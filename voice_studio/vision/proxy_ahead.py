"""Overlap one private FFmpeg encode with the previous face scan, never drop a window."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
from time import perf_counter

from voice_paths import temporary_directory
from voice_studio import inference_pilot, stream_resources
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.mod_runtime import submit_with_context
from voice_studio.vision.activity_proxies import WindowProxies, signature


def encode(ffmpeg, window, proxy):
    """Use the exact same seek, sampling, scaling and encoder for both paths."""
    source, formats, start, end, _ = window
    seek = ["-ss", str(start / 1000)] if start else []
    ffmpeg(["-protocol_whitelist", "file,pipe", "-format_whitelist", formats, *seek,
            "-i", source, "-map", "0:V:0", "-an",
            "-vf", "fps=25:start_time=0,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-t", str((end - start) / 1000), "-c:v", "libx264", "-preset", "ultrafast", str(proxy)], timeout=30)


def attach(stack, workers, plan, done):
    """Share one extra producer across admitted lanes, retiring it before its private files."""
    width = len(workers)
    if (os.getenv("AG_DAG_PROXY_AHEAD") != "1" or os.getenv("AG_MEDIA_ASD_PROXY", "1") != "1"
            or not 2 <= width <= 3 or not width < len(plan) <= width * 3
            or stream_resources.target_mib() < 4096):
        return
    pending = [WindowProxies() for _ in workers]
    for cache in pending:
        stack.callback(cache.close)
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-proxy"))
    for index, worker in enumerate(workers):
        worker.proxy_ahead = ProxyAhead(pool, pending[index], plan[index::width], done)


class ProxyAhead:
    """Allow at most one outstanding encode per lane on a single upload."""

    def __init__(self, pool, cache, windows, done):
        """Associate adjacent windows only within this worker's ordered partition."""
        self.pool, self.cache, self.done = pool, cache, done
        self.following = {current[2:]: following[2:] for current, following in zip(windows, windows[1:])}
        self.pending = None

    def start(self, ffmpeg, window):
        """Queue only after the current proxy exists, giving foreground work priority."""
        bounds = self.following.get(window[2:4])
        if bounds and not self.done.is_set() and self.pending is None:
            following = (*window[:2], *bounds, window[4])
            self.pending = submit_with_context(self.pool, self._produce, ffmpeg, following)

    def _produce(self, ffmpeg, window):
        """Skip speculation under pressure. Revalidate both files before handing them off."""
        check_cancelled()
        if self.done.is_set():
            return
        resident = stream_resources.tree_mib(stream_resources.host_root())
        if resident is None or resident + 1024 > stream_resources.target_mib():
            return
        started = perf_counter()
        try:
            with temporary_directory() as folder:
                # Leave space for normal windows, grayscale spools and the final report.
                if disk_usage(folder).free < 512 * 1024**2:
                    return
                key = signature(window[0])
                path = Path(folder) / "video.mp4"
                encode(ffmpeg, window, path)
                self.cache.save(window, path, key)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            inference_pilot.event("proxy_ahead_miss", reason=type(exc).__name__)
            return
        inference_pilot.event("proxy_ahead_encode", elapsed_ms=round((perf_counter() - started) * 1000))

    def take(self, window, target):
        """Never use a speculative result after cancellation or a failed identity check."""
        if self.pending is None:
            return False
        future, self.pending = self.pending, None
        future.result()
        check_cancelled()
        return self.cache.take(window, target)
