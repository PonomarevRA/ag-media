"""Lend a prepared video proxy to the same worker's clothing review exactly once."""

from contextlib import ExitStack, suppress
import os
from pathlib import Path

from voice_paths import temporary_directory
from voice_studio import inference_pilot


MAX_PROXY_BYTES = 32 * 1024**2


def signature(path):
    """Treat unavailable or replaced source and output files as cache misses."""
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class WindowProxies:
    """Keep at most 64 MiB of short, private video proxies per serial worker."""

    def __init__(self):
        """Allocate scratch space only when a prepared scan succeeds."""
        self.entries = {}
        self.sources = {}

    def save(self, window, path, source_key):
        """Transfer one finished MP4 without copying its bytes or extending its audio lifetime."""
        if signature(window[0]) != source_key:
            raise ValueError("Activity source changed while preparing tracks")
        self.sources[window] = source_key
        if not inference_pilot.enabled() or os.getenv("AG_MEDIA_ASD_PROXY", "1") != "1":
            return
        limit = 3 if os.getenv("AG_MEDIA_PROXY_PACK") == "1" else 2
        if window in self.entries or len(self.entries) >= limit:
            return
        with suppress(OSError), ExitStack() as scratch:
            try:
                size = path.stat().st_size
                # The signature records the actual file size before ownership
                # transfers. A short third tail can fit inside the original cap.
                used = sum(proxy_key[2] for _, _, proxy_key, _ in self.entries.values())
                if not 0 < size <= MAX_PROXY_BYTES or used + size > 2 * MAX_PROXY_BYTES:
                    return
                folder = scratch.enter_context(temporary_directory(prefix="asd-proxy-"))
                stored = Path(folder) / "video.mp4"
                path.replace(stored)
                self.entries[window] = source_key, stored, signature(stored), scratch.pop_all()
            except OSError:
                # The worker already has the scan. Normal encoding is still valid.
                return

    def verify_tracks(self, window):
        """Never consume tracks after a source replacement, even when the proxy was evicted."""
        expected = self.sources.pop(window, None)
        if expected is None or signature(window[0]) != expected:
            raise ValueError("Stale activity tracks")

    def take(self, window, target):
        """Return ownership to the consuming temporary directory, or request a fresh encode."""
        entry = self.entries.pop(window, None)
        if entry is None:
            return False
        source_key, path, proxy_key, scratch = entry
        moved = False
        with suppress(OSError), scratch:
            if signature(window[0]) == source_key and signature(path) == proxy_key:
                path.replace(target)
                moved = True
        return moved

    def close(self):
        """Drop all unconsumed files on early stop, window failure or worker retirement."""
        self.sources.clear()
        while self.entries:
            _, entry = self.entries.popitem()
            try:
                entry[-1].close()
            except OSError:
                inference_pilot.event("asd_proxy_cleanup", status="failed")
