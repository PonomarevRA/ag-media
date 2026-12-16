"""Exchange selected BGR frames via request-private file-backed shared pages."""

import mmap
import os
import shutil
import subprocess
import tempfile
from time import monotonic, sleep

from voice_studio import inference_pilot
from voice_studio.core import host_limits
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.core.media_resources import resource_override
from voice_studio.vision.geometry_reuse import verified_frame_store

MIB = 1024 ** 2
MAX_BYTES = 512 * MIB
RECEIPT = "frames-mapped.count"


def offer(inputs, folder, request, max_side):
    """Limit raw output to unscaled verified frames within the job and scratch budgets."""
    size = request.get("sourceSize")
    if os.name != "posix" or not size or not verified_frame_store(inputs, size):
        return False
    from voice_studio import runtime_policy

    if not runtime_policy.enabled("frames"):
        return False
    width, height = size
    if any(type(n) is not int or not 0 < n <= max_side for n in (width, height)):
        return False
    needed = width * height * 3 * len(request["samples"])
    total, available = host_limits.memory()
    budget = resource_override("VOICE_MEMORY_MIB", min(total, available)) * MIB // 16
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return False
    if not 0 < needed <= min(MAX_BYTES, budget, free - 64 * MIB):
        inference_pilot.event("frame_share_skip", reason="budget", bytes=needed)
        return False
    return True


def report(folder, request):
    """Acknowledge completed reads in the upload context, including resident-worker jobs."""
    from voice_studio import runtime_policy

    width, height = request["sourceSize"]
    count = len(request["samples"])
    try:
        receipt = (folder / RECEIPT).read_text(encoding="ascii")
    except (OSError, UnicodeError):
        receipt = None
    if receipt != str(count):
        runtime_policy.reject("frames", "incomplete-mapping")
        return
    runtime_policy.used("frames")
    inference_pilot.event("frame_share", samples=count, bytes=width * height * 3 * count,
                          transport="mmap", reader_copies=0)


def mapped_command(command, limit):
    """Keep the original ordinal selector and encoder thread budget for raw BGR output."""
    prefix = command[:command.index("-pix_fmt")]
    frames = command[command.index("-frames:v") + 1]
    return [*prefix, "-pix_fmt", "bgr24", "-threads:v", "2", "-frames:v", frames,
            "-c:v", "rawvideo", "-fs", str(limit), "-f", "rawvideo", "pipe:1"]


class FrameViews:
    """Lend immutable views of complete frames while FFmpeg appends later ones."""

    def __init__(self, fd, producer, width, height, count):
        """Keep the output descriptor private and never seek it away from the writer."""
        self.fd = fd
        self.producer = producer
        self.shape = height, width, 3
        self.stride = width * height * 3
        self.count = count
        self.next = 0
        self.deadline = monotonic() + 115

    def read(self, index):
        """Map just one published frame, keeping earlier views valid for motion analysis."""
        import numpy as np

        check_cancelled()
        if index != self.next or index >= self.count:
            raise ValueError("Unexpected shared frame ordinal")
        start = index * self.stride
        end = start + self.stride
        # POSIX dup2 shares the output offset. A completed write advances it and the
        # decoder is append-only. Never expose a partially published pixel plane.
        while os.lseek(self.fd, 0, os.SEEK_CUR) < end:
            check_cancelled()
            if self.producer.poll() is not None:
                if os.lseek(self.fd, 0, os.SEEK_CUR) < end:
                    raise ValueError("Incomplete shared geometry frame")
                break
            if monotonic() >= self.deadline:
                raise TimeoutError("Shared frame decoder stalled")
            sleep(.002)
        base = start - start % mmap.ALLOCATIONGRANULARITY
        mapping = mmap.mmap(self.fd, end - base, access=mmap.ACCESS_READ, offset=base)
        # NumPy owns the mapping reference until the final analysis view is released.
        image = np.ndarray(self.shape, dtype=np.uint8, buffer=mapping, offset=start - base)
        self.next += 1
        return image


def measure(folder, request, workers, analyze):
    """Decode into shared pages, reclaiming the unnamed store even on worker death."""
    width, height = request["sourceSize"]
    count = len(request["samples"])
    expected = width * height * 3 * count
    if not 0 < expected <= MAX_BYTES:
        raise ValueError("Invalid geometry byte budget")
    # A resident process and its one-shot retry may use the same request directory.
    (folder / RECEIPT).unlink(missing_ok=True)
    command = mapped_command(request["frameCommand"], expected)
    with tempfile.TemporaryFile(dir=folder, buffering=0) as out:
        with subprocess.Popen(command, stdout=out, stdin=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as decoder:
            try:
                views = FrameViews(out.fileno(), decoder, width, height, count)
                rows = analyze(request, views.read, workers=workers)
                if (views.next != count or decoder.wait(timeout=3)
                        or os.fstat(out.fileno()).st_size != expected):
                    raise ValueError("Shared frame count or geometry changed")
            finally:
                if decoder.poll() is None:
                    decoder.kill()
                    decoder.wait()
    (folder / RECEIPT).write_text(str(count), encoding="ascii")
    return rows
