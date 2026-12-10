"""Stream lossless geometry samples through one fixed-size RGB/BGR buffer pool."""

from contextlib import contextmanager
from pathlib import Path
import subprocess

from voice_studio.vision.frame_changes import _read_frame
from voice_studio.vision.scene.selection import frame_selection


def geometry_frame_command(inputs, folder, plan, max_side):
    """Use the same frame ordinals, scale and RGB conversion as lossless PNG sampling."""
    filters = (f"select='{frame_selection(plan)}',"
               f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease")
    path = Path(folder) / "geometry-frames.filter"
    path.write_text(filters, encoding="utf-8")
    return ["ffmpeg", "-nostdin", "-v", "error", *inputs, "-map", "0:V:0", "-an", "-sn",
            "-filter_threads", "2", "-filter_script:v", str(path), "-fps_mode", "passthrough",
            "-pix_fmt", "rgb24", "-threads:v", "2", "-frames:v", str(len(plan)),
            "-c:v", "ppm", "-f", "image2pipe", "pipe:1"]


class GeometryFrameReader:
    """Decode FFmpeg's P6 frames into a bounded pool while earlier frames are in use."""

    def __init__(self, stream, max_side, slots=2):
        self.stream = stream
        self.max_side = max_side
        self.slots = slots
        self.shape = None
        self.rgb = self.byte_view = self.bgr = None

    def read(self, index):
        """Fill a leased BGR frame and reject truncated or oversized output."""
        import cv2
        import numpy as np

        if self.stream.readline(4) != b"P6\n":
            raise ValueError("Expected a complete PPM frame from FFmpeg")
        dimensions = self.stream.readline(32).split()
        if len(dimensions) != 2 or not all(value.isdigit() for value in dimensions):
            raise ValueError("Invalid PPM geometry sample dimensions")
        width, height = map(int, dimensions)
        if min(width, height) < 1 or max(width, height) > self.max_side or self.stream.readline(8) != b"255\n":
            raise ValueError("PPM geometry sample exceeds the expected size or bit depth")
        shape = (height, width, 3)
        if shape != self.shape:
            self.shape = shape
            self.rgb = np.empty(shape, np.uint8)
            self.byte_view = memoryview(self.rgb).cast("B")
            self.bgr = tuple(np.empty(shape, np.uint8) for _ in range(self.slots))
        if not _read_frame(self.stream, self.byte_view):
            raise ValueError("Incomplete PPM geometry sample")
        result = self.bgr[index % self.slots]
        cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR, dst=result)
        return result


@contextmanager
def geometry_frame_pipe(command, max_side, *, slots=2):
    """Own the decoder until all samples are consumed, including on worker failure."""
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as decoder:
        try:
            yield GeometryFrameReader(decoder.stdout, max_side, slots).read
            if decoder.stdout.read(1) or decoder.wait(timeout=3):
                raise ValueError("FFmpeg did not finish the geometry sample stream")
        finally:
            if decoder.poll() is None:
                decoder.kill()
                decoder.wait()
