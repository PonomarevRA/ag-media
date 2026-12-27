"""Select native video frames for geometry and scene analysis without importing either worker."""

from threading import Event

from voice_studio.vision.scene.clock import CLOCK_FILTER, read_frame_clock
from voice_studio.vision.scene.selection import frame_selection


class ScanCancellation(Event):
    """Stop abandoned scans locally, while respecting the original request's cancellation."""

    def __init__(self, parent):
        """Keep the caller's signal read-only on a failed sibling stage."""
        super().__init__()
        self.parent = parent

    def is_set(self):
        """Allow either the parent or the local cleanup to stop the decoder."""
        return super().is_set() or (self.parent is not None and self.parent.is_set())


def scan_frames(ffmpeg, inputs, folder, *, include_scores=False):
    """
    Run ffmpeg on inputs and read native timestamps and hard cuts from folder.

    Set include_scores to also return per-frame change scores for peak detection.
    Decoder errors and cancellation propagate to the caller.
    """
    ffmpeg([*inputs, "-map", "0:V:0", "-an", "-sn", "-filter_threads", "2", "-vf", CLOCK_FILTER,
            "-f", "null", "-"], cwd=folder, timeout=900)
    return read_frame_clock(folder, include_scores=include_scores)


def decode_samples(ffmpeg, inputs, folder, plan, *, thumbnails=False, native=False, lossless=False,
                   max_side=1920, timeout=900):
    """
    Run ffmpeg on inputs and save the source ordinals in plan as numbered images in folder.

    Use native resolution or limit the longer side to max_side pixels (48 for thumbnails).
    Native and lossless output use PNG. Decoder errors, cancellation and the timeout in
    seconds propagate to the caller.
    """
    expression = frame_selection(plan)
    limit = 48 if thumbnails else max_side
    filters = f"select='{expression}'"
    if not native:
        filters += f",scale='min({limit},iw)':'min({limit},ih)':force_original_aspect_ratio=decrease"
    filter_file = folder / "frames.filter"
    filter_file.write_text(filters, encoding="utf-8")
    png = native or lossless
    encoding = ["-pix_fmt", "rgb24"] if png else ["-q:v", "3"]
    if png:
        # Native UI crops are transient too. Reduce deflate work without
        # changing the RGB pixels used for text or layout measurements.
        encoding.extend(["-compression_level", "2"])
    output = "%04d.png" if png else "%04d.jpg"
    ffmpeg([*inputs, "-map", "0:V:0", "-an", "-sn", "-filter_threads", "2", "-filter_script:v", str(filter_file),
            "-fps_mode", "passthrough", "-start_number", "0", *encoding, "-threads:v", "2",
            "-frames:v", str(len(plan)), str(folder / output)], timeout=timeout)
