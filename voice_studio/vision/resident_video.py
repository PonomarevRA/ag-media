"""A bounded sequential FFmpeg cursor for source-resolution model inputs."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import get_ident
from pathlib import Path
import selectors
import subprocess
from time import monotonic

import numpy as np

from voice_studio.inference_pilot import enabled, event
from voice_studio.vision.geometry_reuse import identity
from voice_studio.vision.source_clock import probe


_CURRENT = ContextVar("resident_native_reader", default=None)


class NativeReader:
    """Serve a monotone window. Never recycle pixels already handed to a caller."""

    def __init__(self, source, formats):
        """Open only on demand. Multiple windows may run on different worker processes."""
        self.pid = os.getpid()
        self.thread = get_ident()
        self.source = Path(source)
        self.formats = formats
        self.stamp = identity(self.source)
        self.process = None
        self.clock = None
        self.selective = None
        self.session = self.session_key = self.trial = None
        self.open_us = 0
        self.disabled = not self.stamp or not self.source.is_file()
        self.position = self.last = -1
        self.image = None
        self.reads = self.decoded = self.served = self.repeated = 0

    def _start(self, millis, index):
        """Run a single lossless raw stream with backpressure for up to 15 seconds."""
        self.position = index - 1
        self.last = min(self.clock.count, index + int(self.clock.rate * 15))
        self.process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror",
            "-protocol_whitelist", "file,pipe", "-format_whitelist", self.formats,
            "-ss", f"{millis / 1000:.3f}", "-threads:v", "2", "-i", str(self.source),
            "-map", "0:V:0", "-an", "-sn", "-filter_threads", "1",
            "-fps_mode", "passthrough", "-frames:v", str(self.last - index),
            "-c:v", "rawvideo", "-threads:v", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)

    def _advance(self, index, deadline):
        """Fill the destination directly. Skip intervening frames in that same allocation."""
        image = np.empty((self.clock.height, self.clock.width, 3), np.uint8)
        output = memoryview(image).cast("B")
        pipe = self.process.stdout
        os.set_blocking(pipe.fileno(), False)
        with selectors.DefaultSelector() as ready:
            ready.register(pipe, selectors.EVENT_READ)
            while self.position < index:
                filled = 0
                while filled < len(output):
                    n = pipe.readinto(output[filled:])
                    if n is None:
                        remaining = deadline - monotonic()
                        if remaining <= 0 or not ready.select(remaining):
                            raise subprocess.TimeoutExpired("ffmpeg", 4)
                        continue
                    if monotonic() >= deadline:
                        raise subprocess.TimeoutExpired("ffmpeg", 4)
                    if not n:
                        raise ValueError("Incomplete native frame")
                    filled += n
                self.position += 1
                self.decoded += 1
        image.setflags(write=False)
        self.image = image

    def _selected(self, index, deadline):
        """Use the optional companion only for validated, local monotone scans."""
        mode = os.getenv("AG_DAG_SELECTIVE", "")
        if mode not in ("cpu", "metal", "auto"):
            return False
        from voice_studio.vision.selective_video import SelectiveReader, helper_path
        if self.selective is None:
            path = helper_path()
            if path is None:
                return False
            from voice_studio.vision.decoder_session import current
            self.session = current()
            calibrate = mode == "auto" and os.getenv("AG_DAG_DECODER_TRIAL") == "1"
            self.session_key = (self.source, self.stamp, self.formats, self.clock, path, mode, calibrate,
                                os.getenv("AG_DAG_GPU_BGR"), os.getenv("AG_MEDIA_PILOT_DEVICE"))
            if self.session:
                self.selective = self.session.borrow(self.session_key)
            if self.selective is None and calibrate:
                from voice_studio.vision.decoder_trial import DecoderTrial, allow_trial
                args = path, self.source, self.formats, self.clock
                opened = monotonic()
                self.selective = SelectiveReader(*args, "cpu", adaptive=True)
                self.open_us = round((monotonic() - opened) * 1e6)
                if allow_trial():
                    self.trial = DecoderTrial(*args)
            if self.selective is None:
                self.selective = SelectiveReader(path, self.source, self.formats, self.clock, mode)
        if index == self.position and self.image is not None:
            self.repeated += 1
        else:
            try:
                start = monotonic()
                self.image = self.selective.request(index, deadline)
                if self.trial:
                    elapsed = self.open_us + round((monotonic() - start) * 1e6)
                    self.open_us = 0
                    self.selective, self.image, done = self.trial.compare(
                        self.selective, index, self.image, deadline, elapsed)
                    if done:
                        self.trial = None
            except (OSError, ValueError):
                if mode != "auto" or self.selective.mode != "metal":
                    raise
                # Do not reopen the accelerator after a bad surface or command.
                path = self.selective.path
                self._release()
                if monotonic() >= deadline:
                    raise subprocess.TimeoutExpired("ag-frame-reader", 4)
                event("selective_cpu_recovery")
                self.selective = SelectiveReader(path, self.source, self.formats, self.clock, "cpu",
                                                 adaptive=True)
                self.image = self.selective.request(index, deadline)
            self.position = index
            self.decoded += 1
        return True

    def read(self, millis):
        """Decline unsupported clocks and backwards requests without guessing a frame."""
        self.reads += 1
        if self.disabled or type(millis) is not int:
            return None
        deadline = monotonic() + 4
        try:
            if identity(self.source) != self.stamp:
                raise ValueError("Input changed")
            if self.clock is None:
                self.clock = probe(str(self.source), self.formats, self.stamp)
            index = self.clock.ordinal(millis)
            if index is None or index < self.position:
                return None
            if not self._selected(index, deadline):
                if self.process is not None and index >= self.last:
                    # A sparse forward jump must not strand a writer on an unread pipe.
                    self._release()
                if self.process is None:
                    self._start(millis, index)
                if index != self.position:
                    self._advance(index, deadline)
                else:
                    self.repeated += 1
            if identity(self.source) != self.stamp:
                raise ValueError("Input changed")
            self.served += 1
            return self.image
        except subprocess.TimeoutExpired:
            self.stop()
            raise
        except (OSError, ValueError, LookupError, TypeError, ArithmeticError, subprocess.SubprocessError):
            self.stop()
            return None

    def _release(self):
        """Reap a blocked writer before the worker accepts another window."""
        self.image = None
        if self.trial:
            self.trial.close()
            self.trial = None
        if self.selective is not None:
            self.selective.close()
            self.selective = None
        if self.process is not None:
            child, self.process = self.process, None
            child.stdout.close()
            if child.poll() is None:
                child.kill()
            child.wait()

    def stop(self):
        """Disable further speculative reads after an error or cancellation."""
        self.disabled = True
        self._release()

    def close(self):
        """Report per-window reuse without paths or image content."""
        # An incomplete trial must not lock the next window to the provisional CPU.
        if self.session and self.selective and not self.trial and not self.disabled and self.served:
            self.image = None
            self.session.release(self.session_key, self.selective)
            self.selective = None
        self.stop()
        if self.reads:
            event("native_cursor", requests=self.reads, served=self.served,
                  decoded=self.decoded, repeated=self.repeated)


@contextmanager
def native_scope(source, formats):
    """Share a cursor only on the owning thread, within an explicit worker request."""
    reader = None
    if enabled() and os.name == "posix" and source and os.getenv("AG_DAG_CURSOR") == "1":
        reader = NativeReader(source, formats)
    token = _CURRENT.set(reader)
    try:
        yield reader
    except BaseException:
        if reader is not None:
            reader.stop()
        raise
    finally:
        _CURRENT.reset(token)
        if reader is not None:
            reader.close()


def predict_pair(source, formats, first, second):
    """Expose two future positions only after the last source crop has been released."""
    reader = _CURRENT.get()
    if (not reader or not reader.selective or reader.disabled or reader.pid != os.getpid()
            or reader.thread != get_ident() or reader.formats != formats or reader.source != Path(source)):
        return
    a, b = reader.clock.ordinal(first), reader.clock.ordinal(second)
    if a is None or b is None or not reader.selective.bgr:
        return
    reader.image = None
    try:
        reader.selective.queue_pair(a, b)
    except (OSError, ValueError):
        reader.stop()


def native_view(source, formats, millis):
    """Keep the exact source and allowed demuxers. Other callers use their normal seek."""
    reader = _CURRENT.get()
    if (reader is None or reader.pid != os.getpid() or reader.thread != get_ident() or reader.formats != formats
            or reader.source != Path(source)):
        return None
    return reader.read(millis)
