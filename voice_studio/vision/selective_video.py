"""Deadline-bound request protocol for the optional AG Container selective decoder."""
import os
from pathlib import Path
import selectors
from struct import Struct
import subprocess
import sys
from time import monotonic

import numpy as np

from voice_studio.core import container_sdk
from voice_studio.inference_pilot import event

from voice_studio.vision.seek_policy import SeekPolicy

HEADER = Struct("=9I")
MAGIC = 0x41474632


def slots_for(clock):
    """Optional SDK transport. Disk or import failures leave the bounded pipe available."""
    if not container_sdk.allowed() or os.getenv("AG_DAG_FRAME_SLOTS") != "1":
        return None
    try:
        from ag_container.decoder_slots import DecoderSlots
        return DecoderSlots(clock.width, clock.height)
    except (ImportError, ValueError, OSError, MemoryError):
        return None


def helper_path():
    """Use only the companion installed alongside this Studio runtime."""
    resources = Path(__file__).resolve().parents[3]
    path = resources / "bin" / "ag-frame-reader"
    if resources.name == "Resources" and path.is_file() and os.access(path, os.X_OK):
        return path
    return None


def receive(pipe, target, deadline):
    """Read one entire record. A partial response cannot be confused with the next one."""
    output = memoryview(target).cast("B")
    with selectors.DefaultSelector() as ready:
        ready.register(pipe, selectors.EVENT_READ)
        filled = 0
        while filled < len(output):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired("ag-frame-reader", 4)
            count = pipe.readinto(output[filled:])
            if count is None:
                if not ready.select(remaining):
                    raise subprocess.TimeoutExpired("ag-frame-reader", 4)
                continue
            if not count:
                raise ValueError("Short native response")
            filled += count


class SelectiveReader:
    """Keep one libavcodec session per worker window, materializing requested ordinals only."""

    def __init__(self, path, source, formats, clock, mode, *, adaptive=False):
        """Start a child with an explicit file, demuxer whitelist and bounded protocol."""
        self.clock = clock
        self.path = path
        self.requests = []
        self.policy = SeekPolicy(clock.keys) if adaptive or mode == "auto" else None
        if mode == "auto":
            permit = os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") not in {"cpu", "off"}
            mode = "metal" if sys.platform == "darwin" and permit else "cpu"
        self.mode = mode
        self.bgr = mode == "metal" and os.getenv("AG_DAG_GPU_BGR") == "1"
        self.frames = self.converted = self.seeks = self.gpu = 0
        self.elapsed_us = self.native_us = 0
        self.slots = slots_for(clock)
        self.mapped = 0
        self.pending = []
        self.ready = {}
        self.reference_reads = 0
        self.physical = -1
        self.pairs = self.hits = self.extra_frames = 0
        self.child = None
        try:
            args = [str(path), str(source), formats, "bgr" if self.bgr else mode]
            descriptors = ()
            if self.slots is not None:
                fd = self.slots.file.fileno()
                descriptors = (fd,)
                args.append(str(fd))
            self.child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                                          stderr=subprocess.DEVNULL, pass_fds=descriptors)
            os.set_blocking(self.child.stdout.fileno(), False)
        except BaseException:
            self.close()
            raise

    def queue_pair(self, first, second):
        """Reserve two free slots. No other writer may use them before drain()."""
        if (not self.bgr or not self.policy or not self.slots or self.pending or self.ready
                or not self.physical < first < second < self.clock.count or not self.slots.both_free()):
            return False
        # A single unused prediction disables speculative work for this window.
        if self.hits < 2 * self.pairs:
            return False
        seek = self.policy.seek(first)
        command = f"{first} {2 + int(seek)} 0\n{second} 0 1\n".encode("ascii")
        if self.child.stdin.write(command) != len(command):
            raise ValueError("Incomplete prediction")
        self.pending = [(first, seek, 0), (second, False, 1)]
        self.pairs += 1
        return True

    def drain(self, deadline):
        """Complete a batch before checking a prediction or making a new request."""
        for index, seek, slot in self.pending:
            image, count, micros, decode_us = self._receive(index, slot, deadline)
            self.ready[index] = (image, count, micros, decode_us, seek)
            self.physical = index
            self.extra_frames += count
        self.pending.clear()

    def request(self, index, deadline):
        """Check the returned ordinal and dimensions before accepting any image data."""
        start = monotonic()
        if self.pending:
            self.drain(deadline)
        if self.ready:
            cached = self.ready.pop(index, None)
            if cached is not None:
                image, count, micros, decode_us, seek = cached
                self.extra_frames -= count
                self.hits += 1
                self._record(index, seek, count, micros, decode_us, True, start)
                return image
            self.ready.clear()
        seek = self.policy.seek(index) if self.policy else not self.converted
        if index <= self.physical:
            seek = True
        slot = self.slots.free_slot() if self.slots else -1
        command = f"{index} {int(seek)} {slot}\n".encode("ascii")
        if self.child.stdin.write(command) != len(command):
            raise ValueError("Incomplete ordinal")
        image, count, micros, decode_us = self._receive(index, slot, deadline)
        self.physical = index
        self._record(index, seek, count, micros, decode_us, slot >= 0, start)
        return image

    def _receive(self, index, slot, deadline):
        """Validate the entire record before exposing a plane or counting a hit."""
        header = bytearray(HEADER.size)
        receive(self.child.stdout, header, deadline)
        magic, number, width, height, count, micros, gpu, decode_us, address = HEADER.unpack(header)
        if (magic != MAGIC or number != index or address != slot + 1 or not 1 <= count <= self.clock.count
                or (width, height) != (self.clock.width, self.clock.height) or gpu != (2 if self.bgr else int(self.mode == "metal"))):
            raise ValueError("Unexpected native response")
        if slot >= 0:
            image = self.slots.view(slot)
        else:
            image = np.empty((height, width, 3), np.uint8)
            receive(self.child.stdout, image, deadline)
            image.setflags(write=False)
        return image, count, micros, decode_us

    def _record(self, index, seek, count, micros, decode_us, mapped, start):
        """Count only demanded results. Track unused predictions separately."""
        self.mapped += int(mapped)
        if self.policy is not None:
            self.policy.observe(index, seek, count, decode_us)
        if os.getenv("AG_DAG_PROFILE") == "1" and len(self.requests) < 64:
            self.requests.append((index, int(seek), count, decode_us))
        self.frames += count
        self.converted += 1
        self.gpu += int(self.mode == "metal")
        self.seeks += seek
        self.native_us += micros
        self.elapsed_us += round((monotonic() - start) * 1_000_000)

    def close(self, *, report=True):
        """Reap blocked writers on failure, finish normally after the last request."""
        if self.slots:
            self.slots.close()
        child, self.child = self.child, None
        if child is None:
            return
        child.stdin.close()
        child.stdout.close()
        try:
            child.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        if report:
            self.end_window()

    def end_window(self):
        """Retain cost estimates between windows, never a previous timeline position."""
        if not self.converted:
            return
        self.ready.clear()
        event("selective_video", backend=self.mode, bgr=self.bgr, received=self.frames, exported=self.converted,
              reference_reads=self.reference_reads,
              pairs=self.pairs, predicted_hits=self.hits, unused_frames=self.extra_frames,
              seeks=self.seeks, metal=self.gpu, native_us=self.native_us, wall_us=self.elapsed_us,
              skipped=self.policy.predicted_savings if self.policy else 0,
              adaptive=self.policy is not None, samples=self.requests, mapped=self.mapped)
        self.requests = []
        self.reference_reads = 0
        self.physical = -1
        self.pairs = self.hits = self.extra_frames = 0
        self.frames = self.converted = self.seeks = self.gpu = self.mapped = 0
        self.elapsed_us = self.native_us = 0
        if self.policy is not None:
            self.policy.prior = None
            self.policy.predicted_savings = 0
