"""Sample-aligned voice isolation shared by capture, archive and mixer."""

from array import array
import atexit
from pathlib import Path
import socket
import struct
import subprocess
import sys
from threading import Lock
from time import monotonic

from voice_paths import temporary_directory
from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command


class CaptureReference:
    """Match microphone chunks to recent raw speaker audio on the recording clock."""

    def __init__(self):
        """Retain at most two recent system windows per desktop service."""
        self._lock = Lock()
        self._system = []

    def align(self, session, source, start_ms, pcm):
        """Trim and zero-pad overlaps at 32 bytes/ms without crossing session boundaries."""
        with self._lock:
            now = monotonic()
            self._system = [item for item in self._system if item[0] == session and now - item[1] < 30]
            if source == "system":
                self._system = self._system[-1:] + [(session, now, start_ms, pcm)]
                return None
            result = None
            for _, _, start, block in self._system:
                offset = (start - start_ms) * 32
                left, right = max(0, offset), min(len(pcm), offset + len(block))
                if left < right:
                    if result is None:
                        result = bytearray(len(pcm))
                    result[left:right] = block[left-offset:right-offset]
            return bytes(result) if result is not None else None


class _Lane:
    """Serialize access per stream. No large native imports in the HTTP server."""

    def __init__(self):
        """Defer socket and model creation until the first non-silent request."""
        self.lock = Lock()
        self.process = None
        self.channel = None

    def close(self):
        """Release and reap the worker on exit, timeout or protocol failure."""
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process = None

    def _start(self):
        """Use a private duplex socket so shutdown and timeouts cannot leave a blocked reader."""
        self.close()
        self.channel, peer = socket.socketpair()
        self.channel.settimeout(15)
        with peer:
            self.process = subprocess.Popen(
                worker_command(sys.executable, "voice_studio.workers.capture_isolation_worker"),
                stdin=peer, stdout=peer, stderr=subprocess.DEVNULL,
                env=runtime_environment("sherpa", extra_groups=("dub-background", "light-asd")),
            )

    def process_block(self, pcm, reference):
        """Retry an expired socket once. Bound failures and degrade to the ordinary filter."""
        with self.lock:
            for attempt in range(2):
                try:
                    if self.process is None or self.process.poll() is not None:
                        self._start()
                    self.channel.sendall(struct.pack("!IB", len(pcm), reference is not None))
                    self.channel.sendall(pcm)
                    if reference is not None:
                        self.channel.sendall(reference)
                    reply = bytearray(len(pcm) + 1)
                    remaining = memoryview(reply)
                    while remaining:
                        n = self.channel.recv_into(remaining)
                        if not n:
                            raise ConnectionResetError()
                        remaining = remaining[n:]
                    mode = {b"M": "mrx", b"S": "strong", b"U": "unavailable"}.get(bytes(reply[:1]))
                    if not mode:
                        raise OSError("Invalid isolation reply")
                    return bytes(memoryview(reply)[1:]), mode
                except OSError as exc:
                    self.close()
                    if attempt or not isinstance(exc, (ConnectionResetError, BrokenPipeError)):
                        break
            return pcm, "unavailable"


_LANES = {key: _Lane() for key in ("capture", "archive_mic", "system", "microphone")}
for _lane in _LANES.values():
    atexit.register(_lane.close)


def _strong(pcm, *, microphone=False):
    """Apply the existing strong filter in memory, maintaining the input sample clock."""
    from voice_studio.audio.capture_filters import MIC_LEVEL, VOICE_LEVEL, noise_filter

    with temporary_directory() as folder:
        level = MIC_LEVEL if microphone else VOICE_LEVEL
        chain = (f"aresample=48000,{noise_filter(Path(folder), 3)},{level},"
                 f"aresample=16000,apad,atrim=end_sample={len(pcm)//2}")
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1",
             "-i", "pipe:0", "-af", chain, "-f", "s16le", "pipe:1"],
            input=pcm, capture_output=True, timeout=5, cwd=folder,
        )
    if result.returncode or len(result.stdout) != len(pcm):
        raise ValueError("Не удалось очистить звук без изменения длительности.")
    return result.stdout


def _level_dialogue(pcm, *, microphone=False):
    """Level MRX output with more headroom for quiet microphone speech."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(max(samples), -min(samples), 1)
    makeup = 3.0
    if microphone:
        # Measure the level of active samples. Sparse peaks should limit only
        # themselves and must not set the gain of an entire quiet phrase.
        energy = 0
        count = 0
        for value in samples:
            if abs(value) >= 48:
                energy += value * value
                count += 1
        makeup = max(1.0, min(20.0, 3100 / (energy / count) ** 0.5)) if count else 1.0
    gain = makeup if microphone else min(makeup, 27_525 / peak)
    for index, value in enumerate(samples):
        amplified = value * gain
        if microphone and abs(amplified) > 19_660:
            # Soft knee starting at 0.6 full scale, asymptotic to 0.84.
            excess = abs(amplified) - 19_660
            limited = 19_660 + 7865 * excess / (7865 + excess)
            amplified = limited if amplified > 0 else -limited
        samples[index] = round(amplified)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def isolate_block(pcm, reference=None, *, lane="capture"):
    """Never pass a failed ML result to an output as successfully isolated speech."""
    if not 0 < len(pcm) <= 192000 or len(pcm) % 2 or (reference is not None and len(reference) != len(pcm)):
        raise ValueError("Некорректная длина звукового фрагмента.")
    if pcm.count(0) == len(pcm):
        return pcm, "strong"
    cleaned, mode = _LANES[lane].process_block(pcm, reference)
    microphone = lane == "archive_mic"
    if mode == "mrx":
        return _level_dialogue(cleaned, microphone=microphone), mode
    return _strong(cleaned, microphone=microphone), mode
