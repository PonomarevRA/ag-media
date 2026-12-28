"""Decode one video stream with bounded pipe backpressure and an integer PTS clock."""

from contextlib import contextmanager
from queue import Empty, Full, Queue
import re
import subprocess
from threading import Thread

import numpy as np

from voice_studio.core.media_source import LOCAL_FORMATS

_CLOCK = re.compile(rb"\[Parsed_showinfo_\d+ [^]]+\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")


def _timestamps(stderr, clock):
    """Drain FFmpeg diagnostics as they arrive. Pair only numbered showinfo messages with raw frames."""
    overflow = False
    for line in stderr:
        match = _CLOCK.match(line)
        if match and not overflow:
            try:
                clock.put_nowait((int(match[1]), int(match[2])))
            except Full:
                # A broken pipe protocol must fail rather than accumulate the rest of the video.
                overflow = True


@contextmanager
def video_frames(source, info):
    """Limit decoding to one FFmpeg instance and reap it on success, early stop or exception."""
    width, height = info["analysisWidth"], info["analysisHeight"]
    filters = f"scale={width}:{height},settb=1/1000,showinfo=checksum=0"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-xerror",
               *LOCAL_FORMATS, "-threads", "2", "-i", source, "-map", "0:V:0", "-an", "-sn",
               "-filter_threads", "1", "-vf", filters, "-fps_mode", "passthrough", "-threads:v", "1",
               "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    clock = Queue(maxsize=64)
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as decoder:
        reader = Thread(target=_timestamps, args=(decoder.stderr, clock), daemon=True)
        reader.start()
        try:
            yield _read(decoder, clock, width, height, info)
        finally:
            if decoder.poll() is None:
                decoder.kill()
            decoder.wait()
            reader.join(timeout=3)


def _read(decoder, clock, width, height, info):
    """Read only the pixels for the current frame. Never use an average rate for variable-rate input."""
    size = width * height * 3
    index = 0
    previous = None
    while data := decoder.stdout.read(size):
        if len(data) != size:
            raise ValueError("Incomplete decoded frame")
        try:
            number, stamp = clock.get(timeout=5)
        except Empty as exc:
            raise ValueError("Missing decoded presentation time") from exc
        if number != index:
            raise ValueError("Out-of-order frame clock")
        index += 1
        if stamp >= info["endMs"]:
            continue
        if previous is None and abs(stamp - info["startMs"]) <= 1:
            stamp = info["startMs"]
        if stamp < info["startMs"] or stamp == previous:
            continue
        if previous is not None and stamp < previous:
            raise ValueError("Non-monotonic frame clock")
        previous = stamp
        yield stamp, np.frombuffer(data, np.uint8).reshape(height, width, 3)
    if decoder.wait(timeout=10) != 0:
        raise ValueError("Video decoder failed")
