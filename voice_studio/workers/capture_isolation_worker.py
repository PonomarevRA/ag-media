"""Bound the lifetime of optional ML runtimes independently of the desktop server."""

import select
import struct
import sys

from voice_studio.audio.capture_isolation import VoiceIsolation


def main():
    """Serve one request at a time over the inherited private socket, then expire on idle."""
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    processor = VoiceIsolation()
    codes = {"mrx": b"M", "strong": b"S", "unavailable": b"U"}
    while select.select([reader], [], [], 120)[0]:
        header = reader.read(5)
        if len(header) != 5:
            break
        size, paired = struct.unpack("!IB", header)
        if not 0 < size <= 192000 or size % 2 or paired > 1:
            break
        pcm = reader.read(size)
        reference = reader.read(size) if paired else None
        if len(pcm) != size or (paired and len(reference) != size):
            break
        cleaned, mode = processor.process(pcm, reference)
        if len(cleaned) != size:
            break
        writer.write(codes[mode])
        writer.write(cleaned)
        writer.flush()
        del pcm, reference, cleaned


if __name__ == "__main__":
    main()
