"""Rebuild the listening copy on the original screen or audio recording clock."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
import subprocess
from threading import Timer

from voice_studio.core.analysis_cancel import check_cancelled, kill_worker
from voice_studio.synthesis.engines import ffmpeg

RATE = 16_000
BLOCK_BYTES = 4 * RATE * 2
FFMPEG = ("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n")


@contextmanager
def _audio_pipe(args, *, decode):
    """Own a single unidirectional pipe and reap its child even if isolation fails."""
    with subprocess.Popen(
        [*FFMPEG, *args],
        stdin=subprocess.DEVNULL if decode else subprocess.PIPE,
        stdout=subprocess.PIPE if decode else subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as child:
        stream = child.stdout if decode else child.stdin
        # The timeline can be hours long. Bound even a blocked pipe read/write.
        deadline = Timer(7100, child.kill)
        deadline.daemon = True
        deadline.start()
        try:
            yield stream
            stream.close()
            if child.wait(timeout=30):
                raise ValueError("Не удалось прочитать или сохранить звук записи.")
        finally:
            deadline.cancel()
            kill_worker(child, isolated=False)
            # Closing a killed encoder can flush buffered bytes and mask cancellation.
            with suppress(BrokenPipeError):
                stream.close()


def _decode(media, index):
    """Place late samples and discontinuities on a common zero-based clock before pairing."""
    return _audio_pipe([
        "-copyts", "-protocol_whitelist", "file", "-f", "mov", "-i", str(media),
        "-map", f"0:a:{index}", "-ac", "1", "-af", f"aresample={RATE}:async=1:first_pts=0",
        "-f", "s16le", "pipe:1",
    ], decode=True)


def clean_track_metadata(index, source):
    """Use the same source labels for every cleanup level and channel order."""
    label = "System audio" if source == "system" else "Microphone"
    return [f"-metadata:s:a:{index}", f"handler_name={label} (clean)"]


def _encode(path, source):
    """Encode each source independently, retaining its identity after a lossless remux."""
    return _audio_pipe([
        "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
        "-ar", "48000", "-c:a", "aac", "-b:a", "96k",
        *clean_track_metadata(0, source), str(path),
    ], decode=False)


def _process_blocks(readers, writers, pool):
    """Pair only overlapping raw sources and preserve each channel's final partial block."""
    from voice_studio.app.capture_isolation import isolate_block

    fallback = False
    first = True
    while True:
        check_cancelled()
        blocks = {name: stream.read(BLOCK_BYTES) for name, stream in readers.items()}
        if first and not all(blocks.values()):
            raise ValueError("В записи отсутствует звуковая дорожка.")
        first = False
        if not any(blocks.values()):
            return fallback
        # Queue at most one pair. Both channels see the original system audio,
        # regardless of which worker completes first or which source ends first.
        jobs = {}
        for name, pcm in blocks.items():
            if not pcm:
                continue
            lane = "capture"
            reference = None
            if name == "microphone":
                lane = "archive_mic"
                if blocks.get("system"):
                    reference = blocks["system"][:len(pcm)].ljust(len(pcm), b"\0")
            jobs[name] = pool.submit(isolate_block, pcm, reference, lane=lane)
        for name, job in jobs.items():
            cleaned, mode = job.result()
            pcm = blocks[name]
            if len(cleaned) != len(pcm):
                raise ValueError("Длина очищенного фрагмента изменилась.")
            writers[name].write(cleaned)
            fallback |= mode == "unavailable"


def write_isolated_audio(media: Path, sources: list[str], folder: Path) -> bool:
    """Stage clean.m4a in a private scratch folder and report any unavailable model."""
    if (not isinstance(sources, list) or not 1 <= len(sources) <= 2
            or any(name not in ("system", "microphone") for name in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("Неверные источники звука записи.")
    tracks = [folder / f"{name}.m4a" for name in sources]
    with ExitStack() as stack:
        readers = {}
        writers = {}
        for index, name in enumerate(sources):
            readers[name] = stack.enter_context(_decode(media, index))
            writers[name] = stack.enter_context(_encode(tracks[index], name))
        with ThreadPoolExecutor(max_workers=len(sources), thread_name_prefix="archive-audio") as pool:
            fallback = _process_blocks(readers, writers, pool)
    check_cancelled()
    candidate = tracks[0]
    if len(tracks) > 1:
        candidate = folder / "combined.m4a"
        ffmpeg(["-i", str(tracks[0]), "-i", str(tracks[1]), "-map", "0:a", "-map", "1:a",
                "-c:a", "copy", candidate.name], cwd=folder, timeout=90)
    # A failed or cancelled remux must not publish a truncated listening copy.
    check_cancelled()
    candidate.replace(folder / "clean.m4a")
    return fallback
