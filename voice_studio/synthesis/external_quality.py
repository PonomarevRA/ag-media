"""Conservative signal checks on a freshly rendered external take, before dubbing."""

from array import array
from math import cos, log10, pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import wave

from voice_studio.audio.pauses import MIN_PAUSE_MS, WINDOW

# A step below roughly -48 dBFS rarely warrants touching a quiet consonant.
_EDGE_FLOOR = 128


def _samples(raw):
    """Read little-endian PCM16 on either host byte order."""
    values = array("h", raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def _measure(path):
    """Scan 20 ms windows with bounded memory. Treat stereo as interleaved energy."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getparams()[:4]
        if channels not in (1, 2) or width != 2 or not 8000 <= rate <= 192000:
            raise ValueError("Ожидается моно или стерео WAV PCM16.")
        hop = round(rate * WINDOW)
        peak = clipped = energy = active = 0
        first, last = frames, 0
        for start in range(0, frames, hop):
            count = min(hop, frames - start)
            raw = wav.readframes(count)
            if len(raw) != count * channels * 2:
                raise ValueError("Неполный WAV от внешней модели.")
            values = _samples(raw)
            top = max(abs(min(values)), abs(max(values)))
            peak = max(peak, top)
            clipped += values.count(-32768) + values.count(32767)
            # Guard even faint word edges. Use a higher RMS threshold for level
            # matching so long internal pauses cannot inflate the requested gain.
            if top > 8:
                first, last = min(first, start), start + count
                power = sum(value * value for value in values)
                if power >= len(values) * 32 ** 2:
                    energy += power
                    active += len(values)
    if not active:
        raise ValueError("Внешняя модель вернула пустой или неслышимый дубль.")
    if clipped * 100 >= active:
        raise ValueError("Сильный клиппинг во внешнем дубле. Уменьшите уровень у источника.")
    metrics = {
        "sampleRateHz": rate, "channels": channels, "durationMs": round(frames * 1000 / rate),
        "peakDbfs": round(20 * log10(peak / 32768), 3),
        "activeRmsDbfs": round(10 * log10(energy / active / 32768 ** 2), 3),
        "clippedFraction": clipped / (frames * channels),
    }
    return metrics, first, frames - last


def _render(source, target, head, tail, gain):
    """Trim whole frames and use one headroom-limited gain for both channels."""
    multiplier = 10 ** (gain / 20)
    with wave.open(str(source), "rb") as src, wave.open(str(target), "wb") as dst:
        dst.setparams(src.getparams())
        src.setpos(head)
        remaining = src.getnframes() - head - tail
        while remaining:
            count = min(8192, remaining)
            raw = src.readframes(count)
            if len(raw) != count * src.getnchannels() * 2:
                raise ValueError("Неполный WAV от внешней модели.")
            if gain:
                values = _samples(raw)
                for index, value in enumerate(values):
                    values[index] = round(value * multiplier)
                if sys.byteorder != "little":
                    values.byteswap()
                raw = values.tobytes()
            dst.writeframesraw(raw)
            remaining -= count


def _ease_edge(raw, *, incoming):
    """Taper at most 3 ms to zero, leaving low-level onsets and tails intact."""
    values = _samples(raw)
    if len(values) < 2 or abs(values[0 if incoming else -1]) <= _EDGE_FLOOR:
        return raw
    for offset in range(len(values)):
        index = offset if incoming else -1 - offset
        weight = (1 - cos(pi * offset / (len(values) - 1))) / 2
        values[index] = round(values[index] * weight)
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _write_seam(writer, left, silence_frames, right):
    """Ease sharp steps only. No overlaps, inserted gain, or time shifts."""
    if len(left) >= 4 and len(right) >= 4 and not silence_frames:
        # A steep but continuous slope can have a large adjacent difference.
        a, b = _samples(left[-4:])
        c, d = _samples(right[:4])
        step = c - b
        mismatch = max(abs(step - (b - a)), abs(step - (d - c)))
        if abs(step) <= _EDGE_FLOOR or mismatch <= _EDGE_FLOOR:
            writer.writeframesraw(left + right)
            return
    if silence_frames or (left and right):
        left = _ease_edge(left, incoming=False)
        right = _ease_edge(right, incoming=True)
    writer.writeframesraw(left)
    writer.writeframesraw(bytes(2 * silence_frames))
    writer.writeframesraw(right)


def _write_phrase(writer, path, start, end_trim, pending, rest):
    """Stream the middle unchanged and hold just the last edge for the next join."""
    with wave.open(str(path), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, 24000):
            raise ValueError("Ожидается моно WAV PCM16 24 кГц.")
        audio.setpos(start)
        frames = audio.getnframes() - start - end_trim
        # Reserve disjoint edges, even when a cue is shorter than 6 ms.
        edge = min(3 * 24, frames // 2)
        _write_seam(writer, pending, rest, audio.readframes(edge))
        remaining = frames - 2 * edge
        while remaining:
            count = min(8192, remaining)
            writer.writeframesraw(audio.readframes(count))
            remaining -= count
        tail = audio.readframes(edge)
        if audio.tell() != start + frames:
            raise ValueError("Неполный WAV при склейке фраз.")
        return tail


def join_phrases(parts, output: Path, *, preserve_padding=False):
    """Join normalized sentences, keeping native padding when explicitly requested.

    For external takes, retain up to 40 ms of silence on either side and include
    these margins in the rest budget. Built-in takes can keep all original
    samples and append the entire requested rest, including any final rest.
    """
    borders = []
    for path, _ in parts:
        if preserve_padding:
            borders.append((0, 0))
            continue
        metrics, head, tail = _measure(path)
        if metrics["sampleRateHz"] != 24000 or metrics["channels"] != 1:
            raise ValueError("Ожидается моно WAV 24 кГц.")
        borders.append((head, tail))
    margin = 40 * 24
    with wave.open(str(output), "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", ""))
        pending, rest = b"", 0
        for index, (path, pause_ms) in enumerate(parts):
            head, tail = borders[index]
            start = max(0, head - margin) if index else 0
            last = index == len(parts) - 1
            end_trim = 0 if last else max(0, tail - margin)
            pending = _write_phrase(writer, path, start, end_trim, pending, rest)
            rest = pause_ms * 24 if preserve_padding else 0
            if not last:
                saved = min(margin, tail) + min(margin, borders[index + 1][0])
                rest = max(0, pause_ms * 24 - saved)
        _write_seam(writer, pending, rest, b"")


def prepare_take(path: Path) -> dict:
    """Check a private PCM16 working copy. Replace it atomically only after remeasurement.

    The report describes signal levels, not voice similarity. No resampling, EQ,
    compression or removal of pauses inside the utterance.
    """
    path = Path(path)
    try:
        before, head, tail = _measure(path)
        rate = before["sampleRateHz"]
        threshold = round(rate * MIN_PAUSE_MS / 1000)
        head = head - round(rate * .12) if head > threshold else 0
        tail = tail - round(rate * .18) if tail > threshold else 0
        warnings = []
        gain = 0.
        if before["clippedFraction"]:
            warnings.append("clipping")
        if before["activeRmsDbfs"] < -30:
            warnings.append("quiet")
            gain = max(0., min(6., -2. - before["peakDbfs"]))
        after = before
        if head or tail or gain:
            with TemporaryDirectory(dir=path.parent) as folder:
                candidate = Path(folder) / "checked.wav"
                _render(path, candidate, head, tail, gain)
                after, _, _ = _measure(candidate)
                candidate.replace(path)
    except (EOFError, wave.Error) as error:
        raise ValueError("Некорректный WAV от внешней модели.") from error
    return {"before": before, "after": after, "warnings": warnings, "gainDb": round(gain, 3),
            "trimStartMs": round(head * 1000 / rate), "trimEndMs": round(tail * 1000 / rate)}
