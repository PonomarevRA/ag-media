"""Transfer slow reference contours to synthesized speech on its existing sample clock."""

from array import array
from contextlib import ExitStack
import logging
from math import log10
from pathlib import Path
import subprocess
import sys
import wave

from voice_paths import temporary_directory
from voice_studio.audio.pauses import quiet_spans
from voice_studio.prosody.matrix_semantics import MatrixSemantics
from voice_studio.synthesis.dub_local_prosody import shape_local_prosody
from voice_studio.synthesis.expressive_dub import level_shape, mix_correction, pitch_candidate
from voice_studio.synthesis.prosody_alignment import RATE, write_pcm

MIN_BLOCK_MS = 440
MAX_CUE_MS = 24_000
MIN_PAUSE_MS = 80
MAX_GAIN_DB = 4.0
AUDIO_ERRORS = (OSError, ValueError, wave.Error, subprocess.SubprocessError)


def _sample(ms):
    """Convert source milliseconds to mono PCM sample indices."""
    return ms * RATE // 1000


def _slot(audio, start, end):
    """Read an entire slot or return empty PCM if it extends outside the stem."""
    if not 0 <= start < end <= audio.getnframes():
        return b""
    audio.setpos(start)
    return audio.readframes(end - start)


def _speech_blocks(pcm, path):
    """Split at quiet spans of four or more 20 ms frames, with substantial speech on both sides."""
    write_pcm(path, pcm)
    frames = len(pcm) // 2
    blocks = []
    left = 0
    minimum = _sample(MIN_BLOCK_MS)
    for span in quiet_spans(path, MIN_PAUSE_MS):
        begin, end = (round(span[key] * RATE) for key in ("start", "end"))
        if begin - left >= minimum and frames - end >= minimum:
            blocks.append((left, begin))
            left = end
    blocks.append((left, frames))
    return blocks


def match_blocks(reference, dry, folder):
    """Align ordered pause-delimited blocks with compatible relative boundaries.

    Return a single broad slot when one side has a pause the other does not,
    or when similarly numbered pauses are too far apart to establish correspondence.
    """
    original = _speech_blocks(reference, folder / "reference-blocks.wav")
    candidate = _speech_blocks(dry, folder / "dub-blocks.wav")
    source_frames, dub_frames = len(reference) // 2, len(dry) // 2
    same_breaks = len(original) == len(candidate) and 1 < len(original) <= 4
    pairs = list(zip(original, candidate))
    if same_breaks:
        for (first, last), (left, right) in pairs:
            starts_close = abs(first / source_frames - left / dub_frames) <= .18
            ends_close = abs(last / source_frames - right / dub_frames) <= .18
            if not starts_close or not ends_close:
                break
        else:
            return pairs, "matched-pauses"
    return [((0, source_frames), (0, dub_frames))], "whole-cue"


def _relative_levels(shape, whole_level):
    """Express the broad points of this block relative to its full cue."""
    level, anchors = shape
    if level is None or whole_level is None:
        return [None] * 3
    return [level + anchor - whole_level if anchor is not None else None for anchor in anchors]


def _peak(pcm):
    """Return peak magnitude of portable PCM16."""
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    return max(map(abs, samples), default=0)


def _bounded_gains(source_levels, dry_levels, dry, pitched):
    """Limit local loudness changes and retain headroom for both processed variants."""
    peak = max(_peak(dry), _peak(pitched))
    boost = min(MAX_GAIN_DB, max(0., 20 * log10(32767 / peak))) if peak else 0.
    gains = []
    for source, current in zip(source_levels, dry_levels, strict=True):
        change = .8 * (source - current) if source is not None and current is not None else 0.
        gains.append(max(-MAX_GAIN_DB, min(boost, change)))
    return gains


def shape_cue(reference, dry, folder, *, background=None):
    """Return equal-length dynamics-only and dynamics+pitch versions and block evidence."""
    reference_shape, dry_shape = level_shape(reference), level_shape(dry)
    ref_level, dub_level = reference_shape[0], dry_shape[0]
    if ref_level is None or dub_level is None:
        return dry, dry, {"status": "skipped", "reason": "no measurable speech"}
    pairs, mode = match_blocks(reference, dry, folder)
    dynamics, full = bytearray(dry), bytearray(dry)
    blocks = []
    for (first, last), (left, right) in pairs:
        source_block, dry_block = reference[2 * first:2 * last], dry[2 * left:2 * right]
        before_source, before_dub = reference_shape, dry_shape
        if mode == "matched-pauses":
            before_source, before_dub = level_shape(source_block), level_shape(dry_block)
        original = _relative_levels(before_source, ref_level)
        generated = _relative_levels(before_dub, dub_level)
        # Pitch is independent of the gain curve, and an absent filter still allows dynamics.
        try:
            bed_block = background[2 * first:2 * last] if background is not None else None
            pitched, pitch = pitch_candidate(source_block, dry_block, folder, background=bed_block)
        except AUDIO_ERRORS:
            pitched, pitch = dry_block, {"status": "skipped", "reason": "pitch processing unavailable"}
        gains = _bounded_gains(original, generated, dry_block, pitched)
        if max(map(abs, gains)) < .2:
            gains = [0.] * 3
        adjusted = mix_correction(dry_block, dry_block, gains) if any(gains) else dry_block
        dynamics[2 * left:2 * right] = adjusted
        full[2 * left:2 * right] = (adjusted if pitched == dry_block else mix_correction(dry_block, pitched, gains))
        measured = _relative_levels(level_shape(adjusted), dub_level)
        blocks.append({
            "sourceOffsetMs": round(1000 * first / RATE), "sourceEndOffsetMs": round(1000 * last / RATE),
            "dubOffsetMs": round(1000 * left / RATE), "dubEndOffsetMs": round(1000 * right / RATE),
            "gainsDb": [round(gain, 2) for gain in gains], "pitch": pitch,
            "sourceLevelDb": original, "beforeLevelDb": generated, "afterLevelDb": measured,
        })
    changed = full != dry or dynamics != dry
    return dynamics, full, {"status": "applied" if changed else "skipped", "match": mode, "blocks": blocks}


def _copy_until(source, targets, end):
    """Copy PCM in bounded chunks to one or both destination tracks."""
    while source.tell() < end:
        pcm = source.readframes(min(RATE, end - source.tell()))
        if not pcm:
            raise ValueError("Incomplete dialogue PCM.")
        for target in targets:
            target.writeframesraw(pcm)


def render_phrase_prosody(reference_path, dry_path, cues, output, *, dynamics_output=None, background_path=None,
                          matrix_languages=None, matrix_automatic=True):
    """Render contour transfer on the video clock and leave gaps and unmatched cues intact.

    The source stem and dub are 24 kHz mono PCM16 starting at the video origin.
    Supplying a second destination produces a level-only comparison in the same pass.
    """
    rows = []
    semantics = MatrixSemantics(*matrix_languages) if matrix_languages and matrix_automatic else None
    with ExitStack() as stack:
        reference = stack.enter_context(wave.open(str(reference_path), "rb"))
        dry = stack.enter_context(wave.open(str(dry_path), "rb"))
        background = stack.enter_context(wave.open(str(background_path), "rb")) if background_path else None
        for stream in (reference, dry) if background is None else (reference, dry, background):
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("Phrase prosody requires 24 kHz mono PCM16.")
        targets = []
        paths = (output,) if dynamics_output is None else (output, dynamics_output)
        for path in paths:
            target = stack.enter_context(wave.open(str(path), "wb"))
            target.setparams(dry.getparams())
            targets.append(target)
        folder = Path(stack.enter_context(temporary_directory(prefix="dub-phrase-contour-")))
        for cue in cues:
            source_start, source_end = (cue[key] for key in ("sourceSpeechStartMs", "sourceSpeechEndMs"))
            dub_start, dub_end = (cue[key] for key in ("renderedStartMs", "renderedEndMs"))
            left, right = _sample(dub_start), _sample(dub_end)
            if not dry.tell() <= left < right <= dry.getnframes():
                continue
            duration = min(source_end - source_start, dub_end - dub_start)
            if duration < MIN_BLOCK_MS or max(source_end - source_start, dub_end - dub_start) > MAX_CUE_MS:
                continue
            source = _slot(reference, _sample(source_start), _sample(source_end))
            if not source:
                continue
            bed = _slot(background, _sample(source_start), _sample(source_end)) if background else None
            _copy_until(dry, targets, left)
            candidate = dry.readframes(right - left)
            level, full, evidence = shape_cue(source, candidate, folder, background=bed if bed else None)
            if matrix_languages and (matrix_automatic or cue.get("prosodyBlockPlan")):
                source_language, dub_language = matrix_languages
                text_key = "englishText" if dub_language == "en" else "targetText"
                full, local = shape_local_prosody(source, full, folder, source_language=source_language,
                                                  dub_language=dub_language, source_text=cue.get("sourceText", ""),
                                                  dub_text=cue.get("spokenText") or cue.get(text_key, ""),
                                                  background=bed or None, semantics=semantics,
                                                  block_plan=cue.get("prosodyBlockPlan"))
                evidence["localMatrix"] = local
                if local["status"] == "applied":
                    evidence["status"] = "applied"
            targets[0].writeframesraw(full)
            if dynamics_output is not None:
                targets[1].writeframesraw(level)
            rows.append({"cueStartMs": cue["startMs"], "sourceStartMs": source_start,
                         "dubStartMs": dub_start, **evidence})
        _copy_until(dry, targets, dry.getnframes())
    return rows


def apply_phrase_prosody(reference, dialogue, cues, *, background_path=None, matrix_languages=None,
                         matrix_automatic=True):
    """Replace fitted dialogue atomically only when the optional acoustic stage succeeds."""
    output = dialogue.with_name("dialogue-with-source-prosody.wav")
    try:
        rows = render_phrase_prosody(reference, dialogue, cues, output, background_path=background_path,
                                     matrix_languages=matrix_languages, matrix_automatic=matrix_automatic)
        changed = sum(row["status"] == "applied" for row in rows)
        if changed:
            output.replace(dialogue)
        return {"status": "applied" if changed else "no-evidence", "appliedCues": changed, "cues": rows}
    except AUDIO_ERRORS as error:
        logging.getLogger(__name__).warning("Optional phrase prosody failed: %s", error)
        return {"status": "unavailable"}
    finally:
        output.unlink(missing_ok=True)
