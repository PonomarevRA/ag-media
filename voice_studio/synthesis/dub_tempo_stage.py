"""Integrate optional Russian vowel timing into the dry dialogue export."""

import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from voice_paths import model_path
from voice_studio.core.analysis_cancel import analysis_check_output
from voice_studio.core.optional_runtime import runtime_environment
from voice_studio.core.worker_process import worker_command
from voice_studio.speech.gigaam import MODEL_FILES, SLOT, gigaam_ready
from voice_studio.synthesis.dub_timing import DYNAMIC_TEMPO_MIN_MS, DYNAMIC_TEMPO_MIN_WORDS
from voice_studio.synthesis.prosody_alignment import RATE

FRAMES_PER_MS = RATE // 1000


def prepare_tempo_plan(cues, *, mode="vowels"):
    """Use the final spoken script and the rendered clock, including supplied stress marks."""
    plan = []
    for index, cue in enumerate(cues):
        if cue.get("dubLanguage") != "ru":
            continue
        start, end = cue["renderedStartMs"], cue["renderedEndMs"]
        text = cue.get("spokenText") or cue["targetText"]
        if mode == "phrases" and (end - start < DYNAMIC_TEMPO_MIN_MS
                                  or len(text.split()) < DYNAMIC_TEMPO_MIN_WORDS):
            continue
        if not 700 <= end - start <= 24_000:
            continue
        first = start * FRAMES_PER_MS
        frames = cue.get("renderedFrames", (end - start) * FRAMES_PER_MS)
        plan.append({"index": index, "start": first, "stop": first + frames,
                     "text": text})
    return plan


def apply_local_tempo(dialogue, cues, *, mode="vowels"):
    """Replace the dry dialogue only after the isolated worker verifies the source clock."""
    plan = prepare_tempo_plan(cues, mode=mode)
    if not plan or not gigaam_ready() or not SLOT.acquire(blocking=False):
        return
    try:
        with TemporaryDirectory(prefix="vowel-tempo-", dir=dialogue.parent) as folder:
            plan_path = Path(folder) / "cues.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            destination = Path(folder) / "dialogue.wav"
            command = worker_command(sys.executable, "voice_studio.synthesis.dub_phoneme_tempo",
                                     dialogue, destination, plan_path,
                                     *[model_path("gigaam-v4", name) for name in MODEL_FILES], mode)
            result = analysis_check_output(command, env=runtime_environment("gigaam"),
                                           stderr=subprocess.DEVNULL, timeout=min(180, 15 + len(plan) * 2))
            changes = json.loads(result)
            if not changes:
                return
            updates = validated_updates(plan, changes, mode=mode)
            with wave.open(str(dialogue), "rb") as original, wave.open(str(destination), "rb") as adjusted:
                if original.getparams() != adjusted.getparams():
                    raise ValueError("Local tempo changed the dialogue clock")
            if any(row["removedFrames"] for row in changes):
                destination.replace(dialogue)
            for index, remaining, reduction, edits in updates:
                cue = cues[index]
                if reduction:
                    cue["renderedFrames"] = remaining
                    cue["renderedEndMs"] = cue["renderedStartMs"] + round(remaining / FRAMES_PER_MS)
                if mode == "phrases":
                    cue["dynamicTempo"] = {**edits[0], "removedMs": reduction}
                else:
                    cue["localTempo"] = {"basis": "rnnt-word-window-and-acoustic-vowel-core",
                                         "removedMs": reduction, "vowels": edits}
    except (OSError, TypeError, ValueError, LookupError, wave.Error, subprocess.SubprocessError) as error:
        logging.getLogger(__name__).warning("Optional local tempo stage skipped: %s", error)
    finally:
        SLOT.release()


def validated_updates(plan, changes, *, mode="vowels"):
    """Verify each worker edit against its original slot before publication."""
    slots = {row["index"]: row["stop"] - row["start"] for row in plan}
    updates = []
    for row in changes:
        index, removed, edits = row["index"], row["removedFrames"], row["edits"]
        frames = slots.pop(index)
        measured_only = mode == "phrases" and removed == 0 and len(edits) == 1 and edits[0].get("status") == "kept"
        if type(removed) is not int or not 0 <= removed < frames or not edits or (not removed and not measured_only):
            raise ValueError("Invalid local tempo edit")
        if sum(edit["removedFrames"] for edit in edits) != removed:
            raise ValueError("Local tempo edit does not match the removed samples")
        updates.append((index, frames - removed, round(removed / FRAMES_PER_MS), edits))
    return updates
