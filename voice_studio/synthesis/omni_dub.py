"""Reuse a verified longer Russian take for short lines by the same speaker."""

import logging
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic

from voice_studio.mods import ModError
from voice_studio.speech.recognition import transcribe
from voice_studio.synthesis.omnivoice import japanese_prompt
from voice_studio.synthesis.speech_metrics import scorer_ready, speaker_cosine, word_error_rate


def spoken(cue):
    """Match the words sent to the synthesizer, including reviewed overrides."""
    return cue.get("spokenText") or cue["targetText"]


def anchor_plan(cues, references):
    """Choose one medium-length original take per speaker, never chain generated references."""
    short = {}
    anchors = {}
    for number, cue in enumerate(cues, 1):
        speaker = cue["speaker"]
        if cue.get("dubLanguage") != "ru" or not japanese_prompt(references[speaker].get("text") or ""):
            continue
        words = len(re.findall(r"[а-яё]+", spoken(cue).casefold().replace("\u0301", "")))
        if 1 <= words <= 6:
            short.setdefault(speaker, []).append(number)
        elif 7 <= words <= 18 and 3000 <= cue["endMs"] - cue["startMs"] <= 12000:
            anchors.setdefault(speaker, number)
    return {speaker: (anchors[speaker], numbers) for speaker, numbers in short.items() if speaker in anchors}


def verify_reference(source, raw, text, deadline):
    """Reject missing names, transcript mismatches and large speaker changes."""
    if monotonic() >= deadline or not scorer_ready():
        return False
    observed = transcribe(raw.parent, "ru", raw.read_bytes(), deadline=deadline)
    if word_error_rate(text.replace("\u0301", ""), observed, language="ru") != 0:
        return False
    return speaker_cosine(Path(source["path"]), raw, deadline=deadline) >= 0.50


def prepare_references(cues, references, render, folder, staging, deadline, *, prior=None):
    """Render anchors once and retain only validated dry audio for the current export."""
    prepared, replacements = {}, {}
    prior = prior or {}
    for number, cue in enumerate(cues, 1):
        if cue.get("dubLanguage") == "ru" and cue["speaker"] in prior and "tempo" not in cue:
            replacements[number] = prior[cue["speaker"]]
    for speaker, (index, numbers) in anchor_plan(cues, references).items():
        if speaker in prior:
            continue
        prepared[index] = render(index, references)
        raw = folder / "raw.wav"
        source = references[speaker]
        text = spoken(cues[index - 1])
        try:
            if not verify_reference(source, raw, text, deadline):
                continue
            path = staging / f"reference-{index}.wav"
            shutil.copyfile(raw, path)
        except (ValueError, OSError, ModError, subprocess.SubprocessError) as error:
            logging.info("OmniVoice reference check unavailable for cue %d (%s)", index, type(error).__name__)
            continue
        prompt = {**source, "path": str(path), "text": text, "russianReferenceCue": index, "fallback": source}
        for number in numbers:
            replacements[number] = prompt
    return prepared, replacements
