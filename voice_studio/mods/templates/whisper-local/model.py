"""Editable batch adapter for existing local whisper.cpp checkpoints."""

import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from voice_paths import model_path
from voice_studio.core import memory_budget
from voice_studio.core.inference_memory import whisper_mib
from voice_studio.speech.whisper_assets import whisper_cli


def run(payload, settings):
    """Run one CLI for a prepared WAV batch, keeping intermediate files inside this worker."""
    filename = settings["checkpoint"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]+\.bin", filename):
        raise ValueError("Expected a GGML filename")
    return run_with_weights(payload, model_path("whisper", filename))


def run_with_weights(payload, weights):
    """Run the same batch against an explicit checkpoint supplied by a trusted adapter."""
    if not weights.is_file():
        raise ValueError(f"Missing Whisper checkpoint: {weights.name}")
    language = payload.get("language", "auto")
    if not re.fullmatch("[a-z]{2,4}", language):
        raise ValueError("Expected a language code or auto")
    options = payload.get("options", [])
    allowed = {"-tr", "-nt", "-sow", "-ml", "1", "-mc", "0", "-bs", "-bo", "-nf"}
    if not isinstance(options, list) or any(option not in allowed for option in options):
        raise ValueError("Unsupported Whisper options")
    jobs = payload["jobs"]
    if not jobs:
        return []
    threads = max(1, min(int(payload.get("threads") or 4), 32))
    command = [str(whisper_cli()), "-m", str(weights), "-ng", "-oj", "-t", str(threads), "-l", language, *options]
    with TemporaryDirectory() as work:
        results = []
        for index, (source, _) in enumerate(jobs):
            if not Path(source).is_absolute() or not Path(source).is_file():
                raise ValueError("Expected a local WAV file")
            prefix = Path(work) / str(index)
            command.extend(["-f", source, "-of", str(prefix)])
            results.append(prefix.with_suffix(".json"))
        with memory_budget.reserve(whisper_mib(weights)):
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=min(115, payload.get("timeout") or 115))
        # A truncated multibyte word token should not discard all other timed cues.
        transcripts = []
        for path in results:
            if not path.is_file():
                raise ValueError("Whisper did not write a transcript. Check the input audio and model.")
            transcripts.append(json.loads(path.read_text(encoding="utf-8", errors="replace")))
        return transcripts
