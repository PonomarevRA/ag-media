"""Transcribe a standalone hi/ru WAV within an explicitly allocated CPU budget."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_studio.core import media_resources as resources


def select_threads(available, requested, *, qualified):
    """Treat free slots as an explicit allocation, never infer them from host size."""
    if type(available) is not int or available < 1:
        raise ValueError("Provide a positive --available allowance")
    host = resources.resource_override("VOICE_CPU_BUDGET", resources.host_threads())
    budget = min(available, host)
    plan = resources.pilot_resources()
    if plan is not None:
        budget = min(budget, plan.speech(False)[0])
    # The cross-process Studio slot is required before launching the wider mode.
    can_expand = (qualified and resources.fcntl is not None and budget >= 8 and host >= 12
                  and os.getenv("AG_WHISPER_THREADS_KNOWN") == "8"
                  and not os.getenv("VOICE_WHISPER_CLI") and os.getenv("VOICE_ASR_PARALLEL") != "0")
    limit = min(budget, 8 if can_expand else 4)
    if requested is None:
        return limit
    if type(requested) is not int or not 1 <= requested <= limit:
        raise ValueError(f"Explicit --threads exceeds the permitted range 1..{limit}")
    return requested


def main():
    """Run the stock CPU binary without altering any in-process Studio thread allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("language", choices=("hi", "ru"))
    parser.add_argument("--available", type=int, required=True, help="CPU slots reserved by the caller")
    parser.add_argument("--threads", type=int, help="Explicit count, never raised automatically")
    args = parser.parse_args()
    from voice_studio.inference_pilot import digest
    from voice_studio.speech.whisper_assets import BASE_SHA256, whisper_base_model, whisper_cli
    model, binary = whisper_base_model(), whisper_cli()
    try:
        count = select_threads(args.available, args.threads, qualified=digest(model) == BASE_SHA256)
        lock = resources.batch_slot(deadline=monotonic() + 1) if count > 4 else nullcontext()
        with lock, TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "transcript"
            command = [binary, "-m", model, "-l", args.language, "-oj", "-sow", "-ml", "1",
                       "-ng", "-t", str(count), "-f", args.wav.resolve(), "-of", prefix]
            print(f"CPU threads: {count}", file=sys.stderr)
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=600)
            sys.stdout.buffer.write(prefix.with_suffix(".json").read_bytes())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
