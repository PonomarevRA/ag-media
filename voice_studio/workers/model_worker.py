"""Run inference in the separately installed F5 or XTTS environment."""

import json
import sys


def _f5_engine(job):
    """Map supported CPU EMA checkpoints directly, retaining the affordable layers."""
    from voice_studio.core.weight_plan import supports_f5, worker_plan

    if supports_f5(job["device"], job["architecture"]):
        plan = worker_plan("f5", job["checkpoint"])
        if plan:
            # A full prefix needs no per-layer remapping. Direct assignment also
            # avoids creating an initialized model alongside the checkpoint.
            from voice_studio.synthesis.f5_windows import WindowedF5
            return WindowedF5(job, plan)

    from f5_tts.api import F5TTS

    return F5TTS(model=job["architecture"], ckpt_file=job["checkpoint"], vocab_file=job["vocab"],
                 device=job["device"], vocoder_local_path=job["vocoder"])


def synthesize(job, engine=None):
    """Render one WAV with fresh references, optionally reusing a local CPU F5 engine."""
    if job["model"] == "f5":
        if engine is None:
            engine = _f5_engine(job)
        reference = job["references"][0]
        engine.infer(
            ref_file=reference["path"], ref_text=reference["text"],
            gen_text=job["text"], file_wave=job["output"], seed=job["seed"],
        )
    else:
        from pathlib import Path
        import soundfile
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        config = XttsConfig()
        config.load_json(job["config"])
        checkpoint = Path(job["checkpoint"])
        engine = Xtts.init_from_config(config)
        engine.load_checkpoint(config, checkpoint_dir=str(checkpoint.parent),
                               checkpoint_path=str(checkpoint), eval=True)
        engine.to(job["device"])
        torch.manual_seed(job["seed"])
        references = [item["path"] for item in job["references"]]
        conditioning, embedding = engine.get_conditioning_latents(audio_path=references)
        result = engine.inference(job["text"], job["language"], conditioning, embedding,
                                  enable_text_splitting=True)
        soundfile.write(job["output"], result["wav"], config.audio.output_sample_rate)


if __name__ == "__main__":
    from voice_studio.synthesis.worker_watchdog import monitor_worker

    with monitor_worker():
        synthesize(json.load(sys.stdin))
