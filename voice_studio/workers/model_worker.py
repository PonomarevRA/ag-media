"""Run inference in the separately installed F5 or XTTS environment."""

import json
import sys


def _f5_engine(job):
    """Check the CPU weight budget before importing the heavyweight F5 runtime."""
    from voice_studio.core.weight_plan import supports_f5, worker_plan

    if supports_f5(job["device"], job["architecture"]):
        plan = worker_plan("f5", job["checkpoint"])
        if plan:
            # The upstream loader briefly holds both initialized parameters and the EMA state.
            # Map the complete state in place when even this temporary copy would not fit.
            if plan.mode == "staged" or plan.budget < 2 * plan.full:
                from voice_studio.synthesis.f5_windows import WindowedF5
                return WindowedF5(job, plan)

    from f5_tts.api import F5TTS

    return F5TTS(model=job["architecture"], ckpt_file=job["checkpoint"], vocab_file=job["vocab"],
                 device=job["device"], vocoder_local_path=job["vocoder"])


def synthesize(job):
    """Generate a WAV from a trusted checkpoint and the recorded references."""
    if job["model"] == "f5":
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
    synthesize(json.load(sys.stdin))
