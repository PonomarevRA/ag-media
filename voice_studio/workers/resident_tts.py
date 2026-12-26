"""Serve one local engine on a private socket inherited from Studio."""

import gc
import json
import os
import socket
import sys
import tempfile

from voice_studio.synthesis.resident import MAX_REQUEST
from voice_studio.synthesis.worker_watchdog import monitor_worker
from voice_studio.workers.model_worker import _f5_engine, synthesize


def _render_f5(engine, job):
    """Keep only the CPU model. Discard F5's prompt files and caches after each take."""
    if engine is None:
        engine = _f5_engine(job)
    from f5_tts.infer import utils_infer

    root = tempfile.gettempdir()
    with tempfile.TemporaryDirectory(dir=root) as take:
        # The upstream library writes a processed WAV using tempfile, then caches its path.
        tempfile.tempdir = take
        try:
            synthesize(job, engine)
        finally:
            tempfile.tempdir = root
    # A runtime with a different cache contract may finish this take, then exit.
    audio = getattr(utils_infer, "_ref_audio_cache", None)
    text = getattr(utils_infer, "_ref_text_cache", None)
    clear = getattr(engine.ema_model.transformer, "clear_cache", None)
    if not isinstance(audio, dict) or not isinstance(text, dict) or clear is None:
        return None
    audio.clear()
    text.clear()
    clear()
    engine.seed = None
    return engine


def _render(model, engine, job):
    """Dispatch only the adapter selected by the parent at process launch."""
    if model == "f5":
        return _render_f5(engine, job)
    if model == "omnivoice":
        import mlx.core as mx
        from voice_studio.synthesis.omnivoice import render

        engine = render(job, resident=True, engine=engine)
        mx.clear_cache()
        return engine
    raise ValueError("Unsupported resident engine")


def serve(fd, model):
    """Acknowledge complete jobs only. EOF, malformed input and inference errors end reuse."""
    os.set_inheritable(fd, False)
    engine = None
    with socket.socket(fileno=fd) as channel, channel.makefile("rb") as reader:
        while line := reader.readline(MAX_REQUEST + 1):
            if len(line) > MAX_REQUEST or not line.endswith(b"\n"):
                return
            try:
                with monitor_worker():
                    engine = _render(model, engine, json.loads(line))
            except Exception as error:
                from voice_studio.inference_pilot import event
                import traceback
                frames = traceback.extract_tb(error.__traceback__, limit=-5)
                event("tts_render_failed", model=model, reason=type(error).__name__,
                      frames=[[os.path.basename(f.filename), f.lineno, f.name] for f in frames])
                channel.sendall(b"E")
                return
            del line
            gc.collect()
            if engine is None:
                channel.sendall(b"0")
                return
            channel.sendall(b"1")


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2])
