"""Per-worker ORT memory experiments for synchronous RapidOCR 3.10.1 on CPU."""

import os


def _session(stage, engine, mode):
    """
    Return a CPU session for the verified model in stage.model_path.

    Retain the thread and arena settings from RapidOCR's engine config.
    Every active mode skips memory patterns and only nopack skips prepacking.
    """
    from onnxruntime import InferenceSession
    from rapidocr.inference_engine.onnxruntime import OrtInferSession

    options = OrtInferSession._init_sess_opts(engine)
    options.enable_mem_pattern = False
    if mode == "nopack":
        options.add_session_config_entry("session.disable_prepacking", "1")
    return InferenceSession(stage.model_path, sess_options=options, providers=["CPUExecutionProvider"])


def _load_stage(stage, engine, mode, load):
    """
    Return the detector or recognizer built by RapidOCR's lazy load callback.

    The unloaded stage has no custom session. Inject one with the worker's
    engine settings and mode, then clear it even when initialization fails.
    """
    from omegaconf import flag_override

    # OmegaConf normally rejects native objects. Keep the exception local and
    # release the config reference so only the loaded stage owns the session.
    with flag_override(stage, "allow_objects", True):
        stage.session = _session(stage, engine, mode)
        try:
            return load()
        finally:
            del stage.session


def build_ocr(ocr_class, params):
    """
    Return an ocr_class instance using params with both verified model paths.

    Bind AG_CONTAINER_ORT_MEMORY at construction and raise ValueError for unknown modes.
    'rec' disables memory patterns for variable-width lines. 'both' also covers
    the detector. 'nopack' additionally disables weight prepacking in both.
    An unset or 'off' policy keeps the original loader and options unchanged.
    """
    mode = os.environ.get("AG_CONTAINER_ORT_MEMORY")
    if not mode or mode == "off":
        return ocr_class(params=params)
    if mode not in ("rec", "both", "nopack"):
        raise ValueError("Invalid AG_CONTAINER_ORT_MEMORY")

    class MemoryOCR(ocr_class):
        """Keep settings local to this single-request worker and its lazy loaders."""

        def _load_det_model(self):
            """
            Return the cached detector or load it with native settings in rec mode.
            """
            load = super()._load_det_model
            if mode == "rec" or self.text_det is not None:
                return load()
            return _load_stage(self.cfg.Det, self.cfg.EngineConfig.onnxruntime, mode, load)

        def _load_rec_model(self):
            """
            Return the ESLAV recognizer, allocating it on the first frame with text.
            """
            load = super()._load_rec_model
            if self.text_rec is not None:
                return load()
            return _load_stage(self.cfg.Rec, self.cfg.EngineConfig.onnxruntime, mode, load)

    return MemoryOCR(params=params)
