"""CPU F5 inference with a resident prefix and a single mapped DiT block at a time."""
from importlib.resources import files
import math
from pathlib import Path
import sys
from threading import BoundedSemaphore

from voice_studio.core.weight_plan import tensor_spans

from accelerate import init_empty_weights
from omegaconf import OmegaConf
from safetensors import safe_open
import torch


def _asr_pipeline(*args, **kwargs):
    """Load the upstream ASR factory only for an untranscribed reference."""
    from transformers.pipelines import pipeline

    return pipeline(*args, **kwargs)


def _load_api():
    """Avoid importing the entire ASR stack for text-conditioned F5 synthesis."""
    import transformers

    # F5 imports the factory eagerly but uses it only to transcribe missing text.
    # This adapter is imported once in the dedicated worker before any rendering.
    # Preserve existing imports and restore lazy attribute lookup even on errors.
    exports = vars(transformers)
    defer = "pipeline" not in exports
    if defer:
        exports["pipeline"] = _asr_pipeline
    try:
        from f5_tts.api import F5TTS
        from f5_tts.infer import utils_infer
        from f5_tts.model import CFM, DiT
        return F5TTS, utils_infer, CFM, DiT
    finally:
        if defer and exports.get("pipeline") is _asr_pipeline:
            del exports["pipeline"]


F5TTS, utils, CFM, DiT = _load_api()


def _stamp(info):
    """Tie every repeated block visit to the checkpoint validated at startup."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class MappedBlock(torch.nn.Module):
    """Map the byte range of a verified F32 block only during its CPU forward."""

    def __init__(self, block, path, stamp, keys, spans):
        """Keep just shapes and offsets between solver steps, never tensor storage."""
        super().__init__()
        self.block = block
        self.path = path
        self.stamp = _stamp(stamp)
        self.file_elements = stamp.st_size // 4
        self.keys = keys
        self.views = {}
        self.native = sys.byteorder == "little"
        for name, (key, shape) in keys.items():
            size, dtype, offset = spans[key]
            count = math.prod(shape)
            if dtype != "F32" or size != 4 * count:
                raise ValueError("Invalid F5 block storage")
            if offset % 4:
                self.native = False
            self.views[name] = (offset // 4, count, shape)

    def _check_file(self):
        """Detect checkpoint replacement before opening and again before touching mapped bytes."""
        if _stamp(self.path.stat()) != self.stamp:
            raise ValueError("F5 checkpoint changed during inference")

    def _state(self):
        """Share a private mapping with PyTorch until it releases the last view."""
        self._check_file()
        if not self.native:
            # Delegate byte swapping or unaligned views to safetensors.
            with safe_open(self.path, framework="pt", device="cpu") as source:
                self._check_file()
                return {name: source.get_tensor(key) for name, (key, _) in self.keys.items()}
        # Map lazily, touching only the pages of this block. The trailing bytes
        # may contain non-F32 metadata tensors, which no block may reference.
        window = torch.from_file(str(self.path), shared=False, size=self.file_elements, dtype=torch.float32)
        self._check_file()
        state = {}
        for name, (offset, count, shape) in self.views.items():
            state[name] = window.narrow(0, offset, count).reshape(shape)
        return state

    def forward(self, *args, **kwargs):
        """Drop the file mapping as soon as synchronous CPU inference returns."""
        return torch.func.functional_call(self.block, self._state(), args, kwargs, strict=True)


class SerialCFM(CFM):
    """F5 may submit multiple text chunks concurrently to the same mutable model."""

    def __init__(self, **kwargs):
        """Use one inference slot per model, independent of CPU kernel threads."""
        super().__init__(**kwargs)
        # Wait via a condition so the worker watchdog can observe a stalled handoff.
        self.slot = BoundedSemaphore(1)

    def sample(self, *args, **kwargs):
        """Protect per-chunk caches and functional parameter substitution."""
        with self.slot:
            return super().sample(*args, **kwargs)


def _bind(model, path, plan):
    """Validate the complete EMA state before binding resident views or cold blocks."""
    blocks = model.transformer.transformer_blocks
    if len(blocks) != plan.layers:
        raise ValueError("F5 checkpoint depth mismatch")
    skip = {"step", "initted", "mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"}
    expected = model.state_dict()
    resident = {}
    cold = {}
    path = Path(path)
    stamp = path.stat()
    with safe_open(path, framework="pt", device="cpu") as source:
        for key in source.keys():
            name = key.removeprefix("ema_model.")
            if name in skip:
                continue
            tensor = source.get_slice(key)
            if name not in expected or tuple(tensor.get_shape()) != tuple(expected.pop(name).shape):
                raise ValueError("Unexpected F5 tensor or shape")
            if name.startswith("transformer.transformer_blocks."):
                number, _, child = name.removeprefix("transformer.transformer_blocks.").partition(".")
                if int(number) >= plan.retained:
                    cold.setdefault(int(number), {})[child] = (key, tuple(tensor.get_shape()))
                    continue
            resident[name] = source.get_tensor(key)
    if expected:
        raise ValueError("Incomplete F5 checkpoint")
    model.load_state_dict(resident, strict=False, assign=True)
    if cold:
        spans = {name: (size, dtype, offset) for name, size, dtype, offset in tensor_spans(path)}
        for index, keys in cold.items():
            blocks[index] = MappedBlock(blocks[index], path, stamp, keys, spans)


class WindowedF5(F5TTS):
    """Build an empty F5 backbone and reuse the installed engine's inference API."""

    def __init__(self, job, plan):
        """Create CPU buffers normally and allocate learned weights only from the file."""
        package = files("f5_tts")
        cfg = OmegaConf.load(str(package.joinpath(f"configs/{job['architecture']}.yaml"))).model
        if cfg.backbone != "DiT" or cfg.mel_spec.mel_spec_type != "vocos":
            raise ValueError("Unsupported F5 architecture")
        self.device = "cpu"
        self.mel_spec_type = "vocos"
        self.target_sample_rate = cfg.mel_spec.target_sample_rate
        vocab = job["vocab"] or str(package.joinpath("infer/examples/vocab.txt"))
        chars, count = utils.get_tokenizer(vocab, "custom")
        with init_empty_weights(include_buffers=False):
            transformer = DiT(**cfg.arch, text_num_embeds=count, mel_dim=utils.n_mel_channels)
        self.ema_model = SerialCFM(transformer=transformer, vocab_char_map=chars,
                                   mel_spec_kwargs=dict(cfg.mel_spec), odeint_kwargs={"method": "euler"})
        _bind(self.ema_model, job["checkpoint"], plan)
        self.vocoder = utils.load_vocoder("vocos", job["vocoder"] is not None, job["vocoder"], "cpu", None)
