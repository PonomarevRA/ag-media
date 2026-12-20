"""CPU F5 inference with a resident prefix and a single mapped DiT block at a time."""
from importlib.resources import files
from threading import Lock

from accelerate import init_empty_weights
from f5_tts.api import F5TTS
from f5_tts.infer import utils_infer as utils
from f5_tts.model import CFM, DiT
from omegaconf import OmegaConf
from safetensors import safe_open
import torch


class MappedBlock(torch.nn.Module):
    """Keep the block's operations and shapes without permanent parameter storage."""

    def __init__(self, block, path, keys):
        """Bind a verified subset of the local checkpoint to a meta module."""
        super().__init__()
        self.block = block
        self.path = path
        self.keys = keys

    def forward(self, *args, **kwargs):
        """Drop the file mapping as soon as synchronous CPU inference returns."""
        with safe_open(self.path, framework="pt", device="cpu") as source:
            state = {name: source.get_tensor(key) for name, key in self.keys.items()}
            return torch.func.functional_call(self.block, state, args, kwargs, strict=True)


class SerialCFM(CFM):
    """F5 may submit multiple text chunks concurrently to the same mutable model."""

    def __init__(self, **kwargs):
        """Use one inference slot per model, independent of CPU kernel threads."""
        super().__init__(**kwargs)
        self.slot = Lock()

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
                    cold.setdefault(int(number), {})[child] = key
                    continue
            resident[name] = source.get_tensor(key)
    if expected:
        raise ValueError("Incomplete F5 checkpoint")
    model.load_state_dict(resident, strict=False, assign=True)
    for index, keys in cold.items():
        blocks[index] = MappedBlock(blocks[index], path, keys)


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
