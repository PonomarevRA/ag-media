"""Music-aware dialogue isolation for the local screen capture worker."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location

from voice_paths import model_path
from voice_studio.audio.zipformer_audio import HOP_MS, LABELS, MODEL, WINDOW_MS

RATE = 16_000
WINDOW = RATE * WINDOW_MS // 1000
HOP = RATE * HOP_MS // 1000
MUSIC_INDEX = 137  # AudioSet Music, not the top label, since speech can coexist.
MUSIC_THRESHOLD = 0.5
# Only run the architecture installed by scripts/install-mrx-audio.py.
MRX_SOURCE_HASH = "c6cd543c73c0cf0f8b55628dd3966aa0474ebb00d39d4ff3784c7f4e51b1aa1c"


def _load_tagger():
    """Open the installed classifier only when the first audible block arrives."""
    if not MODEL.is_file() or not LABELS.is_file():
        raise FileNotFoundError("Zipformer audio tagging is not installed.")
    import sherpa_onnx as sherpa

    model = sherpa.AudioTaggingModelConfig(
        zipformer=sherpa.OfflineZipformerAudioTaggingModelConfig(str(MODEL)),
        num_threads=2,
        provider="cpu",
    )
    return sherpa.AudioTagging(sherpa.AudioTaggingConfig(model=model, labels=str(LABELS)))


def _contains_music(tagger, samples):
    """Cover both edges of a block without discarding a short final utterance."""
    import numpy as np

    if len(samples) < WINDOW:
        samples = np.pad(samples, (0, WINDOW - len(samples)))
    last = len(samples) - WINDOW
    for offset in range(0, last + HOP, HOP):
        start = min(offset, last)
        stream = tagger.create_stream()
        stream.accept_waveform(RATE, samples[start:start + WINDOW])
        for event in tagger.compute(stream, top_k=527):
            if event.index == MUSIC_INDEX and event.prob >= MUSIC_THRESHOLD:
                return True
    return False


class _Dialogue:
    """Keep MRX and its resampling kernels resident in the isolated worker."""

    def __init__(self):
        """Verify the installed implementation before loading any native weights."""
        folder = model_path("separation", "mrx")
        weights = folder / "default_mrx_pre_trained_weights.pth"
        source = folder / "mrx.py"
        if not weights.is_file() or sha256(source.read_bytes()).hexdigest() != MRX_SOURCE_HASH:
            raise ValueError("Missing or incompatible MRX installation.")
        import torch
        from torchaudio.transforms import Resample
        from voice_studio.workers.mrx_audio_worker import RATE as model_rate, STEMS

        torch.set_num_threads(min(4, torch.get_num_threads()))
        spec = spec_from_file_location("capture_mrx", source)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        self._factory = module.MRX
        self._weights = weights
        self._dialogue_index = STEMS.index("dialogue")
        self.model = self._cpu_model()
        self.device = "cpu"
        mps = getattr(torch.backends, "mps", None)
        try:
            if mps is not None and mps.is_available():
                self.model.to("mps")
                self.device = "mps"
        except (RuntimeError, TypeError, ValueError):
            # Module.to mutates in place and can leave only some weights on Metal.
            self.model = self._cpu_model()
        self.to_model = Resample(RATE, model_rate)
        self.to_pcm = Resample(model_rate, RATE)

    def _cpu_model(self):
        """Load all weights strictly, then retain only the independent dialogue decoder."""
        import torch

        model = self._factory().eval()
        model.load_state_dict(torch.load(self._weights, map_location="cpu", weights_only=True))
        # The pinned MRX shares the encoder and LSTMs across stems. Only the final
        # decoders are independent, so omitting the others preserves dialogue.
        model._decoders = torch.nn.ModuleList([model._decoders[self._dialogue_index]])
        return model

    def _separate(self, stereo):
        """Retry this same CPU input once if Metal fails, then stay on CPU for this worker."""
        import torch

        if self.device == "mps":
            try:
                stems = self.model(stereo.to("mps"))
                voice = stems[0].mean(dim=0).cpu()
                if voice.shape == stereo.shape[1:] and torch.isfinite(voice).all():
                    return voice
            except (RuntimeError, TypeError, ValueError, IndexError):
                # Older Metal backends can reject individual FFT or LSTM operations.
                pass
            self.model = self._cpu_model()
            self.device = "cpu"
        return self.model(stereo)[0].mean(dim=0)

    def __call__(self, samples):
        """Normalize for MRX, then restore the gain and the original sample count."""
        import torch

        with torch.inference_mode():
            audio = self.to_model(torch.from_numpy(samples))
            gain = min(24.0, 0.9 / max(1e-6, audio.abs().max().item()))
            audio.mul_(gain)
            # The longest centered STFT requires enough context for reflection padding.
            if audio.numel() < 8192:
                audio = torch.nn.functional.pad(audio, (0, 8192 - audio.numel()))
            stereo = audio.expand(2, -1).contiguous()
            dialogue = self._separate(stereo)
            return self.to_pcm(dialogue)[:len(samples)].div_(gain).numpy()


class VoiceIsolation:
    """Route one 16 kHz mono source at a time, keeping no samples across calls."""

    def __init__(self):
        self._tagger = None
        self._dialogue = None

    def process(self, pcm: bytes, reference: bytes | None = None) -> tuple[bytes, str]:
        """Return equal-length PCM16LE and a routing decision for the caller's strong filter."""
        if not 0 < len(pcm) <= 2 * RATE * 6 or len(pcm) % 2:
            raise ValueError("Expected 1–96000 mono PCM16 samples.")
        if reference is not None and len(reference) != len(pcm):
            raise ValueError("Expected an aligned system reference.")
        try:
            if reference is not None:
                from voice_studio.audio.capture_echo import cancel_echo

                reduced = cancel_echo(pcm, reference)
                if len(reduced) != len(pcm):
                    return pcm, "unavailable"
                pcm = reduced
            if pcm.count(0) == len(pcm):
                return pcm, "strong"
            import numpy as np

            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            samples /= 32768
            if self._tagger is None:
                self._tagger = _load_tagger()
            if not _contains_music(self._tagger, samples):
                return pcm, "strong"
            if self._dialogue is None:
                self._dialogue = _Dialogue()
            voice = self._dialogue(samples)
            if voice.shape != samples.shape or not np.isfinite(voice).all():
                return pcm, "unavailable"
            # The dialogue estimate is private to this block. Reuse its buffer for quantization.
            np.multiply(voice, 32768, out=voice)
            np.rint(voice, out=voice)
            np.clip(voice, -32768, 32767, out=voice)
            return voice.astype("<i2").tobytes(), "mrx"
        except Exception:
            # Optional native runtimes may fail at import or inference. Keep any valid
            # echo cancellation and let the caller clean this block without dropping it.
            return pcm, "unavailable"
