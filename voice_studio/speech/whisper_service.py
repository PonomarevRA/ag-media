"""Bounded local Whisper Base requests. Only the weights persist across clips."""
import ctypes as ct
import json
import os
from pathlib import Path
from struct import Struct
import sys
from time import monotonic
import wave

from voice_studio import inference_pilot
from voice_studio.speech.transcription_languages import CLIP_LANGUAGES
from voice_studio.speech.whisper_assets import BASE_SHA256, whisper_base_model


HEADER = Struct("!16s3sBB")
LIMIT = 16000 * 2 * 300
LIBRARY = inference_pilot.accelerator_dir() / "whisper-batch.dylib"


def encode(wav, language, words, threads, token):
    """Accept only the exact prepared input format, never filenames over IPC."""
    with wave.open(str(wav), "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Expected PCM16 mono 16 kHz")
        size = source.getnframes() * 2
        if not 0 < size <= LIMIT:
            raise ValueError("Out of range PCM length")
        data = source.readframes(source.getnframes())
        if len(data) != size:
            raise ValueError("Truncated WAV")
    return HEADER.pack(token, language.encode("ascii"), words, threads) + data


def unpack(message):
    """Reject invalid thread budgets, languages and sample counts before native calls."""
    size = len(message) - HEADER.size
    if not 0 < size <= LIMIT or size % 2:
        raise ValueError("Invalid Whisper PCM length")
    token, language, words, threads = HEADER.unpack_from(message)
    lang = language.rstrip(b"\0").decode("ascii")
    if lang not in CLIP_LANGUAGES or words > 1 or not 1 <= threads <= 32:
        raise ValueError("Invalid Whisper request")
    return token.hex(), lang, words, threads, message[HEADER.size:]


class Decoder:
    """One model per service. Dispatch serially to protect the native context."""

    def __init__(self, folder, device):
        """Verify the local model before handing it to the single decoder thread."""
        model = whisper_base_model()
        if device not in ("metal", "cpu") or inference_pilot.digest(model) != BASE_SHA256:
            raise ValueError("Incompatible Whisper profile")
        self.lib = ct.CDLL(str(LIBRARY))
        self.lib.ag_open.argtypes = (ct.c_char_p, ct.c_bool)
        self.lib.ag_decode.argtypes = (ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_int, ct.c_bool, ct.c_char_p)
        self.lib.ag_decode.restype = ct.c_char_p
        self.lib.ag_close.restype = self.lib.ag_release.restype = None
        self.folder, self.device, self.count = folder, device, 0
        self.model, self.loaded = os.fsencode(model), False

    def dispatch(self, requests):
        """Process a transport group in order with a fresh RNG and KV for each row."""
        for _, packet in requests:
            try:
                reply = self.one(packet, len(requests))
            except (OSError, ValueError):
                reply = None
            yield reply

    def one(self, packet, group):
        """Honor the caller's lease before entering and throughout native decoding."""
        token, lang, words, threads, samples = unpack(packet)
        lease = self.folder / token
        if not lease.is_file():
            return None
        start = monotonic()
        if not self.loaded:
            if self.lib.ag_open(self.model, self.device == "metal"):
                raise ValueError("Cannot initialize Whisper")
            self.loaded = True
        result = self.lib.ag_decode(samples, len(samples)//2, lang.encode(), threads, words, os.fsencode(lease))
        self.lib.ag_release()
        if not result or not lease.is_file():
            return None
        self.count += 1
        metadata = dict(device=self.device, pid=os.getpid(), call=self.count, group=group,
                        language=lang, words=bool(words), threads=threads, tensor_batch=1,
                        decode_ms=round(1000*(monotonic()-start)))
        return json.dumps(metadata).encode() + b"\n" + result


def run(folder, device):
    """Bound memory to four outstanding five-minute PCM messages."""
    from voice_studio import service_pool
    service_pool.configure()
    from ag_container.resident_batch import serve_batched
    owner = Decoder(folder, device)
    try:
        serve_batched(folder, owner.dispatch, new_session=object, cost=lambda *_: 1, capacity=4,
                      max_clients=4, max_bytes=LIMIT+HEADER.size, window_seconds=.025, stream_replies=True,
                      idle_seconds=inference_pilot.idle_seconds())
    finally:
        owner.lib.ag_close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
