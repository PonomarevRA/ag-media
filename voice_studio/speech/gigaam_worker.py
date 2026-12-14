"""Decode Russian PCM with the GigaAM-v4 ONNX graphs and source-clock token frames."""

import json
from pathlib import Path
import sys
import wave

import numpy as np
import onnxruntime as ort


SAMPLE_RATE = 16000
FRAME_MS = 40
WINDOW_MS = 18_000
CONTEXT_MS = 480
WINDOW_SAMPLES = 320
HOP_SAMPLES = 160


def mel_filters():
    """Build the 64 unnormalized HTK triangular filters from the model frontend spec."""
    fft_hz = np.linspace(0, SAMPLE_RATE / 2, WINDOW_SAMPLES // 2 + 1)
    upper_mel = 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700)
    bands_hz = 700 * (10 ** (np.linspace(0, upper_mel, 66) / 2595) - 1)
    rising = (fft_hz[:, None] - bands_hz[:-2]) / np.diff(bands_hz)[:-1]
    falling = (bands_hz[2:] - fft_hz[:, None]) / np.diff(bands_hz)[1:]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


def session(path, threads):
    """Create a CPU-only ONNX session bounded by the media stage thread budget."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    from voice_studio.flow_ort import attach
    return attach(path, ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"]))


def read_pcm(wav):
    """Return mono 16 kHz PCM as float32 in the same clock as the original WAV."""
    with wave.open(wav, "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("GigaAM expects mono 16 kHz PCM16.")
        if stream.getnframes() > SAMPLE_RATE * 15 * 60:
            raise ValueError("GigaAM input exceeds the Studio WAV duration limit.")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768


def speech_windows(audio):
    """Prefer quiet cuts near 18 seconds and retain context across continuous speech."""
    length_ms = len(audio) // 16
    samples = len(audio) // HOP_SAMPLES * HOP_SAMPLES
    frames = audio[:samples].reshape(-1, HOP_SAMPLES)
    levels = np.mean(frames * frames, axis=1)
    quiet = np.pad(levels < .0001, (1, 1), constant_values=False)
    changes = np.diff(quiet.astype(np.int8))
    starts, stops = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    # A long pause is a stronger boundary than the fixed context limit when both sides have speech.
    internal = (starts > 0) & (stops < len(levels)) & (stops - starts >= 120)
    breaks = (starts[internal] + stops[internal]) * 5
    start = 0
    while start < length_ms:
        end = min(length_ms, start + WINDOW_MS)
        candidates = breaks[(breaks >= start + 4200) & (breaks < end)]
        if candidates.size:
            end = int(candidates[0])
        elif end < length_ms:
            search_start = end - 2400
            recent = levels[search_start // 10:end // 10]
            quiet_tail = np.convolve(recent, np.ones(16) / 16, mode="valid")
            candidates = np.flatnonzero(quiet_tail < .0001)
            if candidates.size:
                end = search_start + int(candidates[-1] + 8) * 10
        left = max(0, start - CONTEXT_MS)
        right = min(length_ms, end + CONTEXT_MS)
        signal = audio[left * 16:right * 16]
        if np.max(np.abs(signal), initial=0) >= .003:
            yield left, start, end, signal
        start = end


class Decoder:
    """Reuse the installed encoder, decoder and frontend across independent windows."""

    def __init__(self, encoder, advance, vocabulary, threads):
        """Load the two paired ONNX graphs and the formatted SentencePiece vocabulary."""
        self.encoder = session(encoder, threads)
        self.advance = session(advance, threads)
        self.vocab = {}
        for line in Path(vocabulary).read_text(encoding="utf-8").splitlines():
            piece, number = line.rsplit(maxsplit=1)
            self.vocab[int(number)] = piece
        self.window = np.hanning(WINDOW_SAMPLES + 1)[:-1].astype(np.float32)
        self.filters = mel_filters()

    def decode(self, audio):
        """Return formatted pieces and 40-ms frame indices from the primary head."""
        if len(audio) < SAMPLE_RATE:
            audio = np.pad(audio, (0, SAMPLE_RATE - len(audio)))
        frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW_SAMPLES)[::HOP_SAMPLES]
        spec = np.fft.rfft(frames * self.window)
        power = spec.real ** 2 + spec.imag ** 2
        mels = np.log(np.clip(power @ self.filters, 1e-9, 1e9)).T[None, :, :]
        counts, projected = self.encoder.run(["encoded_len", "head_outputs"], {
            "audio_signal": mels, "length": np.array([mels.shape[-1]], dtype=np.int64)})
        tokens, positions = self.advance.run(["tokens", "token_frames"], {"projected": projected, "lengths": counts})
        return [(self.vocab[int(token)], int(frame) * FRAME_MS)
                for token, frame in zip(tokens[:, 0, 0], positions[:, 0, 0], strict=True)
                if token >= 0 and frame >= 0 and self.vocab[int(token)] not in {"<unk>", "<blk>"}]


def timed_words(pieces, offset, start, end):
    """Join SentencePiece tokens and give each overlapping window ownership of its words."""
    groups = []
    for piece, tick in pieces:
        tick += offset
        if groups and piece and all(character in ",.!?…:;%" for character in piece):
            # End punctuation can be emitted long after the audible word.
            groups[-1][0] += piece
            continue
        if not groups or piece.startswith("▁"):
            groups.append([piece.lstrip("▁"), tick, tick])
        else:
            groups[-1][0] += piece
            groups[-1][2] = tick
    words = []
    previous = start
    for text, first, last in groups:
        if not text or not start <= first < end:
            continue
        # RNNT frames measure emission. Preserve that grid and bound the onset estimate.
        onset = max(previous, first - 160)
        stop = min(end, max(onset + FRAME_MS, last + FRAME_MS))
        if onset >= stop:
            if words:
                words[-1]["text"] += " " + text
            continue
        words.append({"text": text, "offsets": {"from": onset, "to": stop}})
        previous = stop
    return words


def phrase_rows(words):
    """Group timed words at punctuation, pauses or a readable subtitle length."""
    rows = []
    phrase = []
    size = 0
    for word in words:
        if phrase and (word["offsets"]["from"] - phrase[-1]["offsets"]["to"] >= 520 or size >= 78):
            rows.append(pack_phrase(phrase))
            phrase, size = [], 0
        phrase.append(word)
        size += len(word["text"]) + 1
        if word["text"].endswith((".", "!", "?", "…")):
            rows.append(pack_phrase(phrase))
            phrase, size = [], 0
    if phrase:
        rows.append(pack_phrase(phrase))
    return rows


def pack_phrase(words):
    """Preserve phrase bounds and the finer aligned word offsets."""
    return {"text": " ".join(word["text"] for word in words),
            "offsets": {"from": words[0]["offsets"]["from"], "to": words[-1]["offsets"]["to"]},
            "words": words}


def transcribe(wav, encoder, advance, vocab, words, threads):
    """Load the model once and return requested timed rows on the source audio clock."""
    ort.disable_telemetry_events()
    audio = read_pcm(wav)
    model = Decoder(encoder, advance, vocab, max(1, min(8, int(threads))))
    return decode_audio(audio, model, words == "1")


def decode_audio(audio, model, words):
    """Keep window state, timestamps and output local to the current recording."""
    result = []
    for left, start, end, window in speech_windows(audio):
        result.extend(timed_words(model.decode(window), left, start, end))
    return {"transcription": result if words else phrase_rows(result), "result": {"language": "ru"}}


def reply(model, line):
    """Return one complete response and release request data before waiting again."""
    request = json.loads(line)
    result = decode_audio(read_pcm(request["wav"]), model, request["words"])
    print(json.dumps({"id": request["id"], "body": result}, allow_nan=False), flush=True)


def serve(threads, encoder, advance, vocab):
    """Load one immutable model configuration. Any failure ends this worker."""
    ort.disable_telemetry_events()
    model = Decoder(encoder, advance, vocab, max(1, min(8, int(threads))))
    while line := sys.stdin.buffer.readline(65537):
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ValueError("Invalid GigaAM request frame")
        reply(model, line)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--resident"]:
        serve(*sys.argv[2:])
    else:
        print(json.dumps(transcribe(*sys.argv[1:]), ensure_ascii=False))
