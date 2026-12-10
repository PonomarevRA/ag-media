"""Associate diarized capture windows with anonymous, source-local speakers."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from subprocess import SubprocessError
from threading import Lock

from voice_studio.mod_runtime import current_snapshot
from voice_studio.mods import ModError
from voice_studio.speech.speaker_diarization import detect_turns, label_words
from voice_studio.speech.speaker_review import extract_embeddings
from voice_studio.speech.voice_profiles import VoiceProfileConfig, VoiceProfileRegistry, local_encoder_id

CONFIG = VoiceProfileConfig(max_profiles=32, max_exemplars=4)
RECENT_SOURCES = 12
RECENT_CHUNKS = 16
VOICE_WARNING = "Разделение голосов временно недоступно. Текст продолжает записываться."


@dataclass
class SourceVoices:
    registry: VoiceProfileRegistry
    offset: int
    recent: OrderedDict


def clean_spans(turns, duration):
    """Find a long exclusive speech interval for each local label, within this PCM window."""
    spans = {}
    for turn in turns:
        number = turn["speaker"]
        start, end = max(0, turn["startMs"]), min(turn["endMs"], duration)
        exclusive = [(start, end)]
        for other in turns:
            if other["speaker"] == number or other["endMs"] <= start or other["startMs"] >= end:
                continue
            left, right = other["startMs"], other["endMs"]
            exclusive = [region for a, b in exclusive
                         for region in ((a, min(b, left)), (max(a, right), b)) if region[0] < region[1]]
        best = max(exclusive, key=lambda span: span[1] - span[0], default=(0, 0))
        previous = spans.get(number, [[0, 0]])[0]
        if best[1] - best[0] >= CONFIG.min_duration_ms and best[1] - best[0] > previous[1] - previous[0]:
            spans[number] = [[best[0], min(best[1], best[0] + CONFIG.max_duration_ms)]]
    return spans


class LiveSpeakerLabels:
    """Keep private acoustic references in the native service for recent active sources."""

    def __init__(self):
        self.sources = OrderedDict()
        self.lock = Lock()

    def label(self, wav, words, turns, duration, stamp, session, source, speaker_floor):
        """Attach stable labels where a clean turn supports them. Preserve ambiguous speech."""
        rows = label_words(words, turns)
        spans = clean_spans(turns, duration)
        if not spans:
            return self._clock(rows, stamp, {}), None
        try:
            encoder = local_encoder_id()
            revision = current_snapshot().fingerprint(["speech.embedding", "speech.embedding-resource"])
            digest = sha256(wav.read_bytes()).hexdigest()
            key = (session, source)
            chunk = (stamp, digest)
            with self.lock:
                state = self.sources.get(key)
                if state is not None and state.registry.encoder_id == f"{encoder}:{revision}" and chunk in state.recent:
                    self.sources.move_to_end(key)
                    return self._clock(rows, stamp, state.recent[chunk]), None
            vectors = extract_embeddings(wav, spans, timeout=8)
            with self.lock:
                mapping = self._assign(key, chunk, f"{encoder}:{revision}", spans, vectors, speaker_floor)
            return self._clock(rows, stamp, mapping), None
        except (OSError, ValueError, ModError, SubprocessError):
            return self._clock(rows, stamp, {}), VOICE_WARNING

    def _assign(self, key, chunk, encoder, spans, vectors, speaker_floor):
        """Serialize bounded gallery updates and keep consistent results on request retries."""
        state = self.sources.get(key)
        if (state is None or state.registry.encoder_id != encoder
                or speaker_floor > state.offset + len(state.registry.profiles)):
            registry = VoiceProfileRegistry(f"{key[0]}:{key[1]}", encoder_id=encoder, config=CONFIG)
            state = SourceVoices(registry, speaker_floor, OrderedDict())
            self.sources[key] = state
        self.sources.move_to_end(key)
        if chunk in state.recent:
            return state.recent[chunk]

        mapping = {}
        stamp, digest = chunk
        for number, ((start, end),) in sorted(spans.items(), key=lambda item: item[1][0][0]):
            candidates = vectors.get(number, ())
            if not candidates:
                continue
            match = state.registry.observe(candidates[0], {
                "sourceId": state.registry.source_id, "startMs": stamp + start, "endMs": stamp + end,
                "key": f"{stamp}:{digest}:{number}", "windowId": str(stamp), "rawSpeaker": number,
            })
            profile_id = match["profileId"]
            if profile_id is not None:
                profile = next(profile for profile in state.registry.profiles if profile["id"] == profile_id)
                mapping[number] = state.offset + profile["number"]

        state.recent[chunk] = mapping
        if len(state.recent) > RECENT_CHUNKS:
            state.recent.popitem(last=False)
        if len(self.sources) > RECENT_SOURCES:
            self.sources.popitem(last=False)
        return mapping

    @staticmethod
    def _clock(rows, stamp, mapping):
        """Offset a window once and leave overlapping speech unattributed."""
        return [{
            "startMs": row["startMs"] + stamp, "endMs": row["endMs"] + stamp, "text": row["text"],
            "speaker": None if row["overlap"] else mapping.get(row["speaker"]), "overlap": row["overlap"],
        } for row in rows]


def segment_live_speakers(wav):
    """Keep local segmentation within the live budget and report a recoverable failure."""
    try:
        return detect_turns(wav, None, timeout=8), None
    except (OSError, ValueError, ModError, SubprocessError):
        return [], VOICE_WARNING
