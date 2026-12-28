"""Review provisional Sherpa clusters against local voice and active-face references."""

from voice_studio.mod_runtime import current_snapshot, model_resource, worker_environment

from voice_studio.mod_runtime import model_provider

from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import wave

from voice_studio import flow_native, inference_pilot
from voice_studio.core.worker_process import worker_command
from voice_studio.core.inference_memory import embedding_mib
from voice_studio.speech import eres_coreml
from voice_studio.vision.face_reid import cosine, unit_vector
from voice_studio.vision.face_speakers import active_face
from voice_studio.speech.short_reply_review import find_replies, review_short_replies
from voice_studio.speech.speaker_diarization import MODEL_PATH, detect_turns, speaker_for
from voice_studio.speech.voiced_speaker_review import review_voiced_windows

MAX_SAMPLES = 72
MAX_CLUSTERS = 24
REVIEW_VERSION = "av-profile-2"


@dataclass
class VoiceProfile:
    number: int
    face: int | None
    time_ms: int
    samples: list
    conflicts: bool


def anchor_spans(cues, audio_start_ms):
    """Select at most three clean non-overlapping examples per provisional label."""
    candidates = defaultdict(list)
    for cue in cues:
        number = cue.get("speaker")
        start, end = cue["startMs"] - audio_start_ms, cue["endMs"] - audio_start_ms
        if number is not None and not cue.get("overlap") and start >= 0 and end - start >= 950:
            candidates[number].append((min(end - start, 3600), start))
    best = sorted(candidates, key=lambda number: -sum(duration for duration, _ in candidates[number]))
    return {number: [[start, start + duration] for duration, start in sorted(candidates[number], reverse=True)[:3]]
            for number in best[:MAX_CLUSTERS]}


@model_provider('speech.embedding', 'builtin.sherpa-embedding')
def extract_embeddings(wav, spans, *, timeout=None):
    """Compute references with the selected provider and bounded native worker mode."""
    from voice_studio.speech.embedding_protocol import validate_spans
    validate_spans(spans)
    mode = os.environ.get('VOICE_SPEAKER_EMBEDDING_MODE', 'resident')
    if mode not in ('oneshot', 'resident'):
        raise ValueError('VOICE_SPEAKER_EMBEDDING_MODE must be oneshot or resident')
    if timeout is not None and (not isfinite(timeout) or timeout <= 0):
        raise ValueError('Embedding timeout must be finite and positive')
    threads = 2
    if inference_pilot.enabled():
        from voice_studio.model_manager import MANAGER
        from voice_studio.speech.embedding_worker import close_worker
        threads = min(threads, MANAGER.plan().threads)
        if mode == 'resident':
            with MANAGER.lease("embedding", embedding_mib(), close_worker) as resident:
                if resident:
                    return _resident_embeddings(wav, spans, threads, timeout)
    elif mode == 'resident':
        return _resident_embeddings(wav, spans, threads, timeout)
    command = worker_command(sys.executable, "voice_studio.speech.speaker_review", wav, threads)
    proc = subprocess.run(command, input=json.dumps(spans),
                          env=eres_coreml.worker_environment(worker_environment()),
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, timeout=35 if timeout is None else timeout, check=True)
    return {int(number): vectors for number, vectors in json.loads(proc.stdout).items()}


def _resident_embeddings(wav, spans, threads, timeout):
    """Resolve the current model inside its lease and bound a single disconnect retry."""
    from voice_studio.speech.embedding_protocol import file_signature
    from voice_studio.speech.embedding_worker import EmbeddingWorkerDisconnected, get_worker
    weights = model_resource('speech.embedding-resource', 'builtin.sherpa-embedding', MODEL_PATH / 'embedding.onnx').resolve()
    identity = {'signature': file_signature(weights), 'threads': threads,
                'configuration': current_snapshot().fingerprint(['speech.embedding', 'speech.embedding-resource'])}
    configured = float(os.environ.get('VOICE_SPEAKER_EMBEDDING_TIMEOUT_SECONDS', '35'))
    if not isfinite(configured) or configured <= 0:
        raise ValueError('Embedding timeout must be finite and positive')
    timeout = configured if timeout is None else min(configured, timeout)
    worker = get_worker()
    deadline = monotonic() + timeout
    try:
        return worker.extract(wav, spans, weights, identity, timeout=timeout)
    except EmbeddingWorkerDisconnected:
        # One replacement after a lost process, within the original budget.
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise
        return worker.extract(wav, spans, weights, identity, timeout=remaining)


def embedding_extractor(weights, threads=2):
    """Resolve the legacy caller's frozen model resource, then open its native encoder."""
    weights = model_resource('speech.embedding-resource', 'builtin.sherpa-embedding', weights)
    return native_embedding_extractor(weights, threads=threads)


def native_embedding_extractor(weights, threads=2):
    """Open already-resolved weights within the caller’s CPU allowance."""
    import sherpa_onnx

    return sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        str(weights), num_threads=threads))


def worker_extractor(weights, threads=2):
    """Give the opt-in worker its own accelerator without changing native callers."""
    native = native_embedding_extractor(weights, threads)
    if eres_coreml.requested():
        return eres_coreml.GuardedEncoder(weights, threads, native)
    return native


def one_embedding(model, pcm, rate, fast):
    """Process one window, preserving the provider's readiness and normalization rules."""
    if isinstance(model, eres_coreml.GuardedEncoder):
        return model.embed(pcm, rate, fast, one_embedding)
    stream = model.create_stream()
    samples = flow_native.pcm_floats(pcm) if fast else array("f", (sample / 32768 for sample in pcm))
    stream.accept_waveform(rate, samples)
    stream.input_finished()
    if model.is_ready(stream):
        return unit_vector([float(value) for value in model.compute(stream)])
    return ()


def infer_embeddings(wav, spans, extractor=None, *, native_path=None):
    """Read only requested PCM windows and reuse one 3D-Speaker extractor."""
    model = extractor if extractor is not None else embedding_extractor(MODEL_PATH / "embedding.onnx")
    calls = None
    if flow_native.builtin(native_path, "embedding.onnx"):
        backend = "eres_guarded" if isinstance(model, eres_coreml.GuardedEncoder) else "sherpa"
        calls = flow_native.NativeCalls(model, "embedding.onnx", backend)
    output = {}
    with wave.open(str(wav)) as audio:
        rate = audio.getframerate()
        for number, windows in spans.items():
            features = []
            for start, end in windows:
                left = min(audio.getnframes(), start * rate // 1000)
                right = min(audio.getnframes(), end * rate // 1000)
                audio.setpos(left)
                pcm = array("h", audio.readframes(right - left))
                if sys.byteorder != "little":
                    pcm.byteswap()
                if calls is None:
                    feature = one_embedding(model, pcm, rate, False)
                else:
                    feature = calls.call(pcm, lambda m, data: one_embedding(m, data, rate, True))
                if feature:
                    features.append(feature)
            output[number] = features
    if calls:
        calls.finish()
    return output


def build_profiles(cues, timeline, embeddings):
    """Find recurring independent visual evidence and retain conflicting active faces."""
    face_votes = defaultdict(Counter)
    first = {}
    for cue in cues:
        number = cue.get("speaker")
        if number is None:
            continue
        first.setdefault(number, cue["startMs"])
        face = active_face(cue, timeline)
        if face is not None:
            duration = min(2200, cue["endMs"] - cue["startMs"])
            face_votes[number][face] += duration if cue.get("visualFace") is not None else duration // 2
    profiles = {}
    for number, first_ms in first.items():
        supported = [face for face, duration in face_votes[number].items() if duration >= 600]
        profiles[number] = VoiceProfile(number, supported[0] if len(supported) == 1 else None,
                                        first_ms, embeddings.get(number, []), len(supported) > 1)
    return profiles


def likelihood(left, right):
    """Measure robust cross-reference agreement instead of relying on a single pair."""
    pairs = sorted(cosine(a, b) for a in left.samples for b in right.samples)
    if not pairs:
        return None
    return pairs[len(pairs) // 2]


def validate_pairs(profiles, overlaps):
    """Accept disjoint mutual matches with independent visual or repeated voice support."""
    from itertools import combinations

    # Whole-cluster reassignment must preserve the published source labels of mixed speech.
    concurrent = {number for span in overlaps for number in span["speakers"]}
    suggestions = []
    candidates = defaultdict(list)
    for left, right in combinations(profiles.values(), 2):
        if left.conflicts or right.conflicts or left.number in concurrent or right.number in concurrent:
            continue
        if left.face is not None and right.face is not None and left.face != right.face:
            continue
        score = likelihood(left, right)
        if score is None:
            continue
        same_face = left.face is not None and left.face == right.face
        samples = min(len(left.samples), len(right.samples))
        # Unseen short fragments need stronger corroboration than two anchored views of one face.
        if (same_face and score >= .72) or (samples >= 2 and score >= .88):
            candidates[left.number].append((score, right.number, same_face))
            candidates[right.number].append((score, left.number, same_face))
    leaders = {}
    for number, rows in candidates.items():
        rows.sort(reverse=True)
        if len(rows) == 1 or rows[0][0] - rows[1][0] >= .055:
            leaders[number] = rows[0]
    for number, (score, other, same_face) in leaders.items():
        if number >= other or leaders.get(other, (None, None))[1] != number:
            continue
        first, second = sorted((number, other), key=lambda value: (profiles[value].time_ms, value))
        suggestions.append({"from": second, "to": first, "voiceCosine": round(score, 3),
                            "basis": "same-active-face-and-voice" if same_face else "repeated-voice"})
    return suggestions


def review_visible_cues(cues, profiles, turns, audio_start_ms, merged):
    """Use the second clustering pass only inside individually corroborated visual cues."""
    groups = defaultdict(list)
    for cue in cues:
        raw, face = cue.get("speaker"), cue.get("visualFace")
        if (raw in merged or raw not in profiles or profiles[raw].face != face or face is None
                or cue.get("overlap") or cue["endMs"] - cue["startMs"] < 950):
            continue
        number, mixed = speaker_for(turns, cue["startMs"] - audio_start_ms, cue["endMs"] - audio_start_ms)
        if number is not None and not mixed:
            groups[face, number].append(cue)
    decisions = []
    for (face, _), rows in groups.items():
        numbers = list(dict.fromkeys(cue["speaker"] for cue in rows))
        if len(numbers) != 2:
            continue
        owner, other = numbers
        score = likelihood(profiles[owner], profiles[other])
        if score is None or score < .47:
            continue
        for cue in rows:
            if cue["speaker"] == other:
                cue["profileSpeakerNumber"] = owner
                decisions.append({"startMs": cue["startMs"], "from": other, "to": owner,
                                  "face": face, "voiceCosine": round(score, 3)})
    return decisions


def skip_review(result, reason):
    """Keep the explanation in the visual report for both fresh and cached runs."""
    result["speakerReview"] = {"status": "skipped", "reason": reason}


def review_speakers(result, wav, audio_start_ms, *, alternate=True):
    """Review raw Sherpa clusters and record why a review could not proceed."""
    evidence = result.get("videoEvidence", {})
    timeline = evidence.get("timeline")
    if not timeline:
        return skip_review(result, "Нет видеоданных о говорящих для проверки")
    cues = result["segments"]
    replies = find_replies(cues, evidence, audio_start_ms)
    spans = anchor_spans(cues, audio_start_ms)
    if not spans and not replies:
        return skip_review(result, "Нет подходящих голосовых образцов или коротких реплик для проверки")
    embeddings = extract_embeddings(wav, spans) if spans else {}
    profiles = build_profiles(cues, timeline, embeddings) if spans else {}
    merges = validate_pairs(profiles, result.get("speechOverlaps", []))
    aliases = {row["from"]: row["to"] for row in merges}
    for cue in result["segments"]:
        if cue.get("speaker") in aliases:
            cue["profileSpeakerNumber"] = aliases[cue["speaker"]]
    known_faces = [profile.face for profile in profiles.values() if profile.face is not None]
    needs_alternate = alternate and len(set(known_faces)) < len(known_faces)
    reviewed = []
    warning = None
    if needs_alternate:
        try:
            turns = detect_turns(wav, None, merge_similar=True)
            reviewed = review_visible_cues(result["segments"], profiles, turns, audio_start_ms, aliases)
        except (ValueError, subprocess.SubprocessError):
            needs_alternate = False
            warning = "Повторная диаризация недоступна. Остальные проверки выполнены."
    restored = review_short_replies(cues, replies, wav, audio_start_ms, extract_embeddings)
    voiced = review_voiced_windows(cues, timeline, result.get("speechOverlaps", []),
                                  wav, audio_start_ms, extract_embeddings)
    if not warning and not any(embeddings.values()) and not restored and not voiced:
        return skip_review(result, "Дополнительная проверка не подтвердила смену говорящего")
    report = {"version": REVIEW_VERSION, "analyzedClusters": len(profiles),
              "voiceSamples": sum(len(profile.samples) for profile in profiles.values()), "merges": merges,
              "secondClustering": needs_alternate, "cueDecisions": reviewed, "shortReplyDecisions": restored, "voicedWindowDecisions": voiced}
    if warning:
        report.update(status="partial", reason=warning)
    result["speakerReview"] = report
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ['--embedding-worker']:
        from voice_studio.speech.embedding_worker_server import serve
        serve()
    else:
        spans = json.load(sys.stdin)
        if len(spans) > MAX_CLUSTERS or sum(map(len, spans.values())) > MAX_SAMPLES:
            raise ValueError("Too many profile references")
        threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
        weights = model_resource("speech.embedding-resource", "builtin.sherpa-embedding", MODEL_PATH / "embedding.onnx")
        extractor = worker_extractor(weights, threads)
        vectors = infer_embeddings(Path(sys.argv[1]), spans, extractor, native_path=weights)
        print(json.dumps(vectors, allow_nan=False))
