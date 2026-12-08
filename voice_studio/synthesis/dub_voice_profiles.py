"""Build bounded speaker prompts for cross-language dubbing."""

from collections import defaultdict
from itertools import combinations
import logging
import subprocess
import wave

from voice_studio.audio.voice_character import characterize, pcm_samples, sample_positions, signal_summary
from voice_studio.synthesis.reference_selection import MIN_AGREEMENT, consistent_group, reference_quality, transcript_coverage
from voice_studio.synthesis.dub_background import RATE as BACKGROUND_RATE
from voice_studio.synthesis.engines import ffmpeg
from voice_studio.vision.face_reid import cosine
from voice_studio.speech.speaker_review import MAX_CLUSTERS, MODEL_PATH, extract_embeddings

RATE = 24_000
MIN_CLIP_MS = 800
MAX_CLIP_MS = 16_000
MAX_PROFILE_MS = 18_000
MAX_CANDIDATES = 6
MAX_SIGNAL_PROBES = 18
JOIN_MS = 120


def duration(cue):
    """Return the exact duration of a source cue in milliseconds."""
    return cue["endMs"] - cue["startMs"]


def reference_candidates(cues, offset, audio_ms, *, audio=None):
    """Collect up to six complete cues per speaker, ranked by the available signal evidence."""
    groups = defaultdict(list)
    for cue in cues:
        if (not cue.get("overlap") and offset <= cue["startMs"] and cue["endMs"] <= offset + audio_ms
                and MIN_CLIP_MS <= duration(cue) <= MAX_CLIP_MS):
            groups[cue["speaker"]].append(cue)
    for cue in cues:
        if not groups[cue["speaker"]]:
            raise ValueError(f"Для спикера {cue['speaker']} нужен чистый образец голоса от 0,8 до 16 секунд.")
    if audio is None:
        return {number: sorted(rows, key=duration, reverse=True)[:MAX_CANDIDATES] for number, rows in groups.items()}
    return {number: rank_candidates(audio, rows, offset) for number, rows in groups.items()}


def cue_samples(audio, cue, offset):
    """Read the exact source cue on the decoded PCM clock without cutting any words."""
    audio.setpos((cue["startMs"] - offset) * RATE // 1000)
    return audio.readframes(duration(cue) * RATE // 1000)


def rank_candidates(audio, cues, offset):
    """Review a bounded set across the source and prioritize usable, distinct material."""
    ordered = sorted(cues, key=lambda cue: cue["startMs"])
    result = []
    for cue in sample_positions(ordered, MAX_SIGNAL_PROBES):
        samples = pcm_samples(cue_samples(audio, cue, offset))
        signal, _, _, active = signal_summary(samples)
        qualified = (signal["activeMs"] >= 600 and signal["speechDbfs"] >= -42
                     and signal["clippedFraction"] < .001)
        coverage = min(1., len(transcript_coverage(cue["sourceText"])) / 28)
        has_voiced_band = qualified and characterize(samples, active) is not None
        rank = reference_quality(signal) + .06 * coverage + .08 * has_voiced_band
        result.append({**cue, "qualityScore": rank, "signalQualified": qualified})
    ranked = sorted(result, key=lambda cue: (-cue["qualityScore"], cue["startMs"]))
    clean = [cue for cue in ranked if cue["signalQualified"]]
    return (clean or ranked[:1])[:MAX_CANDIDATES]


def verified_clips(candidates, embeddings):
    """Pick compatible whole cues by encoder agreement, signal quality and text variety."""
    similar = {}
    for left, right in combinations(range(len(candidates)), 2):
        first = embeddings.get(candidates[left]["startMs"])
        second = embeddings.get(candidates[right]["startMs"])
        if first and second and len(first) == len(second):
            similar[(left, right)] = cosine(first, second)
    cluster = consistent_group(candidates, similar)
    eligible = []
    for left, right in combinations(cluster, 2):
        a, b = candidates[left], candidates[right]
        length = duration(a) + duration(b) + JOIN_MS
        agreement = similar[(left, right)]
        if length > MAX_PROFILE_MS or agreement < MIN_AGREEMENT:
            continue
        quality = (a.get("qualityScore", 0.) + b.get("qualityScore", 0.)) / 2
        variety = 0.
        if quality:
            coverage = transcript_coverage(a["sourceText"]) | transcript_coverage(b["sourceText"])
            variety = min(1., len(coverage) / 45)
        eligible.append(((agreement + .20 * quality + .08 * variety, length), agreement, a, b))
    if eligible:
        _, agreement, a, b = max(eligible, key=lambda item: item[0])
        return sorted((a, b), key=lambda cue: cue["startMs"]), round(agreement, 3)
    if cluster:
        return [candidates[min(cluster)]], None
    return candidates[:1], None


def collect_embeddings(path, groups, offset):
    """Verify candidates only inside reviewed labels with multiple usable cues."""
    spans = {}
    for group in groups.values():
        if len(group) > 1:
            for cue in group:
                start = cue["startMs"]
                spans[start] = [(start - offset, cue["endMs"] - offset)]
    if not spans or not (MODEL_PATH / "embedding.onnx").is_file():
        return {}
    entries = list(spans.items())
    verified = {}
    for first in range(0, len(entries), MAX_CLUSTERS):
        batch = dict(entries[first:first + MAX_CLUSTERS])
        try:
            verified.update({stamp: vectors[0] for stamp, vectors in extract_embeddings(path, batch).items() if vectors})
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            logging.getLogger(__name__).warning("Speaker reference verification unavailable: %s", error)
            break
    return verified


def isolate_reference_audio(original, background, output, offset):
    """Subtract the source-aligned accompaniment before extracting voice samples."""
    # The dialogue PCM starts at the first audio packet, while the bed starts at video zero.
    trim = f"atrim=start_sample={offset * BACKGROUND_RATE // 1000},asetpts=PTS-STARTPTS"
    filters = (f"[1:a]{trim},aresample={RATE},aformat=channel_layouts=mono,volume=-1[bed];"
               "[0:a][bed]amix=inputs=2:duration=first:normalize=0")
    ffmpeg(["-i", str(original), "-i", str(background), "-filter_complex", filters,
            "-c:a", "pcm_s16le", str(output)])


def write_prompt(audio, clips, offset, path):
    """Concatenate exact cue samples and their transcripts with a short quiet join."""
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for index, cue in enumerate(clips):
            if index:
                output.writeframesraw(bytes(JOIN_MS * RATE // 1000 * 2))
            output.writeframesraw(cue_samples(audio, cue, offset))
    phrases = []
    for cue in clips[:-1]:
        text = cue["sourceText"]
        phrases.append(text if text.endswith((".", "!", "?", "…")) else text + ".")
    return " ".join([*phrases, clips[-1]["sourceText"]])


def render_voice_profiles(original, background, cues, offset, folder):
    """Reuse the separated source dialogue for identity-checked Qwen prompts."""
    isolated = folder / "reference-dialogue.wav"
    isolate_reference_audio(original, background, isolated, offset)
    profiles = {}
    with wave.open(str(isolated), "rb") as audio, wave.open(str(original), "rb") as original_audio:
        groups = reference_candidates(cues, offset, audio.getnframes() * 1000 // RATE, audio=audio)
        vectors = collect_embeddings(isolated, groups, offset)
        for number, candidates in groups.items():
            clips, agreement = verified_clips(candidates, vectors)
            path = folder / f"speaker-{number}.wav"
            transcript = write_prompt(audio if agreement is not None else original_audio, clips, offset, path)
            profiles[number] = {"path": str(path), "text": transcript,
                                "startMs": clips[0]["startMs"], "endMs": clips[-1]["endMs"],
                                "clips": [{key: cue[key] for key in ("startMs", "endMs")} for cue in clips],
                                "voiceAgreement": agreement,
                                "selectionBasis": "signal-and-encoder" if agreement is not None else "signal-only"}
            with wave.open(str(path), "rb") as prompt:
                samples = pcm_samples(prompt.readframes(prompt.getnframes()))
            _, _, _, active = signal_summary(samples)
            if character := characterize(samples, active):
                profiles[number]["voiceCharacter"] = character
            if agreement is not None:
                # Retry with one member of the accepted pair on the original mix.
                anchor = max(clips, key=lambda cue: cue["qualityScore"])
                fallback = folder / f"speaker-{number}-original.wav"
                text = write_prompt(original_audio, [anchor], offset, fallback)
                profiles[number]["fallback"] = {"path": str(fallback), "text": text,
                                                "startMs": anchor["startMs"], "endMs": anchor["endMs"]}
    return profiles


def reference_report(profiles):
    """Expose the source spans and agreement in the export without reference file paths."""
    summary = {}
    for number, profile in profiles.items():
        if "profileVersion" in profile:
            summary[number] = {"profileVersion": profile["profileVersion"],
                               "recordedLanguage": profile["recordedLanguage"]}
            if style := profile.get("accentStyle"):
                summary[number]["accentStyle"] = style
            continue
        row = {key: profile[key] for key in ("startMs", "endMs", "clips", "voiceAgreement")}
        for key in ("selectionBasis", "voiceCharacter"):
            if key in profile:
                row[key] = profile[key]
        fallback = profile.get("fallback")
        row["fallback"] = {key: fallback[key] for key in ("startMs", "endMs")} if fallback else None
        summary[number] = row
    return summary
