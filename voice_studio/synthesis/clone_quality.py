"""Local diagnostics for prompt leakage and repeatable voice-clone comparisons."""

from collections import Counter
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import unicodedata

from voice_studio.synthesis.russian_numbers import normalize_russian_numbers


def words(text, language):
    """Keep combining marks in scripts such as Hindi, but ignore Russian stress and ё."""
    if not text:
        return []
    if language == "ru":
        text = normalize_russian_numbers(text.replace("\u0301", ""))
    token = []
    result = []
    for char in unicodedata.normalize("NFC", text.casefold()).replace("ё", "е"):
        if char.isalnum() or (token and unicodedata.category(char).startswith("M")):
            token.append(char)
        elif token:
            result.append("".join(token))
            token.clear()
    if token:
        result.append("".join(token))
    return result


def intrusion_count(target, heard, prompts, language):
    """Count suspected reference-only words, never storing prompt or ASR content.

    Ignore short isolated fillers. A repeated three-letter token, a pair in prompt
    order or a longer word merits review, not proof that the model copied audio.
    """
    expected = set(words(target, language))
    observed = words(heard, language)
    reference = set()
    pairs = set()
    for prompt in prompts:
        tokens = words(prompt, language)
        reference.update(tokens)
        pairs.update(zip(tokens, tokens[1:]))
    if not expected or not observed or not reference:
        return None
    extra = reference - expected
    counts = Counter(observed)
    flagged = set()
    for token in extra:
        if not any(char.isalpha() for char in token):
            continue
        if len(token) >= 5 or (len(token) >= 3 and counts[token] >= 2):
            flagged.add(token)
    for a, b in zip(observed, observed[1:]):
        if a in extra and b in extra and (a, b) in pairs and len(a) + len(b) >= 6:
            flagged.update((a, b))
    return sum(counts[token] for token in flagged)


def control_key(job, prompts, provider, scorer):
    """Match the same held-out recording, ordered prompts, seed and scoring scale."""
    if not job["comparison_id"] or job["seed"] is None or not prompts:
        return None
    if any(key == job["comparison_id"] for key, _ in prompts):
        return None
    payload = [provider, scorer, job["language"], job["comparison_id"], job["text"],
               job["seed"], job["variant"], job["accent_mode"], prompts]
    return sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def control_for_recordings(job, references, holdout, provider, scorer):
    """Stream original WAV bytes into digests so replaced files never share a control."""
    def digest(path):
        """Use bounded memory even with a longer evaluation recording."""
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    prompts = []
    try:
        original = digest(holdout)
        for ref in references:
            path = Path(ref["path"])
            audio = digest(path)
            if audio == original:
                return None
            prompts.append((path.stem, (ref["text"], audio)))
    except OSError:
        return None
    return control_key(job, prompts, provider, (scorer, original))


def compare(previous, cosine, wer, intrusions):
    """Report signed differences. Five cosine points or ten WER points warrant review."""
    report = {"referenceIntrusions": intrusions}
    if cosine is None or wer is None or not isfinite(cosine) or not isfinite(wer):
        return dict(report, status="unscored")
    if not previous:
        return dict(report, status="baseline")
    voice = round(cosine - previous["speaker_cosine"], 5)
    errors = round(wer - previous["word_error_rate"], 5)
    regression = voice <= -.05 or errors >= .1
    return dict(report, status="regression" if regression else "stable",
                previousJob=previous["id"], previousRevision=previous["clone_revision"],
                cosineDelta=voice, werDelta=errors)


def save_comparison(studio, job, references, provider, revision, scorer, metrics, cosine):
    """Find the latest completed control from another revision, excluding archived takes."""
    holdout = studio.media / (job["comparison_id"] + ".wav")
    control = control_for_recordings(job, references, holdout, provider, scorer) if revision else None
    previous = []
    if control:
        previous = studio.rows("""
            SELECT id, clone_revision, speaker_cosine, word_error_rate FROM jobs
            WHERE clone_control=? AND clone_revision<>? AND status='done'
              AND demo=0 AND archived=0 AND speaker_cosine IS NOT NULL AND word_error_rate IS NOT NULL
            ORDER BY rowid DESC LIMIT 1""", (control, revision))
    report = compare(previous[0] if previous else None, cosine, metrics.get("whisper_word_error_rate"),
                     metrics.get("reference_intrusions"))
    if not control:
        report["status"] = "unmatched"
    report["revision"] = revision
    studio.write("UPDATE jobs SET clone_control=?, clone_revision=?, clone_check=? WHERE id=?",
                 (control, revision, json.dumps(report), job["id"]))
