"""Summarize sampled face appearance without using demographics to match identities."""

from voice_studio.mod_runtime import model_resource
from voice_studio.vision.spatial_color import clipped_face_cells, color_grid_enabled

from collections import defaultdict
from math import dist, isfinite
from statistics import median

MIN_SAMPLE_GAP_MS = 120
MIN_APPEARANCE_SCORE = .75
STRONG_APPEARANCE_SCORE = .85
MAX_AGE_SPREAD = 12
APPEARANCE_VOTES = ("female", "male")
AGE_GROUP = ("age", "ageSource", "ageSamples", "ageRange", "ageEvidence")
CLASS_GROUP = ("appearanceClass", "appearanceSource", "appearanceSamples", "appearanceEvidence")
EVIDENCE_KEYS = ("ageEvidence", "appearanceEvidence")
MODEL_SOURCE = "openvino-age-gender"


def appearance_model(path):
    """Load the optional OpenVINO CPU model once per sampling process."""
    path = model_resource('vision.appearance', 'builtin.age-gender', path)
    if not path or not path.is_file():
        return None
    try:
        from openvino import Core
        return Core().compile_model(str(path), "CPU", {"INFERENCE_NUM_THREADS": 1})
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def apparent_age_and_sex(model, crop):
    """Read independent model outputs from a sharp, exposed face crop."""
    import cv2
    if model is None or min(crop.shape[:2]) < 62:
        return {}
    try:
        pixels = cv2.resize(crop, (62, 62), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(pixels[6:-6, 6:-6], cv2.COLOR_BGR2GRAY)
        brightness = cv2.mean(gray)[0]
        sharpness = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_32F))[1].item()
        if not 22 <= brightness <= 235 or sharpness < 3.5:
            return {}
        clipped = clipped_face_cells(gray) if color_grid_enabled() else None
        if clipped is not None and clipped >= 7:
            return {}
        outputs = model(cv2.dnn.blobFromImage(pixels))
    except (AttributeError, cv2.error, KeyError, RuntimeError, TypeError, ValueError):
        return {}
    age = apparent_age_output(outputs, model)
    # The published age/class model was trained on adults only.
    if age is not None and not 18 <= age <= 75:
        return {}
    result = {"age": age} if age is not None else {}
    try:
        scores = tuple(float(score) for score in outputs["prob"].ravel())
    except (AttributeError, KeyError, TypeError, ValueError):
        scores = ()
    if len(scores) == 2 and all(isfinite(score) and 0 <= score <= 1 for score in scores):
        label = 0 if scores[0] >= scores[1] else 1
        result.update(appearanceClass=APPEARANCE_VOTES[label], appearanceScore=scores[label])
    if result:
        result["appearanceQuality"] = round(sharpness * (1 - (clipped or 0) / 32), 2)
        if clipped is not None:
            result["clippedFaceCells"] = clipped
    return result


def apparent_age_output(outputs, model):
    """Read the scalar age output, including the port used by older compatible checkpoints."""
    try:
        try:
            values = outputs["fc3_a"].ravel()
        except KeyError:
            values = outputs[model.output(1)].ravel()
        if len(values) == 1:
            age = float(values[0]) * 100
            if isfinite(age):
                return age
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        return None
    return None


def separated_samples(rows):
    """Keep the sharpest frame in each 120 ms neighborhood of evidence."""
    chosen = []
    for row in sorted(rows, key=lambda row: (-row.get("appearanceQuality", 0), row["timeMs"])):
        if all(abs(row["timeMs"] - previous["timeMs"]) >= MIN_SAMPLE_GAP_MS for previous in chosen):
            chosen.append(row)
    return sorted(chosen, key=lambda row: row["timeMs"])


def age_consensus(rows):
    """Choose a unique majority of sampled ages with at most twelve years of spread."""
    ordered = sorted(range(len(rows)), key=lambda index: rows[index]["age"])
    windows = []
    for position, start in enumerate(ordered):
        window = []
        for index in ordered[position:]:
            if rows[index]["age"] - rows[start]["age"] > MAX_AGE_SPREAD:
                break
            window.append(index)
        windows.append(tuple(window))
    if not windows:
        return []
    largest = max(map(len, windows))
    if largest < 2 or largest * 2 <= len(ordered):
        return []
    best = {window for window in windows if len(window) == largest}
    return [rows[index] for index in next(iter(best))] if len(best) == 1 else []


def evidence(status, rows):
    """Describe the measurement without implying model calibration."""
    result = {"status": status, "sampleTimesMs": sorted(row["timeMs"] for row in rows)}
    measured = [row["clippedFaceCells"] for row in rows if "clippedFaceCells" in row]
    if measured:
        result.update(colorGridSamples=len(measured), maxClippedCells=max(measured))
    return result


def summarize_age(rows, allow_consensus):
    """Estimate apparent adult age and the observed spread of agreeing observations."""
    ages = separated_samples([row for row in rows if "age" in row])
    if not ages:
        return {}
    if len(ages) < 2:
        return {"ageEvidence": evidence("insufficient", ages)}
    if allow_consensus:
        agreeing = age_consensus(ages)
    else:
        values = [row["age"] for row in ages]
        agreeing = ages if max(values) - min(values) <= MAX_AGE_SPREAD else []
    if not agreeing:
        return {"ageEvidence": evidence("conflicting", ages)}
    values = [row["age"] for row in agreeing]
    return {"age": round(median(values)), "ageRange": [round(min(values)), round(max(values))],
            "ageSource": MODEL_SOURCE, "ageSamples": len(agreeing),
            "ageEvidence": evidence("estimated", agreeing)}


def summarize_class(rows):
    """Require corroborating scores and abstain on a competing credible label."""
    samples = separated_samples([row for row in rows if row.get("appearanceClass") in APPEARANCE_VOTES])
    if not samples:
        return {}
    credible = [row for row in samples if row.get("appearanceScore", 0) >= MIN_APPEARANCE_SCORE]
    classes = {row["appearanceClass"] for row in credible}
    if len(classes) > 1:
        return {"appearanceEvidence": evidence("conflicting", credible)}
    if len(credible) < 2 or len(credible) * 2 <= len(samples):
        return {"appearanceEvidence": evidence("insufficient", samples)}
    score = sum(row["appearanceScore"] for row in credible) / len(credible)
    threshold = STRONG_APPEARANCE_SCORE if len(credible) == 2 else .82
    if score < threshold:
        return {"appearanceEvidence": evidence("insufficient", samples)}
    return {"appearanceClass": credible[0]["appearanceClass"], "appearanceSource": MODEL_SOURCE,
            "appearanceSamples": len(credible),
            "appearanceEvidence": {**evidence("estimated", credible), "modelScore": round(score, 3)}}


def describe_appearance(samples, aliases, *, allow_age_consensus=False):
    """Publish estimates only for traits corroborated by separated observations."""
    grouped = defaultdict(list)
    for row in samples:
        grouped[aliases.get(row["face"], row["face"])].append(row)
    profiles = {}
    for face, rows in grouped.items():
        record = summarize_age(rows, allow_age_consensus)
        record.update(summarize_class(rows))
        hair = [row["hairRgb"] for row in separated_samples([row for row in rows if "hairRgb" in row])]
        if len(hair) >= 2 and max(dist(rgb, hair[0]) for rgb in hair) <= 48:
            rgb = [round(median(channel)) for channel in zip(*hair)]
            record.update(hairSwatch="#" + "".join(f"{value:02x}" for value in rgb),
                          hairSource="mediapipe-hair-mask", hairSamples=len(hair))
        if record:
            profiles[face] = {**record, "sampleTimesMs": sorted({row["timeMs"] for row in rows})}
    return profiles


def shift_appearance_times(attributes, offset):
    """Convert appearance witnesses from the current window to the source clock."""
    shifted = dict(attributes)
    if "timeMs" in attributes:
        shifted["timeMs"] = attributes["timeMs"] + offset
    if "sampleTimesMs" in attributes:
        shifted["sampleTimesMs"] = [time + offset for time in attributes["sampleTimesMs"]]
    for key in EVIDENCE_KEYS:
        if (record := attributes.get(key)) is not None and "sampleTimesMs" in record:
            shifted[key] = {**record, "sampleTimesMs": [time + offset for time in record["sampleTimesMs"]]}
    return shifted


def merge_appearance_windows(previous, current):
    """Keep the best supported trait across aligned windows, withholding contradictory traits."""
    merged = {**current, **previous}
    for fields, max_difference in ((AGE_GROUP, MAX_AGE_SPREAD), (CLASS_GROUP, None)):
        label, count, evidence_key = fields[0], fields[2], fields[-1]
        before = previous.get(evidence_key, {})
        after = current.get(evidence_key, {})
        values = previous.get(label), current.get(label)
        conflict = "conflicting" in (before.get("status"), after.get("status"))
        if all(value is not None for value in values):
            conflict |= (values[0] != values[1] if max_difference is None
                         else abs(values[0] - values[1]) > max_difference)
        for field in fields:
            merged.pop(field, None)
        if conflict:
            times = sorted(set(before.get("sampleTimesMs", ())) | set(after.get("sampleTimesMs", ())))
            merged[evidence_key] = {"status": "conflicting", "sampleTimesMs": times[:8]}
            continue
        best = max((previous, current), key=lambda row: (row.get(label) is not None,
                   row.get(count) or 0, len(row.get(evidence_key, {}).get("sampleTimesMs", ()))))
        merged.update({field: best[field] for field in fields if field in best})
    return merged
