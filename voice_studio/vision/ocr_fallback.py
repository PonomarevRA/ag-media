"""Choose a repair provider for missing crops inside the current Studio run."""

import os

from voice_studio.vision import track_ocr
from voice_studio.mod_runtime import current_snapshot, native_batch
from voice_studio.vision import pp_ocr

CAPABILITY = "vision.ocr-fallback"
PADDLE = "builtin.pp-ocrv5"
TESSERACT = "builtin.tesseract"


def fallback_provider(tess_ready):
    """Prefer installed PP-OCR in auto mode. Never replace an explicit choice."""
    snapshot = current_snapshot()
    wire = snapshot.to_wire()
    if CAPABILITY in wire["selections"]:
        selected = snapshot.selected(CAPABILITY)
    elif wire["mods"].get(PADDLE, {}).get("enabled") and pp_ocr.ready():
        return PADDLE, True
    elif wire["mods"].get(TESSERACT, {}).get("enabled"):
        return TESSERACT, tess_ready
    else:
        return PADDLE, False
    if selected == PADDLE:
        return selected, pp_ocr.ready()
    return selected, selected != TESSERACT or tess_ready


def pilot_profile():
    """Separate reusable outputs across pilot configurations without loading model code."""
    fields = ("AC13_DET_MAX", "AC13_REC_BATCH", "AC13_BUFFERS", "AC13_RETRY")
    values = [os.getenv(key, "") for key in fields]
    profile = ":ac13=" + "|".join(values) if any(values) else ""
    if os.getenv("AG_CONTAINER_ORT_MEMORY") or os.getenv("AG_CONTAINER_REC_COLUMNS"):
        profile += ":ram=" + os.getenv("AG_CONTAINER_ORT_MEMORY", "off")
        profile += "/" + os.getenv("AG_CONTAINER_REC_COLUMNS", "0")
    if track_ocr.use_graph():
        profile += ":track-ocr=open-exact-v1-ort2048"
        if os.getenv("AG_CONTAINER_DELTA_MODE"):
            profile += ":delta=" + os.environ["AG_CONTAINER_DELTA_MODE"]
        if os.getenv("AC29_SMALL_TEXT") == "1":
            profile += ":guard"
    mode = os.getenv("AC13_TRACK")
    return profile + ":track=" + mode if mode else profile


def ocr_fingerprint():
    """Separate cached crops across provider switches and first-time installation."""
    return current_snapshot().fingerprint(["vision.ocr", CAPABILITY]) + str(pp_ocr.ready()) + pilot_profile()


def repair_crops(provider, jobs, deadline, tesseract):
    """Dispatch only missing crops. Local indices distinguish crops sharing a timestamp."""
    if provider == PADDLE:
        return native_batch(CAPABILITY, provider, {}, lambda: pp_ocr.read_batch(jobs, deadline=deadline)), True
    if provider == TESSERACT:
        return native_batch(CAPABILITY, provider, {}, tesseract), True
    indexed = [(i, path, (0, 0, 1, 1), w, h) for i, (_, path, _, w, h) in enumerate(jobs)]
    readings, statuses = native_batch(CAPABILITY, provider, {"jobs": indexed}, None)
    complete = all(status == "ok" for status in statuses.values())
    batches = []
    for index in range(len(jobs)):
        rows = readings.get(str(index))
        if rows is None:
            batches.append([] if complete else None)
        else:
            batches.append([{"text": row["text"], "box": row["box"], "score": 1.0} for row in rows])
    return batches, complete
