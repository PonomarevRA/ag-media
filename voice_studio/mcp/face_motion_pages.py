"""Bound face-motion replies while keeping complete native frames in every interval."""

from pydantic_core import to_json

from voice_studio.vision.face_motion import MAX_FRAMES, MAX_PAYLOAD, MAX_WINDOW_MS, validate_options

# Leave space for the batch envelope, tool metadata and the JSON-RPC header.
REPLY_BYTES = MAX_PAYLOAD - 16 * 1024


def _reply_size(payload, *, batch=False):
    """Budget for both FastMCP representations, including indented, escaped batch text."""
    if batch:
        payload = {"intervals": [payload]}
    text = to_json(payload, indent=2).decode()
    return len(to_json({"content": [{"type": "text", "text": text}], "structuredContent": payload}))


def _prefix(page, count):
    """Resume a shortened result at the first excluded presentation timestamp."""
    kept = page["frames"][:count]
    resume = page["frames"][count]["timeMs"]
    status = "ok" if any(row["faces"] for row in kept) else "no-faces"
    return {**page, "frames": kept, "status": status, "nextStartMs": resume, "endMs": resume}


def bounded_page(page, budget, *, batch=False):
    """Fit the largest whole-frame prefix without decoding the interval again."""
    if _reply_size(page, batch=batch) <= budget:
        return page
    low, high = 0, len(page["frames"])
    while high - low > 1:
        count = (low + high) // 2
        if _reply_size(_prefix(page, count), batch=batch) <= budget:
            low = count
        else:
            high = count
    if low == 0:
        raise ValueError("Один кадр превышает лимит. Сократите число интервалов, лиц или масок.")
    return _prefix(page, low)


def read_pages(measure, file_path, requests, *, batch):
    """Preflight all options, then return one independent, bounded page per requested interval."""
    count = len(requests)
    budget = REPLY_BYTES // count
    frame_limit = MAX_FRAMES // count
    specs = []
    for options in requests:
        spec = dict(options, maxFrames=min(options["maxFrames"], frame_limit))
        validate_options(spec, allow_long=True)
        specs.append(spec)

    pages = []
    digest = None
    for spec in specs:
        limits = {}
        if batch:
            limits["byte_limit"] = budget
        if spec["durationMs"] > MAX_WINDOW_MS:
            limits["allow_long"] = True
        page = measure(file_path, spec, **limits)
        if page.get("status") == "unavailable":
            return page
        if digest is not None and page.get("sourceDigest") != digest:
            raise ValueError("Между интервалами изменилось исходное видео.")
        digest = page.get("sourceDigest")
        pages.append(bounded_page(page, budget, batch=batch))
    if not batch:
        return pages[0]
    return {"schema": "face-motion-intervals/v1", "status": "ok", "sourceDigest": digest, "intervals": pages}
