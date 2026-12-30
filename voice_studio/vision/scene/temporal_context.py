"""Use the PP detector graph to inspect a bounded sequence around one short event."""
from time import monotonic

MAX_FRAMES = 6
MAX_GAP_MS = 125


def window(samples):
    """Prefer the strongest short return with adjacent decoded samples in the same shot."""
    from voice_studio.vision.frame_change_pulses import priority_score
    candidates = []
    for i, sample in enumerate(samples):
        scores = [priority_score(r) for r in sample.get("changeRecognitionRegions", ())]
        if scores and max(scores) > 0:
            candidates.append((max(scores), i))
    for _, i in sorted(candidates, key=lambda pair: -pair[0]):
        start = end = i
        for step in range(1, MAX_FRAMES):
            if start and start == i - step + 1 and contiguous(samples[start-1], samples[start]):
                start -= 1
            if end - start + 1 >= MAX_FRAMES:
                break
            if end + 1 < len(samples) and end == i + step - 1 and contiguous(samples[end], samples[end+1]):
                end += 1
            if end - start + 1 >= MAX_FRAMES:
                break
        if end > start:
            return range(start, end+1)
    return ()


def contiguous(a, b):
    """Protect the model cache against cuts and out-of-order timestamps."""
    return a["shot"] == b["shot"] and 0 < b["timeMs"] - a["timeMs"] <= MAX_GAP_MS


def inspect(samples, folder):
    """Keep PP observations separate from independently measured foreground labels.

    Run once per unmetered assist pass. Never spend the short-event crop allowance
    on context. The user-selected fallback and normal cancellation checks still apply.
    """
    import cv2
    from voice_studio.vision.ocr_fallback import fallback_provider, PADDLE, repair_crops
    from voice_studio.vision.scene_ocr import FULL, collect_lines
    from voice_studio.vision.ocr_session import check_vision_cancelled

    indices = window(samples)
    if not indices or fallback_provider(False) != (PADDLE, True):
        return {"status": "skipped"}
    jobs = []
    for index in indices:
        check_vision_cancelled()
        path = folder / f"{index:04}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            return {"status": "missing-image"}
        height, width = image.shape[:2]
        jobs.append((samples[index]["timeMs"], path, FULL, width, height))
    start = monotonic()
    answers, complete = repair_crops(PADDLE, jobs, start + 15, None)
    lines = collect_lines(jobs, answers, line_limit=24, keep_numbers=True, min_alnum=2)
    contexts = []
    for index, job, answer in zip(indices, jobs, answers, strict=True):
        contexts.append(dict(sourceFrame=samples[index]["sourceFrame"], timeMs=job[0],
                             text=lines.get(job[0], []), completed=answer is not None))
    return dict(status="ok" if complete and None not in answers else "partial",
                frames=contexts, seconds=monotonic()-start)
