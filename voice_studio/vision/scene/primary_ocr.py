"""Prepare primary OCR regions and preserve the anchor budget during peak sampling."""

from voice_studio.vision.scene_sampling import evenly_spaced

MAX_OCR_REGIONS = 128


def pending_ocr_regions(sample, history):
    """Apply phase and cooldown gates before decoding, without advancing the accepted history."""
    from voice_studio.vision.scene_ocr import BOTTOM, CENTER, FULL

    if sample.get("peak"):
        # The peak always bypasses signature suppression and the cooldown of regular anchors.
        return [(0, FULL, None)]
    close_face = any(w * h >= .035 for _, _, w, h in sample["faces"])
    if close_face:
        regions = (FULL, BOTTOM) if sample["anchor"] else (BOTTOM,)
    elif sample["phase"] == "middle":
        regions = (FULL, CENTER)
    elif sample["phase"]:
        regions = (FULL,)
    else:
        return []

    pending = []
    for number, region in enumerate(regions):
        previous = history.get((sample["shot"], region))
        prior = None
        if previous is not None:
            prior_stamp, prior = previous
            cooldown = 1700 if close_face and region == BOTTOM else 350
            if sample["timeMs"] - prior_stamp < cooldown:
                continue
        pending.append((number, region, prior))
    return pending


def ocr_jobs(image, path, sample, history, *, scratch=None, pending=None):
    """Submit eligible regions, committing their signatures only after successful preparation."""
    import cv2
    from voice_studio.vision.scene_ocr import FULL, OcrSignatureScratch, pixel_view

    stamp = sample["timeMs"]
    if sample.get("peak"):
        height, width = image.shape[:2]
        return [(stamp, path, FULL, width, height)]
    if pending is None:
        pending = pending_ocr_regions(sample, history)
    jobs = []
    for number, region, prior in pending:
        key = sample["shot"], region
        crop, bounds = pixel_view(image, region)
        if scratch is None:
            scratch = OcrSignatureScratch()
        if not scratch.prepare(crop, prior, cv2):
            continue
        if region == FULL:
            target = path
        else:
            target = path.with_name(f"ocr-{path.stem}-{number}.jpg")
            if not cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                continue
        height, width = crop.shape[:2]
        history[key] = stamp, scratch.remember(prior)
        jobs.append((stamp, target, bounds, width, height))
    return jobs


def primary_jobs(jobs, samples):
    """Fill unused primary OCR slots with change peaks without displacing regular anchors."""
    peaks = {s["timeMs"] for s in samples if s.get("peak")}
    if not peaks or len(jobs) <= MAX_OCR_REGIONS:
        return evenly_spaced(jobs, MAX_OCR_REGIONS)
    anchors = [job for job in jobs if job[0] not in peaks]
    if len(anchors) >= MAX_OCR_REGIONS:
        return evenly_spaced(anchors, MAX_OCR_REGIONS)
    extra = [job for job in jobs if job[0] in peaks]
    selected = anchors + extra[:MAX_OCR_REGIONS - len(anchors)]
    return sorted(selected, key=lambda job: job[0])


def prepare_jobs(folder, samples, cv2, schedule):
    """
    Read only eligible samples from folder and return ordered primary OCR jobs.

    Use cv2 for image reads and the caller's schedule for the same crop, cooldown
    and signature rules as serial execution.
    """
    from voice_studio import inference_pilot
    from voice_studio.vision.frame_pool import read_frame
    from voice_studio.vision.scene.adaptive import scene_reuse_enabled
    from voice_studio.vision.scene_ocr import OcrSignatureScratch

    jobs, history = [], {}
    scratch = OcrSignatureScratch()
    early = scene_reuse_enabled()
    avoided = 0
    for index, sample in enumerate(samples):
        if not sample["ocr"] or sample.get("supplementalOnly"):
            continue
        pending = pending_ocr_regions(sample, history) if early else None
        if early and not pending:
            avoided += 1
            continue
        path = folder / f"{index:04}.jpg"
        image = read_frame(path, cv2) if path.is_file() else None
        if image is not None:
            jobs.extend(schedule(image, path, sample, history, scratch=scratch, pending=pending))
    if early:
        inference_pilot.event("scene_primary_reads", avoided=avoided)
    return jobs
