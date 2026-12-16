"""Use measured regions as additional, bounded detector requests."""

from math import ceil, floor
from bisect import bisect_left, bisect_right
from collections import defaultdict
from time import perf_counter

from voice_studio.vision.frame_pool import read_frame
from voice_studio.vision.frame_changes import BASIS
from voice_studio.vision.object_appearance import ObjectAppearance, retain_confirmed_matches
from voice_studio.vision.scene_objects import STRONG_SCORE, containing_fraction, iou, unique_proposals
from voice_studio.vision.small_object_pass import already_detected
from voice_studio.vision.transient_object_recheck import PAIR_TRIGGER, confirm_pair


MAX_ADDITIONS = 4


def crop_bounds(box, width, height, *, scale=2.2):
    """Give a small change enough original context without extending beyond the image."""
    x, y, w, h = box
    span_x = max(w * scale, .12)
    span_y = max(h * scale, .12)
    cx, cy = x + w / 2, y + h / 2
    return (max(0, floor((cx - span_x / 2) * width)),
            max(0, floor((cy - span_y / 2) * height)),
            min(width, ceil((cx + span_x / 2) * width)),
            min(height, ceil((cy + span_y / 2) * height)))


def region_objects(detector, image, regions, existing):
    """Accept confident boxes touching the changed pixels; keep original observations intact."""
    height, width = image.shape[:2]
    candidates = []
    for region in regions:
        box = region["box"]
        bounds = crop_bounds(box, width, height)
        for item in detector.detect_region(image, bounds):
            hit = item["box"]
            if (item["score"] >= STRONG_SCORE and hit[2] * hit[3] <= .12
                    and max(containing_fraction(box, hit), containing_fraction(hit, box)) >= .25):
                candidates.append(item)
    added = []
    for item in unique_proposals(candidates):
        if already_detected(item, existing) or already_detected(item, added):
            continue
        if any(iou(item["box"], prior["box"]) >= .72 for prior in existing):
            continue
        added.append({**item, "box": [round(value, 4) for value in item["box"]],
                      "basis": "score", "detailBasis": BASIS})
        if len(added) == MAX_ADDITIONS:
            break
    return added


def panel_checks(frames, interfaces):
    """Index measured panels, including explicit negatives at sampled times."""
    checks = defaultdict(list)
    for frame in frames:
        if frame.get("panelChecked"):
            stamp = frame["timeMs"]
            boxes = [item["box"] for item in interfaces.get(stamp, ()) if item.get("panelType")]
            checks[frame["shot"]].append((stamp, boxes))
    return checks


def physical_regions(regions, checks, stamp):
    """Skip changes enclosed by a nearby verified panel and prioritize compact crops."""
    at = bisect_left(checks, stamp, key=lambda row: row[0])
    nearest = min(checks[max(0, at - 1):at + 1], key=lambda row: abs(row[0] - stamp), default=None)
    panels = nearest[1] if nearest and abs(nearest[0] - stamp) <= 600 else ()
    eligible = [region for region in regions if region["box"][2] * region["box"][3] <= .06
                and not any(containing_fraction(panel, region["box"]) >= .90 for panel in panels)]
    return eligible[:1]


def attach_anchor_matches(frames, locations, changed, folder, cv2):
    """Measure appearance across baseline and supplemental frames without changing baseline matches."""
    stamps = sorted(frame["timeMs"] for frame in changed)
    appearance = ObjectAppearance(min_overlap=0, nearby_ms=160)
    for frame in frames:
        stamp = frame["timeMs"]
        if not frame["objects"] or bisect_left(stamps, stamp - 160) == bisect_right(stamps, stamp + 160):
            continue
        image = read_frame(folder / f"{locations[frame['sourceFrame']]:04}.jpg", cv2)
        if image is None:
            continue
        originals = frame["objects"][:12]
        copies = [{key: value for key, value in item.items() if key != "objectMatches"} for item in originals]
        appearance.add(image, {**frame, "objects": copies}, mixed_passes=True)
        for item, measured in zip(originals, copies):
            if matches := measured.get("objectMatches"):
                matches = [{**match, "comparisonBasis": "frame-change-anchor"} for match in matches]
                prior = item.get("objectMatches", [])
                if item.get("detailBasis") == BASIS:
                    item["objectMatches"] = [*matches, *prior]
                else:
                    item["objectMatches"] = [*prior[:2], *matches, *prior[2:]]


def review_transient_pairs(detector, pairs, frames, folder, panels, appearance, cv2):
    """Review only complete pairs and attach separately measured boxes to their frames."""
    checked = confirmed = added = 0
    incomplete = False
    changed = []
    runs = detector.model_runs
    for pair in pairs.values():
        if len(pair) != 2:
            incomplete = True
            continue
        region = pair[0][2]["box"]
        targets = [frames.get(sample["sourceFrame"]) for _, sample, _ in pair]
        if any(frame is None for frame in targets):
            incomplete = True
            continue
        if any(not physical_regions([{"box": region}], panels.get(frame["shot"], ()), frame["timeMs"])
               for frame in targets):
            continue
        images = [read_frame(folder / f"{index:04}.jpg", cv2) for index, _, _ in pair]
        if any(image is None for image in images):
            incomplete = True
            continue
        try:
            checked += 1
            # Retry with more surrounding pixels if the standard crop gives no matching pair.
            for scale in (2.2, 3.2):
                detections = [detector.detect_region(image, crop_bounds(
                    region, image.shape[1], image.shape[0], scale=scale))
                    for image in images]
                match = confirm_pair(detections, region)
                if match:
                    confirmed += 1
                    break
            if not match:
                continue
            for image, frame, item in zip(images, targets, match):
                if already_detected(item, frame["objects"]):
                    continue
                measured = {**item, "box": [round(value, 4) for value in item["box"]],
                            "basis": "score", "detailBasis": BASIS, "changeTrigger": PAIR_TRIGGER}
                appearance.add(image, {**frame, "objects": [measured]})
                frame["objects"].append(measured)
                changed.append(frame)
                added += 1
        except (cv2.error, KeyError, ValueError):
            incomplete = True
    stats = {"eventsChecked": checked, "eventsConfirmed": confirmed, "added": added,
             "modelRuns": detector.model_runs - runs}
    return stats, changed, incomplete


def review_change_objects(detector, samples, frames, folder, *, interfaces=None):
    """Run extra crops after the baseline so they cannot change its confirmation decisions."""
    import cv2

    checks = [(index, sample) for index, sample in enumerate(samples) if sample.get("changeRegions")]
    pairs = defaultdict(list)
    for index, sample in enumerate(samples):
        for region in sample.get("transientObjectChecks", ()):
            pairs[region["eventId"]].append((index, sample, region))
    if not checks and not pairs:
        return None
    if detector is None:
        return {"status": "unavailable", "frames": 0, "added": 0, "modelRuns": 0}
    started = perf_counter()
    runs = detector.model_runs
    frames_by_number = {frame["sourceFrame"]: frame for frame in frames}
    appearance = ObjectAppearance(min_overlap=0, nearby_ms=160)
    assisted = interfaces is not None
    panels = panel_checks(frames, interfaces) if assisted else {}
    checked = added = skipped = color_checked = color_added = 0
    pair_stats, changed, incomplete = review_transient_pairs(
        detector, pairs, frames_by_number, folder, panels, ObjectAppearance(min_overlap=0, nearby_ms=160), cv2)
    status = "partial" if incomplete else "ok"
    for index, sample in checks:
        regions = sample["changeRegions"]
        if assisted:
            regions = physical_regions(regions, panels.get(sample["shot"], ()), sample["timeMs"])
        if not regions:
            skipped += 1
            continue
        frame = frames_by_number.get(sample["sourceFrame"])
        image = read_frame(folder / f"{index:04}.jpg", cv2) if frame is not None else None
        if image is None:
            status = "partial"
            continue
        try:
            from_color_grid = sample.get("changeTrigger") == "local-color-grid"
            objects = region_objects(detector, image, regions, frame["objects"])
            if objects:
                if from_color_grid:
                    for obj in objects:
                        obj["changeTrigger"] = "local-color-grid"
                appearance.add(image, {**frame, "objects": objects})
                frame["objects"].extend(objects)
                changed.append(frame)
            checked += 1
            added += len(objects)
            if from_color_grid:
                color_checked += 1
                color_added += len(objects)
        except (cv2.error, KeyError, ValueError):
            status = "partial"
    if assisted and changed:
        locations = {sample["sourceFrame"]: index for index, sample in enumerate(samples)}
        attach_anchor_matches(frames, locations, changed, folder, cv2)
    retain_confirmed_matches(frames)
    return {"status": status, "frames": checked, "added": added + pair_stats["added"],
            "modelRuns": detector.model_runs - runs, "skippedFrames": skipped,
            **({"colorGridFrames": color_checked, "colorGridAdded": color_added} if color_checked else {}),
            **({"transientRechecks": pair_stats} if pairs else {}),
            "elapsedMs": round(1000 * (perf_counter() - started))}
