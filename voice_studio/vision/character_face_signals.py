"""Measure eye and mouth changes in an already matched character crop."""

import cv2
import numpy as np


FEATURES = ("left_eye", "right_eye", "mouth")
PATCH_WIDTH, PATCH_HEIGHT = 44, 32
PAD = 5
MAX_SAMPLE_GAP_MS = 100
HEAD_SAMPLE_SIZE = 96
HEAD_SAMPLE_COUNT = 5

CROP = np.s_[PAD:PAD + PATCH_HEIGHT, PAD:PAD + PATCH_WIDTH]
RING = np.full((PATCH_HEIGHT + 2 * PAD, PATCH_WIDTH + 2 * PAD), 255, dtype=np.uint8)
RING[CROP] = 0
RING_PIXELS = RING != 0
APERTURE = np.zeros((PATCH_HEIGHT, PATCH_WIDTH), dtype=np.uint8)
cv2.ellipse(APERTURE, (PATCH_WIDTH // 2, PATCH_HEIGHT // 2),
            (PATCH_WIDTH // 2 - 2, PATCH_HEIGHT // 2 - 2), 0, 0, 360, 1, -1)
APERTURE_PIXELS = np.count_nonzero(APERTURE)


def _project(region, anchor, subject):
    """Map an anchor region into an accepted frame using its parent box."""
    x, y, w, h = region
    a, b, aw, ah = anchor
    u, v, sw, sh = subject
    return u + (x - a) * sw / aw, v + (y - b) * sh / ah, w * sw / aw, h * sh / ah


def _patch(gray, box):
    """Normalize scale and leave room for a small contour alignment around the aperture."""
    height, width = gray.shape
    x, y, w, h = box
    left, top = round((x - 2 * PAD * w / PATCH_WIDTH) * width), round((y - 2 * PAD * h / PATCH_HEIGHT) * height)
    right = round((x + w + 2 * PAD * w / PATCH_WIDTH) * width)
    bottom = round((y + h + 2 * PAD * h / PATCH_HEIGHT) * height)
    if min(left, top) < 0 or right > width or bottom > height or min(w * width, h * height) < 5:
        return None
    return cv2.resize(gray[top:bottom, left:right], (PATCH_WIDTH + 4 * PAD, PATCH_HEIGHT + 4 * PAD),
                      interpolation=cv2.INTER_LINEAR)


def _aligned(patch, reference):
    """Use the ring around a feature for alignment so the eye or mouth can change inside it."""
    center = patch[PAD:-PAD, PAD:-PAD]
    if reference is None:
        return center, (0, 0)
    # Matching spatial derivatives makes the offset less sensitive to exposure changes.
    results = cv2.matchTemplate(cv2.Laplacian(patch, cv2.CV_32F),
                                reference, cv2.TM_SQDIFF, mask=RING)
    center_x, center_y = results.shape[1] // 2, results.shape[0] // 2
    # Keep the projected location unless the edge evidence clearly favors an offset.
    score, _, location, _ = cv2.minMaxLoc(results)
    from_center = results[center_y, center_x]
    if from_center <= 1 or score > .78 * from_center:
        return center, (0, 0)
    x, y = location
    return patch[y:y + center.shape[0], x:x + center.shape[1]], (x - center_x, y - center_y)


def _aperture(patch):
    """Measure the extent of the strongest dark contour inside the local elliptical mask."""
    quiet = np.median(patch[RING_PIXELS])
    roi = patch[CROP]
    threshold = quiet - max(16, quiet * .23)
    if quiet < 25 or np.percentile(roi, 85) - np.percentile(roi, 15) < 8:
        # A uniformly lit patch can be a closed eye. A nearly black patch is unresolved.
        return (0.0, 0.0) if quiet >= 25 else None
    mask = (roi < threshold).astype(np.uint8) * APERTURE
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if len(stats) == 1:
        return 0.0, 0.0
    component = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    area = component[cv2.CC_STAT_AREA]
    if area < 4:
        return 0.0, 0.0
    return component[cv2.CC_STAT_HEIGHT] / PATCH_HEIGHT, area / APERTURE_PIXELS


def _peak(response, x0, x1, y0, y1):
    """Find a dark contour cluster inside one anatomically plausible search area."""
    _, energy, _, (x, y) = cv2.minMaxLoc(response[y0:y1, x0:x1])
    return (x + x0, y + y0) if energy >= 7 else None


def _head_candidates(gray, box):
    """Propose frontal eye and mouth locations from local contrast, without a face model."""
    height, width = gray.shape
    x, y, w, h = box
    head = gray[round(y * height):round((y + h) * height), round(x * width):round((x + w) * width)]
    if min(head.shape) < 28:
        return {}
    head = cv2.resize(head, (HEAD_SAMPLE_SIZE, HEAD_SAMPLE_SIZE), interpolation=cv2.INTER_AREA)
    closed = cv2.morphologyEx(head, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 15)))
    response = cv2.blur(cv2.subtract(closed, head), (7, 7))
    left = _peak(response, 13, 45, 22, 62)
    right = _peak(response, 51, 84, 22, 62)
    if left is None or right is None or abs(left[1] - right[1]) > 13 or right[0] - left[0] < 19:
        return {}
    candidates = {"left_eye": left, "right_eye": right}
    middle = (left[0] + right[0]) // 2
    under_eyes = max(left[1], right[1]) + 15
    mouth = _peak(response, max(16, middle - 19), min(80, middle + 19), under_eyes, 86)
    if mouth is not None:
        candidates["mouth"] = mouth
    return candidates


def _candidate_boxes(votes, head_box):
    """Retain only stable proposals in at least three accepted frames."""
    output = {}
    x, y, w, h = head_box
    for name, points in votes.items():
        if len(points) < 3:
            continue
        center = np.median(points, axis=0)
        stable = [point for point in points if np.linalg.norm(point - center) <= 8]
        if len(stable) < 3:
            continue
        a, b = np.median(stable, axis=0) / HEAD_SAMPLE_SIZE
        rw, rh = (.30, .19) if name == "mouth" else (.22, .25)
        left = min(max(0, a - rw / 2), 1 - rw)
        top = min(max(0, b - rh / 2), 1 - rh)
        output[name] = {"box": [round(float(v), 5) for v in (x + w * left, y + h * top, w * rw, h * rh)],
                        "supportFrames": len(stable)}
    return output


class FaceSignals:
    """Accumulate only measured feature masks in frames accepted by the parent track."""

    def __init__(self, anchor_box, regions, speech_intervals, head_box=None):
        """Store feature geometry and optional speech intervals on the source clock."""
        self.anchor = anchor_box
        self.regions = regions
        self.speech_intervals = speech_intervals
        self.references = {}
        self.samples = {name: [] for name in regions}
        self.skipped = {name: [] for name in regions}
        self.head_box = head_box
        self.votes = {name: [] for name in FEATURES}
        self.last_head_stamp = -120
        self.head_frames = 0

    def observe(self, stamp, image, subject):
        """Measure aperture inside each aligned mask and keep its actual frame geometry."""
        sample_head = self.head_box and self.head_frames < HEAD_SAMPLE_COUNT and stamp - self.last_head_stamp >= 120
        if not self.regions and not sample_head:
            return
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if sample_head:
            head = _project(self.head_box, self.anchor, subject)
            for name, point in _head_candidates(gray, head).items():
                self.votes[name].append(point)
            self.last_head_stamp = stamp
            self.head_frames += 1
        for name, region in self.regions.items():
            box = _project(region, self.anchor, subject)
            patch = _patch(gray, box)
            if patch is None:
                self.skipped[name].append(stamp)
                continue
            reference = self.references.get(name)
            aligned, (dx, dy) = _aligned(patch, reference)
            if reference is None:
                self.references[name] = cv2.Laplacian(aligned, cv2.CV_32F)
            value = _aperture(aligned)
            if value is None:
                self.skipped[name].append(stamp)
                continue
            x, y, w, h = box
            self.samples[name].append({"timeMs": stamp,
                                       "box": [round(v, 5) for v in (x + dx * w / PATCH_WIDTH, y + dy * h / PATCH_HEIGHT, w, h)],
                                       "aperture": round(value[0], 3), "darkArea": round(value[1], 3)})

    def result(self, gaps=()):
        """Combine eye and mouth changes into advisory source-clock events."""
        events, closures = [], []
        recovered = [gap["endMs"] for gap in gaps]
        for name, observations in self.samples.items():
            breaks = sorted(recovered + self.skipped[name])
            for samples in contiguous_samples(observations, breaks):
                if name == "mouth":
                    events.extend(mouth_events(samples, self.speech_intervals))
                else:
                    closures.extend(eye_closures(name, samples))
        events.extend(combine_eye_closures(closures))
        events.sort(key=lambda event: event["startMs"])
        output = {"basis": "tracked-aperture-masks", "regions": self.samples, "events": events}
        if self.head_box:
            output["featureCandidates"] = _candidate_boxes(self.votes, self.head_box)
        return output


def contiguous_samples(observations, breaks):
    """Do not infer events across a missing feature observation or a tracking gap."""
    chunk = []
    next_break = iter(breaks)
    boundary = next(next_break, None)
    for row in observations:
        stamp = row["timeMs"]
        split = bool(chunk and stamp - chunk[-1]["timeMs"] > MAX_SAMPLE_GAP_MS)
        while boundary is not None and boundary <= stamp:
            split = True
            boundary = next(next_break, None)
        if split and chunk:
            yield chunk
            chunk = []
        chunk.append(row)
    if chunk:
        yield chunk


def eye_closures(region, samples):
    """Require an observed open → closed → open sequence at the same eye."""
    if len(samples) < 3:
        return []
    normal = float(np.percentile([row["aperture"] for row in samples], 80))
    if normal < .24:
        return []
    low, opened = min(normal * .56, normal - .14), normal * .77
    events = []
    previous = samples[0]
    start = None
    for row in samples[1:]:
        stamp, aperture = row["timeMs"], row["aperture"]
        if start is None and aperture <= low and previous["aperture"] >= opened:
            start = stamp
        elif start is not None and (aperture >= opened or stamp - start > 450):
            if aperture >= opened and 20 <= stamp - start <= 450:
                events.append({"kind": "eye-closure-candidate", "region": region, "startMs": start, "endMs": stamp})
            start = None
        previous = row
    return events


def combine_eye_closures(closures):
    """Merge a strictly overlapping pair into one blink, retaining one-eye evidence separately."""
    left = [event for event in closures if event["region"] == "left_eye"]
    right = [event for event in closures if event["region"] == "right_eye"]
    for event in left:
        other = next((item for item in right
                      if min(item["endMs"], event["endMs"]) > max(item["startMs"], event["startMs"])), None)
        if other is None:
            yield event
            continue
        right.remove(other)
        yield {"kind": "blink-candidate", "region": "both_eyes", "startMs": min(event["startMs"], other["startMs"]),
               "endMs": max(event["endMs"], other["endMs"])}
    yield from right


def mouth_events(samples, speech_intervals):
    """Require repeated aperture changes and distinguish overlap with supplied speech evidence."""
    events = []
    changes = []
    for before, after in zip(samples, samples[1:]):
        stamp = after["timeMs"]
        delta = after["aperture"] - before["aperture"]
        area_delta = after["darkArea"] - before["darkArea"]
        if abs(delta) < .14 or abs(area_delta) < .025 or delta * area_delta <= 0:
            continue
        changes = [item for item in changes if stamp - item[0] <= 460]
        changes.append((stamp, delta))
        if len(changes) < 3 or not (min(value for _, value in changes) < 0 < max(value for _, value in changes)):
            continue
        start = changes[0][0]
        if events and start <= events[-1]["endMs"]:
            events[-1]["endMs"] = stamp
        else:
            events.append({"kind": "mouth-activity", "region": "mouth", "startMs": start, "endMs": stamp})
    corroborated = []
    for event in events:
        for begin, end in speech_intervals:
            start, stop = max(begin, event["startMs"]), min(end, event["endMs"])
            if stop - start >= 80:
                corroborated.append({"kind": "visible-speech-candidate", "region": "mouth",
                                     "startMs": start, "endMs": stop})
    return events + corroborated
