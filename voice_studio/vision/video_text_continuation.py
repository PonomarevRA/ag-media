"""Trace measured video text locally without turning visual matches into OCR reads."""

from dataclasses import dataclass
from itertools import islice

from voice_studio.vision.track_clarity_plan import normalized_box, overlap

MAX_ACTIVE = 24
MAX_TRACKS = 512
MAX_OBSERVATIONS = 40
MAX_LINES = 64
STILL_SIMILARITY = .965
LOSS_SIMILARITY = .60
REANCHOR_OVERLAP = .36


@dataclass
class TextTrack:
    """One shot-local lifetime with independent visual and OCR clocks."""

    text: str
    key: str
    shot: int
    reading_ms: int
    last_reading_ms: int
    last_visible_ms: int
    box: list
    reference: object
    observations: list
    reading_count: int = 1
    missing_ms: int | None = None

    def observe(self, stamp, box, basis, similarity=None):
        """Retain the original and newest box when the public sample budget is full."""
        self.last_visible_ms = stamp
        self.box = box
        item = {"timeMs": stamp, "box": [round(value, 5) for value in box], "basis": basis}
        if similarity is not None:
            item["appearance"] = round(similarity, 3)
        if len(self.observations) == MAX_OBSERVATIONS:
            self.observations[-1] = item
        else:
            self.observations.append(item)

    def read(self, stamp, box, reference):
        """Refresh the appearance anchor using measured text only."""
        self.last_reading_ms = stamp
        self.reading_count += 1
        self.missing_ms = None
        self.reference = reference
        self.observe(stamp, box, "ocr")

    def close(self, reason, *, bound=None, evidence=None, verification=None, candidate=None):
        """Serialize the lifetime separately from its OCR and visual observations."""
        verified_bound = bound if bound is not None and bound > self.last_visible_ms else None
        result = {
            "kind": "text", "text": self.text, "shot": self.shot, "readingMs": self.reading_ms,
            "lastReadingMs": self.last_reading_ms, "lastVisibleMs": self.last_visible_ms,
            "readingCount": self.reading_count, "endMs": verified_bound,
            "endReason": reason, "endEvidence": evidence if verified_bound is not None else None,
            "observations": self.observations,
        }
        if evidence == "two-local-mismatches" and verified_bound is not None:
            result["firstMissingMs"] = verified_bound
        if verification is not None:
            result["verificationDueMs"] = verification
            if candidate is not None:
                result["verificationBox"] = [round(value, 5) for value in candidate]
        return result


def measured_lines(readings):
    """Accept only actual OCR lines with valid source-normalized rectangles."""
    for row in islice(readings, MAX_LINES):
        if not isinstance(row, dict):
            continue
        text = row.get("text")
        box = normalized_box(row.get("box"))
        if isinstance(text, str) and box is not None and sum(char.isalnum() for char in text) >= 3:
            label = text.strip()[:160]
            yield label, " ".join(label.casefold().split()), box


def unique_match(track, box, candidates, used):
    """Avoid crossing two nearby copies of the same text."""
    ranked = sorted((overlap(box, reading[2]), index) for index, reading in enumerate(candidates)
                    if reading[1] == track.key)
    if not ranked or ranked[-1][0] < REANCHOR_OVERLAP or ranked[-1][1] in used:
        return None
    if len(ranked) > 1 and ranked[-1][0] - ranked[-2][0] < .12:
        return None
    return ranked[-1][1]


def local_similarity(track, current, worker):
    """Compare the current crop at the most recently supported text position."""
    if track.reference is None:
        return None
    pixel = worker.pixel_box(track.box, current.shape)
    patch = worker.patch_signature(current, pixel)
    return float((patch * track.reference).sum()) if patch is not None else -1.0


def estimate_presence(track, previous, current, worker, *, adjacent):
    """Check stationary appearance before running the existing reciprocal optical flow."""
    similarity = local_similarity(track, current, worker)
    if similarity is None:
        return None, None, False
    if adjacent:
        if similarity >= STILL_SIMILARITY:
            return track.box, similarity, False
        if fitted := worker.refine_box(previous, current, track.box, track.reference, "text"):
            return fitted[0], fitted[2], False
    return None, None, similarity < LOSS_SIMILARITY


def continue_text_tracks(samples, readings, load_gray, *, shot_bounds=None, max_step_ms=180, max_visual_ms=900):
    """Carry shot-local OCR observations through ordered grayscale images.

    Each sample has a nonnegative timeMs and an integer shot. The callback
    returns a 2-D uint8 raster or None. Readings contain real OCR results on
    those exact timestamps. Optional shot bounds are exclusive authored ends.
    After two consecutive local mismatches, lastVisibleMs and firstMissingMs
    bracket the end of supported visibility. An unmeasured gap, recording
    edge or expired OCR anchor never establishes disappearance.
    """
    from voice_studio.vision import track_clarity_worker as worker

    active, closed = [], []
    previous = None
    previous_stamp = -1
    previous_shot = None
    shot_bounds = shot_bounds or {}
    for sample in samples:
        stamp, shot = sample["timeMs"], sample["shot"]
        if stamp <= previous_stamp:
            continue
        lines = list(measured_lines(readings.get(stamp) or ()))
        if not (active or lines):
            continue
        current = load_gray(sample)
        active = close_boundary(closed, active, previous, current, previous_stamp, stamp,
                                previous_shot, shot, shot_bounds, max_step_ms, worker)
        used = set()
        active = advance_tracks(closed, active, lines, used, previous, current, previous_stamp, stamp,
                                max_visual_ms, worker)
        admit_readings(closed, active, lines, used, current, shot, stamp, worker)
        previous, previous_stamp, previous_shot = current, stamp, shot
    for track in active:
        closed.append(track.close("sample-range-ended"))
    return sorted(closed, key=lambda row: (row["readingMs"], row["shot"], row["text"]))


def close_boundary(closed, active, previous, current, previous_stamp, stamp, previous_shot, shot,
                   shot_bounds, max_step_ms, worker):
    """Enforce shot and decoded-frame continuity before using visual support."""
    if not active:
        return active
    reason, end, evidence = None, None, None
    if shot != previous_shot:
        reason = "shot-boundary"
        end = shot_bounds.get(previous_shot)
        if type(end) is not int or not previous_stamp < end <= stamp:
            end = None
        evidence = "measured-shot-end"
    elif previous is None or current is None:
        reason = "frame-unavailable"
    elif previous.shape != current.shape or stamp - previous_stamp > max_step_ms:
        reason = "sample-gap"
    elif not worker.same_scene(previous, current):
        reason = "scene-change"
    if reason is None:
        return active
    closed.extend(track.close(reason, bound=end, evidence=evidence) for track in active)
    return []


def advance_tracks(closed, active, lines, used, previous, current, previous_stamp, stamp, max_visual_ms, worker):
    """Refresh OCR support or advance one frame without assigning new text."""
    survivors = []
    for track in active:
        adjacent = track.last_visible_ms == previous_stamp
        fitted, similarity, strong_loss = estimate_presence(track, previous, current, worker, adjacent=adjacent)
        at = unique_match(track, fitted or track.box, lines, used)
        if at is not None:
            used.add(at)
            box = lines[at][2]
            track.read(stamp, box, worker.patch_signature(current, worker.pixel_box(box, current.shape)))
        elif fitted is not None and stamp - track.last_reading_ms <= max_visual_ms:
            track.missing_ms = None
            track.observe(stamp, fitted, "appearance", similarity)
        elif strong_loss and track.missing_ms is not None:
            closed.append(track.close("appearance-lost", bound=track.missing_ms, evidence="two-local-mismatches",
                                      verification=track.missing_ms))
            continue
        elif strong_loss and adjacent:
            track.missing_ms = stamp
        else:
            reason = "ocr-recheck-due" if fitted is not None else "tracking-uncertain"
            closed.append(track.close(reason, verification=stamp, candidate=fitted))
            continue
        survivors.append(track)
    return survivors


def admit_readings(closed, active, lines, used, current, shot, stamp, worker):
    """Keep initial measured boxes without extrapolating unsupported raster patches."""
    for index, (text, key, box) in enumerate(lines):
        if len(active) >= MAX_ACTIVE or len(closed) + len(active) >= MAX_TRACKS:
            break
        if index in used:
            continue
        reference = worker.patch_signature(current, worker.pixel_box(box, current.shape)) if current is not None else None
        track = TextTrack(text, key, shot, stamp, stamp, stamp, box, reference, [])
        track.observe(stamp, box, "ocr")
        active.append(track)
