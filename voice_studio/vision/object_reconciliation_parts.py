"""Bounded optional local-part measurements on original video object crops.

ORB describes observed 2D image parts. This does not reconstruct a 3D surface,
train a model, or change detector predictions. A failed read produces no match.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from copy import deepcopy
from math import ceil
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from voice_studio.vision.object_foreground import compare_foregrounds, describe_foreground
from voice_studio.vision.frame_texture_grid import TextureGridScratch
from voice_studio.vision.object_edge_profile import compare_edges, describe_edges
from voice_studio.vision.object_tracking_contract import WEAK_CONTINUATION
from voice_studio.vision.vehicle_body_color import measure_vehicle_bodies
from voice_studio.vision.vehicle_evidence import VEHICLE_LABELS

MAX_FRAMES = 48
MAX_CROPS = 96
MAX_VEHICLE_FRAMES = 96
MAX_VEHICLE_CROPS = 144
MAX_FOREGROUND_CROPS = 32
FOREGROUND_BUDGET_SECONDS = 4
MAX_GALLERY = 64
MAX_CANDIDATES = 16
MAX_FEATURES = 512
MAX_GAP_MS = 30_000


def spread(rows, maximum):
    """Keep deterministic time-spread input rows within a fixed measurement budget."""
    if maximum <= 1:
        return rows[-maximum:] if maximum else []
    if len(rows) <= maximum:
        return rows
    return [rows[round(index * (len(rows) - 1) / (maximum - 1))] for index in range(maximum)]


def crop_features(image, box, detector, *, edge_scratch=None):
    """Measure ORB on a source crop resized to at most 384 pixels on either side."""
    if len(box) != 4 or not all(type(v) in (float, int) and np.isfinite(v) for v in box):
        return None
    height, width = image.shape[:2]
    x, y, w, h = box
    left, top = max(0, int(x * width)), max(0, int(y * height))
    right, bottom = min(width, ceil((x + w) * width)), min(height, ceil((y + h) * height))
    if right - left < 48 or bottom - top < 48:
        return None
    crop = image[top:bottom, left:right]
    scale = min(1, 384 / max(crop.shape[:2]))
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # The central ellipse excludes box corners and margins; this is a crop mask, not segmentation.
    mask = np.zeros_like(gray)
    cv2.ellipse(mask, (gray.shape[1] // 2, gray.shape[0] // 2),
                (int(gray.shape[1] * .45), int(gray.shape[0] * .45)), 0, 0, 360, 255, -1)
    points, descriptors = detector.detectAndCompute(gray, mask)
    if descriptors is None or len(points) < 8:
        return None
    coords = np.float32([point.pt for point in points])
    if edge_scratch is not None:
        edges = describe_edges(gray, mask, edge_scratch)
    else:
        edges = None
    return coords, descriptors, (crop.shape[1], crop.shape[0]), edges


def coverage(points, size):
    """Measure convex-hull extent and occupied 3x3 cells of supported crop parts."""
    width, height = size
    area = cv2.contourArea(cv2.convexHull(points)) / (width * height)
    normalized = points / np.float32([width, height])
    cells = {(min(2, int(x * 3)), min(2, int(y * 3))) for x, y in normalized}
    return round(area, 4), len(cells)


def reciprocal_pairs(first, second):
    """
    Find reciprocal ORB matches in forward query order for two descriptor arrays.

    The pilot narrows reverse queries to surviving destinations. Each destination
    can yield at most one reciprocal pair. Both searches still use their full
    training gallery so the nearest two neighbours and ties stay unchanged.
    """
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(first, second, k=2)
    candidates = [pair[0] for pair in forward
                  if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
    if os.getenv("AG_DAG_REVIEW_FAST") == "1":
        indices = sorted({best.trainIdx for best in candidates})
        if len(indices) < 8:
            return []
        queries = second[indices]
    else:
        indices = range(len(second))
        queries = second
    backward = matcher.knnMatch(queries, first, k=2)
    reverse = {indices[pair[0].queryIdx]: pair[0].trainIdx for pair in backward
               if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance}
    return [best for best in candidates if reverse.get(best.trainIdx) == best.queryIdx]


def compare_parts(first, second):
    """Verify reciprocal distinctive ORB matches with deterministic projective RANSAC.

    At least eight distributed inliers are required on both observed views.
    Central crop interiors are used; no surrounding context score is consulted.
    Bounding boxes are not segmentation: visible background inside a crop remains
    a limitation, so downstream temporal, color and ambiguity vetoes still apply.
    """
    pairs = reciprocal_pairs(first[1], second[1])
    if len(pairs) < 8:
        return None
    a = np.float32([first[0][pair.queryIdx] for pair in pairs])
    b = np.float32([second[0][pair.trainIdx] for pair in pairs])
    # findHomography uses the calling thread's OpenCV RNG; a fixed seed keeps the pilot repeatable.
    cv2.setRNGSeed(0)
    matrix, mask = cv2.findHomography(a, b, cv2.RANSAC, 3, maxIters=500, confidence=.995)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    chosen = mask.ravel().astype(bool)
    count, fraction = int(chosen.sum()), float(chosen.mean())
    if count < 8 or fraction < .55:
        return None
    source_area, source_cells = coverage(a[chosen], first[2])
    target_area, target_cells = coverage(b[chosen], second[2])
    if min(source_area, target_area) < .12 or min(source_cells, target_cells) < 3:
        return None
    result = {'basis': 'orb-local-parts', 'inliers': count, 'inlierFraction': round(fraction, 4),
              'sourceCoverage': source_area, 'targetCoverage': target_area,
              'sourceCells': source_cells, 'targetCells': target_cells}
    if alignment := compare_edges(first[3], second[3], first[2], second[2], matrix):
        result["edgeAlignment"] = alignment
    return result


def candidate_views(previous, item, stamp):
    """Reserve part of the fixed search budget for visually plausible label changes."""
    named, alternatives = [], []
    width, height = item["box"][2:]
    for row in previous:
        previous_time, old, _ = row
        if not 0 < stamp - previous_time <= MAX_GAP_MS:
            continue
        if item["label"].casefold() == old["label"].casefold():
            named.append(row)
            continue
        if {item["label"], old["label"]} & {"mobile-ui", "ui", "person"}:
            continue
        other_width, other_height = old["box"][2:]
        if min(width, height, other_width, other_height) <= 0:
            continue
        aspect_ratio = (width / height) / (other_width / other_height)
        area_ratio = (width * height) / (other_width * other_height)
        if .45 <= aspect_ratio <= 2.2 and .35 <= area_ratio <= 2.85:
            alternatives.append(row)
    alternative_count = min(len(alternatives), MAX_CANDIDATES // 4)
    name_count = min(len(named), MAX_CANDIDATES - alternative_count)
    return spread(named, name_count) + spread(alternatives, min(len(alternatives), MAX_CANDIDATES - name_count))


def measure_foreground_matches(image, item, stamp, previous, stats):
    """Collect comparable masked witnesses independently of the identity inputs."""
    stats['attemptedCrops'] += 1
    try:
        foreground = describe_foreground(image, item.get('box', []))
    except cv2.error:
        # A native diagnostic error must not prevent the existing ORB measurements.
        stats['failedCrops'] += 1
        return None
    if foreground is None:
        return None
    stats['acceptedMasks'] += 1
    matches = []
    for old_stamp, old, descriptor in candidate_views(previous, item, stamp):
        metrics = compare_foregrounds(descriptor, foreground)
        if metrics:
            matches.append({'timeMs': old_stamp, 'label': old['label'], 'box': list(old['box']), **metrics})
    if matches:
        # Prefer nearby source observations so that reporting is independent of OCR and mask scores.
        matches.sort(key=lambda pair: (-pair['timeMs'], pair['label'], pair['box']))
        item['objectForegroundMatches'] = matches[:3]
        stats['storedPairs'] += len(item['objectForegroundMatches'])
    return stamp, item, foreground


class ForegroundPass:
    """Give one ordered lane exclusive ownership of mask history and its time budget."""

    def __init__(self, stats):
        """Keep counters local to this review and exclude queue waits from mask time."""
        self.stats = stats
        self.previous = []
        self.seconds = 0

    def measure(self, image, stamp, objects):
        """Compare against earlier timestamps only, never against a sibling in this frame."""
        current = []
        for item in objects:
            if self.seconds >= FOREGROUND_BUDGET_SECONDS:
                break
            started = perf_counter()
            observation = measure_foreground_matches(image, item, stamp, self.previous, self.stats)
            self.seconds += perf_counter() - started
            if observation is not None:
                current.append(observation)
        self.previous.extend(current)


def part_evidence(previous, item, stamp, features, stats):
    """
    Collect the edge profile and up to three verified witnesses for this crop.

    Compare current features with compatible views in the previous gallery and
    increment stats. Delay writes to item until the mask worker has finished
    so diagnostics keep their original field order at every timestamp in ms.
    """
    fields = {}
    if features[3]:
        fields["objectEdgeProfile"] = features[3]
    matches = []
    for old_stamp, old, descriptor in candidate_views(previous, item, stamp):
        stats['comparisons'] += 1
        metrics = compare_parts(descriptor, features)
        if metrics:
            matches.append({'timeMs': old_stamp, 'label': old['label'],
                            'box': list(old['box']), **metrics})
    matches.sort(key=lambda pair: (-pair['inliers'], -pair['inlierFraction'], pair['timeMs']))
    if matches:
        fields['objectPartMatches'] = matches[:3]
        stats['measuredPairs'] += len(fields['objectPartMatches'])
    return fields


def prepare_object_reconciliation(source: Path, report: dict) -> dict:
    """Return a copied report with bounded measured crop witnesses for optional reconciliation.

    Decode at most 48 existing source timestamps, describe at most 96 crops,
    retain 64 predecessor descriptors, compare at most 16 compatible non-simultaneous
    crops within 30 seconds, and retain at most three source witnesses per crop.
    The vehicle pass samples at most 96 timestamps and 144 vehicle crops and
    shares decoded frames with ORB when possible. Unreadable frames leave no evidence.
    Foreground comparison records diagnostics on at most 32 of the same crops.
    Original scene predictions, boxes, labels and identity inputs are preserved.
    """
    result = deepcopy(report)
    frames = sorted(result.get('sceneEvidence', {}).get('frames', []), key=lambda row: row['timeMs'])
    # Derived pilot pairs must be recomputed; stale copied witnesses cannot survive a failed read.
    for frame in frames:
        for item in frame.get('objects', []):
            item.pop('objectPartMatches', None)
            item.pop('objectForegroundMatches', None)
            item.pop('objectEdgeProfile', None)
            item.pop('vehicleBodyColor', None)
    detected_frames = [(frame, [item for item in frame.get('objects', [])
                                if item.get("detailBasis") != WEAK_CONTINUATION][:12]) for frame in frames]
    selected = spread([(frame, objects) for frame, objects in detected_frames if objects], MAX_FRAMES)
    rows = [(frame, item) for frame, objects in selected for item in objects]
    selected_rows = spread(rows, MAX_CROPS)
    foreground_objects = {id(item) for _, item in spread(
        [(frame, item) for frame, item in selected_rows if item.get('label') not in {'ui', 'mobile-ui', 'person'}],
        MAX_FOREGROUND_CROPS)}
    by_stamp = {}
    for frame, item in selected_rows:
        by_stamp.setdefault(frame['timeMs'], []).append(item)
    vehicle_frames = [(frame, objects, [item for item in objects if item.get('label') in VEHICLE_LABELS])
                      for frame, objects in detected_frames]
    vehicle_rows = [(frame, objects, item) for frame, objects, items in spread(
        [row for row in vehicle_frames if row[2]], MAX_VEHICLE_FRAMES) for item in items]
    vehicle_by_stamp = {}
    for frame, objects, item in spread(vehicle_rows, MAX_VEHICLE_CROPS):
        _, items = vehicle_by_stamp.setdefault(frame["timeMs"], (objects, []))
        items.append(item)
    stats = {'basis': 'bounded-source-crop-orb-pilot', 'decodedFrames': 0, 'describedCrops': 0,
             'comparisons': 0, 'measuredPairs': 0, 'maxFrames': MAX_FRAMES,
             'maxCrops': MAX_CROPS, 'maxGallery': MAX_GALLERY,
             'maxCandidates': MAX_CANDIDATES, 'status': 'no-evidence',
             'vehicleColorFrames': 0, 'vehicleColorCrops': 0,
             'foreground': {'attemptedCrops': 0, 'acceptedMasks': 0, 'storedPairs': 0, 'failedCrops': 0,
                            'maxCrops': MAX_FOREGROUND_CROPS, 'timeBudgetMs': FOREGROUND_BUDGET_SECONDS * 1000,
                            'timeBudgetReached': False}}
    result['objectReconciliationEvidence'] = stats
    capture = cv2.VideoCapture(str(source))
    detector = cv2.ORB_create(nfeatures=MAX_FEATURES, edgeThreshold=12, fastThreshold=12)
    edge_scratch = TextureGridScratch()
    previous = []
    foreground = ForegroundPass(stats['foreground'])
    evidence = []
    from voice_studio.vision.scene.review_decode import decode_crops, width

    stamps = sorted(by_stamp.keys() | vehicle_by_stamp.keys())
    with closing(decode_crops(source, capture, stamps, cv2)) as stream, ExitStack() as stack:
        if not capture.isOpened():
            capture.release()
            stats['status'] = 'source-unavailable'
            return result
        pool = None
        pending = deque()
        if (os.getenv("AG_DAG_REVIEW_FAST") == "1" and foreground_objects
                and len(stamps) >= 8 and width(capture, cv2) > 1):
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        for stamp, image in stream:
            if image is None:
                continue
            if stamp in vehicle_by_stamp:
                siblings, vehicles = vehicle_by_stamp[stamp]
                stats['vehicleColorFrames'] += 1
                measure_vehicle_bodies(image, vehicles, siblings)
                stats['vehicleColorCrops'] += sum("vehicleBodyColor" in item for item in vehicles)
            if stamp not in by_stamp:
                continue
            stats['decodedFrames'] += 1
            current = []
            if pool is not None:
                masks = [item for item in by_stamp[stamp] if id(item) in foreground_objects]
                if masks:
                    # Retain at most two extra source images, including the running one.
                    if len(pending) == 2:
                        pending.popleft().result()
                    pending.append(pool.submit(foreground.measure, image, stamp, masks))
            for item in by_stamp[stamp]:
                if pool is None and id(item) in foreground_objects:
                    foreground.measure(image, stamp, [item])
                features = crop_features(image, item.get('box', []), detector, edge_scratch=edge_scratch)
                stats['describedCrops'] += 1
                if features is None:
                    continue
                evidence.append((item, part_evidence(previous, item, stamp, features, stats)))
                current.append((stamp, item, features))
            previous = (previous + current)[-MAX_GALLERY:]
        for task in pending:
            task.result()
        for item, fields in evidence:
            item.update(fields)
        stats['foreground']['timeBudgetReached'] = foreground.seconds >= FOREGROUND_BUDGET_SECONDS
        if stats['measuredPairs'] or stats['vehicleColorCrops']:
            stats['status'] = 'measured'
    return result
