"""Recover small traffic-light boxes from colored regions in sampled video frames."""

from time import perf_counter

import cv2
import numpy as np

from voice_studio.vision.frame_change_objects import crop_bounds
from voice_studio.vision.recognition_input_policy import suspend_adaptive_inputs
from voice_studio.vision.scene_objects import iou, unique_proposals
from voice_studio.vision.small_object_pass import already_detected

DETAIL_BASIS = "traffic-signal-local"
VEHICLES = {"car", "truck", "bus", "motorcycle"}
SCREENS = {"cell phone", "laptop", "tv"}
MIN_AMBER_SCORE = .45
MAX_CROPS = 3
SAMPLE_GAP_MS = 700
CONFIRM_GAP_MS = 1_600
STRONG_LOCAL_SCORE = .65
# The original coarse color unions, independent of saturation and value.
_HUE_MASK = np.zeros(256, np.uint8)
_HUE_MASK[:34] = 1
_HUE_MASK[43:96] = 1
_HUE_MASK[170:] = 1


def contains(box, x, y):
    """Check a normalized location against a full-frame detection box."""
    left, top, width, height = box
    return left <= x <= left + width and top <= y <= top + height


def on_vehicle(objects, x, y):
    """Exclude seeds on the body of a measured vehicle, where tail lamps appear."""
    for item in objects:
        if item["label"] not in VEHICLES or item["score"] < .5:
            continue
        left, top, width, height = item["box"]
        if contains((left, top + .23 * height, width, .77 * height), x, y):
            return True
    return False


def on_screen(objects, x, y):
    """Exclude colored spots on registered device screens, including map markers."""
    return any(item["label"] in SCREENS and item["score"] >= .50 and contains(item["box"], x, y)
               for item in objects)


def amber_seed(hue, mask, px, py):
    """Require a warm hue majority in the lit core, ignoring adjacent neutral pixels."""
    left, right = max(0, px - 2), min(hue.shape[1], px + 3)
    top, bottom = max(0, py - 2), min(hue.shape[0], py + 3)
    colors = hue[top:bottom, left:right][mask[top:bottom, left:right] != 0]
    return bool(colors.size and np.count_nonzero((colors >= 11) & (colors <= 33)) > colors.size / 2)


class SignalSeedScratch:
    """Own reusable image-sized buffers for one scene's signal pass."""

    def __init__(self):
        """Delay pixel allocations until the first sampled frame."""
        self.shape = None

    def components(self, image):
        """Label the same bright-color band in full preview coordinates."""
        source_height, source_width = image.shape[:2]
        scale = min(1., 960 / max(source_width, source_height))
        width, height = max(1, round(source_width * scale)), max(1, round(source_height * scale))
        if self.shape != (height, width):
            self.shape = (height, width)
            self.top, self.bottom = round(.07 * height), round(.64 * height)
            self.preview = self.preview_band = None
            band_height = self.bottom - self.top
            self.hsv = np.empty((band_height, width, 3), np.uint8)
            self.channels = tuple(np.empty((band_height, width), np.uint8) for _ in range(3))
            self.hue, self.saturation, self.value = self.channels
            self.mask = np.zeros(self.shape, np.uint8)
            self.active = self.mask[self.top:self.bottom]
            self.other = np.empty_like(self.active)
            self.labels = np.empty(self.shape, np.int32)

        if scale == 1.:
            pixels = image[self.top:self.bottom]
        else:
            if self.preview is None:
                self.preview = np.empty((height, width, 3), np.uint8)
                self.preview_band = self.preview[self.top:self.bottom]
            cv2.resize(image, (width, height), dst=self.preview, interpolation=cv2.INTER_AREA)
            pixels = self.preview_band
        cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV, dst=self.hsv)
        cv2.split(self.hsv, self.channels)
        cv2.LUT(self.hue, _HUE_MASK, dst=self.active)
        cv2.threshold(self.saturation, 134, 1, cv2.THRESH_BINARY, dst=self.other)
        cv2.bitwise_and(self.active, self.other, dst=self.active)
        cv2.threshold(self.value, 154, 1, cv2.THRESH_BINARY, dst=self.other)
        cv2.bitwise_and(self.active, self.other, dst=self.active)
        # Label the full mask so centroid rounding and traversal order match the original path.
        _, _, stats, centroids = cv2.connectedComponentsWithStats(self.mask, labels=self.labels)
        return stats, centroids


def signal_seeds(image, objects, *, scratch=None):
    """Rank compact lamp-colored components in a bounded preview."""
    scratch = SignalSeedScratch() if scratch is None else scratch
    stats, centroids = scratch.components(image)
    height, width = scratch.shape
    seeds = []
    for (_, _, span_x, span_y, area), (px, py) in zip(stats[1:], centroids[1:]):
        if not (4 <= area <= 240 and max(span_x, span_y) <= 32 and .35 <= span_x / span_y <= 2.8):
            continue
        x, y = float(px / width), float(py / height)
        if on_vehicle(objects, x, y) or on_screen(objects, x, y):
            continue
        if any(item["label"] == "traffic light" and item["score"] >= .5 and contains(item["box"], x, y)
               for item in objects):
            continue
        amber = amber_seed(scratch.hue, scratch.active, round(px), round(py) - scratch.top)
        seeds.append((float(np.log1p(area)) * (1 - y / .73), x, y, amber))
    return sorted(seeds, reverse=True)


@suspend_adaptive_inputs()
def local_proposals(detector, image, objects, *, scratch=None):
    """Verify at most three separate regions and map the lamp housing to source coordinates."""
    height, width = image.shape[:2]
    used = []
    recovered = []
    for _, x, y, amber in signal_seeds(image, objects, scratch=scratch):
        if any(abs(x - px) < .018 and abs(y - py) < .025 for px, py in used):
            continue
        used.append((x, y))
        seed = (x - .008, y - .017, .016, .034)
        bounds = crop_bounds(seed, width, height)
        for item in detector.detect_region(image, bounds):
            box = item["box"]
            # Weak amber detections also occur on lit street lamps. A second view alone repeats that error.
            if (item["label"] == "traffic light" and box[2] * box[3] <= .024 and contains(box, x, y)
                    and (not amber or item["score"] >= MIN_AMBER_SCORE)):
                recovered.append(item)
        if len(used) == MAX_CROPS:
            break
    return unique_proposals(recovered), len(used)


class TrafficSignalPass:
    """Keep sparse observations with same-shot confirmation for lower scores."""

    def __init__(self):
        """Initialize a pass for one scene analysis window."""
        self.samples = []
        self.scratch = SignalSeedScratch()
        self.next_ms = 0
        self.shot = None
        self.seconds = 0.
        self.crops = 0
        self.model_runs = 0
        self.failed = 0

    def observe(self, detector, image, frame):
        """Use one already decoded object frame after the per-shot cooldown."""
        time_ms, shot = frame["timeMs"], frame["shot"]
        if shot == self.shot and time_ms < self.next_ms:
            return
        self.shot, self.next_ms = shot, time_ms + SAMPLE_GAP_MS
        started = perf_counter()
        runs_before = detector.model_runs
        try:
            observations, crops = local_proposals(detector, image, frame["objects"], scratch=self.scratch)
        except cv2.error:
            self.failed += 1
        else:
            self.crops += crops
            self.samples.append((frame, observations))
        finally:
            self.model_runs += detector.model_runs - runs_before
            self.seconds += perf_counter() - started

    def finish(self):
        """Append confirmed local boxes while preserving ordinary detector annotations."""
        started = perf_counter()
        added = 0
        for index, (frame, observations) in enumerate(self.samples):
            nearby = []
            for other_frame, candidates in self.samples[max(0, index - 1):index] + self.samples[index + 1:index + 2]:
                if frame["shot"] == other_frame["shot"] and abs(frame["timeMs"] - other_frame["timeMs"]) <= CONFIRM_GAP_MS:
                    nearby.extend(candidates)
                    nearby.extend(item for item in other_frame["objects"] if item["label"] == "traffic light")
            for item in observations:
                repeated = any(iou(item["box"], candidate["box"]) >= .24 for candidate in nearby)
                if (item["score"] >= STRONG_LOCAL_SCORE or repeated) and not already_detected(item, frame["objects"]):
                    frame["objects"].append({**item, "box": [round(value, 4) for value in item["box"]],
                                             "basis": "repeated" if repeated else "score", "detailBasis": DETAIL_BASIS})
                    added += 1
        self.seconds += perf_counter() - started
        return {"status": "partial" if self.failed else "ok", "sampledFrames": len(self.samples),
                "failedFrames": self.failed, "cropChecks": self.crops, "modelRuns": self.model_runs, "added": added,
                "elapsedMs": round(1000 * self.seconds)}
