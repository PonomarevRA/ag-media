"""Run the NanoDet-Plus and PicoDet-M 416 COCO detectors through OpenCV DNN."""

from voice_studio.mod_runtime import model_resource, is_replacement
from voice_studio.vision.frame_pool import resized_frame, scratch_lease
from voice_studio.vision.portable_nano import HEADS, QualifiedSession
from voice_studio.vision.object_tracking_contract import TRACKING_PROPOSAL_SCORE

from collections import deque
from copy import deepcopy

import cv2
import numpy as np

from voice_studio.vision.recognition_input_policy import (
    MEASUREMENT_LIMITS, RETRY_LIMITS, adaptive_inputs_enabled, current_recognition_inputs,
)

SIDE = 416
PROPOSAL_SCORE = .32
STRONG_SCORE = .5
ADAPTIVE_OBJECT_SCORE = .58
LABELS = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|"
    "stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|"
    "backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|"
    "baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|"
    "banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|"
    "potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|"
    "oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")
MEAN = (103.53, 116.28, 123.675)
STD = (57.375, 57.12, 58.395)
# Keep the original double-precision normalization and float32 rounding for every channel value.
CHANNEL_VALUES = np.arange(256, dtype=np.float32).reshape(1, 256, 1)
PIXEL_LUT = np.asarray((CHANNEL_VALUES - MEAN) / STD, dtype=np.float32)
CHANNEL_LUTS = tuple(np.ascontiguousarray(channel) for channel in PIXEL_LUT[0].T)


class DetectorInputScratch:
    """Share one byte letterbox between batched and scalar calls on a detector lane."""

    def __init__(self):
        """Keep bytes planar so normalization can write directly into the final tensor."""
        self.padded = np.empty((3, SIDE, SIDE), dtype=np.uint8)
        self.channels = tuple(self.padded)
        self.region = None
        self._blob = None

    @property
    def blob(self):
        """Allocate scalar NCHW storage only if a caller needs a standalone result."""
        if self._blob is None:
            self._blob = np.empty((1, 3, SIDE, SIDE), dtype=np.float32)
        return self._blob

    def prepare(self, resized, left, top, *, target=None):
        """Write the exact BGR lookup values, including padding, into the selected slot."""
        height, width, channels = resized.shape
        if channels != 3 or width == 0 or height == 0:
            raise ValueError("Expected a nonempty BGR view")
        if not 0 <= left <= SIDE - width or not 0 <= top <= SIDE - height:
            raise ValueError("Invalid NanoDet view")
        # OpenCV can return a new array silently when dst has an incompatible layout.
        if target is not None and (target.shape != (3, SIDE, SIDE) or target.dtype != np.float32):
            raise ValueError("Expected a float32 CHW slot")
        region = (height, width, left, top)
        if self.region != region:
            self.padded.fill(114)
            self.tiles = tuple(self.padded[:, top:top + height, left:left + width])
            self.region = region
        cv2.split(resized.astype(np.uint8, copy=False), self.tiles)
        planes = self.blob[0] if target is None else target
        for source, table, plane in zip(self.channels, CHANNEL_LUTS, planes):
            cv2.LUT(source, table, dst=plane)
        return self.blob if target is None else target


class DetectorOutputScratch:
    """Reuse array storage while decoding the NanoDet output heads."""

    def __init__(self, dtype=np.float32):
        """Size storage for the finest output stride and use views for smaller grids."""
        count = (SIDE // 8) ** 2
        self.row_offsets = np.arange(count, dtype=np.intp) * len(LABELS)
        self.class_ids = np.empty(count, dtype=np.intp)
        self.gather = np.empty(count, dtype=np.intp)
        self.confidence = np.empty(count, dtype=dtype)
        self.eligible = np.empty(count, dtype=bool)
        self.above_threshold = np.empty(count, dtype=bool)
        self.logits = np.empty((count, 4, 8), dtype=dtype)
        self.normalizer = np.empty((count, 4, 1), dtype=dtype)
        self.offsets = np.empty((count, 4), dtype=np.result_type(dtype, np.int64))
        self.bins = np.arange(8)

    def candidates(self, probabilities, *, people, minimum_score):
        """Select the original winning class per row and keep its exact confidence."""
        count, _ = probabilities.shape
        classes, confidence = self.class_ids[:count], self.confidence[:count]
        gather, mask = self.gather[:count], self.eligible[:count]
        np.argmax(probabilities, axis=1, out=classes)
        np.add(self.row_offsets[:count], classes, out=gather)
        np.take(probabilities.reshape(-1), gather, out=confidence, mode="clip")
        role = np.equal if people else np.not_equal
        role(classes, 0, out=mask)
        np.greater_equal(confidence, minimum_score, out=self.above_threshold[:count])
        np.logical_and(mask, self.above_threshold[:count], out=mask)
        return np.flatnonzero(mask), confidence, classes

    def distances(self, head, anchors, stride):
        """Evaluate softmax and its expectation without intermediate output rasters."""
        count = len(anchors)
        logits = self.logits[:count]
        normalizer, offsets = self.normalizer[:count], self.offsets[:count]
        np.take(head, anchors, axis=0, out=logits.reshape(count, 32), mode="clip")
        np.max(logits, axis=2, keepdims=True, out=normalizer)
        np.subtract(logits, normalizer, out=logits)
        np.exp(logits, out=logits)
        np.sum(logits, axis=2, keepdims=True, out=normalizer)
        np.divide(logits, normalizer, out=logits)
        np.matmul(logits, self.bins, out=offsets)
        np.multiply(offsets, stride, out=offsets)
        return offsets


def unstable_rounding(score, coordinates):
    """Retry values close to a midpoint in the existing three/four-decimal report."""
    # Conservative guard band for FP32 accumulation order, not an output tolerance.
    if abs((float(score) * 1000) % 1 - .5) <= .003:
        return True
    for value in coordinates:
        if abs((float(value) * 10000) % 1 - .5) <= .02:
            return True
    return False


class ObjectDetector:
    """Keep model-specific preprocessing and grids separate from shared COCO filtering."""

    picodet = False

    def __init__(self, weights, *, reuse_views=False):
        """Load fixed weights and optionally retain one exact previous model view."""
        weights = model_resource('vision.objects', 'builtin.nanodet', weights)
        self._initialize(weights, reuse_views)

    def _initialize(self, weights, reuse_views):
        """Bind an already resolved model to private buffers and request state."""
        self.weights = weights
        self.prepared = []
        self.region_proposals = None
        self.reuse_views = reuse_views
        self.previous_view = None
        self.primary_history = None
        self.cache_hits = 0
        self.model_runs = 0
        self.adaptive_runs = 0
        self.adaptive_measured = 0
        self.net = cv2.dnn.readNet(str(weights))
        self.outputs = self.net.getUnconnectedOutLayersNames()
        self.picodet = set(self.outputs) == {f"transpose_{i}.tmp_0" for i in range(8)}
        from voice_studio.graph_runtime import nano_plan
        self.graph = nano_plan.load(weights) if tuple(self.outputs) == HEADS else None
        self.portable = QualifiedSession(weights) if tuple(self.outputs) == HEADS else None
        self.compute = None
        self._input_scratch = None
        self._output_scratch = None

    def input_scratch(self):
        """Keep batch preparation and scalar retries on the same lane-local workspace."""
        if self._input_scratch is None:
            from voice_studio.flow_gpu import optional_scratch
            self._input_scratch = optional_scratch(DetectorInputScratch(), PIXEL_LUT, SIDE)
        return self._input_scratch

    @classmethod
    def from_resolved(cls, weights):
        """Open an already selected local model without resolving the primary provider again."""
        detector = cls.__new__(cls)
        detector._initialize(weights, False)
        return detector

    def fork(self):
        """Reuse only the resolved weight path, without sharing mutable OpenCV state."""
        sibling = ObjectDetector.from_resolved(self.weights)
        sibling.compute = self.compute
        return sibling

    def prepare_views(self, image, sectors, threshold):
        """Compute only the primary forward for each view, without policy decisions."""
        resize = pico_view if self.picodet else resize_view
        return [(view, threshold, self.detect_resized_view(view, False, minimum_score=threshold))
                for view in primary_views(image, sectors, resize=resize)]

    def enable_primary_history(self):
        """Keep at most six resized model inputs (under 3 MiB of pixels) on repetitive videos."""
        self.primary_history = deque(maxlen=6)

    def primary_objects(self, resized, people, options):
        """Reuse raw detections only. Each appearance retains its own retry policy and clock."""
        if people or self.primary_history is None:
            return self._compute_primary(resized, people, options)
        threshold = options.get("minimum_score", PROPOSAL_SCORE)
        if not self.prepared:
            for view, score, objects in reversed(self.primary_history):
                if threshold != score or view.shape != resized.shape or view.dtype != resized.dtype:
                    continue
                if cv2.norm(view, resized, cv2.NORM_INF) == 0:
                    self.cache_hits += 1
                    return deepcopy(objects)
        objects = self._compute_primary(resized, people, options)
        # resize_view owns each raster. Later projection and tracking mutate the proposals.
        self.primary_history.append((resized, threshold, deepcopy(objects)))
        return objects

    def _compute_primary(self, resized, people, options):
        """Use a prepared result only for exactly matching pixels, class and threshold."""
        if not people and self.prepared:
            threshold = options.get("minimum_score", PROPOSAL_SCORE)
            for index, (view, score, objects) in enumerate(self.prepared):
                if score == threshold and view.shape == resized.shape and cv2.norm(view, resized, cv2.NORM_INF) == 0:
                    self.prepared.pop(index)
                    return objects
        if not people and not options and getattr(self, 'region_proposals', None):
            from voice_studio.vision.scene.region_prefetch import crop_key

            objects = self.region_proposals.pop(crop_key(resized), None)
            if objects is not None:
                # Attribute this real forward from the private worker once, to its consumer.
                self.model_runs += 1
                return objects
        return self.detect_resized_view(resized, people, **options)

    def clear_view_cache(self):
        """Drop input pixels and proposals at a shot boundary while keeping run counters."""
        self.previous_view = None
        if self.primary_history is not None:
            self.primary_history.clear()

    def detect(self, image, *, sectors=None, minimum_score=None):
        """Find objects in the full view and optional overlapping sector crops."""
        height, width = image.shape[:2]
        detector_options = {} if minimum_score is None else {"minimum_score": minimum_score}
        candidates = self.detect_view(image, **detector_options)
        if sectors is None:
            sectors = height >= width * 1.25
        if sectors:
            for bounds in object_sectors(width, height):
                candidates.extend(self.detect_region(image, bounds, **detector_options))
        return unique_proposals(candidates)

    def detect_with_tracking(self, image, *, sectors=None):
        """Return unchanged standard proposals and separate low-score tracking candidates."""
        proposals = self.detect(image, sectors=sectors, minimum_score=TRACKING_PROPOSAL_SCORE)
        ordinary = [item for item in proposals if not item.get("trackingProposalOnly")]
        weak = [item for item in proposals if item.get("trackingProposalOnly")]
        return ordinary, weak

    def detect_region(self, image, bounds, *, people=False, minimum_score=None):
        """Project detections from one crop back to source coordinates, excluding clipped edges."""
        height, width = image.shape[:2]
        left, top, right, bottom = bounds
        span_x, span_y = right - left, bottom - top
        candidates = []
        options = {} if minimum_score is None else {"minimum_score": minimum_score}
        if people:
            options["people"] = True
        for item in self.detect_view(image[top:bottom, left:right], **options):
            x, y, w, h = item["box"]
            if ((left and x <= .01) or (right < width and x + w >= .99)
                    or (top and y <= .01) or (bottom < height and y + h >= .99)):
                continue
            box = [(left + x * span_x) / width, (top + y * span_y) / height,
                   w * span_x / width, h * span_y / height]
            candidates.append({**item, "box": box})
        return candidates

    def detect_view(self, image, *, people=False, minimum_score=None):
        """Return person or object proposals in the view's normalized coordinates."""
        resized = pico_view(image) if self.picodet else resize_view(image)
        options = {} if minimum_score is None else {"minimum_score": minimum_score}
        if not self.reuse_views:
            return self.detect_recognition_view(resized, people, options)
        adaptive = adaptive_inputs_enabled()
        previous = self.previous_view
        if previous is not None:
            previous_image, previous_people, previous_options, previous_adaptive, previous_objects = previous
            # A zero maximum difference means every resized byte matches.
            if (people == previous_people and options == previous_options and adaptive == previous_adaptive
                    and resized.shape == previous_image.shape
                    and cv2.norm(resized, previous_image, cv2.NORM_INF) == 0):
                self.cache_hits += 1
                return deepcopy(previous_objects)
        objects = self.detect_recognition_view(resized, people, options)
        # Sector projection mutates returned boxes, so retain independent coordinates.
        self.previous_view = resized, people, options, adaptive, deepcopy(objects)
        return objects

    def detect_recognition_view(self, resized, people, options):
        """Keep primary evidence and admit only strong, compatible fallback proposals."""
        objects = self.primary_objects(resized, people, options)
        if (not adaptive_inputs_enabled() or self.adaptive_runs >= RETRY_LIMITS["detector"]
                or self.adaptive_measured >= MEASUREMENT_LIMITS["detector"]
                or any(item["score"] >= STRONG_SCORE for item in objects)):
            return objects
        diagnostics = current_recognition_inputs()
        if diagnostics is not None and not diagnostics.remaining("detector"):
            return objects
        from voice_studio.vision.recognition_photometry import prepare_recognition_input

        self.adaptive_measured += 1
        try:
            corrected, facts = prepare_recognition_input(resized, purpose="detector")
        except (ValueError, cv2.error):
            return objects
        if diagnostics is not None and not diagnostics.measured("detector", facts, retry=facts["applied"]):
            return objects
        if not facts["applied"]:
            return objects
        self.adaptive_runs += 1
        threshold = max(ADAPTIVE_OBJECT_SCORE, options.get("minimum_score", PROPOSAL_SCORE))
        try:
            recovered = self.detect_resized_view(corrected, people, minimum_score=threshold)
        except cv2.error:
            return objects
        compatible = [item for item in recovered if item["score"] >= threshold and
                      all(iou(prior["box"], item["box"]) < .38 for prior in objects)]
        if diagnostics is not None:
            diagnostics.recovered("detector", len(compatible))
        if not compatible:
            return objects
        return unique_proposals([*objects, *[{**item, "recognitionInput": "adaptive"} for item in compatible]])

    def reference_heads(self, data):
        """Run one unmodified input as an independent graph check."""
        self.net.setInput(data)
        return self.net.forward(self.outputs)

    def detect_resized_view(self, resized, people, *, minimum_score=PROPOSAL_SCORE):
        """Decode one normalized view using square RGB for PicoDet or padded BGR for NanoDet."""
        if self.picodet:
            # Prepared regions may have entered through the shared aspect-preserving queue.
            square = pico_view(resized)
            with scratch_lease((1, 3, SIDE, SIDE), np.float32) as target:
                scratch = self.input_scratch()
                data = scratch.blob if target is None else target
                # The BGR lookup tables have ImageNet's mean and sigma in reverse order.
                scratch.prepare(square, 0, 0, target=data[0, ::-1])
                return self._infer_view(data, square, people, minimum_score)
        scaled_h, scaled_w = resized.shape[:2]
        left, top = (SIDE - scaled_w) // 2, (SIDE - scaled_h) // 2
        scratch = self.input_scratch()
        # A boundary retry still reads the original tensor inside decode_view.
        with scratch_lease((1, 3, SIDE, SIDE), np.float32) as target:
            def prepare(image):
                """Write the active slot directly, retaining lane-local fallback semantics."""
                if target is None:
                    return scratch.prepare(image, left, top)
                scratch.prepare(image, left, top, target=target[0])
                return target

            if self.compute is None:
                data = prepare(resized)
            else:
                data = self.compute.run("letterbox", prepare, resized)
            return self._infer_view(data, resized, people, minimum_score)

    def _infer_view(self, data, resized, people, minimum_score):
        """Consume one normalized tensor synchronously, including any reference retry."""
        self.model_runs += 1

        def reference():
            """Keep the original OpenCV computation available for the same input."""
            return self.reference_heads(data)

        outputs = None
        if self.graph and self.graph.width == 1:
            outputs = self.graph.infer(data, self.reference_heads)
        if outputs is not None:
            return self.decode_view(outputs, resized, people, minimum_score, graph_input=data)
        if self.compute is not None and not self.graph and not getattr(self.portable, "provider", None):
            # A provider can change after a failed audit. Cache only the stable OpenCV mapping.
            outputs = self.compute.run("heads", self.reference_heads, data)
        else:
            outputs = self.portable.infer(data, reference) if self.portable else reference()
        return self.decode_view(outputs, resized, people, minimum_score)

    def decode_view(self, outputs, resized, people, minimum_score, *, graph_input=None, on_retry=None):
        """Decode one image independently; NMS must never suppress another batch member."""
        def retry():
            """Rerun the same pixels through OpenCV once, without re-entering graph inference."""
            from voice_studio.inference_pilot import event
            if on_retry is not None:
                on_retry()
            event("graph_boundary_retry")
            return self.decode_view(self.reference_heads(graph_input), resized, people, minimum_score)

        if graph_input is not None:
            for head in outputs:
                if head.shape[-1] == len(LABELS) and np.any(np.abs(head.max(axis=-1) - minimum_score) <= 3e-6):
                    return retry()
        if self._output_scratch is None or self._output_scratch.logits.dtype != outputs[0].dtype:
            self._output_scratch = DetectorOutputScratch(outputs[0].dtype)
        boxes, scores, classes = decode_boxes(outputs, people=people, minimum_score=minimum_score,
                                              scratch=self._output_scratch, picodet=self.picodet)
        return project_candidates(boxes, scores, classes, resized, minimum_score,
                                  retry if graph_input is not None else None)


def project_candidates(boxes, scores, classes, resized, minimum_score, retry, *, selected=False):
    """Clip and round the first 20 survivors, running CPU NMS only on raw candidates."""
    scaled_h, scaled_w = resized.shape[:2]
    left, top = (SIDE - scaled_w) // 2, (SIDE - scaled_h) // 2
    if selected:
        picked = range(len(boxes))
    else:
        picked = cv2.dnn.NMSBoxesBatched(boxes, scores, classes, minimum_score, 0.45)
    objects = []
    for index in np.asarray(picked).reshape(-1)[:20]:
        x, y, w, h = boxes[index]
        x1, x2 = np.clip([(x - left) / scaled_w, (x + w - left) / scaled_w], 0, 1)
        y1, y2 = np.clip([(y - top) / scaled_h, (y + h - top) / scaled_h], 0, 1)
        coordinates = (x1, y1, x2 - x1, y2 - y1)
        area = coordinates[2] * coordinates[3]
        if retry is not None and (abs(area - .002) <= 2e-6 or
                abs(scores[index] - PROPOSAL_SCORE) <= 3e-6 or unstable_rounding(scores[index], coordinates)):
            return retry()
        if area >= 0.002:
            box = [round(float(value), 4) for value in coordinates]
            item = {"label": LABELS[classes[index]], "box": box, "score": round(scores[index], 3)}
            if scores[index] < PROPOSAL_SCORE:
                item["trackingProposalOnly"] = True
            objects.append(item)
    return objects


def primary_views(image, sectors, *, resize=None):
    """Keep full-frame and optional tiled model inputs in the original order."""
    resize = resize or resize_view
    yield resize(image)
    if sectors:
        height, width = image.shape[:2]
        for left, top, right, bottom in object_sectors(width, height):
            yield resize(image[top:bottom, left:right])


def pico_view(image):
    """Match the PaddleDetection 416 evaluation reader's square bicubic resize."""
    if image.shape[:2] == (SIDE, SIDE):
        return image
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)


def resize_view(image):
    """Produce the same aspect-preserving model view for foreground and queued calls."""
    height, width = image.shape[:2]
    scale = SIDE / max(width, height)
    return resized_frame(image, (round(width * scale), round(height * scale)), cv2)


def object_sectors(width, height):
    """Overlap the long axis or four quadrants to retain detail without cutting objects."""
    span_x, span_y = round(width * .64), round(height * .64)
    if height >= width * 1.25:
        return [(0, 0, width, span_y), (0, height - span_y, width, height)]
    if width >= height * 1.25:
        return [(0, 0, span_x, height), (width - span_x, 0, width, height)]
    return [(left, top, left + span_x, top + span_y)
            for top in (0, height - span_y) for left in (0, width - span_x)]


def iou(left, right):
    """Compare two normalized boxes on the same full-frame coordinate system."""
    x, y, w, h = left
    u, v, p, q = right
    area = max(0, min(x + w, u + p) - max(x, u)) * max(0, min(y + h, v + q) - max(y, v))
    return area / max(1e-9, w * h + p * q - area)


def unique_proposals(candidates):
    """Keep primary proposals ahead of recovered proposals across overlapping views."""
    kept = []
    def priority(hit):
        """Retain the existing strong/weak score order within each input type."""
        return hit.get("recognitionInput") != "adaptive", not hit.get("trackingProposalOnly"), hit["score"]

    for item in sorted(candidates, key=priority, reverse=True):
        adjusted = item.get("recognitionInput") == "adaptive"
        if not any((adjusted or item["label"] == existing["label"]) and
                   iou(item["box"], existing["box"]) >= .4 for existing in kept):
            kept.append(item)
    return kept[:20]


def containing_fraction(outer, inner):
    """Return the share of the smaller measured box covered by the first."""
    overlap = iou(outer, inner)
    inner_area = inner[2] * inner[3]
    return overlap * (outer[2] * outer[3] + inner_area) / ((1 + overlap) * inner_area)


def calibrate_tiles(detector, plan, folder):
    """Enable tiles for shots where one anchor shows a new confident small object."""
    from voice_studio.vision.frame_pool import read_frame

    enabled = set()
    for index, sample in enumerate(plan):
        if not sample["sectors"]:
            continue
        image = read_frame(folder / f"{index:04}.jpg")
        if image is None:
            continue
        full = detector.detect(image, sectors=False)
        combined = detector.detect(image, sectors=True)
        for hit in combined:
            box = hit["box"]
            if hit["score"] < STRONG_SCORE or box[2] * box[3] > .025:
                continue
            if not any(item["label"] == hit["label"] and iou(box, item["box"]) >= .35 for item in full):
                enabled.add(sample["shot"])
                break
    return enabled


def drinkware_crop(image, box, expansion):
    """Build one bounded crop whose edges are stable under small detector jitter."""
    x, y, w, h = box
    height, width = image.shape[:2]
    before_x, before_y, after_x, after_y = expansion
    left = round(round(max(0, x - before_x * w), 2) * width)
    top = round(round(max(0, y - before_y * h), 2) * height)
    right = round(round(min(1, x + after_x * w), 2) * width)
    bottom = round(round(min(1, y + after_y * h), 2) * height)
    return left, top, right, bottom


def scan_drinkware(detector, image, bounds):
    """Return exact source boxes for confident cups, or veto if the laptop is confirmed."""
    left, top, right, bottom = bounds
    span_x, span_y = right - left, bottom - top
    if min(span_x, span_y) < 48:
        return []
    height, width = image.shape[:2]
    proposals = detector.detect_view(image[top:bottom, left:right])
    if any(hit["label"] == "laptop" and hit["score"] >= .45 for hit in proposals):
        return None
    cups = []
    for hit in sorted(proposals, key=lambda row: -row["score"]):
        if hit["label"] not in {"cup", "wine glass"} or hit["score"] < STRONG_SCORE:
            continue
        x, y, w, h = hit["box"]
        if min(x, y, 1 - x - w, 1 - y - h) < .015:
            continue
        box = [(left + x * span_x) / width, (top + y * span_y) / height,
               w * span_x / width, h * span_y / height]
        if not any(iou(box, other["box"]) >= .25 for other in cups):
            cups.append({**hit, "box": box, "detailBasis": "local-drinkware"})
    return cups


def refine_drinkware(detector, image, objects):
    """Retry one weak laptop footprint before replacing it with distinct, evidenced cups."""
    candidates = [obj for obj in objects if obj["label"] == "laptop" and obj["score"] < .45]
    if not candidates:
        return objects, None
    outer = min(candidates, key=lambda obj: obj["box"][2] * obj["box"][3])
    for expansion in ((.74, .52, 2.10, 1.69), (.90, .85, 2.37, 1.95)):
        cups = scan_drinkware(detector, image, drinkware_crop(image, outer["box"], expansion))
        if cups is None:
            return objects, None
        if len(cups) >= 2 and any(containing_fraction(outer["box"], cup["box"]) >= .8 for cup in cups):
            break
    else:
        return objects, None
    kept, removed = [], []
    for obj in objects:
        if obj in candidates and (obj is outer or iou(obj["box"], outer["box"]) >= .35):
            removed.append(obj)
        else:
            kept.append(obj)
    for cup in cups:
        if not any(obj["label"] in {"cup", "wine glass"} and iou(cup["box"], obj["box"]) >= .55 for obj in kept):
            kept.append(cup)
    kept.sort(key=lambda row: -row["score"])
    return kept, {"proposal": outer, "suppressed": removed, "basis": "local-drinkware", "verifiedCups": len(cups)}


def confirm_objects(frames):
    """Keep strong boxes and promote lower scores only with a nearby matching observation."""
    sampled = [frame for frame in frames if frame["objects"]]
    raw = [frame["objects"] for frame in sampled]
    for index, frame in enumerate(sampled):
        nearby = []
        for other in (index - 1, index + 1):
            if not 0 <= other < len(sampled):
                continue
            adjacent = sampled[other]
            if frame.get("shot") == adjacent.get("shot") and abs(frame["timeMs"] - adjacent["timeMs"]) <= 1400:
                nearby.extend(raw[other])
        confirmed = []
        for item in raw[index]:
            strong = item["score"] >= STRONG_SCORE
            repeated = any(item["label"] == other["label"] and iou(item["box"], other["box"]) >= .30
                           for other in nearby)
            if strong or repeated:
                box = [round(value, 4) for value in item["box"]]
                confirmed.append({**item, "box": box, "basis": "score" if strong else "repeated"})
        frame["objects"] = confirmed[:12]


def decode_boxes(outputs, *, people=False, minimum_score=PROPOSAL_SCORE, scratch=None, picodet=False):
    """Pair output heads by grid size so inference works across OpenCV output orderings."""
    heads = {(out.shape[1], out.shape[2]): out[0] for out in outputs}
    if scratch is None:
        scratch = DetectorOutputScratch(outputs[0].dtype)
    boxes, scores, classes = [], [], []
    strides = (8, 16, 32, 64) if picodet else (8, 16, 32)
    for stride in strides:
        side = (SIDE + stride - 1) // stride
        count = side ** 2
        probabilities = heads[count, len(LABELS)]
        anchors, confidence, class_ids = scratch.candidates(probabilities, people=people,
                                                            minimum_score=minimum_score)
        if not len(anchors):
            continue
        offsets = scratch.distances(heads[count, 32], anchors, stride)
        for anchor, (left, top, right, bottom) in zip(anchors, offsets):
            center = stride / 2 if picodet else (stride - 1) / 2
            x = (anchor % side) * stride + center
            y = (anchor // side) * stride + center
            boxes.append([float(x - left), float(y - top), float(left + right), float(top + bottom)])
            scores.append(float(confidence[anchor]))
            classes.append(int(class_ids[anchor]))
    return boxes, scores, classes
