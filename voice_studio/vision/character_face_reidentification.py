"""Verify seeded human face identities with the installed face models."""

import cv2

from voice_paths import model_path
from voice_studio.mod_runtime import model_resource
from voice_studio.vision.face_reid import MIN_MARGIN, MIN_MATCH, Signatures, cosine
from voice_studio.vision.track_clarity_plan import normalized_box, overlap


MAX_FACE_CANDIDATES = 8


class FaceProfileMatcher:
    """Compare qualified face detections to verified, private reference embeddings."""

    def __init__(self, positive_views, negative_views, frame_limit):
        """Open the same YuNet and SFace models used by the existing face analysis."""
        model = model_resource("vision.faces", "builtin.yunet", model_path("vision", "yunet.onnx"))
        self.signatures = Signatures(model_path("vision", "sface-int8.onnx"),
                                     max_samples=frame_limit * MAX_FACE_CANDIDATES + 24)
        if not model or not model.is_file() or self.signatures.status != "ok":
            raise ValueError("The face identity search needs installed YuNet and SFace models.")
        self.detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320), .79, .3, 50)
        self.positive = [(stamp, self.measure_view(image, box)[0]) for stamp, image, box in positive_views]
        self.negative = [self.measure_view(image, box)[0] for _, image, box in negative_views]

    def _detections(self, image):
        """Yield the strongest supported detections with source-relative boxes."""
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, rows = self.detector.detect(image)
        if rows is None:
            return
        for row in sorted(rows, key=lambda item: -item[-1])[:MAX_FACE_CANDIDATES]:
            left, top, w, h = map(float, row[:4])
            if min(w, h) < 30:
                continue
            right, bottom = min(width, left + w), min(height, top + h)
            left, top = max(0, left), max(0, top)
            box = normalized_box([left / width, top / height, (right - left) / width, (bottom - top) / height])
            if box is not None:
                yield box, row

    def measure_view(self, image, anchor):
        """Return a private vector and the uniquely matched detector box for a supplied anchor."""
        options = [(overlap(box, anchor), box, row) for box, row in self._detections(image)]
        options.sort(key=lambda item: -item[0])
        if (options and options[0][0] >= .30
                and (len(options) == 1 or options[0][0] - options[1][0] >= .12)):
            _, box, row = options[0]
            if vector := self.signatures.feature(image, row):
                return vector, box
        raise ValueError("A human-face reference must enclose one clearly visible face.")

    def match(self, image):
        """Reject a candidate face if it matches a lookalike or another location equally well."""
        candidates, vetoed = [], False
        for box, row in self._detections(image):
            vector = self.signatures.feature(image, row)
            if not vector:
                continue
            score, stamp = max((cosine(vector, reference), at) for at, reference in self.positive)
            if score < MIN_MATCH:
                continue
            negative = max((cosine(vector, reference) for reference in self.negative), default=-1.)
            if negative >= MIN_MATCH and score - negative < MIN_MARGIN:
                vetoed = True
                continue
            candidates.append({"box": [round(value, 5) for value in box], "score": round(score, 4),
                               "referenceFrameMs": stamp, "basis": "face-profile-reidentified"})
        candidates.sort(key=lambda item: -item["score"])
        if not candidates:
            return None, "distractor" if vetoed else "unseen"
        if len(candidates) > 1 and candidates[0]["score"] - candidates[1]["score"] < MIN_MARGIN:
            return None, "ambiguous"
        return candidates[0], "candidate"
