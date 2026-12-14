"""Local AG Media input adapters, kept outside the generic ONNX optimizer."""
import cv2
import numpy as np
from voice_studio.vision import scene_objects as so
from voice_studio.vision.portable_nano import HEADS
from .tune import timing


def pixels(paths, per_file=8):
    """Decode evenly spaced frames without retaining source paths in the report."""
    for path in paths:
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Unreadable image")
            yield image
            continue
        stream = cv2.VideoCapture(str(path))
        try:
            count = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
            if count < per_file:
                raise ValueError("Need at least eight frames per clip")
            for n in range(per_file):
                stream.set(cv2.CAP_PROP_POS_FRAMES, (2*n+1)*count//(2*per_file))
                ok, image = stream.read()
                if not ok:
                    raise ValueError("Unreadable video frame")
                yield image
        finally:
            stream.release()


class NanoTask:
    """Compare NanoDet classifications, scores and boxes at the actual Studio thresholds."""

    name = "nanodet-opencv"

    def __init__(self, path):
        """Keep an independent original detector as the application reference."""
        cv2.setNumThreads(1)
        self.detector = so.ObjectDetector(path)
        self.views = []
        self.scratch = so.DetectorInputScratch()

    def feeds(self, sources):
        """Keep only resized views and their normalized inputs for this dataset."""
        self.views = []
        rows = []
        for image in pixels(sources):
            view = so.resize_view(image)
            self.views.append(view)
            h, w = view.shape[:2]
            blob = self.scratch.prepare(view, (416-w)//2, (416-h)//2)
            rows.append({"input.1": blob.copy()})
        return rows

    def raw(self, row):
        """Run stock OpenCV without triggering other experimental inference paths."""
        self.detector.net.setInput(row["input.1"])
        return self.detector.net.forward(HEADS)

    def decode(self, index, heads):
        """Check all objects, low-confidence tracking proposals and people separately."""
        view = self.views[index]
        return [self.detector.decode_view(heads, view, people, threshold)
                for people, threshold in ((False, so.PROPOSAL_SCORE), (False, so.TRACKING_PROPOSAL_SCORE),
                                          (True, so.PROPOSAL_SCORE))]

    def checker(self, names, held):
        """Reject empty evaluation sets and evaluate each candidate on the same regions."""
        order = [names.index(name) for name in HEADS]
        targets = [self.decode(i, self.raw(row)) for i, row in enumerate(held)]
        if not any(result[1] for result in targets):
            raise ValueError("NanoDet validation must include at least one detection")

        def equal(index, outputs):
            """Compare original Studio postprocessing exactly, including order and rounding."""
            return self.decode(index, [outputs[i] for i in order]) == targets[index]

        return equal

    def measure(self, held, repeats):
        """Exclude shared decoding and scoring costs from both sides of the comparison."""
        def run():
            """Run all reference forwards in order."""
            for row in held:
                self.raw(row)
        return timing(run, len(held), repeats)
