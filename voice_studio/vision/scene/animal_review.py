"""Verify ambiguous large animal boxes without changing an explicit detector choice."""

from voice_studio.mods import ModError

# Similar silhouettes in the COCO vocabulary. Never promote an unrelated detection.
HERD = frozenset(("horse", "cow", "sheep", "zebra"))


class AnimalReview:
    """Keep one lazy verifier per scene worker and one measured box per shot."""

    def __init__(self, cv2):
        self.cv2 = cv2
        self.verifier = None
        self.unavailable = False
        self.previous = None
        self.runs = self.accepted = 0

    def _load(self):
        """Load the verified optional asset only for the implicit Studio default."""
        from voice_studio.mod_runtime import animal_review_asset, current_snapshot
        from voice_studio.vision.scene_objects import ObjectDetector

        asset = animal_review_asset(current_snapshot())
        if asset is None:
            return None
        # The normal constructor resolves the primary provider, which must not change.
        from hashlib import file_digest

        with asset.path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != asset.sha:
                return None
        net = ObjectDetector.from_resolved(asset.path)
        return net if net.picodet else None

    def check(self, image, frame, items):
        """Require spatial agreement on a fresh inference, even when continuing a track."""
        from voice_studio.vision.scene_objects import iou

        if self.unavailable:
            return items
        shot, stamp = frame["shot"], frame["timeMs"]
        previous = self.previous
        self.previous = None
        if previous and (previous[0] != shot or not 0 < stamp - previous[1] <= 750):
            previous = None
        animals = [item for item in items if item["label"] in HERD]
        candidates = [item for item in animals if item["score"] < .70
                      and item["box"][2] * item["box"][3] >= .08]
        if not candidates and not previous:
            return items
        try:
            if self.verifier is None:
                self.verifier = self._load()
            if self.verifier is None:
                self.unavailable = True
                return items
            proposals = self.verifier.detect(image, sectors=False)
            self.runs += 1
        except (self.cv2.error, ModError, OSError, ValueError):
            self.unavailable = True
            return items
        for item in proposals:
            if item["label"] not in HERD:
                continue
            box = item["box"]
            matches = [a for a in animals if iou(box, a["box"]) >= .55]
            if len(matches) > 1:
                continue
            prior = matches[0] if matches else None
            if prior is not None:
                if (prior not in candidates or prior["label"] == item["label"]
                        or item["score"] < max(.75, prior["score"] + .15)):
                    continue
            elif not (not animals and previous and previous[2] == item["label"] and item["score"] >= .60
                      and iou(previous[3], box) >= .50):
                continue
            self.previous = (shot, stamp, item["label"], box)
            self.accepted += 1
            verified = dict(item, verifiedBy="picodet")
            if prior:
                verified.update(primaryLabel=prior["label"], primaryScore=prior["score"])
                return [verified if hit is prior else hit for hit in items]
            return [*items, verified]
        return items
