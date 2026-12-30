"""Own NanoDet, per-shot checks and optional object passes for one scene worker."""

import logging
from time import perf_counter

from voice_studio.vision import container_compute
from voice_studio.vision.scene import adaptive
from voice_studio.vision.screen_perspective import DISPLAY_LABELS


class SceneObjects:
    """Collect object evidence on the original clock until the final continuation pass."""

    def __init__(self, folder, request, cv2, weights, is_replacement):
        """
        Open the detector for request and calibrate any tiled shots from folder.

        A provider selected by is_replacement may run without local weights.
        A cv2 loading error leaves non-object observations available.
        """
        from voice_studio.vision.object_appearance import ObjectAppearance
        from voice_studio.vision.scene_objects import ObjectDetector, calibrate_tiles, refine_drinkware
        from voice_studio.vision.small_object_pass import SmallObjectPass
        from voice_studio.vision.scene.animal_review import AnimalReview
        from voice_studio.vision.traffic_signal_pass import TrafficSignalPass

        self.folder = folder
        self.request = request
        self.cv2 = cv2
        self.refine = refine_drinkware
        try:
            available = weights.is_file() or is_replacement("vision.objects", "builtin.nanodet")
            detector = ObjectDetector(weights, reuse_views=True) if available else None
        except cv2.error:
            detector = None
        if detector is not None and not is_replacement("vision.objects", "builtin.nanodet"):
            container_compute.attach(detector)
        self.detector = detector
        self.status = "ok" if detector else "unavailable"
        features = request.get("pilotFeatures") or {}
        self.display_candidates = []
        self.track = bool(features.get("objectTrackContinuation"))
        self.signals = TrafficSignalPass() if detector and features.get("trafficSignalRecovery") else None
        self.tracking_raw = {}
        self.checks_by_shot = {}
        self.active_shot = None
        self.seconds = self.appearance_seconds = 0
        self.tiled_shots = set()
        if detector is not None and request["objectSampling"] == "shot-tiles":
            started = perf_counter()
            try:
                self.tiled_shots = calibrate_tiles(detector, request["samples"], folder)
            except (cv2.error, KeyError, ValueError):
                self.status = "partial"
            self.seconds += perf_counter() - started
        self.small = SmallObjectPass() if detector and request["objectSampling"] == "small-detail" else None
        self.appearance = ObjectAppearance()
        self.review = AnimalReview(cv2)

    def samples(self):
        """
        Yield readable samples in decoder order, including OCR-only images.

        Charge wait time and planned checks before skipping unreadable frames.
        """
        inputs = adaptive.scene_samples(self.folder, self.request, self.detector, self.tiled_shots, self.track)
        for _, sample, path, image, wait_seconds in inputs:
            self.seconds += wait_seconds
            shot = sample["shot"]
            checks = self.checks_by_shot.setdefault(shot, {"shot": shot, "planned": 0, "checked": 0})
            if sample["objects"]:
                checks["planned"] += 1
                if image is None and self.detector:
                    self.status = "partial"
            if image is not None:
                yield sample, path, image

    def observe(self, sample, path, image, frame):
        """
        Add detections to frame for the decoded image at path.

        Reset cached detector views on shot changes. A partial detection may still
        contribute appearance evidence but only checked frames count toward coverage.
        """
        detector = self.detector
        if not detector or not sample["objects"]:
            return
        shot = sample["shot"]
        if shot != self.active_shot:
            detector.clear_view_cache()
            self.active_shot = shot
        started = perf_counter()
        try:
            extra = []
            if self.small is not None and sample["sectors"]:
                frame["objects"] = self.small.observe_anchor(detector, image, shot, source_path=path)
            else:
                sectors = sample["sectors"] or shot in self.tiled_shots
                if self.track:
                    frame["objects"], extra = detector.detect_with_tracking(image, sectors=sectors)
                else:
                    frame["objects"] = detector.detect(image, sectors=sectors)
            refined, correction = self.refine(detector, image, frame["objects"])
            refined = self.review.check(image, frame, refined)
            frame["objects"] = refined
            if self.track:
                self.tracking_raw[frame["timeMs"]] = (path, [*refined, *extra])
            if correction:
                frame["objectReview"] = correction
            frame["objectChecked"] = True
            self.checks_by_shot[shot]["checked"] += 1
            if self.request.get("screenPerspectiveOcr", True) and not sample.get("changeOnly"):
                for item in refined:
                    if item["label"] in DISPLAY_LABELS and item["score"] >= .50:
                        self.display_candidates.append((frame["timeMs"], shot, path, item))
            if self.small is not None:
                self.small.add_sample(path, frame)
        except (self.cv2.error, KeyError, ValueError):
            self.status = "partial"
        finally:
            self.seconds += perf_counter() - started
        if self.signals is not None and frame["objectChecked"] and not sample.get("changeOnly"):
            self.signals.observe(detector, image, frame)
        started = perf_counter()
        self.appearance.add(image, frame)
        self.appearance_seconds += perf_counter() - started

    def confirm(self, frames):
        """
        Keep confirmed matches in frames and return the optional small-object report.

        Reapply the match filter after refinement because it can replace detections.
        """
        from voice_studio.vision.object_appearance import retain_confirmed_matches
        from voice_studio.vision.scene_objects import confirm_objects

        confirm_objects(frames)
        retain_confirmed_matches(frames)
        if self.small is None:
            return None
        report = self.small.run(self.detector)
        retain_confirmed_matches(frames)
        self.seconds += report["elapsedMs"] / 1000
        if report["status"] == "partial":
            self.status = "partial"
        return report

    def finish(self, frames, pilot_results):
        """
        Continue tracks on the complete frames timeline and append enabled pilot_results.

        The signal pass finishes after tracking, including when tracking fails.
        """
        if self.track:
            from voice_studio.vision.object_track_continuation import continue_object_tracks

            from voice_studio.vision.resident_video import native_scope

            native = self.request.get("nativeCheckSource") or {}
            try:
                with native_scope(native.get("source"), native.get("formats")):
                    pilot_results["objectTracking"] = continue_object_tracks(
                        frames, self.tracking_raw, detector=self.detector, native_source=native or None,
                    )
            except (OSError, ValueError, self.cv2.error):
                logging.getLogger(__name__).exception("Object track continuation failed")
                pilot_results["objectTracking"] = {"status": "failed"}
        if self.signals is not None:
            pilot_results["trafficSignalRecovery"] = self.signals.finish()
            self.seconds += pilot_results["trafficSignalRecovery"]["elapsedMs"] / 1000

    def report(self):
        """
        Report container counters once and return detection totals in shot order.
        """
        container_compute.report(self.detector)
        checks = list(self.checks_by_shot.values())
        return {
            "objectSampling": self.request["objectSampling"], "objectChecksByShot": checks,
            "objectMs": round(self.seconds * 1000), "objectAppearanceMs": round(self.appearance_seconds * 1000),
            "objectFrames": sum(row["checked"] for row in checks),
            "objectModelRuns": self.detector.model_runs if self.detector else 0,
            "objectViewCacheHits": self.detector.cache_hits if self.detector else 0,
            "objectVerification": {"provider": "picodet", "runs": self.review.runs,
                                   "accepted": self.review.accepted},
        }
