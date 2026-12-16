"""Optional, scene-local NanoDet prefix and one-hop proposal audit."""
from collections import Counter
from copy import deepcopy
import os

import cv2
import numpy as np

from voice_studio import inference_pilot
from voice_studio.vision.scene_objects import (
    PROPOSAL_SCORE, SIDE, TRACKING_PROPOSAL_SCORE, DetectorInputScratch, resize_view,
)


def open_route(detector, tracking):
    """Keep v7 batching when a required model, weight digest or provider is unavailable."""
    mode = os.getenv("AG_MEDIA_TEMPORAL")
    if mode not in ("shadow", "features", "windows", "metal") or not inference_pilot.enabled():
        return None
    try:
        if mode == "metal":
            from voice_studio.model_manager import MANAGER
            if os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto" or not MANAGER.plan().gpu:
                return None
            from voice_studio.vision.nano_metal import MetalFeatures
            return TemporalRoute(mode, MetalFeatures(detector.weights), None, tracking)
        from voice_studio.vision.feature_change import ChangeHead
        from voice_studio.vision.nano_features import NanoFeatures, WindowFeatures
        encoder = WindowFeatures if mode == "windows" else NanoFeatures
        return TemporalRoute(mode, encoder(detector.weights), ChangeHead() if mode == "shadow" else None, tracking)
    except Exception as exc:
        # ORT reports provider failures through native, version-dependent exception types.
        inference_pilot.event("temporal_unavailable", reason=type(exc).__name__)
        return None


def eligible(sample, tiled_shots):
    """Only replace single, full-frame NanoDet inputs; leave targeted and tiled checks alone."""
    if not sample.get("objects") or sample.get("shot") in tiled_shots:
        return False
    if any(sample.get(key) for key in ("sectors", "anchor", "peak", "phase", "supplementalOnly")):
        return False
    return not any(value and key.startswith(("change", "transient")) for key, value in sample.items())


class TemporalRoute:
    """Run two heads on one frozen encoder, keeping estimates separate from published evidence."""

    def __init__(self, mode, encoder, change_head, tracking):
        """The route belongs to a single ordered scene consumer, never to a batch lane."""
        self.mode = mode
        self.encoder = encoder
        self.change_head = change_head
        self.threshold = TRACKING_PROPOSAL_SCORE if tracking else PROPOSAL_SCORE
        self.scratch = DetectorInputScratch()
        self.counts = Counter()
        self.anchor = self.last_heads = None
        self.disabled = False
        self.qualified = set()

    def boundary(self):
        """Drop both feature and detection history at a cut, gap or protected observation."""
        self.anchor = self.last_heads = None
        self.encoder.reset()

    def _candidate(self, detector, view, data, features, stamp, shot, mode, tail):
        """Allow exact exits, but never send flow or a predicted empty frame to the report."""
        # Different inputs can yield identical features. Always collect a submitted
        # tail before taking that shortcut, including any provider exception.
        queued = tail.result() if tail is not None else None
        if self.anchor is not None:
            prior, prior_map, objects, _, _ = self.anchor
            if np.array_equal(features, prior_map):
                self.counts["exact_exit"] += 1
                # Re-run NMS and any rounding-sensitive OpenCV retry on today's
                # pixels, even if the neural tail can reuse every prior logit.
                current = detector.decode_view(self.last_heads, view, False, self.threshold, graph_input=data)
                return deepcopy(current), "exact_exit"
            if self.mode == "shadow":
                prediction = self._estimate(prior, prior_map, objects, view, features)
                if prediction is not None:
                    # Force a fresh real anchor. Never estimate an estimate.
                    self.anchor = self.last_heads = None
                    return prediction, "estimated"
        heads = self.encoder.heads(features) if tail is None else queued
        self.counts["tails"] += 1
        objects = detector.decode_view(heads, view, False, self.threshold, graph_input=data)
        self.last_heads = heads
        self.anchor = view, features, deepcopy(objects), stamp, shot
        return objects, mode

    def _estimate(self, prior, prior_map, objects, view, features):
        """The trained edit detector may veto an exit, never authorize one on its own."""
        self.counts["change_checks"] += 1
        if self.change_head.changed(prior_map, features):
            self.counts["change_veto"] += 1
            return None
        if not objects:
            if cv2.norm(prior, view, cv2.NORM_INF) <= 2:
                self.counts["empty_estimate"] += 1
                return []
            return None
        from voice_studio.vision.flow_transfer import transfer
        self.counts["flow_checks"] += 1
        result = transfer(prior, view, objects)
        if result is not None:
            self.counts["flow_estimate"] += 1
        return result

    def _reference(self, detector, view, data):
        """Consult a matching prefetch or perform one ordinary forward for the control."""
        for raster, score, objects in detector.prepared:
            if score == self.threshold and np.array_equal(view, raster):
                return objects
        if self.mode == "shadow":
            self.counts["shadow_opencv"] += 1
            return detector.decode_view(detector.reference_heads(data), view, False, self.threshold)
        return detector.detect_resized_view(view, False, minimum_score=self.threshold)

    def prepare(self, detector, image, sample):
        """Verify each path on first use and periodically, disabling it on any disagreement."""
        if self.disabled:
            return
        try:
            stamp, shot = sample["timeMs"], sample["shot"]
            view = resize_view(image)
            if self.anchor is not None:
                old, _, _, last, previous_shot = self.anchor
                if previous_shot != shot or not 0 < stamp - last <= 500 or old.shape != view.shape:
                    self.boundary()
            height, width = view.shape[:2]
            data = self.scratch.prepare(view, (SIDE-width)//2, (SIDE-height)//2)
            features = self.encoder.encode(data)
            self.publish(detector, sample, view, data, features, self.encoder.last_mode)
        except Exception as exc:
            self.reject(detector, exc)

    def publish(self, detector, sample, view, data, features, mode, tail=None):
        """Decode on the consumer using the mode and retry pixels of this exact input."""
        stamp, shot = sample["timeMs"], sample["shot"]
        if self.anchor is not None:
            # Exact exits keep the original logits. Expire them even when every
            # pair of neighbouring observations is closer than the gap limit.
            _, _, _, last, prior_shot = self.anchor
            if shot != prior_shot or not 0 < stamp - last <= 500:
                self.anchor = self.last_heads = None
        self.counts["inputs"] += 1
        self.counts[mode] += 1
        objects, route = self._candidate(detector, view, data, features, stamp, shot, mode, tail)
        if self.mode == "shadow" or route not in self.qualified or self.counts["inputs"] % 16 == 0:
            reference = self._reference(detector, view, data)
            self.counts["compared"] += 1
            if objects != reference:
                self.counts[route + "_diverged"] += 1
                if self.mode == "shadow":
                    self.boundary()
                else:
                    # A queued prefix may already be running. Only the producer may reset it.
                    self.disabled = True
                    detector.clear_view_cache()
                    self.anchor = self.last_heads = None
            else:
                self.qualified.add(route)
            if self.mode == "shadow":
                # Keep the original lane's prepared list and retry policy intact.
                return
            objects = reference
        elif route != "exact_exit":
            detector.model_runs += 1
        detector.prepared = [(view, self.threshold, objects)]

    def reject(self, detector, exc):
        """Fall back to the ordinary detector for this and all subsequent observations."""
        self.disabled = True
        if self.mode != "shadow":
            detector.clear_view_cache()
        self.counts["errors"] += 1
        inference_pilot.event("temporal_fallback", reason=type(exc).__name__)

    def report(self):
        """Publish only aggregate counters, never images, feature maps or detections."""
        stats = self.encoder.stats() if self.mode == "metal" else {}
        inference_pilot.event("temporal_nano", mode=self.mode, disabled=self.disabled, **self.counts, **stats)
