"""Admit one synchronous Light-ASD call per adapter across workers sharing a profile."""
import os

from voice_studio import inference_pilot as policy
from voice_studio.core.workspace_lock import workspace_lock
from voice_studio.model_manager import MANAGER


class WindowRoute:
    """Keep the qualified model choice stable for one window, rechecking contention per track."""

    def __init__(self, compute, network, classifier, weights):
        """Resolve a verified profile once. Never automatically promote CPU to an untested GPU."""
        self.compute = compute
        self.modules = network, classifier
        self.weights = weights
        self.scorer = None
        self.device = None
        if not policy.enabled():
            return
        choice = os.getenv("AG_MEDIA_ASD_DEVICE", "auto")
        self.automatic = choice == "auto"
        try:
            if self.automatic:
                choice = compute.calibrated(weights)
            if not isinstance(choice, str) or choice == "cpu":
                self._fallback("profile-cpu" if self.automatic else "override-cpu")
                return
            self.hybrid = choice.endswith("-hybrid")
            if choice == "cpu-shared":
                self.scorer = self._select("cpu")
                if self.scorer is None:
                    self._fallback("cpu-shared-unavailable")
                return
            if os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") != "auto":
                self._fallback("override-cpu")
                return
            # All aliases (including ROCm, Metal and hybrid modes) share the physical route.
            self.device = compute.adapter(choice)
            if self.device is None:
                self._fallback("unavailable")
        except compute.FAILURES as exc:
            self._fallback(type(exc).__name__)

    @staticmethod
    def _fallback(reason):
        """Use the worker's original scoring path for this call."""
        policy.event("asd_route", device="cpu", reason=reason)
        return None

    def _select(self, device):
        """Load GPU weights only after admission and use FP32 for all automatic choices."""
        if self.automatic:
            # The verified choice is pinned. Re-reading a replaced profile here could
            # load a different adapter than the one protected by the active lock.
            scorer = self.compute.resident(*self.modules, device, "fp32", self.hybrid)
            if scorer.failed:
                return None
            name = "cpu-shared" if device == "cpu" else device + ("-hybrid" if self.hybrid else "")
            policy.event("asd_selected", device=name, precision="fp32")
            return scorer
        return self.compute.select(*self.modules, self.weights)

    def attempt(self, video, audio):
        """Yield scores or a CPU retry signal. Busy adapters are eligible again on the next call."""
        if self.device is None:
            if self.scorer is None:
                return None
            result = self.compute.attempt(self.scorer, video, audio)
            if result is None:
                self.scorer = None
                return self._fallback("cpu-shared-failed")
            policy.event("asd_route", device="cpu-shared", reason="profile" if self.automatic else "override")
            return result
        if not MANAGER.plan().gpu:
            return self._fallback("budget")

        # Use only canonical addresses returned by adapter(), never raw profile strings.
        folder = policy.home() / "asd-slots" / self.device.replace(":", "-")
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with workspace_lock(folder):
                if self.scorer is None:
                    with self.compute.torch.inference_mode(False):
                        self.scorer = self._select(self.device)
                result = self.compute.attempt(self.scorer, video, audio)
                if result is None:
                    self.device = self.scorer = None
                    return self._fallback("device-failed")
                policy.event("asd_route", device=self.device, reason="profile" if self.automatic else "override")
                return result
        except BlockingIOError:
            return self._fallback("busy")
        except self.compute.FAILURES as exc:
            return self._fallback(type(exc).__name__)
