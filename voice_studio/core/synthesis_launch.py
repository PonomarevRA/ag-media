"""Compare loading strategies for one supported checkpoint, without loading ML libraries."""
from dataclasses import dataclass

from voice_studio import inference_pilot
from voice_studio.core import container_sdk


def planner():
    """Use the optional pilot SDK. Older bundles keep their local weight planner."""
    if not inference_pilot.enabled():
        return None
    try:
        return container_sdk.component(container_sdk.sdk_root(), "launch")
    except (ImportError, OSError):
        return None


@dataclass(frozen=True)
class Capacity:
    """Remaining physical headroom and aggregate weight allowance after other workers, in MiB."""
    available: int
    limit: int
    reserve: int

    @property
    def budget(self):
        """Do not lend runtime headroom to tensor storage."""
        return min(self.limit, max(0, self.available - self.reserve))


def loading(sdk, model, layout, capacity):
    """Prefer all layers, then the largest affordable prefix plus one live block.

    Keep the minimum candidate even below the floor so the SDK can explain refusal.
    A single indivisible layout has no independent staged alternative.
    """
    routes = [sdk.Candidate("full", model, layout.full, capacity.reserve)]
    if layout.minimum < layout.full:
        staged = max(layout.minimum, min(capacity.budget, layout.full - 1))
        routes.append(sdk.Candidate("staged", model, staged, capacity.reserve, priority=1))
    return sdk.select(model, routes, available_mib=capacity.available, weight_limit_mib=capacity.limit)
