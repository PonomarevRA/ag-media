"""Admission for indivisible MLX checkpoints, including their speech codecs."""

from voice_studio.core import synthesis_launch, synthesis_memory
from voice_studio.core.host_limits import MIB
from voice_studio.core.weight_plan import WeightPlan


def prepare(model, hub=None, *, for_execution=False):
    """Read the complete execution layout, or probe SDK support for legacy callers."""
    if model not in {"qwen", "chatterbox"} or not (for_execution or synthesis_launch.planner()):
        return None, None
    from voice_studio.synthesis.commercial_voice import weight_files

    try:
        files = weight_files(model, hub)
        if not files:
            raise ValueError("Incomplete layout")
        size = sum(path.stat().st_size for path in files)
    except (OSError, ValueError, RecursionError):
        raise ValueError("Проверьте файлы модели и речевого токенизатора перед запуском.") from None
    # A single indivisible load group prevents the SDK from offering a staged path.
    full = (size + MIB - 1) // MIB
    return files[0], WeightPlan("full", full, full, full, 1, 1)


def catalog_plan(model, budget=None):
    """
    Preview a complete checkpoint and codec without loading their tensors.

    Args:
        model: Builtin indivisible synthesis model ID.
        budget: Optional simulated weight ceiling in MiB. Omit for live headroom.

    Returns:
        The full-load forecast or None for an unsupported or incomplete installation.
    """
    try:
        # Preview the exact load group even without the optional SDK selector.
        path, layout = prepare(model, for_execution=True)
        if layout is None:
            return None
        details = {"budgetSource": "simulation"}
        if budget is None:
            budget, details = synthesis_memory.preview(model, path, layout)
    except (OSError, ValueError):
        # A partial installation should not prevent browsing other models.
        return None
    fits = budget >= layout.full
    return dict(mode="full" if fits else "blocked", minimumMiB=layout.full, fullMiB=layout.full,
                budgetMiB=budget, retainedLayers=int(fits), totalLayers=1, **details)
