"""Admission for indivisible MLX checkpoints, including their speech codecs."""

from voice_studio.core import synthesis_launch, synthesis_memory
from voice_studio.core.host_limits import MIB
from voice_studio.core.weight_plan import WeightPlan


def prepare(model, hub=None, *, for_execution=False):
    """Always charge actual launches. Legacy catalogs still lack SDK strategy previews."""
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
    """Preview the same full load as the worker. Explicit budgets simulate a weight ceiling."""
    try:
        path, layout = prepare(model)
        if layout is None:
            return None
        details = {}
        if budget is None:
            budget, details = synthesis_memory.preview(model, path, layout)
    except (OSError, ValueError):
        # A partial installation should not prevent browsing other models.
        return None
    fits = budget >= layout.full
    return dict(mode="full" if fits else "blocked", minimumMiB=layout.full, fullMiB=layout.full,
                budgetMiB=budget, retainedLayers=int(fits), totalLayers=1, **details)
