"""Find optional AG Container capabilities without importing a planner or starting a service."""
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]


def allowed(env=None):
    """Inherit Studio's opt-out in model workers, including manually configured ones."""
    source = os.environ if env is None else env
    return source.get("AG_MEDIA_USE_CONTAINER") != "0"


@lru_cache(maxsize=1)
def sdk_root():
    """Prefer the bundled resident SDK, then an explicitly configured absolute directory."""
    if not allowed():
        return None
    for root in (STUDIO, Path(os.getenv("AG_CONTAINER_SDK", ""))):
        package = root / "ag_container"
        if root.is_absolute() and (package / "resident.py").is_file() and (package / "__init__.py").is_file():
            return root.resolve()
    return None


def component(root, name):
    """Require the selected SDK's own module, even when another version is already imported."""
    if not allowed() or root is None or name not in {"resident", "observed", "launch"}:
        raise ImportError("AG Container capability unavailable")
    expected = root / "ag_container" / f"{name}.py"
    if not expected.is_file():
        raise ImportError(f"Missing AG Container component {name}")
    module = import_module(f"ag_container.{name}")
    location = getattr(module, "__file__", None)
    if not location or Path(location).resolve() != expected:
        raise ImportError(f"Unexpected AG Container component {name}")
    return module


def worker_path(env, name):
    """Workers can use an explicit single-purpose SDK without a full resident installation."""
    if not allowed() or not allowed(env):
        return None
    root = Path(env.get("AG_CONTAINER_SDK", ""))
    if name not in {"adaptive", "resident_batch"} or not root.is_absolute():
        return None
    if (root / "ag_container" / f"{name}.py").is_file():
        return str(root)
    return None
