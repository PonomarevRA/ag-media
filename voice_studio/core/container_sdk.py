"""Find optional AG Container capabilities without importing a planner or starting a service."""
from functools import lru_cache
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import sys
from types import ModuleType

STUDIO = Path(__file__).resolve().parents[2]


def allowed(env=None):
    """Inherit Studio's opt-out in model workers, including manually configured ones."""
    source = os.environ if env is None else env
    return source.get("AG_MEDIA_USE_CONTAINER") != "0"


def module_file(root, name):
    """Resolve only the local interpreter's extension suffixes or an SDK source file."""
    package = root / "ag_container"
    for suffix in EXTENSION_SUFFIXES:
        binary = package / (name + suffix)
        if binary.is_file() and not binary.is_symlink():
            return binary
    return package / (name + ".py")


@lru_cache(maxsize=1)
def sdk_root():
    """Prefer the bundled resident SDK, then an explicitly configured absolute directory."""
    if not allowed():
        return None
    for root in (STUDIO, Path(os.getenv("AG_CONTAINER_SDK", ""))):
        package = root / "ag_container"
        if not root.is_absolute() or not (package / "__init__.py").is_file():
            continue
        if module_file(root, "resident").is_file():
            return root.resolve()
        # Windows uses pipes for IPC and the same compiled launch planner for models.
        if root == STUDIO and (package / "VERSION").is_file() and module_file(root, "launch").is_file():
            return root.resolve()
    return None


def component(root, name):
    """Require the selected SDK's own module, even when another version is already imported."""
    if not allowed() or root is None or name not in {"resident", "observed", "launch"}:
        raise ImportError("AG Container capability unavailable")
    expected = module_file(root, name)
    if not expected.is_file():
        raise ImportError(f"Missing AG Container component {name}")
    qualified = f"ag_container.{name}"
    if root != STUDIO and root == sdk_root() and qualified not in sys.modules:
        # The native host runs with -I. Scope imports to the configured package,
        # including relative imports, without exposing its parent on sys.path.
        directory = expected.parent
        if expected.resolve() != expected or directory.is_symlink():
            raise ImportError("Unexpected AG Container component path")
        namespace = "_studio_ag_container_" + os.fsencode(directory).hex()
        package = ModuleType(namespace)
        package.__path__ = [str(directory)]
        sys.modules.setdefault(namespace, package)
        qualified = f"{namespace}.{name}"
    module = import_module(qualified)
    location = getattr(module, "__file__", None)
    if not location or Path(location).resolve() != expected:
        raise ImportError(f"Unexpected AG Container component {name}")
    return module


def worker_path(env, name):
    """Workers can use an explicit single-purpose SDK without a full resident installation."""
    if not allowed() or not allowed(env):
        return None
    if name not in {"adaptive", "resident_batch"}:
        return None
    if (STUDIO / "ag_container/VERSION").is_file() and module_file(STUDIO, name).is_file():
        return str(STUDIO)
    root = Path(env.get("AG_CONTAINER_SDK", ""))
    if root.is_absolute() and module_file(root, name).is_file():
        return str(root)
    return None
