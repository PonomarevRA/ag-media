"""Private endpoints for one Studio server and its isolated inference workers."""
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys
import tempfile
from threading import Lock

_FLAGS = {"whisper": "AG_MEDIA_WHISPER_BATCH", "asd": "AG_MEDIA_ASD_BATCH", "ocr": "AG_MEDIA_OCR_BATCH"}
_ROOT = "AG_MEDIA_SERVICE_ROOT"
_owner = None
_lock = Lock()


def _requested(kind, env):
    """Prepare shared endpoints for explicit or locally qualified services only."""
    if os.name != "posix" or env.get("AG_MEDIA_PILOT") != "1":
        return False
    if _FLAGS[kind] in env or kind == "asd":
        return env.get(_FLAGS[kind]) == "1"
    from voice_studio import hardware_profile
    profile = hardware_profile.read()
    return bool(profile and getattr(profile, kind))


def enabled(kind):
    """Check endpoint eligibility. Automatic clients also recheck load before inference."""
    return _requested(kind, os.environ)


def _private(path):
    """Reject foreign, group-readable and symlinked endpoints before starting a worker."""
    if not path.is_absolute():
        raise ValueError("Expected an absolute service directory")
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private service directory")
    return path


def _root(env):
    """Only the server owns cleanup. Its workers inherit the same private parent."""
    global _owner
    if _ROOT in env:
        return _private(Path(env[_ROOT]))
    with _lock:
        if _owner is None:
            _owner = tempfile.TemporaryDirectory(prefix="ag-media-", dir="/tmp")
        return _private(Path(_owner.name))


def directory(kind, profile_string):
    """Use separate queues for incompatible weights, options and application instances."""
    if kind not in _FLAGS or not isinstance(profile_string, str) or not profile_string:
        raise ValueError("Expected a service and a nonempty execution profile")
    if kind in ("ocr", "whisper") and os.getenv("AG_MEDIA_OBSERVED_QUEUE") == "1":
        profile_string = "observed-v1/" + profile_string
    digest = sha256(profile_string.encode()).hexdigest()[:32]
    path = _root(os.environ) / f"{kind}-{digest}"
    if len(os.fsencode(path / "gpu.sock")) > 103:
        raise ValueError("Service socket path is too long")
    path.mkdir(mode=0o700, exist_ok=True)
    return _private(path)


def _sdk(env):
    """Accept a local SDK directory only when it includes the batch server."""
    root = Path(env.get("AG_CONTAINER_SDK", ""))
    if root.is_absolute() and (root / "ag_container/resident_batch.py").is_file():
        return str(root)
    return None


def prepare(env):
    """Propagate the endpoint and SDK after a worker replaces its Python search path."""
    if not any(_requested(kind, env) for kind in _FLAGS):
        return env
    try:
        env[_ROOT] = str(_root(env))
        sdk = _sdk(env)
        if sdk:
            paths = env.get("PYTHONPATH", "").split(os.pathsep)
            if sdk not in paths:
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [*paths, sdk]))
    except (OSError, ValueError) as error:
        # An invalid parent must never redirect a client to an unrelated queue.
        from voice_studio.inference_pilot import event
        event("service_pool_unavailable", reason=type(error).__name__)
        for name in _FLAGS.values():
            env[name] = "0"
    return env


def configure():
    """Bind the endpoint before concurrent uploads or worker creation."""
    # The graph service can run without enabling any experimental model lane.
    from voice_studio import inference_queue
    if os.name == "posix" and (inference_queue.enabled() or
                              os.getenv("AG_MEDIA_GRAPH_BACKEND", "auto") in ("auto", "resident")):
        from voice_studio.graph_resident import sdk_root
        root = sdk_root()
        if root is not None and str(root) not in sys.path:
            sys.path.insert(0, str(root))
    inference_queue.configure()
    if not any(enabled(kind) for kind in _FLAGS):
        return
    env = prepare(dict(os.environ))
    if not any(_requested(kind, env) for kind in _FLAGS):
        for flag in _FLAGS.values():
            os.environ[flag] = "0"
        return
    os.environ[_ROOT] = env[_ROOT]
    sdk = _sdk(env)
    if sdk:
        if sdk not in sys.path:
            sys.path.append(sdk)
        os.environ["PYTHONPATH"] = env["PYTHONPATH"]
