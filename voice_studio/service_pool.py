"""Private endpoints for one Studio server and its isolated inference workers."""
from hashlib import sha256
import os
import sys

from voice_studio.core import container_sdk, service_endpoints

_FLAGS = {"whisper": "AG_MEDIA_WHISPER_BATCH", "asd": "AG_MEDIA_ASD_BATCH", "ocr": "AG_MEDIA_OCR_BATCH"}


def _requested(kind, env):
    """Prepare shared endpoints for explicit or locally qualified services only."""
    if not container_sdk.allowed(env) or os.name != "posix" or env.get("AG_MEDIA_PILOT") != "1":
        return False
    if _FLAGS[kind] in env or kind == "asd":
        return env.get(_FLAGS[kind]) == "1"
    from voice_studio import hardware_profile
    profile = hardware_profile.read()
    return bool(profile and getattr(profile, kind))


def enabled(kind):
    """Check endpoint eligibility. Automatic clients also recheck load before inference."""
    return _requested(kind, os.environ)


def directory(kind, profile_string):
    """Use separate queues for incompatible weights, options and application instances."""
    if kind not in _FLAGS or not isinstance(profile_string, str) or not profile_string:
        raise ValueError("Expected a service and a nonempty execution profile")
    if kind in ("ocr", "whisper") and os.getenv("AG_MEDIA_OBSERVED_QUEUE") == "1":
        profile_string = "observed-v1/" + profile_string
    digest = sha256(profile_string.encode()).hexdigest()[:32]
    path = service_endpoints.root(os.environ) / f"{kind}-{digest}"
    if len(os.fsencode(path / "gpu.sock")) > 103:
        raise ValueError("Service socket path is too long")
    path.mkdir(mode=0o700, exist_ok=True)
    return service_endpoints.require_private(path)


def prepare(env):
    """Propagate the endpoint and SDK after a worker replaces its Python search path."""
    if not any(_requested(kind, env) for kind in _FLAGS):
        return env
    try:
        env[service_endpoints.ROOT_ENV] = str(service_endpoints.root(env))
        sdk = container_sdk.worker_path(env, "resident_batch")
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
        root = container_sdk.sdk_root()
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
    os.environ[service_endpoints.ROOT_ENV] = env[service_endpoints.ROOT_ENV]
    sdk = container_sdk.worker_path(env, "resident_batch")
    if sdk:
        if sdk not in sys.path:
            sys.path.append(sdk)
        os.environ["PYTHONPATH"] = env["PYTHONPATH"]
