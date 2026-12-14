"""Publish immutable candidates locally. Never accept executable paths from profiles."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from voice_studio import inference_pilot as policy

SCHEMA = 1


def signature(source):
    """Tie measurements to their source, interpreter, hardware, runtime and optimizer."""
    from . import engine
    folder = Path(__file__).parent
    revision = [policy.digest(p) for p in sorted(folder.glob("*.py"))]
    devices = []
    for item in getattr(engine.ort, "get_ep_devices", lambda: [])():
        device = item.device
        devices.append((item.ep_name, device.vendor, device.vendor_id, device.device_id, str(device.type)))
    identity = hashlib.sha256(json.dumps(sorted(devices)).encode()).hexdigest()
    from voice_studio.vision.portable_nano import MODEL_SHA
    cv = None
    if policy.digest(Path(source)) == MODEL_SHA:
        import cv2
        cv = cv2.__version__
        revision += [policy.digest(folder.parent / "vision" / file)
                     for file in ("scene_objects.py", "frame_batch.py", "nano_tensor.py")]
    return dict(schema=SCHEMA, host=policy.host(), model=policy.digest(Path(source)),
                ort=engine.ort.__version__, providers=engine.ort.get_available_providers(),
                devices=identity, cv=cv, code=revision)


def directory():
    """Only the current local pilot profile can own an application deployment."""
    return policy.home() / "nanodet-graph"


def save(source, best, report, root):
    """Commit a complete graph before atomically switching the profile pointer."""
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    tag = signature(source)
    if report["source_sha256"] != tag["model"] or report["host"] != tag["host"]:
        raise ValueError("Source or host changed during tuning")
    row = report.get("selected")
    if row and (row.get("ok") is not True or not 0 < row["cost_ms"] <= report["ceiling_ms"] * 0.95):
        raise ValueError("Unqualified candidate")
    data = dict(signature=tag, approved=False)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        if row:
            checksum = policy.digest(best)
            staged = Path(tmp)/"artifact.onnx"
            shutil.copyfile(best, staged)
            if policy.digest(staged) != checksum:
                raise ValueError("Artifact changed during publication")
            staged.replace(root / (checksum+".onnx"))
            data.update(approved=True, width=row["width"], provider=row["provider"],
                        kind=row["kind"], sha256=checksum, task=report.get("task_check"))
        pointer = Path(tmp) / "profile.json"
        pointer.write_text(json.dumps(data, indent=2)+"\n")
        pointer.replace(root/"profile.json")
    return data["approved"]


def publish(source, best, report):
    """An application deployment requires a separate OpenCV detection check."""
    if report.get("task_check") != "nanodet-opencv" or (best and report["selected"]["task_failures"] != 0):
        raise ValueError("No matching NanoDet task gate")
    return save(source, best, report, directory())


def resolve(source, root, *, nano=False):
    """Reject stale, untrusted or corrupted local profiles before constructing ORT sessions."""
    from . import engine
    root = Path(root)
    data = json.loads((root/"profile.json").read_text())
    if not isinstance(data, dict) or data.get("approved") is not True:
        return None
    if data.get("signature") != signature(source):
        return None
    if nano and data.get("task") != "nanodet-opencv":
        return None
    if type(data.get("width")) is not int or data["width"] not in (1, 2, 4):
        return None
    if data.get("provider") not in engine.providers(True) or data.get("kind") not in ("fp32", "fp16", "int8", "source"):
        return None
    checksum = data.get("sha256")
    if not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum):
        return None
    path = root / (checksum+".onnx")
    if path.is_symlink() or policy.digest(path) != checksum:
        return None
    return path, data


class AutoModel:
    """Serve ordered feeds using a validated profile with a scalar reference for tails."""

    def __init__(self, source, root):
        """Keep the original graph available when no valid profile exists."""
        from . import engine
        self.original = engine.session(source, optimized=False)
        self.fast = None
        self.width = 1
        try:
            chosen = resolve(source, root)
            if chosen:
                path, data = chosen
                if data["provider"] != engine.CPU and os.getenv("AG_MEDIA_PILOT_DEVICE") == "cpu":
                    return
                self.fast = engine.Runner(engine.session(path, data["provider"]))
                self.width = data["width"]
        except Exception as exc:
            policy.event("graph_unavailable", reason=type(exc).__name__)

    def predict(self, rows):
        """Restore original order and retry the entire failed group with the source model."""
        import numpy as np
        result = []
        for i in range(0, len(rows), self.width):
            group = rows[i:i+self.width]
            if self.fast and len(group) == self.width:
                try:
                    outputs = self.fast.predict(group)
                    if not all(np.isfinite(value).all() for value in outputs):
                        raise ValueError("Non-finite graph result")
                    if self.width == 1:
                        result.append(outputs)
                    else:
                        if any(not x.ndim or len(x) != self.width for x in outputs):
                            raise ValueError("Lost batch axis")
                        result.extend([[x[j:j+1] for x in outputs] for j in range(self.width)])
                    continue
                except Exception as exc:
                    self.fast = None
                    policy.event("graph_retry", reason=type(exc).__name__)
            for row in group:
                result.append(self.original.run(None, row))
        return result
