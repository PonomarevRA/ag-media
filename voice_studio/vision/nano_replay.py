"""Isolated pilot benchmark: retain only v9-eligible JPEGs in private, ignored storage."""
import json
from pathlib import Path
from tempfile import mkdtemp
import shutil

from voice_studio.vision.temporal_nano import eligible


def capture(folder, samples, tiled_shots, tracking):
    """Record source order and thresholds, never copying audio, text or analysis results."""
    root = Path(__file__).resolve().parents[2] / "experiments" / "adaptive" / "var" / "lab" / "replay"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = Path(mkdtemp(prefix="scene-", dir=root))
    indices = []
    for i, sample in enumerate(samples):
        if eligible(sample, tiled_shots):
            source = folder / f"{i:04}.jpg"
            if source.is_file() and not source.is_symlink():
                shutil.copyfile(source, target / source.name)
                indices.append(i)
    manifest = {"indices": indices, "tracking": bool(tracking), "total": len(samples)}
    (target / "index.json").write_text(json.dumps(manifest))
