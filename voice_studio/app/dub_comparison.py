"""Resolve the current local blind dubbing comparison without exposing its key."""

import json
import re

DIRECTORY = "dub-comparison"
TRACKS = ("original", "a", "b", "c")
VERSIONS = (
    frozenset(("omnivoice16", "omnivoice16-natural", "omnivoice16-localized")),
    frozenset(("qwen17", "omnivoice16", "omnivoice16-stress")),
    frozenset(("baseline", "timing", "grain")),
    frozenset(("baseline", "level", "expression")),
    frozenset(("baseline", "static-eq", "dynamic-eq")),
    frozenset(("baseline", "spectral-balance", "adaptive-resonance")),
    frozenset(("baseline", "fixed-voices", "fixed-voices-pitch")),
    frozenset(("continuous-bed", "cue-windows", "speech-windows")),
    frozenset(("cue-windows", "speech-windows", "stereo-residual")),
)
KEY = re.compile(r"[0-9a-f]{32}")
AUDIO_ROUTE = re.compile(r"/dub-comparison/([0-9a-f]{32})/(original|a|b|c)\.wav")


def _read_pack(folder, expected_key=None):
    """Read a complete, fixed-layout export and verify its directory identity."""
    manifest = folder / "manifest.json"
    try:
        if folder.is_symlink() or manifest.is_symlink() or manifest.stat().st_size > 8192:
            return None
        value = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("version") != 1:
            return None
        key, title, duration = (value.get(field) for field in ("id", "title", "durationMs"))
        labels, markers = value.get("labels"), value.get("markers")
        if not isinstance(key, str) or not KEY.fullmatch(key) or expected_key not in (None, key):
            return None
        if not isinstance(title, str) or not 1 <= len(title) <= 160 or type(duration) is not int or not 0 < duration <= 900_000:
            return None
        if not isinstance(labels, dict) or set(labels) != set(TRACKS[1:]):
            return None
        if not all(isinstance(label, str) for label in labels.values()) or frozenset(labels.values()) not in VERSIONS:
            return None
        if not isinstance(markers, list) or len(markers) > 12 or any(
            type(stamp) is not int or not 0 <= stamp < duration for stamp in markers
        ):
            return None
        for track in TRACKS:
            path = folder / f"{track}.wav"
            if path.is_symlink() or not path.is_file():
                return None
        return {"id": key, "title": title, "durationMs": duration, "markers": markers, "labels": labels}
    except (OSError, ValueError):
        return None


def _collection(workspace):
    """Select only a real comparison collection under this workspace."""
    folder = workspace.resolve() / "dub-comparisons"
    return folder if not folder.is_symlink() and folder.is_dir() else None


def _find_pack(workspace, key):
    """Resolve an exact pack by ID, including the original single-comparison layout."""
    if not isinstance(key, str) or not KEY.fullmatch(key):
        return None, None
    collection = _collection(workspace)
    folders = [collection / key] if collection else []
    folders.append(workspace.resolve() / DIRECTORY)
    for folder in folders:
        if comparison := _read_pack(folder, key):
            return comparison, folder
    return None, None


def public_comparisons(workspace):
    """List labelled experiments in reverse publication order, withholding all answer keys."""
    collection = _collection(workspace)
    candidates = []
    if collection:
        try:
            for path in collection.iterdir():
                if KEY.fullmatch(path.name) and not path.is_symlink():
                    candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            pass
    packs = [_read_pack(path, path.name) for _, path in sorted(candidates, reverse=True)[:24]]
    packs.append(_read_pack(workspace.resolve() / DIRECTORY))
    public = {}
    for pack in packs:
        if pack and pack["id"] not in public:
            public[pack["id"]] = {key: value for key, value in pack.items() if key != "labels"}
    return list(public.values())


def comparison_labels(workspace, key):
    """Read the answer key only on an explicit reveal for this experiment."""
    comparison, _ = _find_pack(workspace, key)
    return comparison["labels"] if comparison else None


def comparison_audio(workspace, key, track):
    """Resolve only the four named WAVs belonging to the requested experiment."""
    if track not in TRACKS:
        return None
    _, folder = _find_pack(workspace, key)
    return folder / f"{track}.wav" if folder else None
