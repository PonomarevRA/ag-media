"""Entrypoint copied into a reviewed package with its immutable checkpoint metadata."""

from hashlib import file_digest
import json
from pathlib import Path


def run(payload, settings):
    """Verify the installed artifact before passing it to the designated native loader."""
    manifest = json.loads(Path(__file__).with_name("mod.json").read_bytes())
    weights = Path(manifest["requirements"]["files"][0])
    if weights.is_symlink() or weights.parent.is_symlink() or not weights.is_file():
        raise ValueError("Missing or redirected checkpoint")
    with weights.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["provenance"]["sha256"]:
            raise ValueError("Installed checkpoint SHA-256 mismatch")
    if manifest["capabilities"][0]["id"] == "speech.asr":
        # Captured beside this entrypoint, including in disposable worker directories.
        from whisper_adapter import run_with_weights
        return run_with_weights(payload, weights)
    return {"modelPath": str(weights)}
