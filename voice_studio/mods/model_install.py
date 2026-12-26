"""Install disabled single-checkpoint providers without executing downloaded code."""

from contextlib import ExitStack
from itertools import islice
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock

from .discovery import MAX_PACKAGES, read_package
from .errors import ModError
from .model_source import checkpoint_source, copy_checkpoint, resume_import
from .schema import identifier, json_bytes

_IMPORT_SLOT = Lock()

ONNX_CAPABILITIES = (
    "vision.objects", "vision.faces", "vision.face-embedding", "vision.expressions",
    "vision.depth", "speech.embedding-resource",
)


def _check_destination(registry, mod_id, state):
    """Reject shadowing, stale activation, unsafe directories and undiscoverable packages."""
    for folder in (registry.directory, registry.data_dir / "weights"):
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ModError("Expected regular package and weight directories")
        target = folder / mod_id
        if target.is_symlink() or target.exists():
            raise ModError("A package or checkpoint with this ID already exists")
    if mod_id in registry._builtins or mod_id.startswith("builtin."):
        raise ModError("Cannot replace a bundled provider")
    if registry.directory.exists():
        entries = islice(registry.directory.iterdir(), MAX_PACKAGES)
        if sum(1 for _ in entries) >= MAX_PACKAGES:
            raise ModError("Package catalog is full")
    if mod_id in state["enabled"] or mod_id in state["settings"] or mod_id in state["selections"].values():
        raise ModError("This ID has saved provider state. Choose a new ID.")


def _stage_adapter(folder, capability, name, weights, provenance):
    """Pin only host-owned adapter code, the external weight location and its digest."""
    folder.mkdir()
    module = Path(__file__).parent
    shutil.copyfile(module / "model_adapter.py", folder / "model.py")
    contract = "studio.model-resource"
    if capability == "speech.asr":
        contract = "studio.asr"
        shutil.copyfile(module / "templates/whisper-local/model.py", folder / "whisper_adapter.py")
    manifest = {
        "apiVersion": 1, "id": folder.name, "name": name, "version": "1.0.0",
        "description": "Imported checkpoint. Requires compatibility with the native loader.",
        "capabilities": [{"id": capability, "entrypoint": "model.py:run", "modelSetting": "checkpoint",
                          "contract": {"id": contract, "version": 1}}],
        "settingsSchema": {"type": "object", "properties": {
            "checkpoint": {"type": "string", "enum": [name]}}},
        "settings": {"checkpoint": name},
        "requirements": {"files": [str(weights)]},
        "license": "MIT (adapter). Check the original model license before use.",
        "provenance": provenance,
    }
    (folder / "mod.json").write_bytes(json_bytes(manifest))
    return read_package(folder).fingerprint


def _publish(registry, package, artifacts):
    """Publish the validated package last and unwind both moves if the state commit fails."""
    with ExitStack() as rollback:
        with registry.store.transaction() as state:
            # Downloads happen outside this lock. A concurrent installer may have won.
            _check_destination(registry, package.name, state)
            for source, parent in ((artifacts, registry.data_dir / "weights"), (package, registry.directory)):
                parent.mkdir(mode=0o700, exist_ok=True)
                final = parent / package.name
                source.rename(final)
                rollback.callback(final.rename, source)
        rollback.pop_all()


def install_model(registry, *, id, capability, path=None, repo=None, revision=None, filename=None,
                  sha256=None, progress=None):
    """Copy one local or checksum-pinned Hub file into private storage as a disabled provider.

    Accept Whisper GGML or a single ONNX export for a supported native loader.
    Optional progress receives bytes copied and total bytes (None when unknown).
    Return the review fingerprint and observed artifact hash. Invalid inputs and
    transfer or publication failures raise ModError without selecting a provider.
    """
    identifier(id, "mod id")
    identifier(capability, "capability")
    if capability != "speech.asr" and capability not in ONNX_CAPABILITIES:
        raise ModError("No compatible single-file loader for this capability")
    suffix = ".bin" if capability == "speech.asr" else ".onnx"
    # HTTP and MCP can reach this installer independently in the same process.
    if not _IMPORT_SLOT.acquire(blocking=False):
        raise ModError("A checkpoint import is already running")
    try:
        source, name = checkpoint_source(path, repo, revision, filename, sha256, suffix)
        _check_destination(registry, id, registry.store.read())
        registry.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with TemporaryDirectory(dir=registry.data_dir, prefix=".import-") as work:
            artifacts = Path(work) / "_weights"
            artifacts.mkdir(mode=0o700)
            target = artifacts / ("model" + suffix)
            if isinstance(source, str):
                cache = registry.data_dir / ".hub-transfer"
                digest, size = resume_import(source, target, sha256, cache, progress)
            else:
                digest, size = copy_checkpoint(source, target, sha256, progress=progress)
            provenance = {"source": "local" if path is not None else source, "sha256": digest, "bytes": size}
            package = Path(work) / id
            weights = registry.data_dir / "weights" / id / target.name
            fingerprint = _stage_adapter(package, capability, name, weights, provenance)
            _publish(registry, package, artifacts)
    except (OSError, ValueError) as error:
        raise ModError(f"Unable to install model: {error}") from error
    finally:
        _IMPORT_SLOT.release()
    return {"id": id, "capability": capability, "fingerprint": fingerprint,
            "sha256": digest, "bytes": size, "enabled": False}
