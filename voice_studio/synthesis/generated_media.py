"""Publish local prompt-based audio or video from a selected, explicitly trusted mod."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.mod_contract_bridge import validate_provider_output
from voice_studio.mod_runtime import execution_scope
from voice_studio.mods import ModError, ModExecutionError

MAX_DURATION_MS = 120000
MP4_BRANDS = {b"isom", b"avc1", b"mp41", b"mp42", b"M4V ", b"dash", b"MSNV",
              *(f"iso{i}".encode() for i in range(2, 10))}


def _inspect_output(path, kind):
    """Require one regular host-named output of the requested container and stream type."""
    from voice_studio.graph.media_graph_ingest import probe_source

    if path.is_symlink() or not path.is_file():
        raise ModExecutionError("Provider did not create the requested media file")
    info = path.stat()
    if info.st_nlink != 1 or not 0 < info.st_size <= MAX_UPLOAD_BYTES:
        raise ModExecutionError("Generated media must be a nonempty standalone file up to 2 GiB")
    with path.open("rb") as stream:
        header = stream.read(12)
    if kind == "audio":
        valid = header[:4] in (b"RIFF", b"RF64") and header[8:] == b"WAVE"
    else:
        valid = header[4:8] == b"ftyp" and header[8:] in MP4_BRANDS
    if not valid:
        raise ModExecutionError("Unexpected generated media container")
    try:
        metadata = probe_source(path)
    except ValueError as exc:
        raise ModExecutionError("Cannot verify generated media: " + str(exc)) from exc
    if metadata["kind"] != kind:
        raise ModExecutionError("Missing requested media stream")
    if metadata["durationMs"] > MAX_DURATION_MS:
        raise ModExecutionError("Generated media exceeds 120 seconds")
    return metadata


def synthesize_media(root, kind, prompt, duration_ms):
    """Generate into private staging, publishing only a verified file under the Studio workspace."""
    if kind not in ("audio", "video"):
        raise ModError("Choose audio or video")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
        raise ModError("Expected a nonblank prompt up to 4096 characters")
    if type(duration_ms) is not int or not 1 <= duration_ms <= MAX_DURATION_MS:
        raise ModError("Expected a duration from 1 to 120000 milliseconds")
    capability = "synthesis." + kind
    with execution_scope() as snapshot:
        provider = snapshot.selected(capability)
        directory = Path(root).resolve() / "generated"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink():
            raise ModError("The generated media directory cannot be a symbolic link")
        suffix = ".wav" if kind == "audio" else ".mp4"
        target = directory / (uuid4().hex + suffix)
        with TemporaryDirectory(dir=directory, prefix=".render-") as work:
            path = Path(work) / ("output" + suffix)
            payload = {"prompt": prompt, "durationMs": duration_ms, "output": str(path)}
            result = snapshot.invoke(capability, payload, timeout=900)
            validate_provider_output(capability, payload, result)
            metadata = _inspect_output(path, kind)
            path.rename(target)
        return {**metadata, "path": str(target), "provider": provider,
                "modelId": snapshot.selected_model(capability),
                "modProvenance": snapshot.provenance([capability])}
