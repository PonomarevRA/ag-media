"""Bounded streaming of single checkpoints from local files or public Hugging Face repos."""

from contextlib import contextmanager
import errno
from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import re
import stat
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .errors import ModError
from .model_hosts import HubHosts

MAX_BYTES = 4 * 1024**3
_CHUNK = 1024**2
_DOWNLOAD_SECONDS = 3600
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,159}")


class _HubRedirect(HTTPRedirectHandler):
    """Allow only encrypted redirects to known Hub file delivery services."""

    def __init__(self):
        """Share one host policy across all redirects for this transfer."""
        super().__init__()
        self.policy = HubHosts()

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Check each redirect before any request leaves the client."""
        # urllib otherwise drains the entire redirect body into memory before retrying.
        if fp is not None:
            fp.close()
        url = urlsplit(newurl)
        if url.scheme != "https" or not self.policy.allows(url.netloc):
            raise ModError("Unexpected Hugging Face download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def checkpoint_source(path, repo, revision, filename, digest, suffix):
    """Validate mutually exclusive sources and return a Path or fixed-host URL plus label."""
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[a-fA-F0-9]{64}", digest)):
        raise ModError("Expected a 64-digit SHA-256 hex checksum")
    if path is not None:
        if any(value is not None for value in (repo, revision, filename)):
            raise ModError("Choose either a local path or a Hugging Face file")
        if not isinstance(path, (str, Path)) or "\0" in str(path):
            raise ModError("Invalid local checkpoint path")
        try:
            source = Path(path).expanduser()
        except RuntimeError as error:
            raise ModError("Invalid home directory in checkpoint path") from error
        if not source.is_absolute() or ".." in source.parts or source.is_symlink() or not source.is_file():
            raise ModError("Expected an absolute local path to a regular, non-symlink file")
        name = source.name
    else:
        if digest is None:
            raise ModError("Hugging Face downloads require a SHA-256 checksum")
        revision = "main" if revision is None else revision
        if (not isinstance(repo, str) or repo.count("/") != 1 or not isinstance(revision, str)
                or not isinstance(filename, str) or len(filename) > 512):
            raise ModError("Expected Hugging Face owner/repo, revision and filename")
        for part in [*repo.split("/"), revision, *filename.split("/")]:
            if not _SEGMENT.fullmatch(part):
                raise ModError("Invalid Hugging Face repository, revision or filename")
        source = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        name = filename.split("/")[-1]
    if len(name) > 160 or name != name.strip() or Path(name).suffix.lower() != suffix:
        raise ModError(f"Expected a compatible {suffix} checkpoint filename up to 160 characters")
    return source, name


@contextmanager
def _open_source(source):
    """Open a validated local Path or public Hub URL and close its stream on exit.

    Yields the binary stream and its declared size in bytes, or None for an unknown size.
    HTTP and transfer failures raise ModError without exposing signed URLs in tracebacks.
    """
    if isinstance(source, Path):
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(source, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ModError("Expected a regular checkpoint file")
            yield stream, info.st_size
        return
    try:
        with build_opener(_HubRedirect()).open(source, timeout=45) as stream:
            if stream.status != 200:
                raise ModError("Expected a complete Hugging Face file response")
            size = stream.headers.get("Content-Length")
            yield stream, int(size) if size is not None else None
    except HTTPError as error:
        # urllib raises before entering the stream context. Close without reading the error body.
        error.close()
        hint = "Check the repository, revision, filename and public access."
        if error.code == 429 or error.code >= 500:
            hint = "Try again later."
        raise ModError(f"Hugging Face transfer failed (HTTP {error.code}). {hint}") from None
    except (HTTPException, OSError, ValueError) as error:
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise ModError("Not enough disk space to save the checkpoint.") from None
        # A transport exception may include the signed CDN address in its message.
        raise ModError("Hugging Face transfer failed. Check the network and available disk space.") from None


def copy_checkpoint(source, target, expected, *, progress=None):
    """Stream into a new file and return the verified SHA-256 digest and byte count.

    Optional progress receives bytes written and the declared total (None if unknown).
    Transfer progress alone does not imply successful checksum verification or installation.
    """
    digest = sha256()
    size = 0
    # Standard ONNX single-file exporters start with ModelProto.ir_version.
    # Header checks screen wrong formats. Only the native loader can assess compatibility.
    magic = b"lmgg" if target.suffix == ".bin" else b"\x08"
    remote = isinstance(source, str)
    started = monotonic()
    deadline = started + _DOWNLOAD_SECONDS
    next_report = started + 0.2
    with _open_source(source) as (stream, declared):
        if declared is not None and not 0 < declared <= MAX_BYTES:
            raise ModError("Checkpoint is empty or exceeds 4 GiB")
        reported = 0
        if progress is not None:
            progress(0, declared)
        with target.open("xb") as output:
            # read1 returns after one buffered network read, including for slow senders.
            read = stream.read1 if remote else stream.read
            header = bytearray()
            while chunk := read(_CHUNK):
                now = monotonic()
                if remote and now > deadline:
                    raise ModError("Hugging Face download exceeded one hour")
                if size < len(magic):
                    header.extend(chunk[:len(magic) - size])
                    if not magic.startswith(header):
                        raise ModError("Unexpected GGML or ONNX checkpoint header")
                size += len(chunk)
                if size > MAX_BYTES:
                    raise ModError("Checkpoint exceeds 4 GiB")
                if declared is not None and size > declared:
                    raise ModError("Checkpoint exceeds declared size")
                digest.update(chunk)
                output.write(chunk)
                # Network read1 can yield just a few bytes. Report slow transfers
                # periodically and batch fast ones into the same units as local copies.
                if progress is not None and (size - reported >= _CHUNK or now >= next_report):
                    progress(size, declared)
                    reported = size
                    next_report = now + 0.2
    if progress is not None and size != reported:
        progress(size, declared)
    if size <= len(magic) or (declared is not None and size != declared):
        raise ModError("Incomplete checkpoint")
    actual = digest.hexdigest()
    if expected is not None and expected.lower() != actual:
        raise ModError("Checkpoint SHA-256 mismatch")
    return actual, size
