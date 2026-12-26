"""Bounded streaming of single checkpoints from local files or public Hugging Face repos."""

from contextlib import contextmanager
import errno
from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import re
import stat
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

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


class _InvalidPayload(ModError):
    """A retained prefix fails its pinned checksum or can no longer fit the payload."""


class _Interrupted(ModError):
    """Retry only transient transport failures, never validation or storage errors."""


def _response_size(stream, offset):
    """Check that an open-ended Range reply continues exactly at the saved offset."""
    length = stream.headers.get("Content-Length")
    size = int(length) if length is not None else None
    if stream.status == 200:
        return size
    if stream.status != 206 or not offset:
        raise ModError("Expected a complete Hugging Face file response")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", stream.headers.get("Content-Range", ""))
    if match:
        start, end, total = map(int, match.groups())
        if start == offset <= end == total - 1 and (size is None or size == total - start):
            return total
    raise ModError("Unexpected Hugging Face byte range")


@contextmanager
def _open_source(source, offset):
    """Open only validated input, keeping signed CDN URLs out of errors."""
    if isinstance(source, Path):
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(source, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ModError("Expected a regular checkpoint file")
            yield stream, info.st_size
        return
    request = Request(source, headers={"Range": f"bytes={offset}-"}) if offset else source
    try:
        with build_opener(_HubRedirect()).open(request, timeout=45) as stream:
            yield stream, _response_size(stream, offset)
    except HTTPError as error:
        error.close()
        if error.code in (408, 429) or error.code >= 500:
            raise _Interrupted(f"Hugging Face transfer failed (HTTP {error.code}). Try again later.") from None
        raise ModError(f"Hugging Face transfer failed (HTTP {error.code}). "
                       "Check the repository, revision, filename and public access.") from None
    except (HTTPException, ConnectionError, TimeoutError, URLError):
        raise _Interrupted("Hugging Face transfer interrupted. Check the network.") from None
    except (OSError, ValueError) as error:
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise ModError("Not enough disk space to save the checkpoint.") from None
        raise ModError("Hugging Face transfer failed. Check the network and available disk space.") from None


class _Transfer:
    """Hold hashed prefix state across retries without rehashing gigabytes after each drop."""

    def __init__(self, target, magic, total, progress):
        self.target = target
        self.magic = magic
        self.total = total
        self.progress = progress
        self.digest = sha256()
        self.size = 0
        self.opened = False
        self.last_read = monotonic()

    def _saved_stream(self):
        """Reopen only a private, singly linked staging file without truncating first."""
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        stream = os.fdopen(os.open(self.target, flags), "r+b")
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            stream.close()
            raise ModError("Invalid checkpoint staging link")
        return stream

    def _check_magic(self, chunk):
        """Validate the GGML or ONNX signature even when a drop split the header."""
        if self.size < len(self.magic):
            part = self.magic[self.size:self.size + len(chunk)]
            if not chunk.startswith(part):
                raise _InvalidPayload("Unexpected GGML or ONNX checkpoint header")

    def restore(self):
        """Rehash a previous private prefix; never trust a persisted byte count or digest."""
        if self.target.is_symlink():
            raise ModError("Invalid checkpoint staging link")
        if not self.target.exists():
            return
        with self._saved_stream() as saved:
            self.opened = True
            if os.fstat(saved.fileno()).st_size > (self.total or MAX_BYTES):
                raise _InvalidPayload("Checkpoint exceeds declared size")
            while chunk := saved.read(_CHUNK):
                self._check_magic(chunk)
                self.digest.update(chunk)
                self.size += len(chunk)
                if self.progress:
                    self.progress(self.size, self.total)

    def consume(self, stream, declared, remote):
        """Append a validated partial response, or restart safely if the server ignored Range."""
        if declared is not None:
            if not 0 < declared <= MAX_BYTES:
                raise ModError("Checkpoint is empty or exceeds 4 GiB")
            if self.total is not None and declared != self.total:
                raise ModError("Unexpected checkpoint size")
            self.total = declared
        restart = self.size and stream.status == 200
        if restart:
            self.size = 0
            self.digest = sha256()
        if self.progress:
            self.progress(self.size, self.total)
        read = stream.read1 if remote else stream.read
        reported = self.size
        next_report = self.last_read + 0.2
        with (self._saved_stream() if self.opened else self.target.open("xb")) as output:
            self.opened = True
            if restart:
                output.truncate(0)
            if output.seek(0, os.SEEK_END) != self.size:
                raise ModError("Checkpoint staging file changed")
            while chunk := read(_CHUNK):
                now = monotonic()
                if remote and self.magic and now - self.last_read > _DOWNLOAD_SECONDS:
                    raise ModError("Hugging Face download stalled for one hour")
                self.last_read = now
                self._check_magic(chunk)
                self.size += len(chunk)
                if self.size > MAX_BYTES or (self.total is not None and self.size > self.total):
                    raise _InvalidPayload("Checkpoint exceeds declared size")
                self.digest.update(chunk)
                output.write(chunk)
                if self.progress and (self.size - reported >= _CHUNK or now >= next_report):
                    self.progress(self.size, self.total)
                    reported = self.size
                    next_report = now + 0.2
        if self.progress and self.size != reported:
            self.progress(self.size, self.total)
        if self.total is not None and self.size < self.total:
            raise _Interrupted("Incomplete checkpoint")

    def run(self, source, expected):
        """Retry short responses and network errors with bounded exponential backoff."""
        remote = isinstance(source, str)
        for attempt in range(4):
            if self.total and self.size == self.total:
                break
            try:
                with _open_source(source, self.size) as (stream, declared):
                    self.consume(stream, declared, remote)
                break
            except _Interrupted:
                if not remote or attempt == 3:
                    raise
                if self.progress:
                    self.progress(self.size, self.total)
                sleep(0.5 * 2**attempt)
        if self.size <= len(self.magic):
            raise ModError("Incomplete checkpoint")
        actual = self.digest.hexdigest()
        if expected is not None and expected.lower() != actual:
            raise _InvalidPayload("Checkpoint SHA-256 mismatch")
        return actual, self.size


def copy_checkpoint(source, target, expected, *, progress=None):
    """Copy a new import, reporting bytes even when the Hub omits Content-Length."""
    magic = b"lmgg" if target.suffix == ".bin" else b"\x08"
    return _Transfer(target, magic, None, progress).run(source, expected)


def _resume(source, partial, size, expected, magic, progress):
    """Retain interrupted prefixes, discarding a corrupt body before the next request."""
    transfer = _Transfer(partial, magic, size, progress)
    try:
        transfer.restore()
        if size is None and transfer.size > len(magic) and transfer.digest.hexdigest() == expected.lower():
            return transfer.digest.hexdigest(), transfer.size
        return transfer.run(source, expected)
    except _InvalidPayload:
        partial.unlink(missing_ok=True)
        raise


def fetch_pinned(url, partial, size, expected, progress):
    """Resume a known-size pinned weight in a private directory locked by the caller."""
    _resume(url, partial, size, expected, b"", progress)


def resume_import(source, target, expected, cache, progress):
    """Keep one partial per registry, reusable only for the exact public URL and SHA-256."""
    from voice_studio.core.workspace_lock import workspace_lock

    if cache.is_symlink() or (cache / "studio.lock").is_symlink():
        raise ModError("Invalid checkpoint staging directory")
    cache.mkdir(mode=0o700, exist_ok=True)
    identity = sha256((source + "\0" + expected.lower()).encode()).hexdigest()
    partial = cache / (identity + ".part")
    magic = b"lmgg" if target.suffix == ".bin" else b"\x08"
    with workspace_lock(cache):
        for old in cache.glob("*.part"):
            if old != partial and re.fullmatch(r"[0-9a-f]{64}\.part", old.name):
                old.unlink()
        try:
            digest, size = _resume(source, partial, None, expected, magic, progress)
        except _Interrupted:
            raise
        except (ModError, KeyboardInterrupt):
            # Invalid responses and rejected imports must not seed the next job.
            if partial.is_file() and not partial.is_symlink():
                partial.unlink()
            raise
        partial.replace(target)
        return digest, size
