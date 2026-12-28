"""Index short runs of measured frames in one private, disposable database per upload."""

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
from shutil import disk_usage
import sqlite3
from time import time
from uuid import uuid4
import zlib


PAGE_FRAMES = 48
PAGE_BYTES = 768 * 1024
RESERVE_BYTES = 256 * 1024**2
KEEP_SECONDS = 24 * 3600
HANDLE = re.compile("[a-f0-9]{32}")
NOT_FOUND = "Контуры недоступны. Повторите анализ этого видео."


def _directory(root):
    """Keep computed content under the active Studio profile, never in the application bundle."""
    return Path(root) / "face-motion-v1"


def cleanup(root):
    """Remove only expired cache entries created by this layer, including abandoned partial writes."""
    folder = _directory(root)
    if not folder.is_dir():
        return
    cutoff = time() - KEEP_SECONDS
    for path in folder.iterdir():
        if path.suffix not in {".sqlite", ".partial"} or not HANDLE.fullmatch(path.stem):
            continue
        try:
            if not path.is_symlink() and path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            # A viewer on another thread may still have the old cache open.
            continue


@contextmanager
def pending_store(root):
    """Expose the handle only after the worker has closed and the caller verified its input."""
    folder = _directory(root)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    cleanup(root)
    handle = uuid4().hex
    path = folder / (handle + ".partial")
    path.touch(mode=0o600, exist_ok=False)
    try:
        yield handle, path
        os.replace(path, path.with_suffix(".sqlite"))
    finally:
        path.unlink(missing_ok=True)


def _bytes(value):
    """Use a consistent wire representation for individual frames and the streamed export."""
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _append(db, path, start, end, rows, found):
    """Commit a small chunk without holding a transaction open during model inference."""
    if disk_usage(path.parent).free < RESERVE_BYTES + PAGE_BYTES:
        raise OSError("Insufficient space for the next contour page")
    body = b",".join(rows)
    with db:
        db.execute("INSERT INTO pages VALUES(?,?,?,?,?)",
                   (start, end, found, len(body), zlib.compress(body, 1)))


def write_pages(path, info, frames):
    """Consume consecutive rows in one pass and keep at most one uncompressed page in memory."""
    with closing(sqlite3.connect(path)) as db:
        # Partial stores are private, unpublished and always discarded after a crash.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA cache_size=-1024")
        db.execute("CREATE TABLE pages(start INTEGER PRIMARY KEY, end INTEGER, found INTEGER, size INTEGER, body BLOB)")
        db.execute("CREATE TABLE header(data TEXT)")
        rows = []
        count = pages = size = 0
        start = end = info["startMs"]
        first = None
        found = False
        for row in frames:
            if row["timeMs"] != end or row["endMs"] <= end:
                raise ValueError("Non-contiguous face observation")
            encoded = _bytes(row)
            if len(encoded) > PAGE_BYTES:
                raise ValueError("Oversized face observation")
            if rows and (len(rows) >= PAGE_FRAMES or size + len(encoded) + 1 > PAGE_BYTES):
                _append(db, path, start, end, rows, found)
                pages += 1
                start = end
                rows = []
                size = 0
                found = False
            if row["faces"]:
                found = True
                if first is None:
                    first = end
            rows.append(encoded)
            size += len(encoded) + 1
            count += 1
            end = row["endMs"]
        if not rows or end != info["endMs"]:
            raise ValueError("Incomplete face observation stream")
        _append(db, path, start, end, rows, found)
        header = dict(info, schema="face-motion/paged-v1", status="no-faces" if first is None else "ok",
                      firstFaceMs=first, frameCount=count, pageCount=pages + 1)
        with db:
            db.execute("INSERT INTO header VALUES(?)", (_bytes(header),))
        return header


@contextmanager
def _open(root, handle):
    """Resolve a private handle in this profile and never create a database on a failed lookup."""
    if not isinstance(handle, str) or not HANDLE.fullmatch(handle):
        raise ValueError(NOT_FOUND)
    path = _directory(root) / (handle + ".sqlite")
    try:
        if path.is_symlink() or not path.is_file():
            raise ValueError(NOT_FOUND)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA cache_size=-1024")
            info = json.loads(db.execute("SELECT data FROM header").fetchone()[0])
            os.utime(path)
            yield db, info
    except (sqlite3.DatabaseError, FileNotFoundError, zlib.error) as exc:
        raise ValueError(NOT_FOUND) from exc


def _inline(info):
    """The downloaded file contains measured frames and carries no local cache handle."""
    return dict(info, schema="face-motion/v1", nextStartMs=None)


def read_page(root, handle, stamp):
    """Seek on source time and inflate just the covering half-open interval."""
    if type(stamp) is not int or stamp < 0:
        raise ValueError("Укажите позицию в миллисекундах.")
    with _open(root, handle) as (db, info):
        row = db.execute("SELECT start,end,found,body FROM pages WHERE start<=? ORDER BY start DESC LIMIT 1",
                         (stamp,)).fetchone()
        if row is None or stamp >= row[1]:
            raise ValueError("Позиция вне обработанного фрагмента.")
        start, end, found, body = row
        frames = json.loads(b"[" + zlib.decompress(body) + b"]")
        return dict(_inline(info), startMs=start, endMs=end, frames=frames, frameCount=len(frames),
                    status="ok" if found else "no-faces", nextStartMs=end if end < info["endMs"] else None)


@contextmanager
def export_json(root, handle):
    """Compute a byte length from metadata and stream one page at a time to the HTTP client."""
    with _open(root, handle) as (db, info):
        prefix = _bytes(_inline(info))[:-1] + b',"frames":['
        length = len(prefix) + db.execute("SELECT sum(size) FROM pages").fetchone()[0] + info["pageCount"] - 1 + 2

        def chunks():
            """Read pages in presentation order without sorting or materializing the whole payload."""
            yield prefix
            for index, (body,) in enumerate(db.execute("SELECT body FROM pages ORDER BY start")):
                if index:
                    yield b","
                yield zlib.decompress(body)
            yield b"]}"

        yield length, chunks()
