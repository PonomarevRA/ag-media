"""Read-only BGR pages for cooperating workers inside a private job directory."""

from hashlib import sha256
import mmap
import os
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile

import numpy as np

_HEADER = Struct("!8sII32s16x")
_FORMAT = b"BGR8-v01"


class FramePages:
    """Publish at most one immutable image per slot. The job owner removes the directory.

    Writes use ordinary buffered I/O so scratch exhaustion is recoverable. Never
    replace or truncate a published inode, even after every local view is gone.
    """

    def __init__(self, folder, slots, max_bytes):
        """Divide the published byte budget across fixed, independently writable slots."""
        if type(slots) is not int or type(max_bytes) is not int or not 0 < slots <= 4096:
            raise ValueError("Invalid frame slot count or budget")
        self.slot_bytes = max_bytes // slots
        if self.slot_bytes <= _HEADER.size:
            raise ValueError("Insufficient page budget")
        self.folder = Path(folder)
        self.slots = slots
        self.folder.mkdir(mode=0o700, exist_ok=True)

    def _target(self, index):
        """Use numeric slot names only, independent of user input paths."""
        if type(index) is not int or not 0 <= index < self.slots:
            raise IndexError(index)
        return self.folder / f"{index}.bgr"

    def publish(self, index, key, image):
        """Commit a complete plane with a single link, leaving an existing winner intact."""
        path = self._target(index)
        if path.exists():
            return False
        if (image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
                or not image.flags.c_contiguous or not image.size
                or image.nbytes + _HEADER.size > self.slot_bytes):
            return False
        height, width = image.shape[:2]
        with NamedTemporaryFile(dir=self.folder) as temp:
            temp.write(_HEADER.pack(_FORMAT, height, width, sha256(key).digest()))
            temp.write(memoryview(image).cast("B"))
            temp.flush()
            try:
                os.link(temp.name, path)
            except FileExistsError:
                return False
        return True

    def read(self, index, key):
        """Borrow an existing plane without copying. The last crop owns the mapping."""
        try:
            with self._target(index).open("rb") as source:
                size = os.fstat(source.fileno()).st_size
                if not _HEADER.size < size <= self.slot_bytes:
                    return None
                tag, height, width, digest = _HEADER.unpack(source.read(_HEADER.size))
                if (tag != _FORMAT or digest != sha256(key).digest()
                        or size != _HEADER.size + height * width * 3):
                    return None
                mapping = mmap.mmap(source.fileno(), size, access=mmap.ACCESS_READ)
        except FileNotFoundError:
            return None
        return np.ndarray((height, width, 3), np.uint8, buffer=mapping, offset=_HEADER.size)
