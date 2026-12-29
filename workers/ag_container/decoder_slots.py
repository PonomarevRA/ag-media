"""Two process-shared output slots. A retained crop prevents its slot from being reused."""
import mmap
import os
import tempfile
import weakref

import numpy as np


class DecoderSlots:
    """Bound writable output to two padded planes. Fall back to a pipe when both are live."""

    def __init__(self, width, height):
        """Provision real backing before allowing an external writer to access the file."""
        if min(width, height) <= 0 or width * height > 2560 * 1440:
            raise ValueError("Frame exceeds shared transport budget")
        self.shape = height, width, 3
        page = mmap.ALLOCATIONGRANULARITY
        self.size = ((height * width * 3 + 64 + page - 1) // page) * page
        self.live = [None, None]
        self.file = tempfile.TemporaryFile(buffering=0)
        try:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(self.file.fileno(), 0, self.size * 2)
            else:
                remaining = self.size * 2
                zeros = memoryview(bytes(128 * 1024))
                while remaining:
                    filled = self.file.write(zeros[:remaining])
                    if not filled:
                        raise OSError("Cannot reserve shared frame storage")
                    remaining -= filled
        except BaseException:
            self.close()
            raise

    def free_slot(self):
        """Return a free slot for the single producer, or a negative pipe sentinel."""
        for i, ref in enumerate(self.live):
            if ref is None or ref() is None:
                return i
        return -1

    def both_free(self):
        """Permit a batch reservation only if no mapped view survives on either slot."""
        return all(ref is None or ref() is None for ref in self.live)

    def view(self, slot):
        """Map only after the producer acknowledges its write. Track even derived views."""
        if slot not in (0, 1) or (self.live[slot] and self.live[slot]() is not None):
            raise ValueError("Invalid or occupied slot")
        plane = mmap.mmap(self.file.fileno(), self.size, access=mmap.ACCESS_READ, offset=self.size * slot)
        self.live[slot] = weakref.ref(plane)
        return np.ndarray(self.shape, dtype=np.uint8, buffer=plane)

    def close(self):
        """Drop the file handle. Borrowers retain the underlying pages independently."""
        self.file.close()
