"""Keep at most one idle decoder between windows of one upload's private worker."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from threading import get_ident

from voice_studio.inference_pilot import event


_ACTIVE = ContextVar("window_decoder", default=None)


class WindowDecoder:
    """Transfer exclusive ownership between non-overlapping scans on this thread."""

    def __init__(self):
        """Capture the execution lane. A copied context is not a lease."""
        self.owner = os.getpid(), get_ident()
        self.reader = self.key = None
        self.closed = False

    def borrow(self, key):
        """Check the exact file identity, stream options, dimensions and backend."""
        if self.closed or self.owner != (os.getpid(), get_ident()):
            return None
        if self.key != key:
            self.discard()
        child, self.reader = self.reader, None
        if child is not None and child.child.poll() is not None:
            child.close()
            return None
        if child is not None:
            event("decoder_reuse")
        return child

    def release(self, key, child):
        """Flush per-window accounting and force a seek before the next scan."""
        if self.closed or self.owner != (os.getpid(), get_ident()):
            child.close()
            return
        self.discard()
        if child.pending:
            from time import monotonic
            import subprocess
            try:
                child.drain(monotonic() + .25)
            except (OSError, ValueError, subprocess.SubprocessError):
                child.close()
                return
        child.end_window()
        self.key, self.reader = key, child

    def discard(self):
        """Free the idle decoder before scoring, on error or on a change of source."""
        child, self.reader = self.reader, None
        self.key = None
        if child is not None:
            child.close()


def current():
    """Return the active worker session, if enabled."""
    return _ACTIVE.get()


@contextmanager
def worker_decoders():
    """Bound reuse to the window server. Never share across uploads or global workers."""
    session = WindowDecoder() if os.getenv("AG_DAG_WINDOW_DECODER") == "1" else None
    token = _ACTIVE.set(session)
    try:
        yield session
    finally:
        _ACTIVE.reset(token)
        if session:
            session.closed = True
            session.discard()
