"""Overlap cold Light-ASD imports with the first face scan in a private worker."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import os
from threading import Event
from time import perf_counter

from voice_studio import flow_schedule, inference_pilot
from voice_studio.model_manager import MANAGER


def can_start(budget, lanes):
    """Leave a core per lane for imports and at least 2 GiB of residency per lane."""
    return (budget.overlap and budget.threads >= max(8, lanes * 4)
            and budget.resident_mib >= max(4096, lanes * 2048))


def warm_modules(stop, weights):
    """Warm imports and optionally start a separate model owner during the face scan."""
    started = perf_counter()
    for module in ("torch", "scipy.io.wavfile", "scipy.ndimage", "voice_studio.vendor.speech_features.base",
                   "voice_studio.workers.asd_compute", "voice_studio.vendor.light_asd.Model",
                   "voice_studio.vendor.light_asd.loss"):
        if stop.is_set():
            return
        import_module(module)
    inference_pilot.event("asd_preload", elapsed_ms=round((perf_counter() - started) * 1000))
    if (not stop.is_set() and os.getenv("AG_MEDIA_ASD_BATCH") == "1"
            and os.getenv("AG_MEDIA_ASD_BATCH_PRELOAD") == "1"):
        from voice_studio.mod_runtime import is_replacement
        if not is_replacement("vision.active-speaker", "builtin.light-asd"):
            from voice_studio.workers import asd_batch, asd_compute
            asd_batch.preload(asd_compute, weights)


class WorkerStartup:
    """One optional background task per process, owned by its serial window server."""

    def __init__(self):
        """Start without creating a thread or loading a native runtime."""
        self.pool = None
        self.future = None
        self.stop = Event()
        self.attempted = False

    def begin(self, args):
        """Start once, when a prepared or speech-bearing request can use the imports."""
        if self.attempted or not (args.prepare or args.spans_ms):
            return
        self.attempted = True
        if not flow_schedule.enabled() or os.getenv("AG_MEDIA_ASD_PRELOAD", "1") != "1":
            return
        if args.consume or not args.weights.is_file() or not can_start(MANAGER.plan(), flow_schedule.current_lanes()):
            return
        try:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asd-import")
            self.future = self.pool.submit(warm_modules, self.stop, args.weights)
        except (RuntimeError, OSError, MemoryError) as error:
            inference_pilot.event("asd_preload_miss", reason=type(error).__name__)

    def finish(self):
        """Join before synchronous use. A failed speculative import leaves the normal path in charge."""
        if self.pool is None:
            return
        started = perf_counter()
        try:
            if self.future is not None:
                self.future.result()
        except Exception as error:
            inference_pilot.event("asd_preload_miss", reason=type(error).__name__)
        finally:
            self.close()
        inference_pilot.event("asd_preload_wait", elapsed_ms=round((perf_counter() - started) * 1000))

    def close(self):
        """Stop between imports, cancel queued work and join before normal server teardown."""
        self.stop.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
            self.future = None
