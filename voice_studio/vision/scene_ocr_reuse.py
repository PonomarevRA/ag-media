"""Meter OCR within one scene and reuse successful exact crop inputs."""

from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from hashlib import file_digest
import os
from pathlib import Path
from threading import Lock
from time import perf_counter


ACTIVE_SCENE_OCR = ContextVar("active_scene_ocr", default=None)
# A normal analysis must not opt into metered sampling, serial UI work or extra report fields.
_UNMETERED = ContextVar("scene_ocr_unmetered", default=None)
MAX_CACHE_ENTRIES = 256
MAX_CACHE_LINES = 128
MAX_CACHE_TEXT = 8192


@contextmanager
def scene_ocr_scope(limit=None, *, reuse=False, reserve=64):
    """Share one optional crop limit and exact-result cache across a scene worker."""
    scope = SceneOCRWork(limit, reuse, reserve)
    token = ACTIVE_SCENE_OCR.set(scope)
    try:
        yield scope
    finally:
        ACTIVE_SCENE_OCR.reset(token)


def current_scope():
    """Find the explicit budget or the isolated pilot's unrestricted OCR cache."""
    return ACTIVE_SCENE_OCR.get() or _UNMETERED.get()


@contextmanager
def scene_ocr_run(pilot, reserve):
    """Reuse exact inputs for one worker request while respecting explicit sampling budgets."""
    from voice_studio import inference_pilot

    enabled = inference_pilot.enabled()
    legacy = bool(pilot and pilot["sampling"] in ("event-ocr-reuse", "stable-events"))
    reuse = os.getenv("AG_MEDIA_OCR_REUSE", "1") == "1" if enabled else legacy
    if not pilot and not enabled:
        yield None
        return
    limit = pilot["limit"] if pilot else None
    scope = SceneOCRWork(limit, reuse, reserve)
    if enabled and reuse and os.getenv("AG_MEDIA_SCENE_REUSE", "1") == "1":
        # retry_empty_ocr already charges each original request. Only coalesce the
        # corrected backend calls, with separate keys and no second quota.
        scope.corrected = SceneOCRWork(None, True, 0)
    if enabled and not pilot and "AG_MEDIA_OCR_REUSE" not in os.environ:
        from voice_studio.vision.ocr_session import ACTIVE
        schedule = getattr(ACTIVE.get(), "schedule", None)
        if schedule:
            scope.capacity = schedule.cache
            if scope.corrected:
                scope.corrected.capacity = schedule.cache
    context = ACTIVE_SCENE_OCR if pilot else _UNMETERED
    token = context.set(scope)
    try:
        yield scope
    finally:
        context.reset(token)
        if scope.corrected is not None:
            inference_pilot.event("scene_ocr_corrected", dispatched=scope.corrected.dispatched,
                                  reused=scope.corrected.reused)
        inference_pilot.event("scene_ocr_reuse", enabled=reuse, sameBatch=scope.batch_hits,
                              priorBatch=scope.cache_hits, concurrent=scope.joined, **scope.summary())


def crop_key(job, options):
    """Hash the exact encoded pixels submitted to OCR without hashing time or position."""
    _, path, _, width, height = job
    try:
        with Path(path).open("rb") as image:
            return options, width, height, file_digest(image, "sha256").digest()
    except OSError:
        return None


def merge_statuses(past, current):
    """Keep degraded backend states visible alongside successful batches."""
    for engine, state in current.items():
        if past.get(engine, "ok") == "ok" or state != "ok":
            past[engine] = state


class SceneOCRWork:
    """Account for every request and keep the most recent bounded raw OCR results."""

    def __init__(self, limit, reuse, reserve):
        """Keep successful crops and any running reads private to this analysis."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("The OCR crop limit must be a non-negative integer.")
        if type(reserve) is not int or reserve < 0:
            raise ValueError("The targeted OCR reserve must be a non-negative integer.")
        self.limit = limit
        self.reuse = reuse
        self.reserve = reserve
        self.requested = self.dispatched = self.reused = self.batches = 0
        self.engine_calls = self.normal_dispatched = 0
        self.adaptive_crops = 0
        self.normal_adaptive_crops = 0
        self.ocr_seconds = 0.0
        self.corrected = None
        self.capacity = MAX_CACHE_ENTRIES
        self.cache = OrderedDict()
        self.inflight = {}
        self.batch_hits = self.cache_hits = self.joined = 0
        self._targeted = False
        self._lock = Lock()
        self._admission = Lock() if limit is not None else nullcontext()

    @contextmanager
    def targeted(self):
        """Allow event-driven OCR to draw on the reserved part of the crop limit."""
        previous = self._targeted
        self._targeted = True
        try:
            yield
        finally:
            self._targeted = previous

    @contextmanager
    def request(self, count):
        """Classify requested crops as dispatched, reused or dropped."""
        # Only budgeted scopes require serial admission. Keep ordinary panel OCR parallel.
        with self._admission:
            with self._lock:
                self.requested += count
            yield

    def available(self, count):
        """Allow baseline work within its share and targeted work within the total."""
        if self.limit is None:
            return count
        remaining = self.limit - self.dispatched - self.adaptive_crops
        if not self._targeted:
            remaining = min(remaining, self.limit - self.reserve - self.normal_dispatched - self.normal_adaptive_crops)
        return max(0, min(count, remaining))

    def reserve_adaptive(self, count):
        """Charge corrected crops to the same global and targeted limits as originals."""
        with self._lock:
            admitted = self.available(count)
            self.adaptive_crops += admitted
            if not self._targeted:
                self.normal_adaptive_crops += admitted
            return admitted

    def engine_started(self):
        """Count backend launches, including Tesseract repairs in pool threads."""
        with self._lock:
            self.engine_calls += 1

    def dispatch(self, jobs, operation):
        """Time actual OCR work and charge each admitted crop once."""
        with self._lock:
            self.batches += 1
            self.dispatched += len(jobs)
            if not self._targeted:
                self.normal_dispatched += len(jobs)
        started = perf_counter()
        try:
            return operation(jobs)
        finally:
            with self._lock:
                self.ocr_seconds += perf_counter() - started

    def read_replacement(self, jobs, operation):
        """Preserve the replacement provider's merged output and apply the crop limit."""
        selected = jobs[:self.available(len(jobs))]
        if not selected:
            return {}, {}
        self.engine_started()
        return self.dispatch(selected, operation)

    def read_native(self, jobs, operation, options):
        """Return spatially unprojected readings in the same order as the request."""
        if not self.reuse:
            selected = jobs[:self.available(len(jobs))]
            if not selected:
                return [None] * len(jobs), {}
            lines, statuses = self.dispatch(selected, operation)
            return lines + [None] * (len(jobs) - len(selected)), statuses

        output = [None] * len(jobs)
        statuses = {}
        pending, repeats = self.select(jobs, options, output, statuses)
        if pending:
            self.read_selected(jobs, pending, operation, output, statuses)
        retry = self.resolve(repeats, output, statuses)
        retry = retry[:self.available(len(retry))]
        if retry:
            results, worked = self.dispatch([jobs[index] for index in retry], operation)
            merge_statuses(statuses, worked)
            for index, lines in zip(retry, results):
                output[index] = lines
        return output, statuses

    def select(self, jobs, options, output, statuses):
        """Claim each unseen crop once. Independent batches can still run concurrently."""
        pending, repeats = {}, []
        keys = [crop_key(job, options) for job in jobs]
        with self._lock:
            limit = self.available(len(jobs))
            for index, key in enumerate(keys):
                if key in self.cache:
                    lines, worked = self.cache[key]
                    self.cache.move_to_end(key)
                    output[index] = deepcopy(lines)
                    merge_statuses(statuses, worked)
                    self.reused += 1
                    self.cache_hits += 1
                elif key in self.inflight:
                    repeats.append((index, self.inflight[key], key in pending))
                elif len(pending) < limit:
                    # An unreadable path cannot represent any other crop.
                    if key is None:
                        key = object()
                    pending[key] = index
                    self.inflight[key] = Future()
        return pending, repeats

    def read_selected(self, jobs, pending, operation, output, statuses):
        """Publish before waiting on peers and release all waiters even on backend failure."""
        shared = {}
        try:
            results, worked = self.dispatch([jobs[i] for i in pending.values()], operation)
            merge_statuses(statuses, worked)
            for (key, index), lines in zip(pending.items(), results):
                output[index] = lines
                if isinstance(key, tuple) and self.can_reuse(lines, worked):
                    shared[key] = deepcopy(lines), dict(worked)
        finally:
            with self._lock:
                for key in pending:
                    entry = shared.get(key)
                    self.inflight.pop(key).set_result(entry)
                    if entry is not None:
                        self.remember(key, *entry)

    def resolve(self, repeats, output, statuses):
        """Give each duplicate its own result, retrying degraded reads independently."""
        retry = []
        for index, future, local in repeats:
            entry = future.result()
            if entry is None:
                retry.append(index)
                continue
            lines, worked = entry
            output[index] = deepcopy(lines)
            merge_statuses(statuses, worked)
            with self._lock:
                self.reused += 1
                if local:
                    self.batch_hits += 1
                else:
                    self.joined += 1
        return retry

    @staticmethod
    def can_reuse(lines, statuses):
        """Treat real empty reads as valid, excluding absent or degraded crops."""
        if not isinstance(lines, list) or not statuses or any(value != "ok" for value in statuses.values()):
            return False
        return all(isinstance(row, dict) and isinstance(row.get("text"), str) for row in lines)

    def remember(self, key, lines, statuses):
        """Retain only bounded entries with complete backend results."""
        if len(lines) > MAX_CACHE_LINES or sum(len(line.get("text", "")) for line in lines) > MAX_CACHE_TEXT:
            return
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        self.cache[key] = lines, statuses

    @property
    def dropped(self):
        """Count unserved crops after admission without maintaining a second counter."""
        return self.requested - self.dispatched - self.reused

    def summary(self):
        """Return measured OCR work without leaking crop content or file paths."""
        return {"requested": self.requested, "dispatched": self.dispatched, "reused": self.reused,
                "dropped": self.dropped,
                "batches": self.batches, "engineCalls": self.engine_calls,
                "ocrMs": round(self.ocr_seconds * 1000), "cacheEntries": len(self.cache),
                **({"adaptiveCrops": self.adaptive_crops} if self.adaptive_crops else {})}
