"""Bounded admission and payload-free progress for trusted resident workers."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from threading import Condition
from time import monotonic
from uuid import uuid4


@dataclass(eq=False)
class _Ticket:
    """An opaque process-local handle, with no reference to a request or its result."""
    number: int
    queued: float
    started: float | None = None


class BusyError(RuntimeError):
    """The owner must reject this request before inference starts."""


class ObservedQueue:
    """Track one bounded worker epoch, including queued jobs and aggregate service times.

    AGC1 owns dispatch order for batched handlers. For synchronous single-owner
    handlers use slot() to perform FIFO admission on the caller's own thread.
    A publisher must be a short, non-reentrant operation on trusted metadata.
    """

    def __init__(self, capacity, publish=None):
        """Set the maximum number of unfinished requests, including active ones."""
        if type(capacity) is not int or not 1 <= capacity <= 1024:
            raise ValueError("Invalid queue capacity")
        self.capacity = capacity
        self._changed = Condition()
        self._waiting = deque()
        self._running = set()
        self._epoch = uuid4().hex
        self._publish = publish
        self._counts = dict(accepted=0, completed=0, failed=0, cancelled=0, expired=0, rejected=0)
        self._wait = self._work = 0.
        self._last = None
        self._publish_errors = 0

    def snapshot(self):
        """Copy only numeric counters, generated IDs and a fixed state vocabulary."""
        with self._changed:
            waiting = [item.number for item in self._waiting]
            active = sorted(item.number for item in self._running)
            return dict(workerId=self._epoch, capacity=self.capacity, **self._counts,
                        waitingIds=waiting, runningIds=active, publishErrors=self._publish_errors,
                        queued=len(self._waiting), running=len(self._running),
                        queueMs=round(self._wait * 1000, 3), computeMs=round(self._work * 1000, 3),
                        last=dict(self._last) if self._last else None)

    def _update(self):
        """Wake waiters even if reporting fails. Never repeat work for telemetry."""
        self._changed.notify_all()
        if self._publish is not None:
            try:
                self._publish(self.snapshot())
            except Exception:
                # A failed observer cannot invalidate a completed take.
                self._publish_errors += 1

    def _submit(self):
        """Reserve space before the executor can see this request."""
        with self._changed:
            if len(self._waiting) + len(self._running) >= self.capacity:
                self._counts["rejected"] += 1
                self._update()
                raise BusyError("Resident queue full")
            self._counts["accepted"] += 1
            ticket = _Ticket(self._counts["accepted"], monotonic())
            self._waiting.append(ticket)
            self._update()
            return ticket

    def _start(self, ticket):
        """Mark actual handler entry, excluding time waiting for a batch."""
        with self._changed:
            self._waiting.remove(ticket)
            ticket.started = monotonic()
            self._running.add(ticket)
            self._update()

    def _finish(self, ticket, state):
        """Release one reservation exactly once, including cancellation before start."""
        with self._changed:
            end = monotonic()
            if ticket.started is None:
                self._waiting.remove(ticket)
                elapsed = 0.
            else:
                self._running.remove(ticket)
                elapsed = end - ticket.started
            wait = (ticket.started or end) - ticket.queued
            self._wait += wait
            self._work += elapsed
            self._counts[state] += 1
            self._last = dict(requestId=ticket.number, state=state, queueMs=round(wait * 1000, 3),
                              computeMs=round(elapsed * 1000, 3))
            self._update()

    @contextmanager
    def slot(self, deadline, check=None):
        """Serialize a synchronous worker without losing thread-local cancellation."""
        if not isfinite(deadline):
            raise ValueError("Expected a finite monotonic deadline")
        ticket = self._submit()
        state = "cancelled"
        try:
            while True:
                if check is not None:
                    check()
                with self._changed:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        state = "expired"
                        raise TimeoutError("Expired in resident queue")
                    if not self._running and self._waiting[0] is ticket:
                        self._start(ticket)
                        break
                    self._changed.wait(min(remaining, .1))
            state = "failed"
            yield
            state = "completed"
        finally:
            self._finish(ticket, state)


def serve_observed(directory, handler, *, cost, capacity, max_clients, publish,
                   serial=False, **limits):
    """Run a dict-session AGC1 worker. Only validated packets get a ticket.

    A serial iterator computes one result per next(). A tensor or crop batch
    computes all rows together. Times for those rows overlap by design.
    """
    from .resident import MAX_BYTES
    from .resident_batch import serve_batched

    queue = ObservedQueue(max_clients, publish)
    key = object()

    def admit(session, packet):
        """Let the model validate cost before registering a new request."""
        units = cost(session, packet)
        if type(units) is not int or not 0 <= units <= capacity:
            raise ValueError("Invalid resident request cost")
        session[key] = queue._submit()
        return units

    def dispatch(group):
        """Track execution, closing unfinished tickets on malformed or interrupted batches."""
        pending = deque(session.pop(key) for session, _ in group)
        try:
            if serial:
                answers = iter(handler(group))
            else:
                for ticket in pending:
                    queue._start(ticket)
                rows = handler(group)
                if not isinstance(rows, list) or len(rows) != len(group):
                    raise ValueError("Misaligned resident batch")
                answers = iter(rows)
            while pending:
                ticket = pending[0]
                if serial:
                    queue._start(ticket)
                answer = next(answers, None)
                valid = type(answer) is bytes and 0 < len(answer) <= MAX_BYTES
                queue._finish(pending.popleft(), "completed" if valid else "failed")
                yield answer
            if serial and next(answers, key) is not key:
                raise ValueError("Too many resident responses")
        finally:
            for ticket in pending:
                queue._finish(ticket, "failed")

    serve_batched(directory, dispatch, cost=admit, capacity=capacity, new_session=dict,
                  max_clients=max_clients, stream_replies=True, **limits)
