"""Coalesce compatible NanoDet views across sessions with one GPU owner."""
import json
from time import perf_counter

from voice_studio.vision.nano_service import Handler, LIMIT, SIDE, VIEW, _json, read_views

MAX_PACKET = 1 + LIMIT * (VIEW.size + SIDE * SIDE * 3)


class Session(Handler):
    """Own one client's temporal maps and counters while borrowing device weights."""

    def __init__(self, owner):
        """Allocate no new detector or GPU context for a new socket."""
        super().__init__(owner.weights, shared=owner)
        self.owner = owner

    def _begin(self, hybrid):
        """Assign process-wide session IDs and reset only this client's state."""
        self.number = self.owner.number
        self.preloaded = self.owner.preloaded
        self.coalesced_batches = self.max_group_clients = self.max_group_views = 0
        self.shared_forward_units = 0.
        info = json.loads(super()._begin(hybrid))
        self.owner.number = self.number
        return _json(dict(info, batching=True))

    def _end(self):
        """Report participation per request and a fractional share of each forward."""
        stats = json.loads(super()._end())
        return _json(dict(stats, coalesced_batches=self.coalesced_batches,
                          max_group_clients=self.max_group_clients,
                          max_group_views=self.max_group_views,
                          shared_forward_units=self.shared_forward_units))

    def record_group(self, clients, views):
        """Summing the shares of every client yields the number of device batches."""
        self.coalesced_batches += int(clients > 1)
        self.max_group_clients = max(self.max_group_clients, clients)
        self.max_group_views = max(self.max_group_views, views)
        self.shared_forward_units += 1 / clients


def cost(session, message):
    """Keep stateful calls separate and reserve slots only for full detector views."""
    if session.current is session.net and 1 <= message[0] <= LIMIT:
        return message[0]
    return 0


def dispatch(requests):
    """Normalize admitted views into adjacent slots, then restore wire order."""
    first, packet = requests[0]
    if not cost(first, packet):
        if packet == b"warm":
            return [first.owner(packet)]
        reply = first(packet)
        if 1 <= packet[0] <= LIMIT:
            first.record_group(1, packet[0])
        return [reply]

    replies = [None] * len(requests)
    ranges = []
    scores = []
    for index, (session, payload) in enumerate(requests):
        start = len(scores)
        try:
            _, thresholds = read_views(payload, session.scratch, first.buffer[start:])
        except ValueError:
            # Reuse any partially written slots. Never return another session's rows.
            continue
        scores.extend(thresholds)
        ranges.append((index, session, start, len(scores)))
    if not ranges:
        return replies

    started = perf_counter()
    packed = first.net.packed(first.buffer[:len(scores)])
    rows = first.outputs.decode(packed, scores)
    elapsed = (perf_counter() - started) * 1000
    if len(rows) != len(scores):
        raise ValueError("Unexpected detector output size")
    for index, session, start, stop in ranges:
        replies[index] = _json(rows[start:stop])
        session.frames += stop - start
        session.batches += 1
        session.gpu_ms += elapsed
        session.record_group(len(ranges), len(scores))
    return replies


def run_batched(directory, owner, idle):
    """Share at most eight views and wait at most 1 ms for another client."""
    from ag_container.resident_batch import serve_batched
    serve_batched(directory, dispatch, new_session=lambda: Session(owner), cost=cost,
                  capacity=LIMIT, max_clients=8, max_bytes=MAX_PACKET, idle_seconds=idle)
