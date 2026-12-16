"""Keep bounded work in flight across Metal, CPU heads and ordered scene processing."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from time import perf_counter_ns

from voice_studio.vision.scene_objects import SIDE, DetectorInputScratch, resize_view
from voice_studio.vision.temporal_nano import eligible


class PrefixLane:
    """Own GPU history and rotate normalized input buffers for OpenCV retries."""

    def __init__(self, encoder, depth):
        """Keep ordered prefix state independent of consumer-side logits and tracking."""
        self.encoder = encoder
        self.slots = [DetectorInputScratch() for _ in range(depth + 1)]
        self.slot = 0
        self.previous = None

    def encode(self, image, sample, index):
        """Break reuse on cuts, clock gaps, shape changes and protected frames."""
        if image is None:
            self.previous = None
            return None
        stamp, shot = sample["timeMs"], sample["shot"]
        view = resize_view(image)
        reset = self.previous is None
        if not reset:
            prior, last, shape, previous_index = self.previous
            # The ordinary loader skips supplemental-only rows.
            reset = (index != previous_index + 1 or prior != shot or
                     not 0 < stamp - last <= 500 or view.shape != shape)
        if reset:
            self.encoder.reset()
        self.previous = shot, stamp, view.shape, index
        height, width = view.shape[:2]
        scratch = self.slots[self.slot]
        self.slot = (self.slot + 1) % len(self.slots)
        data = scratch.prepare(view, (SIDE-width)//2, (SIDE-height)//2)
        features = self.encoder.encode(data)
        return reset, view, data, features, self.encoder.last_mode


def pipeline(stream, samples, tiled_shots, lane, detector, route, width):
    """Use at most two ORT workers. Only the consumer touches the live detector."""
    depth = 2 if width >= 4 else 1
    route.counts["queue_depth"] = depth
    prefix = PrefixLane(route.encoder, depth)
    context = copy_context()

    def advance(enabled):
        """Keep the existing batch queue and its context-local JPEG pool on one worker."""
        entry = next(stream, None)
        if entry is None:
            return None
        index, _, _, image, _ = entry
        prepared = lane.prepared
        lane.prepared = []
        sample = samples[index]
        encoded = tail = None
        if enabled:
            try:
                encoded = prefix.encode(image if eligible(sample, tiled_shots) else None, sample, index)
                # ORT reads an immutable frontier. Do not run a speculative tail on
                # exact repeats, which can reuse the last verified logits.
                if encoded is not None and encoded[-1] != "repeat":
                    tail = tails.submit(route.encoder.heads, encoded[3])
            except Exception as exc:
                # Keep the source frame even if the provider failed mid-dispatch.
                encoded = exc
        return entry, prepared, encoded, tail

    try:
        with (
            ThreadPoolExecutor(max_workers=depth, thread_name_prefix="nano-tail") as tails,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="nano-prefix") as pool,
        ):
            # One ordered encoder owns all mutable GPU maps. Decode each result
            # before its input slot can be recycled, even if later tails finish first.
            pending = deque(pool.submit(context.run, advance, True) for _ in range(depth))
            while pending:
                start = perf_counter_ns()
                result = pending.popleft().result()
                if result is None:
                    break
                received = perf_counter_ns()
                route.counts["queue_wait_ns"] += received - start
                (index, row, path, image, _), prepared, encoded, tail = result
                detector.prepared = prepared
                detector.model_runs += len(prepared)
                if isinstance(encoded, Exception):
                    route.reject(detector, encoded)
                pending.append(pool.submit(context.run, advance, not route.disabled))
                if not route.disabled and encoded is not None:
                    reset, view, data, features, mode = encoded
                    if reset:
                        route.anchor = route.last_heads = None
                    try:
                        if tail is not None:
                            route.counts["queued_tails"] += 1
                        route.publish(detector, samples[index], view, data, features, mode, tail)
                    except Exception as exc:
                        route.reject(detector, exc)
                # Wall time counts only blocking and decoding, not hidden prefetch work.
                finished = perf_counter_ns()
                route.counts["queue_consumer_ns"] += finished - received
                yield index, row, path, image, (finished - start) / 1e9
    finally:
        detector.prepared = []
        context.run(stream.close)
