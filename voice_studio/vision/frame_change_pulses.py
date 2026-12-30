"""Keep short returns through native decoding, cut reconciliation and crop selection."""

from collections import defaultdict, deque

from voice_studio.vision.frame_change_events import overlap
from voice_studio.vision.short_pulse import detect, local_transitions


PULSE_BASIS = "short-pulse"
MAX_PULSE_MS = 85
TRANSITION_BASIS = "short-transition"
MAX_PRIORITY_REGIONS = 64


def holds_two_frames(box, first, second, following):
    """Require a quiet second sample and an observed edit at the next boundary."""
    import cv2

    height, width = first.shape[:2]
    x, y, w, h = box
    # Include the adjacent cursor position without inspecting unrelated panels.
    left, right = max(0, round((x - h) * width)), round((x + w + h) * width)
    top, bottom = max(0, round(y * height) - 2), round((y + h) * height) + 2
    area = (slice(top, bottom), slice(left, right))
    if cv2.norm(first[area], second[area], cv2.NORM_INF) > 24:
        return False
    diff = cv2.absdiff(second[area], following[area])
    quiet = cv2.inRange(diff, (0, 0, 0), (54, 54, 54))
    return quiet.size - cv2.countNonZero(quiet) >= 8


class PulseScan:
    """Measure one- and two-frame excursions before FFmpeg finishes the clock file."""

    def __init__(self, limit, *, transitions=False):
        """Bound pending pixel evidence independently of regular change sampling."""
        self.history = deque(maxlen=3)
        self.pending = []
        self.transitions = [] if transitions else None
        self.dropped_transitions = 0
        self.limit = limit
        self.dropped = 0

    def observe(self, rgb, index):
        """Retain BGR copies because the decoder reuses RGB buffers after two frames."""
        import cv2

        after = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for length in (1, 2):
            if len(self.history) <= length:
                break
            before = self.history[-length - 1]
            # Only pixel evidence is available here. Apply the real PTS limit in rows().
            hits = detect(before, self.history[-length], after, MAX_PULSE_MS)
            if hits and length == 2:
                second = detect(before, self.history[-1], after, MAX_PULSE_MS)
                hits = [hit for hit in hits if any(overlap(hit["box"], item["box"]) >= .55
                                                    for item in second)]
            if hits:
                self.pending.append((index - length, index, hits))
                if len(self.pending) >= self.limit:
                    self.dropped += sum(len(entry[2]) for entry in self.pending[1::2])
                    del self.pending[1::2]
        if self.transitions is not None and self.history:
            # Only the last two entries could have started two frames ago.
            for first, pending in reversed(self.transitions[-2:]):
                if first == index - 2:
                    for edit in pending:
                        if holds_two_frames(edit["box"], self.history[-2], self.history[-1], after):
                            edit["changeFrames"] = 2
            edits = local_transitions(self.history[-1], after)
            if edits:
                self.transitions.append((index, edits))
                if len(self.transitions) >= self.limit:
                    self.dropped_transitions += sum(len(items) for _, items in self.transitions[1::2])
                    del self.transitions[1::2]
        self.history.append(after)

    def transition_rows(self, frames, cuts):
        """Report a changed frame only for its own display interval within a shot."""
        boundaries = set(cuts)
        for first, edits in self.transitions:
            if first + 1 >= len(frames) or first in boundaries or first + 1 in boundaries:
                continue
            before, previous = frames[first - 1]
            source, start = frames[first]
            _, end = frames[first + 1]
            if not 0 <= previous < start < end or end - start > MAX_PULSE_MS:
                continue
            regions = []
            for edit in edits:
                length = edit.get("changeFrames", 1)
                if length == 2:
                    later = first + 2
                    if (later in boundaries or later >= len(frames)
                            or not end < frames[later][1] <= start + MAX_PULSE_MS):
                        length = 1
                boundary, stop = frames[first + length]
                regions.append({**edit, "changeFrames": length, "detectionBasis": TRANSITION_BASIS,
                                "beforeSourceFrame": before, "nextSourceFrame": boundary,
                                "changeDurationMs": stop - start})
            yield {"sourceFrame": source, "startMs": start, "endMs": end, "regions": regions}

    def rows(self, frames, cuts):
        """Require distinct increasing timestamps and a return in the same native shot."""
        boundaries = set(cuts)
        for first, after, hits in self.pending:
            if any(i in boundaries or frames[i][1] <= frames[i - 1][1] for i in range(first, after + 1)):
                continue
            source, start = frames[first]
            returned, end = frames[after]
            if start < 0 or end - start > MAX_PULSE_MS:
                continue
            regions = []
            for hit in hits:
                regions.append({"box": hit["box"], "changedPixels": hit["changedPixels"],
                                "detectionBasis": PULSE_BASIS, "pulseScore": hit["score"],
                                "pulseFrames": after - first, "pulseDurationMs": end - start,
                                "beforeSourceFrame": frames[first - 1][0], "returnSourceFrame": returned})
            # The crop itself witnesses only the first visible frame.
            yield {"sourceFrame": source, "startMs": start, "endMs": frames[first + 1][1], "regions": regions}


def priority_score(region):
    """Prefer returns, then two-frame edits with a witnessed following change."""
    if "pulseScore" in region:
        return 2 + region["pulseScore"]
    bonus = 1 if region.get("changeFrames") == 2 else 0
    return bonus + region.get("changeScore", 0)


def prioritize_pulses(report, frame_indices, cuts, frame_limit, region_limit):
    """Promote pulse evidence within the row caps after editor cuts are known."""
    pulses = defaultdict(list)
    for row in report.pop("pulseRows"):
        first = frame_indices[row["sourceFrame"]]
        length = row["regions"][0]["pulseFrames"]
        if any(i in cuts for i in range(first, first + length + 1)):
            continue
        pulses[row["startMs"] // 1000].append(row)
    if "transitionRows" in report:
        report["transitionRegions"] = 0
        for row in report.pop("transitionRows"):
            first = frame_indices[row["sourceFrame"]]
            if first in cuts or first + 1 in cuts:
                continue
            if first + 2 in cuts:
                row["regions"] = [item for item in row["regions"] if item["changeFrames"] == 1]
            if row["regions"]:
                pulses[row["startMs"] // 1000].append(row)
    report["pulseRegions"] = 0
    if not pulses:
        return
    regular = defaultdict(list)
    for row in report["rows"]:
        regular[row["startMs"] // 1000].append(row)
    merged = []
    for second in sorted(regular.keys() | pulses.keys()):
        if second not in pulses:
            merged.extend(regular[second])
            continue
        priority = by_source_frame(pulses[second])
        ranked = sorted(priority.values(), key=lambda row: priority_score(row["regions"][0]), reverse=True)
        selected = ranked[:frame_limit]
        for position, row in enumerate(ranked):
            for index, region in enumerate(row["regions"]):
                kind = "Pulse" if "pulseScore" in region else "Transition"
                if position >= frame_limit or index >= region_limit:
                    report[f"dropped{kind}Regions"] += 1
                else:
                    report[f"{kind.lower()}Regions"] += 1
        baseline = {row["sourceFrame"]: row for row in regular[second]}
        for row in selected:
            merge_regions(row, baseline.get(row["sourceFrame"]), region_limit)
        others = [row for source, row in baseline.items() if source not in priority]
        selected.extend(others[:frame_limit - len(selected)])
        report["omittedFrames"] += len(ranked) + len(others) - len(selected)
        merged.extend(sorted(selected, key=lambda row: row["startMs"]))
    report["rows"] = merged


def by_source_frame(rows):
    """Combine simultaneous appearances whose return frames may differ."""
    priority = {}
    for row in rows:
        source = row["sourceFrame"]
        if source not in priority:
            priority[source] = {**row, "regions": []}
        regions = priority[source]["regions"]
        for region in row["regions"]:
            if "changeScore" in region and any(overlap(region["box"], old["box"]) >= .4 for old in regions):
                continue
            regions.append(region)
    for row in priority.values():
        row["regions"].sort(key=priority_score, reverse=True)
    return priority


def merge_regions(row, old, limit):
    """Retain different baseline regions and remap only their original event links."""
    regions = row["regions"][:limit]
    row["regions"] = regions
    if not old:
        return
    positions = {}
    for index, region in enumerate(old["regions"]):
        if len(regions) == limit:
            break
        if any(overlap(region["box"], kept["box"]) >= .55 for kept in regions):
            continue
        positions[index] = len(regions)
        regions.append(region)
    for witness in old.get("eventWitnesses", ()):
        if witness["index"] in positions:
            row.setdefault("eventWitnesses", []).append({**witness, "index": positions[witness["index"]]})
