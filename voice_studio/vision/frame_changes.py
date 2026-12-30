"""Measure bounded pixel-change candidates before selecting OCR and object frames."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Timer
from time import perf_counter

from voice_studio.vision import track_ocr
from voice_studio.vision.frame_change_events import EVENT_SAMPLING, REFERENCE_SAMPLING


MOD_ID = "builtin.frame-changes"
CAPABILITY = "vision.frame-changes"
BASIS = "tile-difference"
GRAPHIC_BASIS = "overlay-persistence"
MIN_GRAPHIC_MS = 420
SIDE = 320
TILE = 16
MAX_REGIONS = 4
MAX_FRAMES_PER_SECOND = 8
MAX_PENDING_FRAMES = 16384
MAX_SUPPLEMENTAL_FRAMES = 4096
MAX_OBJECT_FRAMES_PER_SECOND = 4
MAX_OBJECT_REGIONS = 2
MAX_RECOGNITION_REGIONS = 64
REFERENCE_WARMUP_FRAMES = 3
GLOBAL_FRACTION = .32
TIMEOUT = 480


def assist_settings():
    """Read the captured frame-change mod settings only for its assist mode."""
    from voice_studio.mod_runtime import current_snapshot

    record = current_snapshot().to_wire()["mods"].get(MOD_ID, {})
    settings = record.get("settings", {})
    return settings if record.get("enabled") and settings.get("mode") == "assist" else {}


def run_scan(inputs, folder, clock_filter, settings):
    """Reuse the vision interpreter for one scan; return only bounded measurements."""
    from voice_studio.vision.video_revolver import VISION, run_worker

    request = Path(folder) / "change-scan.json"
    options = {"inputs": inputs, "clockFilter": clock_filter,
               "threshold": settings["pixelThreshold"], "mode": settings["mode"],
               "adaptiveThreshold": settings.get("adaptiveThreshold", False),
               "compensateCamera": settings.get("compensateCamera", False),
               "sampling": settings.get("sampling", "baseline")}
    if os.environ.get("AC20_FLASH") == "1" or ("AC20_FLASH" not in os.environ and track_ocr.enabled()):
        options["shortPulses"] = True
        if track_ocr.enabled():
            options["shortTransitions"] = True
    request.write_text(json.dumps(options), encoding="utf-8")
    result = run_worker("voice_studio.vision.frame_changes", [request], [VISION], timeout=TIMEOUT + 15)
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise ValueError("Frame change worker returned no completed scan")
    return {**result, "mode": settings["mode"]}


def changed_regions(previous, current, threshold, *, adaptive=False, camera=None):
    """Return local boxes for a pair or None for a broad change."""
    regions, _ = compare_frames(previous, current, threshold, adaptive=adaptive, camera=camera)
    return regions


def compare_frames(previous, current, threshold, *, adaptive=False, camera=None, scratch=None):
    """Measure a frame pair and indicate whether the result came from a fallback."""
    from voice_studio.vision.frame_change_motion import adaptive_quiet_pixels, quiet_pixels

    difference = scratch.difference if scratch is not None else None
    output = scratch.quiet if scratch is not None else None
    quiet = quiet_pixels(previous, current, threshold, difference=difference, output=output)
    regions = regions_from_mask(quiet, scratch=scratch)
    if regions:
        return regions, False
    if camera is not None:
        aligned = camera.quiet_mask(previous, current, threshold, quiet)
        if aligned is not quiet:
            return regions_from_mask(aligned, scratch=scratch), True
    if adaptive:
        expanded = regions_from_mask(adaptive_quiet_pixels(previous, current, threshold), scratch=scratch)
        if expanded:
            return expanded, True
    return regions, False


class FrameChangeScratch:
    """Reuse raster and tile outputs for one worker scan and its component extraction."""

    def __init__(self):
        """Allocate fixed storage for the scan raster and its largest component."""
        import numpy as np

        self.difference = np.empty((SIDE, SIDE, 3), dtype=np.uint8)
        self.quiet = np.empty((SIDE, SIDE), dtype=np.uint8)
        self.changed = np.empty_like(self.quiet)
        self.tile_pixels = SIDE // TILE
        shape = (self.tile_pixels, self.tile_pixels)
        self.tile_view = self.changed.reshape(self.tile_pixels, TILE, self.tile_pixels, TILE)
        self.tile_sums = np.empty(shape, dtype=np.uint16)
        self.activity = np.empty(shape, dtype=np.uint8)
        self.labels = np.empty(shape, dtype=np.int32)
        self.component_tiles = np.empty(self.tile_pixels ** 2, dtype=np.uint8)
        self.component_pixels = np.empty(SIDE * SIDE, dtype=np.uint8)

    def components(self, quiet):
        """Yield exact pixel boxes and counts for connected changed tiles."""
        import cv2
        import numpy as np

        cv2.inRange(quiet, 0, 0, dst=self.changed)
        # A complete 16×16 tile of changed pixels sums to 65,280.
        np.sum(self.tile_view, axis=(1, 3), dtype=np.uint16, out=self.tile_sums)
        cv2.inRange(self.tile_sums, 5 * 255, 65_535, dst=self.activity)
        if not cv2.countNonZero(self.activity):
            return
        _, _, stats, _ = cv2.connectedComponentsWithStats(self.activity, labels=self.labels, connectivity=8)
        for label, (left, top, width, height, _) in enumerate(stats[1:], start=1):
            x, y = int(left) * TILE, int(top) * TILE
            columns, rows = int(width) * TILE, int(height) * TILE
            selected = self.component_tiles[:width * height].reshape(height, width)
            area = self.component_pixels[:columns * rows].reshape(rows, columns)
            cv2.inRange(self.labels[top:top + height, left:left + width], label, label, dst=selected)
            cv2.resize(selected, (columns, rows), dst=area, interpolation=cv2.INTER_NEAREST)
            cv2.bitwise_and(self.changed[y:y + rows, x:x + columns], area, dst=area)
            changed = cv2.countNonZero(area)
            if changed:
                dx, dy, w, h = cv2.boundingRect(area)
                yield x + dx, y + dy, w, h, changed


def regions_from_mask(quiet, *, scratch=None):
    """Merge neighboring changed cells and return tight normalized pixel bounds."""
    import cv2

    changed = SIDE * SIDE - cv2.countNonZero(quiet)
    if changed >= SIDE * SIDE * GLOBAL_FRACTION:
        return None
    if changed < 5:
        return []
    if scratch is None:
        scratch = FrameChangeScratch()
    regions = []
    for x, y, w, h, changed in scratch.components(quiet):
        if w * h > SIDE * SIDE * GLOBAL_FRACTION:
            continue
        regions.append({"box": [round(value / SIDE, 5) for value in (x, y, w, h)],
                        "changedPixels": changed})
    regions.sort(key=lambda item: -item["changedPixels"])
    return regions[:MAX_REGIONS]


def _read_frame(stream, target):
    """Fill one RGB buffer, accepting EOF only between complete frames."""
    offset = stream.readinto(target)
    if not offset:
        return False
    while offset < len(target):
        received = stream.readinto(target[offset:])
        if not received:
            raise ValueError("Incomplete video pixel frame")
        offset += received
    return True


def _rgb_frames(stream):
    """Lease an RGB raster through adjacent comparison and its graphic history window."""
    import numpy as np

    from voice_studio.vision.frame_graphics import HISTORY_SIZE, SAMPLE_STEP

    # The incoming graphic sample is compared with all eight retained samples.
    # An extra slot keeps its write separate from the oldest live sample.
    sample_slots = HISTORY_SIZE + 1
    rasters = np.empty((sample_slots + 2, SIDE, SIDE, 3), dtype=np.uint8)
    slots = tuple((raster, memoryview(raster).cast("B")) for raster in rasters)
    for ordinal in count():
        if ordinal % SAMPLE_STEP:
            index = sample_slots + ordinal % 2
        else:
            index = (ordinal // SAMPLE_STEP) % sample_slots
        raster, target = slots[index]
        if not _read_frame(stream, target):
            return
        yield raster


def scan_pixels(process, threshold, graphics, *, adaptive=False, camera=None, event_sampling=False,
                reference=None, adjacent_samples=None, color_samples=None, pulses=None):
    """Compare consecutive frames and retain a small, time-distributed set per source second.

    Read FFmpeg's clock in a separate pass after decoding. Full frames stay
    inside the bounded raster pool for adjacent pairs and graphic history.
    Compact pending candidates on long inputs when the metadata budget fills.
    """
    from voice_studio.vision.frame_change_events import pixel_signatures
    from voice_studio.vision.spatial_color import local_chroma_mask
    if reference is not None:
        from voice_studio.vision.frame_change_reference import mark_reference_regions, merge_reference_regions

    samples = []
    supplemental = []
    previous = None
    wide = 0
    frame_count = dropped = 0
    scratch = FrameChangeScratch()
    for current in _rgb_frames(process.stdout):
        graphics.observe(current, frame_count)
        if pulses is not None:
            pulses.observe(current, frame_count)
        if previous is not None:
            regions, is_supplemental = compare_frames(
                previous, current, threshold, adaptive=adaptive, camera=camera, scratch=scratch,
            )
            if color_samples is not None and regions == []:
                mask = local_chroma_mask(previous, current, threshold, scratch.difference)
                if mask is not None and (color_regions := regions_from_mask(mask, scratch=scratch)):
                    color_samples.append((frame_count, color_regions))
                    if len(color_samples) >= MAX_SUPPLEMENTAL_FRAMES:
                        del color_samples[1::2]
            if adjacent_samples is not None and regions and not is_supplemental:
                adjacent_samples.append((frame_count, regions))
                if len(adjacent_samples) >= MAX_PENDING_FRAMES:
                    del adjacent_samples[1::2]
            if reference is not None:
                mask = reference.observe(previous, current, broad=regions is None)
                stable = regions_from_mask(mask, scratch=scratch) if mask is not None else None
                if stable:
                    mark_reference_regions(current, stable)
                    regions = merge_reference_regions(regions, stable, MAX_REGIONS)
                    is_supplemental = False
            if regions is None:
                wide += 1
            elif regions:
                target = supplemental if is_supplemental else samples
                limit = MAX_SUPPLEMENTAL_FRAMES if is_supplemental else MAX_PENDING_FRAMES
                if event_sampling and not is_supplemental:
                    target.append((frame_count, regions, pixel_signatures(previous, current, regions)))
                else:
                    target.append((frame_count, regions))
                if len(target) >= limit:
                    dropped += len(target) // 2
                    del target[1::2]
        previous = current
        frame_count += 1
    return samples, supplemental, wide, frame_count, dropped


def clock_rows(samples, frames, cuts):
    """Attach source frame intervals without admitting cut pairs or duplicate timestamps."""
    cut_frames = set(cuts)
    last_stamp = None
    for sample in samples:
        index, regions = sample[:2]
        if index in cut_frames or not 0 < index < len(frames):
            continue
        source_frame, stamp = frames[index]
        if index + 1 < len(frames):
            end = frames[index + 1][1]
        else:
            end = stamp + max(1, stamp - frames[index - 1][1])
        if stamp < 0 or end <= stamp or stamp == last_stamp:
            continue
        last_stamp = stamp
        row = {"sourceFrame": source_frame, "startMs": stamp, "endMs": end, "regions": regions}
        if len(sample) > 2:
            row["_pixelSignatures"] = sample[2]
        yield row


def bound_samples(samples, frames, cuts, *, for_objects=False):
    """Keep first, last and evenly spaced witnesses in each second without crossing a cut."""
    return bound_rows(clock_rows(samples, frames, cuts), for_objects=for_objects)


def reference_cut_guard(rows, frames, cuts):
    """Keep adjacent observations but discard reference-only witnesses near a cut."""
    blocked = {frames[index][0] for cut in cuts
               for index in range(cut, min(len(frames), cut + REFERENCE_WARMUP_FRAMES + 1))}
    invalid = set()
    kept = []
    for row in rows:
        if row["sourceFrame"] not in blocked:
            kept.append(row)
            continue
        indices = [index for index, region in enumerate(row["regions"]) if not region.get("referenceOnly")]
        positions = {before: after for after, before in enumerate(indices)}
        witnesses = []
        for item in row.get("eventWitnesses", ()):
            if item["index"] in positions:
                witnesses.append({**item, "index": positions[item["index"]]})
            else:
                invalid.add(item["eventId"])
        if not indices:
            continue
        regions = [{key: value for key, value in row["regions"][index].items()
                    if key not in ("detectionBasis", "sharpness")} for index in indices]
        revised = {**row, "regions": regions}
        if "_pixelSignatures" in row:
            revised["_pixelSignatures"] = [row["_pixelSignatures"][index] for index in indices]
        if "eventWitnesses" in row:
            revised["eventWitnesses"] = witnesses
        kept.append(revised)
    if invalid:
        for row in kept:
            if "eventWitnesses" in row:
                row["eventWitnesses"] = [item for item in row["eventWitnesses"] if item["eventId"] not in invalid]
    return kept, invalid


def bound_rows(dense_rows, *, for_objects=False, event_sampling=False, stable_reference=False):
    """Thin one dense source-clock stream without increasing the existing per-second cap."""
    from voice_studio.vision.frame_change_events import prefer_witness_rows
    from voice_studio.vision.scene_sampling import evenly_spaced

    buckets = defaultdict(list)
    for row in dense_rows:
        buckets[row["startMs"] // 1000].append(row)
    rows = []
    omitted = 0
    for bucket in buckets.values():
        if event_sampling:
            limit = MAX_OBJECT_FRAMES_PER_SECOND if for_objects else MAX_FRAMES_PER_SECOND
            if stable_reference:
                anchors = evenly_spaced(bucket, limit // 2)
                anchored = {row["sourceFrame"] for row in anchors}
                free = [row for row in bucket if row["sourceFrame"] not in anchored]
                witnesses = prefer_witness_rows(free, limit - len(anchors))
                kept = sorted([*anchors, *witnesses], key=lambda row: row["startMs"])
            else:
                kept = prefer_witness_rows(bucket, limit)
        elif for_objects:
            # Select adjacent candidate pairs from the original clock, before thinning.
            starts = range(0, max(1, len(bucket) - 1), 2)
            pairs = [bucket[index:index + 2] for index in starts]
            if len(bucket) > 2 and len(bucket) % 2:
                pairs.append(bucket[-2:])
            selected = evenly_spaced(pairs, MAX_OBJECT_FRAMES_PER_SECOND // 2)
            kept = list({row["sourceFrame"]: row for pair in selected for row in pair}.values())
        else:
            kept = evenly_spaced(bucket, MAX_FRAMES_PER_SECOND)
        rows.extend(kept)
        omitted += len(bucket) - len(kept)
    return rows, omitted


def fill_supplemental_rows(rows, supplemental):
    """Use free per-second slots for fallback results while retaining the fixed sample set."""
    from voice_studio.vision.scene_sampling import evenly_spaced

    counts = defaultdict(int)
    baseline_stamps = set()
    for row in rows:
        stamp = row["startMs"]
        baseline_stamps.add(stamp)
        counts[stamp // 1000] += 1
    buckets = defaultdict(list)
    for row in supplemental:
        stamp = row["startMs"]
        if stamp not in baseline_stamps:
            buckets[stamp // 1000].append(row)
    extra = []
    for second, bucket in buckets.items():
        available = MAX_FRAMES_PER_SECOND - counts[second]
        if available > 0:
            extra.extend({**row, "supplemental": True} for row in evenly_spaced(bucket, available))
    return sorted(rows + extra, key=lambda row: row["startMs"]), len(supplemental) - len(extra)


def fill_color_slots(rows, candidates):
    """Reserve at most one existing object slot for a distinct local colour change."""
    from voice_studio.vision.frame_change_events import overlap

    baseline = defaultdict(list)
    for row in rows:
        baseline[row["startMs"] // 1000].append(row)
    extra = []
    used = set()
    for row in candidates:
        second = row["startMs"] // 1000
        if second in used:
            continue
        bucket = baseline[second]
        if any(primary["sourceFrame"] == row["sourceFrame"] or abs(primary["startMs"] - row["startMs"]) <= 80
               and any(overlap(a["box"], b["box"]) >= .55 for a in primary["regions"] for b in row["regions"])
               for primary in bucket):
            continue
        if len(bucket) >= MAX_OBJECT_FRAMES_PER_SECOND:
            # Preserve the other checks and replace the weakest optional region witness.
            weakest = min(bucket, key=lambda item: max(region["changedPixels"] for region in item["regions"]))
            bucket.remove(weakest)
        extra.append(row)
        used.add(second)
    return [row for bucket in baseline.values() for row in bucket], extra


def measure(request):
    """Decode one shared clock and RGB stream, timing out the owned FFmpeg subprocess."""
    import cv2
    from voice_studio.vision.frame_change_events import group_events
    from voice_studio.vision.frame_change_motion import CameraCompensator
    from voice_studio.vision.frame_graphics import GraphicTracker
    from voice_studio.vision.spatial_color import color_grid_enabled
    from voice_studio.vision.scene.clock import read_frame_clock

    cv2.setNumThreads(1)
    folder = request.parent
    options = json.loads(request.read_text(encoding="utf-8"))
    started = perf_counter()
    filters = (f"[0:V:0]split=2[time][local];[time]{options['clockFilter']}[clock];"
               f"[local]scale={SIDE}:{SIDE},format=rgb24[pixels]")
    command = ["ffmpeg", "-nostdin", "-v", "error", *options["inputs"],
               "-filter_complex_threads", "2", "-filter_complex", filters,
               "-map", "[clock]", "-an", "-sn", "-f", "null", "-",
               "-map", "[pixels]", "-an", "-sn", "-pix_fmt", "rgb24", "-threads:v", "1",
               "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
    graphics = GraphicTracker()
    adaptive = options.get("adaptiveThreshold", False)
    camera = CameraCompensator() if options.get("compensateCamera") else None
    sampling = options.get("sampling", "baseline")
    event_sampling = sampling in EVENT_SAMPLING
    wants_objects = options["mode"] in ("objects", "assist")
    pulses = None
    if wants_objects and options.get("shortPulses"):
        from voice_studio.vision.frame_change_pulses import PulseScan
        pulses = PulseScan(MAX_SUPPLEMENTAL_FRAMES, transitions=options.get("shortTransitions", False))
    color_samples = [] if wants_objects and color_grid_enabled() else None
    reference = None
    adjacent_samples = None
    if sampling == REFERENCE_SAMPLING:
        from voice_studio.vision.frame_change_reference import StableRegionChanges
        reference = StableRegionChanges(SIDE, TILE, options["threshold"])
        adjacent_samples = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=folder) as process:
        timer = Timer(TIMEOUT, process.kill)
        timer.daemon = True
        timer.start()
        try:
            samples, supplemental, wide, count, dropped = scan_pixels(
                process, options["threshold"], graphics, adaptive=adaptive, camera=camera,
                event_sampling=event_sampling, reference=reference, adjacent_samples=adjacent_samples,
                color_samples=color_samples, pulses=pulses,
            )
            if process.wait() != 0:
                raise ValueError("FFmpeg frame change decode failed")
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
    frames, cuts = read_frame_clock(folder)
    if len(frames) != count:
        raise ValueError("Frame change pixels and timestamps do not match")
    event_fields = {}
    if event_sampling:
        dense_rows = list(clock_rows(samples, frames, cuts))
        if reference is not None:
            dense_rows, _ = reference_cut_guard(dense_rows, frames, cuts)
        events, omitted_events = group_events(dense_rows, sorted(frames[index][1] for index in cuts))
        for row in dense_rows:
            row.pop("_pixelSignatures", None)
        rows, omitted = bound_rows(dense_rows, event_sampling=True, stable_reference=reference is not None)
        baseline_rows = dense_rows if adjacent_samples is None else list(clock_rows(adjacent_samples, frames, cuts))
        object_rows, _ = bound_rows(baseline_rows, for_objects=True) if wants_objects else ([], 0)
        event_fields = {"events": events, "omittedEvents": omitted_events}
        if reference is not None:
            event_fields["stableReference"] = reference.summary()
        if options["mode"] == "assist":
            fixed_rows, _ = bound_rows(baseline_rows)
            event_fields["motionRows"] = [
                {key: row[key] for key in ("sourceFrame", "startMs", "regions")} for row in fixed_rows
            ]
    else:
        rows, omitted = bound_samples(samples, frames, cuts)
        object_rows, _ = bound_samples(samples, frames, cuts, for_objects=True) if wants_objects else ([], 0)
    if supplemental:
        extra, extra_omitted = bound_samples(supplemental, frames, cuts)
        rows, full_slots = fill_supplemental_rows(rows, extra)
        omitted += extra_omitted + full_slots
    if pulses is not None:
        event_fields["pulseRows"] = list(pulses.rows(frames, cuts))
        event_fields["droppedPulseRegions"] = pulses.dropped
        if pulses.transitions is not None:
            event_fields["transitionRows"] = list(pulses.transition_rows(frames, cuts))
            event_fields["droppedTransitionRegions"] = pulses.dropped_transitions
    if color_samples:
        event_fields["colorObjectRows"] = list(clock_rows(color_samples, frames, cuts))
        event_fields["colorObjectCandidates"] = len(color_samples)
    return {"status": "ok", "basis": BASIS, "sampling": sampling, **event_fields,
            "objectRows": object_rows, "framesCompared": max(0, count - 1),
            "globalFrames": wide, "omittedFrames": omitted + dropped, "rows": rows,
            "adaptiveThreshold": adaptive, "compensateCamera": camera is not None,
            "compensatedFrames": camera.compensated_frames if camera is not None else 0,
            "graphicRows": graphics.report(frames, SIDE, MIN_GRAPHIC_MS, GRAPHIC_BASIS),
            "elapsedMs": round((perf_counter() - started) * 1000)}


def constrain_graphics(rows, boundaries):
    """Keep persistent graphics on both sides of a cut as separate graph witnesses."""
    for row in rows:
        start, end = row["startMs"], row["endMs"]
        cuts = boundaries[bisect_right(boundaries, start):bisect_left(boundaries, end)]
        for stop in (*cuts, end):
            if stop - start >= MIN_GRAPHIC_MS:
                yield {**row, "startMs": start, "endMs": stop}
            start = stop


def augment_plan(plan, frames, cuts, report):
    """Route capped extra source frames/regions without altering baseline flags."""
    mode = report.get("mode")
    if mode not in ("objects", "assist") or report.get("status") != "ok":
        return
    by_frame = {sample["sourceFrame"]: sample for sample in plan}
    boundaries = sorted({index for index in cuts if 0 < index < len(frames)})
    frame_indices = {ordinal: index for index, (ordinal, _) in enumerate(frames)}
    event_sampling = report.get("sampling") in EVENT_SAMPLING
    cut_stamps = sorted(frames[index][1] for index in boundaries)
    rows = report.pop("objectRows", [])
    if mode == "assist":
        from voice_studio.vision.frame_change_panels import assign_motion

        buckets = defaultdict(list)
        for row in rows:
            buckets[row["startMs"] // 1000].append(row)
        rows = [row for bucket in buckets.values() for row in local_pair(bucket)]
        motion_rows = report.pop("motionRows", report.get("rows", ()))
        baseline = [row for row in motion_rows if not row.get("supplemental") and frame_indices[row["sourceFrame"]] not in cuts]
        assign_motion(plan, baseline, [0, *cut_stamps])

    def sample_for(row):
        """Reuse a planned frame or schedule this exact source frame once."""
        ordinal = row["sourceFrame"]
        index = frame_indices[ordinal]
        if index in cuts:
            return None
        sample = by_frame.get(ordinal)
        if sample is None:
            sample = {"sourceFrame": ordinal, "timeMs": row["startMs"], "shot": bisect_right(boundaries, index),
                      "objects": False, "sectors": False, "ocr": False, "anchor": False, "phase": None,
                      "changeOnly": True}
            plan.append(sample)
            by_frame[ordinal] = sample
        return sample
    color_rows = report.pop("colorObjectRows", [])
    if color_rows:
        rows = [row for row in rows if frame_indices[row["sourceFrame"]] not in cuts]
        candidates = (row for row in color_rows if frame_indices[row["sourceFrame"]] not in cuts)
        rows, color_rows = fill_color_slots(rows, candidates)
    for row in rows:
        if sample := sample_for(row):
            sample["changeRegions"] = row["regions"][:MAX_OBJECT_REGIONS]
    report["colorObjectChecks"] = len(color_rows)
    for row in color_rows:
        if (sample := sample_for(row)) and not sample.get("changeRegions"):
            sample["changeRegions"] = row["regions"][:1]
            sample["changeTrigger"] = "local-color-grid"
    if event_sampling:
        from voice_studio.vision.transient_object_recheck import transient_pairs

        for clocks, region in transient_pairs(frames, frame_indices, cuts, report, SIDE):
            for ordinal, stamp in clocks:
                sample = sample_for({"sourceFrame": ordinal, "startMs": stamp})
                sample.setdefault("transientObjectChecks", []).append(region)
    if "pulseRows" in report:
        from voice_studio.vision.frame_change_pulses import prioritize_pulses
        prioritize_pulses(report, frame_indices, cuts, MAX_FRAMES_PER_SECOND, MAX_REGIONS)
    for row, index, witness in crop_witnesses(report.get("rows", ()), event_sampling=event_sampling):
        existing = row["sourceFrame"] in by_frame
        if sample := sample_for(row):
            measured = row["regions"][index]
            region = {"index": index, "box": measured["box"]}
            if witness:
                region.update(witness)
                region.update({"eventRole": region.pop("role"), "sampleEndMs": row["endMs"]})
            if row.get("supplemental") or measured.get("referenceOnly"):
                region["supplemental"] = True
            if not existing and (witness or region.get("supplemental")):
                sample["supplementalOnly"] = True
            sample.setdefault("changeRecognitionRegions", []).append(region)
    plan.sort(key=lambda row: row["sourceFrame"])


def crop_witnesses(rows, *, event_sampling):
    """Give verified transient crops first use of the unchanged OCR crop budget."""
    from voice_studio.vision.frame_change_events import direct_crop_witnesses
    from voice_studio.vision.scene_sampling import evenly_spaced

    # These crops run the object detector and OCR together on the actual onset,
    # including small flashes below the usual area and persistence thresholds.
    from voice_studio.vision.frame_change_pulses import MAX_PRIORITY_REGIONS, priority_score
    unified = track_ocr.enabled()
    pulses = []
    for row in rows:
        for index, region in enumerate(row["regions"]):
            if "pulseScore" in region or (unified and "changeScore" in region):
                key = "pulseScore" if "pulseScore" in region else "changeScore"
                witness = {"role": "onset", "transient": True, key: region[key]}
                if "changeFrames" in region:
                    witness["changeFrames"] = region["changeFrames"]
                pulses.append((row, index, witness))
    pulses.sort(key=lambda item: priority_score(item[2]), reverse=True)
    direct = pulses[:MAX_PRIORITY_REGIONS if unified else MAX_RECOGNITION_REGIONS]
    if len(direct) == MAX_RECOGNITION_REGIONS:
        return direct
    if event_sampling:
        occupied = {row["startMs"] // 1000 for row, _, _ in direct}
        eligible = [row for row in rows if row["startMs"] // 1000 not in occupied]
        direct.extend(evenly_spaced(direct_crop_witnesses(eligible, SIDE), MAX_RECOGNITION_REGIONS - len(direct)))
    if not direct:
        return [(row, index, None) for row, index in recognition_witnesses(rows)]
    used_seconds = {row["startMs"] // 1000 for row, _, _ in direct}
    remaining = [row for row in rows if row["startMs"] // 1000 not in used_seconds]
    regular = recognition_witnesses(remaining)
    selected = evenly_spaced(regular, MAX_RECOGNITION_REGIONS - len(direct))
    return sorted(direct + [(row, index, None) for row, index in selected],
                  key=lambda item: item[0]["startMs"])


def local_pair(rows):
    """Keep at most the first compact change pair per second in balanced assist mode."""
    local = [row for row in rows if any(region["box"][2] * region["box"][3] <= .06 for region in row["regions"])]
    if len(local) >= 2 and local[1]["startMs"] - local[0]["startMs"] <= 160:
        return local[:2]
    return local[:1]


def recognition_witnesses(rows):
    """Give fixed regions first refusal on crop slots and use fallback regions in the gaps."""
    from voice_studio.vision.scene_sampling import evenly_spaced

    baseline, supplemental = [], []
    for row in rows:
        target = supplemental if row.get("supplemental") else baseline
        target.append(row)
    known = evenly_spaced(best_crop_regions(baseline), MAX_RECOGNITION_REGIONS)
    available = MAX_RECOGNITION_REGIONS - len(known)
    if not supplemental or not available:
        return known
    used_seconds = {row["startMs"] // 1000 for row, _ in known}
    candidates = [row for row in supplemental if row["startMs"] // 1000 not in used_seconds]
    return known + evenly_spaced(best_crop_regions(candidates), available)


def best_crop_regions(rows):
    """Pick the strongest compact region per second from one source of measurements."""
    candidates = defaultdict(list)
    for row in rows:
        second = row["startMs"] // 1000
        for index, region in enumerate(row["regions"]):
            _, _, width, height = region["box"]
            area = width * height
            pixels = region["changedPixels"]
            if not .008 <= area <= .16 or min(width, height) < .055 or pixels < 240:
                continue
            density = pixels / (area * SIDE * SIDE)
            if density < .12:
                continue
            score = density * pixels
            candidates[second].append((score, row, index))
    selected = []
    for bucket in candidates.values():
        score, row, index = max(bucket, key=lambda entry: entry[0])
        box = row["regions"][index]["box"]
        # During an entrance, the later comparable box more often encloses the settled graphic.
        later = [entry for entry in bucket if entry[0] >= .25 * score
                 and 0 < entry[1]["startMs"] - row["startMs"] <= 350
                 and comparable_region(box, entry[1]["regions"][entry[2]]["box"])]
        if later:
            _, row, index = max(later, key=lambda entry: (entry[1]["startMs"], entry[0]))
        selected.append((row, index))
    return selected


def comparable_region(first, second):
    """Require material overlap and similar extent before preferring a later witness."""
    x, y, width, height = first
    a, b, w, h = second
    common = max(0, min(x + width, a + w) - max(x, a)) * max(0, min(y + height, b + h) - max(y, b))
    smaller, larger = sorted((width * height, w * h))
    return smaller >= .60 * larger and common >= .48 * smaller


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1])), allow_nan=False))
