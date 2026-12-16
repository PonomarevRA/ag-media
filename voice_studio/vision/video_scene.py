"""Plan local scene OCR and object recognition without re-running face detection."""

from voice_studio.core.analysis_stages import ignore_progress, queued_stage_slot
from voice_studio.core.process_usage import process_usage
from voice_studio.mod_runtime import current_snapshot, model_provider, is_replacement, submit_with_context
from voice_studio.mods.errors import ModError

from bisect import bisect_left
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from contextvars import copy_context
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from threading import Event, Lock
from time import perf_counter

from voice_studio.synthesis.engines import ROOT, ffmpeg
from voice_studio.vision.scene.clock import (
    CLOCK_FILTER, LOW_CONTRAST_CUT, SCENE_CUT_THRESHOLD, SCENE_FRAME,
    merge_shot_cuts, read_frame_clock, scene_cuts,
)
from voice_studio.vision.scene.selection import SCROLL_SAMPLE_MS, frame_selection, scene_source_inputs, scroll_clock
from voice_studio.vision.scene_sampling import DEFAULT_OBJECT_SAMPLING, evenly_spaced, label_visible_faces, sample_plan
from voice_studio.vision.video_colors import hex_rgb, mean_rgb
from voice_studio.vision.video_revolver import VISION, VISUAL_SLOT, probe_video, run_worker

from voice_paths import model_path, temporary_directory
MAX_OCR_REGIONS = 128
MAX_SCROLL_FRAMES = 320
PANEL_SAMPLE_MS = 400
PILOT_OCR_BUDGET = 256
EARLY_SCAN_SLOT = Lock()


class ScanCancellation(Event):
    """Stop abandoned scans locally, while respecting the original request's cancellation."""

    def __init__(self, parent):
        """Keep the caller's signal read-only on a failed sibling stage."""
        super().__init__()
        self.parent = parent

    def is_set(self):
        """Allow either the parent or the local cleanup to stop the decoder."""
        return super().is_set() or (self.parent is not None and self.parent.is_set())


@contextmanager
def prepare_scene_during_faces(source, formats, delay):
    """Scan source geometry at speech start or after a configured head start for faces."""
    from voice_studio.core.analysis_cancel import CANCELLATION, analysis_cancellation
    from voice_studio.inference_pilot import event

    face_done = Event()
    parent, connection = CANCELLATION.get() or (None, None)
    cancel = ScanCancellation(parent)

    def prepare():
        """Skip the extra worker if faces already finished; fall back on scan failure."""
        if face_done.wait(delay) or not EARLY_SCAN_SLOT.acquire(blocking=False):
            return None
        started = perf_counter()
        try:
            event("scene_scan_started", delay_s=delay)
            with analysis_cancellation(cancel, connection=connection), temporary_directory() as folder:
                video = source.result() if isinstance(source, Future) else source
                inputs = scene_source_inputs(Path(video).resolve(), formats)
                scan_start = perf_counter()
                scan = scan_scene(inputs, Path(folder), colors_only=False)
                from voice_studio.runtime_policy import span
                span("scene-scan", scan_start, perf_counter())
            elapsed = round((perf_counter() - started) * 1000)
            event("scene_scan_completed", elapsed_ms=elapsed)
            return scan, elapsed
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (OSError, ValueError, subprocess.SubprocessError):
            logging.getLogger(__name__).warning("Early scene scan failed; the scene stage will retry.", exc_info=True)
            return None
        finally:
            EARLY_SCAN_SLOT.release()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-scan") as worker:
        pending = submit_with_context(worker, prepare)
        try:
            yield face_done.set, pending.result
        finally:
            face_done.set()
            cancel.set()


@model_provider('vision.scene-batch', 'builtin.scene-batch')
def review_scene(source, work, formats, evidence=None, *, object_sampling=DEFAULT_OBJECT_SAMPLING, window=None, colors_only=False,
                 publish_mosaic=None, emit=ignore_progress, publish_preview=ignore_progress,
                 prepared_scan=ignore_progress):
    """Analyze the scene and optionally publish measured change geometry before recognition."""
    source = Path(source).resolve()
    if probe_video(source, formats) is False:
        return {"status": "no-video"}
    try:
        from voice_studio.vision.scene_overlap import SPECULATIVE
        if not colors_only:
            from voice_studio.vision.video_revolver import preload_gpu
            preload_gpu()
        job = SPECULATIVE.get()
        # The speculative lane has its own single global permit. Never hold
        # VISUAL_SLOT while the same upload still needs it for Light-ASD.
        slot = nullcontext() if job else queued_stage_slot(VISUAL_SLOT, emit, "scene", already_started=True)
        with slot, temporary_directory() as folder:
            started = perf_counter()
            root = Path(folder)
            evidence = evidence or {}
            inputs = scene_source_inputs(source, formats, window)
            prepared = prepared_scan() if prepared_scan is not ignore_progress else None
            if prepared is None:
                scan = scan_scene(inputs, root, colors_only=colors_only)
            else:
                scan, early_scan_ms = prepared
            frames, native_cuts, changes = scan[:3]
            from voice_studio.vision.geometry_reuse import remember_clock

            remember_clock(inputs, frames, native_cuts)
            supplied_cuts = evidence.get("editorTimeline", {}).get("shots", [])
            cuts = merge_shot_cuts(frames, native_cuts, supplied_cuts)
            shot_starts = [frames[index][1] for index in sorted(cuts) if 0 < index < len(frames)]
            if not colors_only and not window:
                from voice_studio.compute_schedule import scene_ready
                if job:
                    job.starts = shot_starts
                else:
                    scene_ready(formats, shot_starts, evidence)
            plan = sample_plan(frames, cuts, object_sampling)
            if len(scan) == 4:
                from voice_studio.vision.scene.peaks import augment_peaks

                augment_peaks(plan, frames, cuts, scan[3])
            if changes and changes["status"] == "ok":
                from voice_studio.vision.frame_changes import REFERENCE_SAMPLING, augment_plan, constrain_graphics, reference_cut_guard
                cuts_by_ordinal = {frames[index][0] for index in cuts if 0 <= index < len(frames)}
                kept = [row for row in changes["rows"] if row["sourceFrame"] not in cuts_by_ordinal]
                changes["cutCandidatesRemoved"] = len(changes["rows"]) - len(kept)
                changes["rows"] = kept
                extra_cuts = cuts.difference(native_cuts)
                if changes.get("sampling") == REFERENCE_SAMPLING and extra_cuts:
                    changes["rows"], invalid = reference_cut_guard(kept, frames, extra_cuts)
                    changes["events"] = [event for event in changes["events"] if event["eventId"] not in invalid]
                changes["graphicRows"] = list(constrain_graphics(changes.get("graphicRows", ()), sorted(shot_starts)))
                if changes.get("events"):
                    from voice_studio.vision.frame_change_events import constrain_events
                    constrain_events(changes, sorted(shot_starts))
                augment_plan(plan, frames, cuts, changes)
                changes.pop("objectRows", None)
            if not plan:
                return {"status": "no-video"}
            preview_seconds = 0.0
            if (publish_preview is not ignore_progress and changes and changes["status"] == "ok"
                    and (changes["rows"] or changes["graphicRows"])):
                publishing = perf_counter()
                # Recognition adds readings to the scan later. Give observers an independent view.
                preview = {"status": "partial", "shotStartsMs": shot_starts, "frameChanges": changes}
                publish_preview(deepcopy(preview))
                preview_seconds = perf_counter() - publishing
            label_visible_faces(plan, evidence.get("timeline") or {})
            decode_samples(inputs, root, plan, thumbnails=colors_only)
            decoded = perf_counter()
            request = {"sampling": "shots", "objectSampling": object_sampling, "samples": plan,
                       "colorsOnly": colors_only}
            features = {} if colors_only else scene_pilot_features()
            if not colors_only:
                request["includeMosaicFiles"] = publish_mosaic is not None
                request["scrollInputs"] = inputs
                request["nativeCheckSource"] = {"source": str(source), "formats": formats,
                                                "offsetMs": window[0] if window else 0}
                request["scrollClock"] = scroll_clock(frames, cuts)
                if features:
                    request["pilotFeatures"] = features
                if pilot := scene_ocr_pilot(features):
                    request["ocrPilot"] = pilot
            (root / "samples.json").write_text(json.dumps(request), encoding="utf-8")
            result = run_worker("voice_studio.vision.video_scene", [root], [VISION], timeout=max(420, len(plan)))
            for index, page in enumerate(result.get("interfaceScrolls", [])):
                filename = page.pop("_mosaicFile", None)
                if publish_mosaic and isinstance(filename, str) and re.fullmatch(r"screen-scroll-[0-9]+\.png", filename):
                    url = publish_mosaic(index, root / filename, mosaic_markdown(page))
                    if url:
                        page["previewUrl"] = url
            if changes:
                if measured := result.pop("frameChangeRecognition", None):
                    from voice_studio.vision.frame_change_recognition import attach_change_recognition
                    attach_change_recognition(changes, measured)
                result["frameChanges"] = changes
                if changes["status"] != "ok":
                    result.setdefault("stages", {})["frame-changes"] = changes["status"]
                objects_status = (result.get("frameChangeObjects") or {}).get("status", "ok")
                if objects_status != "ok":
                    result.setdefault("stages", {})["frame-change-objects"] = objects_status
            if features.get("motionEvidence"):
                result["motionEvidence"] = read_motion_evidence(inputs, root, frames, cuts)
            result["shotStartsMs"] = shot_starts
            starts = [0, *result["shotStartsMs"]]
            for shot in result.get("shotColors", []):
                shot["startMs"] = starts[shot.pop("shot")]
            result["decodeMs"] = round((decoded - started - preview_seconds) * 1000)
            result["elapsedMs"] = round((perf_counter() - started) * 1000)
            if prepared is not None:
                result["earlyScanMs"] = early_scan_ms
            return result
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (OSError, ValueError, subprocess.SubprocessError):
        logging.getLogger(__name__).exception("Scene analysis failed")
        return {"status": "failed", "reason": "Не удалось обработать сцену. Пересчитайте «Надписи, предметы и камера»."}


def mosaic_markdown(page):
    """Format a screenshot page from saved OCR without running its vision models again."""
    from voice_studio.vision.screen_markdown import scroll_markdown

    return scroll_markdown([page]) if "mosaicText" in page else None


def scene_pilot_features():
    """Read scene scheduling and optional pilots from the frozen mod configuration."""
    from voice_studio.vision.frame_changes import MOD_ID

    mod = current_snapshot().to_wire()["mods"].get(MOD_ID, {})
    settings = mod.get("settings") or {}
    keys = ("parallelPrimaryOcr", "trafficSignalRecovery")
    if mod.get("enabled"):
        keys += ("interfaceStateOcr", "smallUiControls", "objectTrackContinuation", "motionEvidence",
                 "textTrackContinuation")
    return {key: True for key in keys if settings.get(key) is True}


def scene_ocr_pilot(features=None):
    """Read a frozen optional OCR policy from the active scene mod."""
    from voice_studio.vision.frame_changes import MOD_ID

    mod = current_snapshot().to_wire()["mods"].get(MOD_ID, {})
    if not mod.get("enabled"):
        return None
    settings = mod["settings"]
    sampling = settings.get("sampling", "baseline")
    budget = settings.get("ocrBudget", 0)
    if sampling == "baseline" and budget == 0 and not (features or {}).get("interfaceStateOcr"):
        return None
    return {"sampling": sampling, "limit": budget or PILOT_OCR_BUDGET}


def scan_scene(inputs, folder, *, colors_only):
    """Use the optional algorithm in the early pass and keep baseline usable on failure."""
    from voice_studio.mods import ModError
    from voice_studio.vision.frame_changes import BASIS, CAPABILITY, MOD_ID

    changes = None
    if not colors_only:
        snapshot = current_snapshot()
        record = snapshot.to_wire()["mods"].get(MOD_ID, {})
        if record.get("enabled"):
            try:
                changes = snapshot.invoke_mod(MOD_ID, CAPABILITY, {
                    "inputs": inputs, "folder": folder, "clockFilter": CLOCK_FILTER,
                })
                frames, cuts = read_frame_clock(folder)
                return frames, cuts, changes
            except (ModError, OSError, ValueError, subprocess.SubprocessError):
                changes = {"status": "failed", "basis": BASIS}
    from voice_studio.vision.scene.peaks import want_peaks

    if not colors_only and want_peaks():
        frames, cuts, scores = scan_frames(inputs, folder, include_scores=True)
        return frames, cuts, changes, scores
    frames, cuts = scan_frames(inputs, folder)
    return frames, cuts, changes


def read_motion_evidence(inputs, work, frames, cuts):
    """Measure a bounded lossless sample without affecting the base scene result."""
    from voice_studio.core.optional_runtime import runtime_ready
    from voice_studio.vision.motion_evidence import empty_motion, motion_sample_plan

    if not runtime_ready("vision"):
        return empty_motion()
    plan = motion_sample_plan(frames, cuts)
    if len(plan) < 2:
        return empty_motion()
    motion_work = work / "local-motion"
    try:
        motion_work.mkdir()
        (motion_work / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        decode_samples(inputs, motion_work, plan, lossless=True, max_side=320, timeout=90)
        return run_worker("voice_studio.vision.motion_evidence", [motion_work], [VISION], timeout=30)
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (OSError, ValueError, subprocess.SubprocessError):
        logging.getLogger(__name__).warning("Local motion evidence failed.", exc_info=True)
        return empty_motion("failed")


def scan_frames(inputs, folder, *, include_scores=False):
    """Read native timestamps and hard cuts from a low-resolution decode of the selected input."""
    ffmpeg([*inputs, "-map", "0:V:0", "-an", "-sn", "-filter_threads", "2", "-vf", CLOCK_FILTER,
            "-f", "null", "-"], cwd=folder, timeout=900)
    return read_frame_clock(folder, include_scores=include_scores)


def decode_samples(inputs, folder, plan, *, thumbnails=False, native=False, lossless=False,
                   max_side=1920, timeout=900):
    """Extract selected frames, optionally preserving low-contrast contours in bounded PNGs."""
    expression = frame_selection(plan)
    limit = 48 if thumbnails else max_side
    filters = f"select='{expression}'"
    if not native:
        filters += f",scale='min({limit},iw)':'min({limit},ih)':force_original_aspect_ratio=decrease"
    filter_file = folder / "frames.filter"
    filter_file.write_text(filters, encoding="utf-8")
    png = native or lossless
    encoding = ["-pix_fmt", "rgb24"] if png else ["-q:v", "3"]
    if lossless:
        encoding.extend(["-compression_level", "2"])
    output = "%04d.png" if png else "%04d.jpg"
    ffmpeg([*inputs, "-map", "0:V:0", "-an", "-sn", "-filter_threads", "2", "-filter_script:v", str(filter_file),
            "-fps_mode", "passthrough", "-start_number", "0", *encoding, "-threads:v", "2",
            "-frames:v", str(len(plan)), str(folder / output)], timeout=timeout)


def dense_scroll_samples(folder, request, candidates):
    """Decode only a capped subset of panel-motion intervals; OCR is deferred to the mosaic."""
    import cv2
    from voice_studio.vision.frame_change_panels import matching_panel
    from voice_studio.vision.scene_objects import iou
    from voice_studio.vision.screen_analysis import side_panel
    from voice_studio.vision.screen_scroll import scrolling_intervals, stable_runs

    if not candidates or not request.get("scrollClock"):
        return []
    ranges = scrolling_intervals(candidates, padding_ms=SCROLL_SAMPLE_MS)
    stable = {}
    for shot, rows in stable_runs(candidates):
        stable.setdefault(shot, []).append((rows[0][0], rows[-1][0]))
    current = {candidate[1] for candidate in candidates}
    hints = {}
    for shot, stamp, _, region in candidates:
        if region.get("changeAssisted") or region.get("knownPanel"):
            hints.setdefault(shot, []).append((stamp, region))
    moving, still, last_still = [], [], {}
    for shot, stamp, source_frame in request["scrollClock"]:
        if stamp in current:
            continue
        entry = {"sourceFrame": source_frame, "timeMs": stamp, "shot": shot}
        if any(start <= stamp <= end for start, end in ranges.get(shot, ())):
            moving.append(entry)
        elif (stamp - last_still.get(shot, -PANEL_SAMPLE_MS) >= PANEL_SAMPLE_MS
              and any(start <= stamp <= end for start, end in stable.get(shot, ()))):
            still.append(entry)
            last_still[shot] = stamp
    # Preserve temporal coverage on stable panels while assigning most of the budget to scroll.
    motion_limit = MAX_SCROLL_FRAMES - min(len(still), MAX_SCROLL_FRAMES // 4)
    selected = evenly_spaced(moving, motion_limit)
    selected.extend(evenly_spaced(still, MAX_SCROLL_FRAMES - len(selected)))
    if not selected:
        return []
    selected.sort(key=lambda row: row["sourceFrame"])
    target = folder / "screen-dense"
    target.mkdir()
    try:
        decode_samples(request["scrollInputs"], target, selected, timeout=35)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    samples = []
    for index, sample in enumerate(selected):
        path = target / f"{index:04}.jpg"
        if not path.is_file():
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        nearby = hints.get(sample["shot"], ())
        stamp = sample["timeMs"]
        index = bisect_left(nearby, stamp, key=lambda item: item[0])
        neighbors = nearby[max(0, index - 1):index + 1]
        hint = min(neighbors, key=lambda item: abs(item[0] - stamp), default=None)
        region = None
        if hint and abs(hint[0] - stamp) <= 1200:
            if hint[1].get("changeAssisted"):
                region = matching_panel(image, hint[1])
            elif (len(neighbors) == 2 and neighbors[0][0] <= stamp <= neighbors[1][0]
                  and all(row.get("knownPanel") and iou(row["box"], hint[1]["box"]) >= .9 for _, row in neighbors)):
                region = hint[1]
        if region := region or side_panel(image):
            samples.append((sample["shot"], sample["timeMs"], path, region, sample["sourceFrame"]))
    return samples


def detail_screen_states(folder, request, screens, interfaces):
    """Read changed large regions from native frames using the screenshot analyzer."""
    import cv2
    from voice_studio.vision.scene_objects import iou
    from voice_studio.vision.screen_analysis import screenshot_layout

    started = perf_counter()
    plan = screens.detail_states.plan()
    if not plan or not request.get("scrollInputs"):
        return {"status": "no-candidates", "planned": 0, "analyzed": 0}
    native = folder / "screen-native"
    native.mkdir()
    # A single decode selects source ordinals; avoid one slow seek per region.
    frames = list({row["sourceFrame"]: row for row in plan}.values())
    try:
        decode_samples(request["scrollInputs"], native, frames, native=True, timeout=35)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"status": "partial", "planned": len(plan), "analyzed": 0}
    paths = {row["sourceFrame"]: native / f"{index:04}.png" for index, row in enumerate(frames)}
    analyzed = 0
    failures = 0
    ocr_jobs = 0
    def read(index, state):
        """Use a private working directory per crop and merge results in source order."""
        target = native / f"ocr-{index}"
        target.mkdir()
        path = paths[state["sourceFrame"]]
        try:
            return screenshot_layout(path, region=state["box"], work_dir=target)
        except (cv2.error, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            return None

    from voice_studio.model_manager import MANAGER
    from voice_studio.vision.scene_ocr_reuse import ACTIVE_SCENE_OCR
    limits = MANAGER.plan()
    scope = ACTIVE_SCENE_OCR.get()
    # Quotas and mutable OCR reuse caches need deterministic serial admission.
    if (limits.overlap and len(plan) > 1 and (scope is None or (scope.limit is None and not scope.reuse))
            and not is_replacement("vision.ocr", "builtin.apple-ocr")):
        with ThreadPoolExecutor(max_workers=min(3, limits.vision_batch)) as pool:
            futures = [submit_with_context(pool, read, i, state) for i, state in enumerate(plan)]
            readings = [job.result() for job in futures]
    else:
        readings = [read(i, state) for i, state in enumerate(plan)]
    for state, reading in zip(plan, readings):
        if reading is None:
            failures += 1
            continue
        ocr_jobs += reading["ocrJobs"]
        layout = reading.get("interface") or {"box": state["box"], "elements": [], "connections": []}
        if not reading["ocr"] and not layout["elements"]:
            continue
        elements = list(layout["elements"])
        for item in reading.get("controlGrid", {}).get("controls", ()):
            if all(iou(item["box"], present["box"]) < .5 for present in elements):
                elements.append(item)
        detailed = {**layout, "elements": elements, "basis": "frame-layout",
                    "regionKind": state["regionKind"], "lastObservedMs": state["lastObservedMs"],
                    "cropAvailable": True, "detailBasis": "original-resolution"}
        if state["regionKind"] == "panel":
            detailed["panelType"] = state.get("panelType", "mobile-ui")
        if "previousStateMs" in state:
            detailed["previousStateMs"] = state["previousStateMs"]
        for line in reading["ocr"]:
            if all(iou(line["box"], item["box"]) < .55 for item in elements):
                elements.append({**line, "role": "screen_text", "basis": "ocr"})
        rows = interfaces.setdefault(state["timeMs"], [])
        remaining = []
        for item in rows:
            if iou(item["box"], state["box"]) < .65:
                remaining.append(item)
                continue
            for row in item["elements"]:
                if row.get("basis") == "scroll-mosaic" and all(iou(row["box"], part["box"]) < .55 for part in elements):
                    elements.append(row)
        rows[:] = [detailed, *remaining]
        analyzed += 1
    return {"status": "partial" if failures else "ok", "planned": len(plan),
            "analyzed": analyzed, "ocrJobs": ocr_jobs, "elapsedMs": round(1000 * (perf_counter() - started))}


def pending_ocr_regions(sample, history):
    """Apply phase and cooldown gates before decoding, without advancing the accepted history."""
    from voice_studio.vision.scene_ocr import BOTTOM, CENTER, FULL

    if sample.get("peak"):
        # The peak always bypasses signature suppression and the cooldown of regular anchors.
        return [(0, FULL, None)]
    close_face = any(w * h >= .035 for _, _, w, h in sample["faces"])
    if close_face:
        regions = (FULL, BOTTOM) if sample["anchor"] else (BOTTOM,)
    elif sample["phase"] == "middle":
        regions = (FULL, CENTER)
    elif sample["phase"]:
        regions = (FULL,)
    else:
        return []

    pending = []
    for number, region in enumerate(regions):
        previous = history.get((sample["shot"], region))
        prior = None
        if previous is not None:
            prior_stamp, prior = previous
            cooldown = 1700 if close_face and region == BOTTOM else 350
            if sample["timeMs"] - prior_stamp < cooldown:
                continue
        pending.append((number, region, prior))
    return pending


def ocr_jobs(image, path, sample, history, *, scratch=None, pending=None):
    """Submit eligible regions, committing their signatures only after successful preparation."""
    import cv2
    from voice_studio.vision.scene_ocr import FULL, OcrSignatureScratch, pixel_view

    stamp = sample["timeMs"]
    if sample.get("peak"):
        height, width = image.shape[:2]
        return [(stamp, path, FULL, width, height)]
    if pending is None:
        pending = pending_ocr_regions(sample, history)
    jobs = []
    for number, region, prior in pending:
        key = sample["shot"], region
        crop, bounds = pixel_view(image, region)
        if scratch is None:
            scratch = OcrSignatureScratch()
        if not scratch.prepare(crop, prior, cv2):
            continue
        if region == FULL:
            target = path
        else:
            target = path.with_name(f"ocr-{path.stem}-{number}.jpg")
            if not cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                continue
        height, width = crop.shape[:2]
        history[key] = stamp, scratch.remember(prior)
        jobs.append((stamp, target, bounds, width, height))
    return jobs


def add_shot_color(colors, sample, image, cv2):
    """Collect equally spaced frame means without letting dense object mode change the weighting."""
    if sample["ocr"]:
        blue, green, red, _ = cv2.mean(image)
        colors.setdefault(sample["shot"], []).append((red, green, blue))


def summarize_shot_colors(colors):
    """Keep the mean and the size of the sample behind it for each measured shot."""
    return [{"shot": shot, "average": hex_rgb(mean_rgb(samples)), "sampleCount": len(samples)}
            for shot, samples in colors.items()]


def read_shot_colors(folder, samples, cv2):
    """Average tiny decoded thumbnails without loading object or text recognition."""
    colors = {}
    for index, sample in enumerate(samples):
        image = cv2.imread(str(folder / f"{index:04}.jpg"))
        if image is not None:
            add_shot_color(colors, sample, image, cv2)
    return {"status": "ok", "shotColors": summarize_shot_colors(colors)}


def analyze_frames(folder):
    """Execute bounded tasks and keep all results tied to their sampled source time."""
    import cv2
    # GCD treats a positive thread count as the system pool size.
    cv2.setNumThreads(0)
    request = json.loads((folder / "samples.json").read_bytes())
    if request.get("colorsOnly"):
        return read_shot_colors(folder, request["samples"], cv2)
    from voice_studio.vision.recognition_input_policy import recognition_input_run

    from voice_studio.vision.ocr_session import scene_sessions

    from voice_studio.vision.frame_pool import scene_frame_scope

    with recognition_input_run() as recognition, scene_sessions(), scene_frame_scope(folder):
        result = analyze_scene_request(folder, request, cv2)
    return {**result, "recognitionPreprocessing": recognition.summary()}


def analyze_scene_request(folder, request, cv2):
    """Reuse exact OCR inputs within one scene while retaining explicit pilot budgets."""
    from voice_studio.vision.frame_changes import MAX_RECOGNITION_REGIONS
    from voice_studio.vision.scene_ocr_reuse import scene_ocr_run

    pilot = request.get("ocrPilot")
    reserve = min(MAX_RECOGNITION_REGIONS, pilot["limit"] // 4) if pilot else 0
    with scene_ocr_run(pilot, reserve) as ocr:
        result = analyze_scene_frames(folder, request, cv2, ocr=ocr if pilot else None)
    if pilot:
        result["ocrPilot"] = {**pilot, "targetedReserve": reserve, **ocr.summary()}
    return result


def primary_jobs(jobs, samples):
    """Fill unused primary OCR slots with change peaks without displacing regular anchors."""
    peaks = {s["timeMs"] for s in samples if s.get("peak")}
    if not peaks or len(jobs) <= MAX_OCR_REGIONS:
        return evenly_spaced(jobs, MAX_OCR_REGIONS)
    anchors = [job for job in jobs if job[0] not in peaks]
    if len(anchors) >= MAX_OCR_REGIONS:
        return evenly_spaced(anchors, MAX_OCR_REGIONS)
    extra = [job for job in jobs if job[0] in peaks]
    selected = anchors + extra[:MAX_OCR_REGIONS - len(anchors)]
    return sorted(selected, key=lambda job: job[0])


def recognize_primary_ocr(jobs, samples=()):
    """Apply the same crop order, cap and OCR options in either execution mode."""
    from voice_studio.vision.scene_ocr import recognize

    selected = primary_jobs(jobs, samples)
    started = perf_counter()
    readings, statuses = recognize(selected)
    return readings, statuses, len(selected), round((perf_counter() - started) * 1000)


def prepare_primary_ocr(folder, samples, cv2):
    """Prepare only the independent transcript-free full-frame OCR work."""
    from voice_studio import inference_pilot
    from voice_studio.vision.frame_pool import read_frame
    from voice_studio.vision.scene.adaptive import scene_reuse_enabled
    from voice_studio.vision.scene_ocr import OcrSignatureScratch

    jobs, history = [], {}
    scratch = OcrSignatureScratch()
    early = scene_reuse_enabled()
    avoided = 0
    for index, sample in enumerate(samples):
        if not sample["ocr"] or sample.get("supplementalOnly"):
            continue
        pending = pending_ocr_regions(sample, history) if early else None
        if early and not pending:
            avoided += 1
            continue
        path = folder / f"{index:04}.jpg"
        image = read_frame(path, cv2) if path.is_file() else None
        if image is not None:
            jobs.extend(ocr_jobs(image, path, sample, history, scratch=scratch, pending=pending))
    if early:
        inference_pilot.event("scene_primary_reads", avoided=avoided)
    return recognize_primary_ocr(jobs, samples)


def graphic_preparation_parallel():
    """Leave native frame preparation serial when CPU or memory is constrained."""
    from voice_studio.core.media_resources import host_memory_mib, host_threads, pilot_resources

    limits = pilot_resources()
    threads = limits.threads if limits is not None else host_threads()
    memory_mib = limits.memory_mib if limits is not None else host_memory_mib()
    return threads >= 8 and memory_mib >= 8192


def analyze_scene_frames(folder, request, cv2, *, ocr=None):
    """Optionally overlap independent OCR and object work in a single scene worker."""
    from voice_studio import inference_pilot
    parallel = bool((request.get("pilotFeatures") or {}).get("parallelPrimaryOcr"))
    if inference_pilot.enabled():
        from voice_studio.model_manager import MANAGER
        # Studio already defaults to parallel OCR. Never undo an explicit opt-out.
        parallel = parallel and MANAGER.plan().overlap
        inference_pilot.event("scene_primary_ocr", parallel=parallel)
    if not parallel:
        return measure_scene_frames(folder, request, cv2, ocr=ocr)
    context = copy_context()
    from voice_studio.vision.scene_prefetch import graphic_prefetch

    allow_ui = bool(request.get("scrollInputs")) and graphic_preparation_parallel()
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-primary-ocr") as pool,
          graphic_prefetch(allow_ui) as graphics):
        primary = pool.submit(context.run, prepare_primary_ocr, folder, request["samples"], cv2)
        return measure_scene_frames(folder, request, cv2, ocr=ocr, primary=primary,
                                    auxiliary=pool, graphics=graphics)


def measure_scene_frames(folder, request, cv2, *, ocr=None, primary=None, auxiliary=None, graphics=None):
    """Run whole-frame, panel, and targeted recognition under one optional OCR policy."""
    from voice_studio.vision.camera_motion import CameraMotion
    from voice_studio.vision.depth_scene import annotate_depth
    from voice_studio.vision.frame_change_objects import review_change_objects
    from voice_studio.vision.frame_change_recognition import recognize_change_regions
    from voice_studio.vision.object_appearance import ObjectAppearance, retain_confirmed_matches
    from voice_studio.vision.scene_objects import ObjectDetector, calibrate_tiles, confirm_objects, refine_drinkware
    from voice_studio.vision.scene_ocr import OcrSignatureScratch, recognize
    from voice_studio.vision.screen_analysis import ScreenAnalysis, merge_scroll_layouts, merge_readings
    from voice_studio.vision.screen_perspective import DISPLAY_LABELS
    from voice_studio.vision.screen_perspective_ocr import retry_display_ocr
    from voice_studio.vision.screen_states import read_screen_states
    from voice_studio.vision.small_object_pass import SmallObjectPass
    from voice_studio.vision.traffic_signal_pass import TrafficSignalPass
    from voice_studio.vision.ui_activity import UIActivity

    weights = model_path("vision", "nanodet.onnx")
    try:
        detector = ObjectDetector(weights, reuse_views=True) if weights.is_file() or is_replacement('vision.objects', 'builtin.nanodet') else None
    except cv2.error:
        detector = None
    from voice_studio.vision import container_compute
    if detector is not None and not is_replacement("vision.objects", "builtin.nanodet"):
        container_compute.attach(detector)
    stages = {"nanodet": "ok" if detector else "unavailable"}
    features = request.get("pilotFeatures") or {}
    display_candidates = []
    track_objects = bool(features.get("objectTrackContinuation"))
    signal_pass = TrafficSignalPass() if detector and features.get("trafficSignalRecovery") else None
    tracking_raw = {}
    frames, jobs, history = [], [], {}
    ocr_scratch = OcrSignatureScratch() if primary is None else None
    checks_by_shot = {}
    colors = {}
    active_shot = None
    object_seconds = appearance_seconds = 0
    tiled_shots = set()
    if detector is not None and request["objectSampling"] == "shot-tiles":
        calibration_started = perf_counter()
        try:
            tiled_shots = calibrate_tiles(detector, request["samples"], folder)
        except (cv2.error, KeyError, ValueError):
            stages["nanodet"] = "partial"
        object_seconds += perf_counter() - calibration_started
    small_objects = SmallObjectPass() if detector and request["objectSampling"] == "small-detail" else None
    appearance = ObjectAppearance()
    camera = CameraMotion()
    screens = ScreenAnalysis()
    ui_activity = UIActivity()
    frame_paths = {}
    motion_seconds = 0
    from voice_studio.vision.scene.adaptive import scene_samples

    inputs = scene_samples(folder, request, detector, tiled_shots, track_objects)
    for index, sample, path, image, wait_seconds in inputs:
        object_seconds += wait_seconds
        shot = sample["shot"]
        checks = checks_by_shot.setdefault(shot, {"shot": shot, "planned": 0, "checked": 0})
        if sample["objects"]:
            checks["planned"] += 1
        if image is None:
            if sample["objects"] and detector:
                stages["nanodet"] = "partial"
            continue
        if graphics is not None and sample["ocr"]:
            graphics.submit(path, image)
        if not sample.get("changeOnly"):
            add_shot_color(colors, sample, image, cv2)
            ui_activity.add(image, sample)
            motion_started = perf_counter()
            camera.add(image, sample)
            motion_seconds += perf_counter() - motion_started
        frame = {"timeMs": sample["timeMs"], "sourceFrame": sample["sourceFrame"],
                 "shot": shot, "text": [], "objects": [], "objectChecked": False}
        if detector and sample["objects"]:
            if shot != active_shot:
                detector.clear_view_cache()
                active_shot = shot
            object_started = perf_counter()
            try:
                extra = []
                if small_objects is not None and sample["sectors"]:
                    frame["objects"] = small_objects.observe_anchor(detector, image, shot, source_path=path)
                else:
                    sectors = sample["sectors"] or shot in tiled_shots
                    if track_objects:
                        frame["objects"], extra = detector.detect_with_tracking(image, sectors=sectors)
                    else:
                        frame["objects"] = detector.detect(image, sectors=sectors)
                refined, correction = refine_drinkware(detector, image, frame["objects"])
                frame["objects"] = refined
                if track_objects:
                    tracking_raw[frame["timeMs"]] = (path, [*refined, *extra])
                if correction:
                    frame["objectReview"] = correction
                frame["objectChecked"] = True
                checks["checked"] += 1
                if request.get("screenPerspectiveOcr", True) and not sample.get("changeOnly"):
                    display_candidates.extend((frame["timeMs"], shot, path, item) for item in refined
                                              if item["label"] in DISPLAY_LABELS and item["score"] >= .50)
                if small_objects is not None:
                    small_objects.add_sample(path, frame)
            except (cv2.error, KeyError, ValueError):
                stages["nanodet"] = "partial"
            finally:
                object_seconds += perf_counter() - object_started
            if signal_pass is not None and frame["objectChecked"] and not sample.get("changeOnly"):
                signal_pass.observe(detector, image, frame)
            appearance_started = perf_counter()
            appearance.add(image, frame)
            appearance_seconds += perf_counter() - appearance_started
        if sample["ocr"]:
            frame["panelChecked"] = True
            if primary is None:
                jobs.extend(ocr_jobs(image, path, sample, history, scratch=ocr_scratch))
            frame_paths[frame["timeMs"]] = path
            screens.sample(image, path, sample, frame["objects"])
        frames.append(frame)
    confirm_objects(frames)
    retain_confirmed_matches(frames)
    small_report = None
    if small_objects is not None:
        small_report = small_objects.run(detector)
        retain_confirmed_matches(frames)
        object_seconds += small_report["elapsedMs"] / 1000
        if small_report["status"] == "partial":
            stages["nanodet"] = "partial"
    readings, ocr_stages, primary_crops, ocr_ms = (recognize_primary_ocr(jobs, request["samples"]) if primary is None
                                                  else primary.result())
    started_interface = perf_counter()
    perspective_ocr = None
    if display_candidates:
        try:
            perspective_ocr = retry_display_ocr(folder, display_candidates, readings,
                                                selection_mode=request.get("ocrFrameSelection"))
        except (OSError, RuntimeError, ValueError, cv2.error):
            logging.getLogger(__name__).exception("Perspective display OCR failed; preserving scene evidence")
            perspective_ocr = {"status": "failed"}
    from voice_studio.vision.scene_graphic_ui import measure_scene_graphic_ui, prepare_scene_graphic_ui

    graphic_prepare = None
    if auxiliary is not None and graphic_preparation_parallel():
        # Primary OCR has finished. Reuse its thread for the independent native crops.
        graphic_prepare = submit_with_context(auxiliary, prepare_scene_graphic_ui,
                                              folder, request, frame_paths, readings, decode_samples, graphics)
    scroll_started = perf_counter()
    screens.retain_recognized_screens(readings)
    supplemental = dense_scroll_samples(folder, request, screens.scroll_candidates)
    mosaics = {}
    scrolls, scroll_statuses = screens.scroll(mosaics, (row[:4] for row in supplemental),
                                               folder=folder,
                                               include_mosaic_files=request.get("includeMosaicFiles", False))
    scroll_ms = round(1000 * (perf_counter() - scroll_started))
    interfaces, screen_crops, screen_statuses = screens.summarize(frame_paths, readings, scrolls, supplemental=supplemental)
    merge_scroll_layouts(interfaces, mosaics)
    screens.retain_panels(interfaces, scrolls, supplemental)
    screen_details = detail_screen_states(folder, request, screens, interfaces)
    state_samples = {(shot, stamp): (shot, stamp, path, region)
                     for shot, stamp, path, region, *_ in [*supplemental, *screens.scroll_candidates]}
    try:
        screen_state_count, state_statuses = read_screen_states(folder, state_samples.values(), interfaces)
    except (OSError, ValueError, cv2.error, ModError, subprocess.SubprocessError):
        logging.getLogger(__name__).exception("Screen state analysis failed; preserving scene evidence")
        screen_state_count, state_statuses = 0, {"screen-state": "failed"}
    screen_statuses.update({f"states-{key}": value for key, value in state_statuses.items()})
    assisted = any("changeBands" in sample for sample in request["samples"])
    change_objects = review_change_objects(detector, request["samples"], frames, folder,
                                           interfaces=interfaces if assisted else None)
    change_recognition = None
    if any(sample.get("changeRecognitionRegions") for sample in request["samples"]):
        with ocr.targeted() if ocr is not None else nullcontext():
            change_recognition = recognize_change_regions(detector, request["samples"], folder, recognize=recognize)
    pilot_results = {}
    state_samples_extra = []
    if features.get("interfaceStateOcr") or features.get("smallUiControls"):
        from voice_studio.vision.scene_screen_pilots import analyze_screen_pilots
        pilot_results, state_samples_extra = analyze_screen_pilots(
            folder, request, interfaces, supplemental, screens.scroll_candidates, decode_samples, ocr=ocr,
        )
    try:
        pilot_results["graphicUiDetails"] = measure_scene_graphic_ui(
            folder, request, frame_paths, readings, interfaces, decode_samples, ocr=ocr, prepare=graphic_prepare,
        )
    except (OSError, ValueError, RuntimeError, cv2.error, ModError, subprocess.SubprocessError):
        logging.getLogger(__name__).exception("Graphic UI detail failed; preserving scene evidence")
        pilot_results["graphicUiDetails"] = {"status": "failed"}
    present = {frame["timeMs"] for frame in frames}
    for shot, stamp, _, _, source_frame in (*supplemental, *state_samples_extra):
        if stamp not in present and stamp in interfaces:
            frames.append({"timeMs": stamp, "sourceFrame": source_frame, "shot": shot,
                           "text": [], "objects": [], "objectChecked": False})
            present.add(stamp)
    frames.sort(key=lambda row: row["timeMs"])
    if features.get("textTrackContinuation"):
        from voice_studio.vision.scene_text_tracking import read_scene_text_tracks

        with ocr.targeted() if ocr is not None else nullcontext():
            pilot_results["textTrackContinuation"] = read_scene_text_tracks(
                folder, request, frames, readings, frame_paths, recognize, cv2,
            )
    if track_objects:
        from voice_studio.vision.object_track_continuation import continue_object_tracks
        try:
            pilot_results["objectTracking"] = continue_object_tracks(frames, tracking_raw, detector=detector,
                                                                            native_source=request.get("nativeCheckSource"))
        except (OSError, ValueError, cv2.error):
            logging.getLogger(__name__).exception("Object track continuation failed")
            pilot_results["objectTracking"] = {"status": "failed"}
    if signal_pass is not None:
        pilot_results["trafficSignalRecovery"] = signal_pass.finish()
        object_seconds += pilot_results["trafficSignalRecovery"]["elapsedMs"] / 1000
    for feature, result in pilot_results.items():
        if result.get("status") in ("failed", "partial"):
            stages[feature] = result["status"]
    screen_statuses.update({f"scroll-{key}": value for key, value in scroll_statuses.items()})
    for frame in frames:
        stamp = frame["timeMs"]
        frame["text"] = readings.get(stamp, [])
        if stamp in interfaces:
            frame["interfaces"] = interfaces[stamp]
            scroll_lines = [{"text": row["text"], "box": row["box"]}
                            for region in interfaces[stamp] for row in region["elements"]
                            if row["basis"] == "scroll-mosaic" and row.get("text")]
            if scroll_lines:
                frame["text"] = merge_readings(scroll_lines, frame["text"])
    screen_complete = state_statuses.get("screen-state") != "failed" and all(
        screen_statuses.get(f"{prefix}tesseract", screen_statuses.get(f"{prefix}apple-vision", "ok")) == "ok"
        for prefix in ("", "controls-", "scroll-", "states-")
    )
    screen_complete = screen_complete and not any(
        stages.get(feature) in ("failed", "partial") for feature in
        ("interfaceStateOcr", "smallUiControls", "graphicUiDetails")
    )
    depth_assist = annotate_depth(frames, request["samples"], folder, cv2)
    cpu_ms, peak_mib = process_usage()
    container_compute.report(detector)
    return {"status": "ok", "depthAssist": depth_assist, "stages": {**stages, **ocr_stages}, "sampling": request["sampling"], **pilot_results,
            **({"objectTiledShots": sorted(tiled_shots)} if request["objectSampling"] == "shot-tiles" else {}),
            **({"screenPerspectiveOcr": perspective_ocr} if perspective_ocr is not None else {}),
            **({"smallObjectPass": small_report} if small_report is not None else {}),
            "objectSampling": request["objectSampling"], "objectChecksByShot": list(checks_by_shot.values()),
            "interfaceFrames": len(interfaces), "interfaceOcrCrops": screen_crops,
            "interfaceDetail": screen_details,
            "interfaceStateOcrCrops": screen_state_count,
            "interfaceScrolls": scrolls, "interfaceScrollMs": scroll_ms, "interfaceScrollFrames": len(supplemental),
            "interfaceStatus": "ok" if screen_complete else "partial", "interfaceOcrStatuses": screen_statuses, "interfaceMs": round(1000 * (perf_counter() - started_interface)),
            "ocrPasses": primary_crops, "ocrMs": ocr_ms, "objectMs": round(object_seconds * 1000),
            "objectAppearanceMs": round(appearance_seconds * 1000),
            "objectFrames": sum(row["checked"] for row in checks_by_shot.values()),
            **({"frameChangeObjects": change_objects} if change_objects is not None else {}),
            **({"frameChangeRecognition": change_recognition} if change_recognition is not None else {}),
            "objectModelRuns": detector.model_runs if detector else 0,
            "objectViewCacheHits": detector.cache_hits if detector else 0,
            "cameraMotion": camera.intervals, "cameraMotionMs": round(motion_seconds * 1000),
            "cameraMotionStatus": "ok" if camera.intervals else "unmeasured",
            "pythonWorkerCpuMs": cpu_ms,
            "pythonWorkerPeakMiB": peak_mib,
            "frames": frames, "shotColors": summarize_shot_colors(colors), "uiActivity": ui_activity.summary()}


if __name__ == "__main__":
    if sys.argv[1] == "--screenshot":
        from voice_studio.vision.screen_analysis import screenshot_layout
        options = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        report = screenshot_layout(Path(sys.argv[2]), **options)
    elif sys.argv[1] == "--scroll-screenshots":
        from voice_studio.vision.screen_scroll import screenshot_scroll_layout
        request = Path(sys.argv[2])
        report = screenshot_scroll_layout(json.loads(request.read_text(encoding="utf-8")), request.parent)
    else:
        report = analyze_frames(Path(sys.argv[1]))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
