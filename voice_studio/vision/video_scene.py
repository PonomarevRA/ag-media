"""Plan local scene OCR and object recognition without re-running face detection."""

from voice_studio.vision.frame_pool import read_frame
from voice_studio.core.analysis_stages import ignore_progress, queued_stage_slot
from voice_studio.core.process_usage import process_usage
from voice_studio.mod_runtime import current_snapshot, model_provider, is_replacement, submit_with_context

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import json
import logging
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from threading import Event, Lock
from time import perf_counter

from voice_studio.mods import ModError
from voice_studio.synthesis.engines import ROOT, ffmpeg
from voice_studio.vision.scene import decoding
from voice_studio.vision.scene.change_evidence import attach_changes, augment_samples, recognize_changes
from voice_studio.vision.scene.decoding import ScanCancellation
from voice_studio.vision.scene.mosaics import mosaic_markdown, publish_mosaics
from voice_studio.vision.scene.primary_ocr import MAX_OCR_REGIONS, ocr_jobs, pending_ocr_regions, prepare_jobs, primary_jobs
from voice_studio.vision.scene.screens import MAX_SCROLL_FRAMES, PANEL_SAMPLE_MS, screenshot_report
from voice_studio.vision.scene.worker_scope import (
    analyze_with_budget, graphic_preparation_parallel, parallel_primary_ocr, primary_worker, recognition_scope,
)
from voice_studio.vision.scene.clock import (
    CLOCK_FILTER, LOW_CONTRAST_CUT, SCENE_CUT_THRESHOLD, SCENE_FRAME,
    merge_shot_cuts, read_frame_clock, scene_cuts,
)
from voice_studio.vision.scene.selection import SCROLL_SAMPLE_MS, frame_selection, scene_source_inputs, scroll_clock
from voice_studio.vision.scene_sampling import DEFAULT_OBJECT_SAMPLING, evenly_spaced, label_visible_faces, sample_plan
from voice_studio.vision.video_colors import hex_rgb, mean_rgb
from voice_studio.vision.video_revolver import VISION, VISUAL_SLOT, probe_video, run_worker

from voice_paths import model_path, temporary_directory

PILOT_OCR_BUDGET = 256
EARLY_SCAN_SLOT = Lock()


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


def scene_plan(scan, supplied_cuts, object_sampling):
    """
    Merge supplied_cuts into scan and return cuts, start times in ms and ordered samples.

    Use object_sampling for the baseline. Augmentation updates scan change evidence in place.
    """
    frames, native_cuts, changes = scan[:3]
    cuts = merge_shot_cuts(frames, native_cuts, supplied_cuts)
    shot_starts = [frames[index][1] for index in sorted(cuts) if 0 < index < len(frames)]
    plan = sample_plan(frames, cuts, object_sampling)
    if len(scan) == 4:
        from voice_studio.vision.scene.peaks import augment_peaks

        augment_peaks(plan, frames, cuts, scan[3])
    if changes and changes["status"] == "ok":
        augment_samples(plan, frames, cuts, native_cuts, shot_starts, changes)
    return cuts, shot_starts, plan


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
            cuts, shot_starts, plan = scene_plan(scan, supplied_cuts, object_sampling)
            if not colors_only and not window:
                from voice_studio.compute_schedule import scene_ready
                if job:
                    job.starts = shot_starts
                else:
                    scene_ready(formats, shot_starts, evidence)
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
            batch = job.samples if job and not colors_only and not window else None
            resolved = None
            if batch is not None:
                from voice_studio.inference_pilot import event
                resolved, reused = batch.resolve(source, inputs, shot_starts, plan, root)
                event("scene_early_reuse", reused=reused, samples=len(plan), missing=len(plan) - reused)
            # Mask routing always uses the completed view, including on a pixel cache hit.
            label_visible_faces(plan, evidence.get("timeline") or {})
            if resolved is not None:
                root = resolved
            else:
                decode_samples(inputs, root, plan, thumbnails=colors_only)
            decoded = perf_counter()
            request = {"sampling": "shots", "objectSampling": object_sampling, "samples": plan,
                       "colorsOnly": colors_only}
            if resolved is not None and reused and getattr(job, "proposals", None):
                from voice_studio.vision.scene.streaming import attach_ready
                attach_ready(request, job.proposals)
            features = {} if colors_only else scene_pilot_features()
            if not colors_only:
                from voice_studio.vision.scene.streaming import admit_screen_lane
                if admit_screen_lane():
                    request["parallelScreens"] = True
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
            publish_mosaics(result, root, publish_mosaic, mosaic_markdown)
            if changes:
                attach_changes(result, changes)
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
    return decoding.scan_frames(ffmpeg, inputs, folder, include_scores=include_scores)


def decode_samples(inputs, folder, plan, *, thumbnails=False, native=False, lossless=False,
                   max_side=1920, timeout=900):
    """Extract selected frames, optionally preserving low-contrast contours in bounded PNGs."""
    return decoding.decode_samples(ffmpeg, inputs, folder, plan, thumbnails=thumbnails, native=native,
                                   lossless=lossless, max_side=max_side, timeout=timeout)


def dense_scroll_samples(folder, request, candidates):
    """Decode only a capped subset of panel-motion intervals; OCR is deferred to the mosaic."""
    from voice_studio.vision.scene import screens

    return screens.dense_scroll_samples(folder, request, candidates, decode_samples)


def detail_screen_states(folder, request, screens, interfaces):
    """Read changed large regions from native frames using the screenshot analyzer."""
    from voice_studio.vision.scene import screens as screen_pass

    return screen_pass.detail_screen_states(folder, request, screens, interfaces, decode_samples)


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
        image = read_frame(folder / f"{index:04}.jpg", cv2)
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
    with recognition_scope(folder) as recognition:
        result = analyze_scene_request(folder, request, cv2)
    return {**result, "recognitionPreprocessing": recognition.summary()}


def analyze_scene_request(folder, request, cv2):
    """Reuse exact OCR inputs within one scene while retaining explicit pilot budgets."""
    return analyze_with_budget(folder, request, cv2, analyze_scene_frames)


def recognize_primary_ocr(jobs, samples=()):
    """Apply the same crop order, cap and OCR options in either execution mode."""
    from voice_studio.vision.scene_ocr import recognize

    selected = primary_jobs(jobs, samples)
    started = perf_counter()
    readings, statuses = recognize(selected)
    return readings, statuses, len(selected), round((perf_counter() - started) * 1000)


def prepare_primary_ocr(folder, samples, cv2):
    """Prepare only the independent transcript-free full-frame OCR work."""
    jobs = prepare_jobs(folder, samples, cv2, ocr_jobs)
    return recognize_primary_ocr(jobs, samples)


def analyze_scene_frames(folder, request, cv2, *, ocr=None):
    """Optionally overlap independent OCR and object work in a single scene worker."""
    if not parallel_primary_ocr(request):
        return measure_scene_frames(folder, request, cv2, ocr=ocr)
    from voice_studio.vision.scene.streaming import ui_lane
    primary = primary_worker(folder, request, cv2, prepare_primary_ocr, graphic_preparation_parallel)
    with primary as pending, ui_lane(request.get("parallelScreens") is True) as ui:
        primary, pool, graphics = pending
        # A dedicated, bounded pool avoids waiting behind OCR in the auxiliary lane.
        edges = (ThreadPoolExecutor(max_workers=2, thread_name_prefix="ui-edge")
                 if graphic_preparation_parallel() else nullcontext(None))
        with edges as edge_pool:
            return measure_scene_frames(folder, request, cv2, ocr=ocr, primary=primary,
                                        auxiliary=pool, graphics=graphics, edge_pool=edge_pool, ui=ui)


def measure_scene_frames(folder, request, cv2, *, ocr=None, primary=None, auxiliary=None,
                         graphics=None, edge_pool=None, ui=None):
    """
    Measure the ordered samples in folder and return a scene report for request.

    Use the worker cv2 runtime and optional ocr budget. With a primary OCR future,
    defer all screen passes until its result is available, then reuse auxiliary
    and graphics for native crops. The optional edge pool works within one
    image at a time. Cancellation and primary failures propagate.
    """
    from voice_studio.vision.camera_motion import CameraMotion
    from voice_studio.vision.depth_scene import annotate_depth
    from voice_studio.vision.scene_ocr import OcrSignatureScratch, recognize
    from voice_studio.vision.scene.objects import SceneObjects
    from voice_studio.vision.scene.screens import SceneScreens
    from voice_studio.vision.ui_activity import UIActivity

    from voice_studio.vision.scene.streaming import PhaseTimes
    phases = PhaseTimes()
    objects = SceneObjects(folder, request, cv2, model_path("vision", "nanodet.onnx"), is_replacement)
    frames, jobs, history = [], [], {}
    ocr_scratch = OcrSignatureScratch() if primary is None else None
    colors = {}
    camera = CameraMotion()
    screens = SceneScreens(folder, request, cv2, decode_samples)
    ui_activity = UIActivity(edge_pool=edge_pool, early=request.get("earlyUi"))
    motion_seconds = 0
    for sample, path, image in objects.samples():
        if graphics is not None and sample["ocr"]:
            graphics.submit(path, image)
        if not sample.get("changeOnly"):
            add_shot_color(colors, sample, image, cv2)
            if ui is None:
                ui_activity.add(image, sample)
            motion_started = perf_counter()
            camera.add(image, sample)
            motion_seconds += perf_counter() - motion_started
        frame = {"timeMs": sample["timeMs"], "sourceFrame": sample["sourceFrame"],
                 "shot": sample["shot"], "text": [], "objects": [], "objectChecked": False}
        objects.observe(sample, path, image, frame)
        if sample["ocr"]:
            frame["panelChecked"] = True
            if primary is None:
                jobs.extend(ocr_jobs(image, path, sample, history, scratch=ocr_scratch))
            if ui is None:
                screens.sample(image, path, sample, frame["objects"])
        if ui is not None:
            ui.submit(ui_activity, screens, image, path, sample, frame["objects"])
        frames.append(frame)
    if ui is not None:
        ui.finish()
        from voice_studio.vision.scene import concurrent_passes
        concurrent_passes.predecode(ui.worker, screens, decode_samples)
        concurrent_passes.start_dense(auxiliary, edge_pool, primary, screens, objects, dense_scroll_samples)
    phases.end("frames")
    try:
        small_report = objects.confirm(frames)
    finally:
        # The nested pixel readers must finish before the edge pool can close.
        if screens.pending_dense is not None:
            screens.pending_dense.exception()
    phases.end("confirmation")
    if primary is None:
        readings, ocr_stages, primary_crops, ocr_ms = recognize_primary_ocr(jobs, request["samples"])
    else:
        readings, ocr_stages, primary_crops, ocr_ms = primary.result()
    phases.end("ocr_wait")
    screens.prepare(readings, objects.display_candidates, auxiliary, graphics, graphic_preparation_parallel)
    phases.end("prepare")
    from voice_studio.vision.scene.panel_workers import panel_workers
    from voice_studio.vision.scene.region_prefetch import consume, region_prefetch
    with region_prefetch(ui, objects.detector, folder, request["samples"]) as pending_regions:
        with panel_workers(edge_pool if ui is not None else None):
            interfaces = screens.layouts(dense_scroll_samples, detail_screen_states)
    phases.end("layouts")
    with consume(objects.detector, pending_regions):
        change_objects, change_recognition = recognize_changes(
            objects.detector, request["samples"], frames, folder, interfaces, ocr, recognize,
        )
    phases.end("changes")
    pending_depth = None
    if ui is not None and not objects.track and objects.signals is None:
        pending_depth = concurrent_passes.start_depth(ui.worker, frames, request["samples"], folder, cv2)
    pilot_results = screens.pilots(frames, ocr, recognize)
    phases.end("pilots")
    objects.finish(frames, pilot_results)
    # A load failure leaves no network to inspect. Report the frozen selection for this job.
    pico = getattr(objects.detector, "picodet", False) is True
    if objects.detector is None:
        pico = current_snapshot().selected("vision.objects", default="builtin.nanodet") == "builtin.picodet"
    stages = {"picodet" if pico else "nanodet": objects.status}
    for feature, result in pilot_results.items():
        if result.get("status") in ("failed", "partial"):
            stages[feature] = result["status"]
    interface_report = screens.merge(frames, stages)
    phases.end("tracks")
    if pending_depth is not None:
        depth_assist = concurrent_passes.apply_depth(pending_depth, frames, request["samples"], folder, cv2)
    else:
        depth_assist = annotate_depth(frames, request["samples"], folder, cv2)
    phases.end("depth")
    phases.publish()
    cpu_ms, peak_mib = process_usage()
    object_report = objects.report()
    result = {
        "status": "ok", "depthAssist": depth_assist, "stages": {**stages, **ocr_stages},
        "sampling": request["sampling"], **pilot_results, **object_report, **interface_report,
        "interfaceMs": round(1000 * (perf_counter() - screens.started)),
        "ocrPasses": primary_crops, "ocrMs": ocr_ms,
        "cameraMotion": camera.intervals, "cameraMotionMs": round(motion_seconds * 1000),
        "cameraMotionStatus": "ok" if camera.intervals else "unmeasured",
        "pythonWorkerCpuMs": cpu_ms, "pythonWorkerPeakMiB": peak_mib,
        "frames": frames, "shotColors": summarize_shot_colors(colors), "uiActivity": ui_activity.summary(),
    }
    if request["objectSampling"] == "shot-tiles":
        result["objectTiledShots"] = sorted(objects.tiled_shots)
    if small_report is not None:
        result["smallObjectPass"] = small_report
    if change_objects is not None:
        result["frameChangeObjects"] = change_objects
    if change_recognition is not None:
        result["frameChangeRecognition"] = change_recognition
    return result


if __name__ == "__main__":
    if sys.argv[1] in ("--screenshot", "--scroll-screenshots"):
        report = screenshot_report(sys.argv)
    else:
        report = analyze_frames(Path(sys.argv[1]))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
