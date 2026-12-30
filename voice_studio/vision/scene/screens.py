"""Collect dense scroll and native screen evidence, then merge it with primary OCR."""

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import logging
from pathlib import Path
import subprocess
from time import perf_counter

from voice_studio.vision.image_status import ocr_status
from voice_studio.vision.frame_pool import read_frame
from voice_studio.mod_runtime import is_replacement, submit_with_context
from voice_studio.mods.errors import ModError
from voice_studio.vision.scene.selection import SCROLL_SAMPLE_MS
from voice_studio.vision.scene_sampling import evenly_spaced


MAX_SCROLL_FRAMES = 320
PANEL_SAMPLE_MS = 400


def dense_scroll_samples(folder, request, candidates, decode_samples):
    """
    Decode a bounded subset of the moving and stable panels in candidates.

    Use the scroll clock from request, write extra images under folder via
    decode_samples and return their source ordinals with the matched panels.
    """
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
    from voice_studio.vision.scene.panel_workers import ordered

    def inspect(index, sample):
        """Read one independent crop while keeping hint selection on its own timestamp."""
        path = target / f"{index:04}.jpg"
        if not path.is_file():
            return None
        image = read_frame(path, cv2)
        if image is None:
            return None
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
            return sample["shot"], sample["timeMs"], path, region, sample["sourceFrame"]
        return None

    return [row for row in ordered(inspect, enumerate(selected)) if row is not None]


def decode_detail(folder, request, plan, decode_samples):
    """Resolve the native detail frame paths without reading or changing UI state."""
    native = folder / "screen-native"
    native.mkdir()
    frames = list({row["sourceFrame"]: row for row in plan}.values())
    decode_samples(request["scrollInputs"], native, frames, native=True, timeout=35)
    return {row["sourceFrame"]: native / f"{index:04}.png" for index, row in enumerate(frames)}


def detail_screen_states(folder, request, screens, interfaces, decode_samples):
    """
    Read the native states planned by screens from the scroll source in request.

    Run decode_samples once per batch under folder. Merge successful layouts into
    interfaces in plan order and return a partial status on decode or crop failures.
    """
    import cv2
    from voice_studio.vision.scene_objects import iou
    from voice_studio.vision.screen_analysis import screenshot_layout

    started = perf_counter()
    plan = screens.detail_states.plan()
    if not plan or not request.get("scrollInputs"):
        return {"status": "no-candidates", "planned": 0, "analyzed": 0}
    native = folder / "screen-native"
    pending = getattr(screens, "pending_detail", None)
    try:
        paths = (pending.result() if pending is not None else
                 decode_detail(folder, request, plan, decode_samples))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"status": "partial", "planned": len(plan), "analyzed": 0}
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



class SceneScreens:
    """Keep screen observations and their OCR statuses local to one worker request."""

    def __init__(self, folder, request, cv2, decode_samples):
        """
        Retain the worker folder, request and native decoder for later OCR passes.

        Use cv2 from the active vision runtime to classify recoverable image failures.
        """
        from voice_studio.vision.screen_analysis import ScreenAnalysis

        self.folder = folder
        self.request = request
        self.cv2 = cv2
        self.decode_samples = decode_samples
        self.screens = ScreenAnalysis()
        self.frame_paths = {}
        self.pending_dense = None

    def sample(self, image, path, sample, objects):
        """
        Associate the decoded image at path and its detected objects with the sample clock.
        """
        self.frame_paths[sample["timeMs"]] = path
        self.screens.sample(image, path, sample, objects)

    def prepare(self, readings, display_candidates, auxiliary, graphics, allow_parallel):
        """
        Retry display_candidates against primary readings before any panel recognition.

        When allow_parallel permits reuse of the auxiliary thread, prepare native graphic
        crops from graphics without consuming the targeted OCR budget.
        """
        from voice_studio.vision.screen_perspective_ocr import retry_display_ocr

        self.started = perf_counter()
        self.readings = readings
        self.perspective_ocr = None
        if display_candidates:
            try:
                self.perspective_ocr = retry_display_ocr(
                    self.folder, display_candidates, readings, selection_mode=self.request.get("ocrFrameSelection"),
                )
            except (OSError, RuntimeError, ValueError, self.cv2.error):
                logging.getLogger(__name__).exception("Perspective display OCR failed, preserving scene evidence")
                self.perspective_ocr = {"status": "failed"}
        from voice_studio.vision.scene_graphic_ui import prepare_scene_graphic_ui

        self.graphic_prepare = None
        if auxiliary is not None and allow_parallel():
            self.graphic_prepare = submit_with_context(
                auxiliary, prepare_scene_graphic_ui, self.folder, self.request, self.frame_paths,
                readings, self.decode_samples, graphics,
            )

    def layouts(self, dense_samples, detail_states):
        """
        Merge dense_samples and detail_states into one layout per observed timestamp.

        Return the shared interfaces for change recognition before the optional UI pilots.
        """
        from voice_studio.vision.screen_analysis import merge_scroll_layouts
        from voice_studio.vision.screen_states import read_screen_states

        from voice_studio.vision.scene.streaming import PhaseTimes
        timings = PhaseTimes()
        screens = self.screens
        started = perf_counter()
        if self.pending_dense is None:
            screens.retain_recognized_screens(self.readings)
            self.supplemental = dense_samples(self.folder, self.request, screens.scroll_candidates)
        else:
            self.supplemental = self.pending_dense.result()
        timings.end("dense")
        mosaics = {}
        self.scrolls, self.scroll_statuses = screens.scroll(
            mosaics, (row[:4] for row in self.supplemental), folder=self.folder,
            include_mosaic_files=self.request.get("includeMosaicFiles", False),
        )
        self.scroll_ms = round(1000 * (perf_counter() - started))
        timings.end("registration")
        self.interfaces, self.crops, self.statuses = screens.summarize(
            self.frame_paths, self.readings, self.scrolls, supplemental=self.supplemental,
        )
        merge_scroll_layouts(self.interfaces, mosaics)
        screens.retain_panels(self.interfaces, self.scrolls, self.supplemental)
        timings.end("summary")
        self.details = detail_states(self.folder, self.request, screens, self.interfaces)
        timings.end("native")
        # Prefer the original candidate when both observations refer to the same frame.
        state_samples = {(shot, stamp): (shot, stamp, path, region)
                         for shot, stamp, path, region, *_ in [*self.supplemental, *screens.scroll_candidates]}
        try:
            self.state_count, states = read_screen_states(self.folder, state_samples.values(), self.interfaces)
        except (OSError, ValueError, self.cv2.error, ModError, subprocess.SubprocessError):
            logging.getLogger(__name__).exception("Screen state analysis failed, preserving scene evidence")
            self.state_count, states = 0, {"screen-state": "failed"}
        timings.end("states")
        timings.publish("layout_phases_ms")
        self.state_failed = states.get("screen-state") == "failed"
        self.statuses.update({f"states-{key}": value for key, value in states.items()})
        return self.interfaces

    def pilots(self, frames, ocr, recognize):
        """
        Extend frames with observed UI states before continuing text tracks.

        Respect the optional ocr budget and use recognize for targeted text.
        Return per-pilot outcomes in the order in which they were produced.
        """
        from voice_studio.vision.scene_graphic_ui import measure_scene_graphic_ui

        features = self.request.get("pilotFeatures") or {}
        pilot_results = {}
        state_samples_extra = []
        if features.get("interfaceStateOcr") or features.get("smallUiControls"):
            from voice_studio.vision.scene_screen_pilots import analyze_screen_pilots

            pilot_results, state_samples_extra = analyze_screen_pilots(
                self.folder, self.request, self.interfaces, self.supplemental,
                self.screens.scroll_candidates, self.decode_samples, ocr=ocr,
            )
        try:
            pilot_results["graphicUiDetails"] = measure_scene_graphic_ui(
                self.folder, self.request, self.frame_paths, self.readings, self.interfaces,
                self.decode_samples, ocr=ocr, prepare=self.graphic_prepare,
            )
        except (OSError, ValueError, RuntimeError, self.cv2.error, ModError, subprocess.SubprocessError):
            logging.getLogger(__name__).exception("Graphic UI detail failed, preserving scene evidence")
            pilot_results["graphicUiDetails"] = {"status": "failed"}
        present = {frame["timeMs"] for frame in frames}
        for shot, stamp, _, _, source_frame in (*self.supplemental, *state_samples_extra):
            if stamp not in present and stamp in self.interfaces:
                frames.append({"timeMs": stamp, "sourceFrame": source_frame, "shot": shot,
                               "text": [], "objects": [], "objectChecked": False})
                present.add(stamp)
        frames.sort(key=lambda row: row["timeMs"])
        if features.get("textTrackContinuation"):
            from voice_studio.vision.scene_text_tracking import read_scene_text_tracks

            with ocr.targeted() if ocr is not None else nullcontext():
                pilot_results["textTrackContinuation"] = read_scene_text_tracks(
                    self.folder, self.request, frames, self.readings, self.frame_paths, recognize, self.cv2,
                )
        return pilot_results

    def merge(self, frames, stages):
        """
        Merge primary OCR and scroll lines into frames, preserving their time order.

        Return interface metrics. Any failed screen pass or degraded UI pilot in
        stages makes this part of the report partial.
        """
        from voice_studio.vision.screen_analysis import merge_readings

        self.statuses.update({f"scroll-{key}": value for key, value in self.scroll_statuses.items()})
        for frame in frames:
            stamp = frame["timeMs"]
            frame["text"] = self.readings.get(stamp, [])
            if stamp not in self.interfaces:
                continue
            frame["interfaces"] = self.interfaces[stamp]
            scroll_lines = []
            for region in self.interfaces[stamp]:
                for row in region["elements"]:
                    if row["basis"] == "scroll-mosaic" and row.get("text"):
                        scroll_lines.append({"text": row["text"], "box": row["box"]})
            if scroll_lines:
                frame["text"] = merge_readings(scroll_lines, frame["text"])
        complete = not self.state_failed and all(
            ocr_status(self.statuses, prefix) == "ok"
            for prefix in ("", "controls-", "scroll-", "states-")
        )
        complete = complete and not any(
            stages.get(feature) in ("failed", "partial") for feature in
            ("interfaceStateOcr", "smallUiControls", "graphicUiDetails")
        )
        report = {
            "interfaceFrames": len(self.interfaces), "interfaceOcrCrops": self.crops,
            "interfaceDetail": self.details, "interfaceStateOcrCrops": self.state_count,
            "interfaceScrolls": self.scrolls, "interfaceScrollMs": self.scroll_ms,
            "interfaceScrollFrames": len(self.supplemental), "interfaceStatus": "ok" if complete else "partial",
            "interfaceOcrStatuses": self.statuses,
        }
        if self.perspective_ocr is not None:
            report["screenPerspectiveOcr"] = self.perspective_ocr
        return report


def screenshot_report(arguments):
    """
    Decode worker arguments for a single screen or a scroll capture manifest.

    Return the requested layout and propagate invalid JSON to the worker process.
    """
    if arguments[1] == "--screenshot":
        from voice_studio.vision.screen_analysis import screenshot_layout
        options = json.loads(arguments[3]) if len(arguments) > 3 else {}
        return screenshot_layout(Path(arguments[2]), **options)
    from voice_studio.vision.screen_scroll import screenshot_scroll_layout

    request = Path(arguments[2])
    return screenshot_scroll_layout(json.loads(request.read_text(encoding="utf-8")), request.parent)
