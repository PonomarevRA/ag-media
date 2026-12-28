"""Dependency-keyed checkpoints for the common short-media pipeline.

Only settings and completed raw stage outputs are shared. Editorial profile bindings
are reapplied later by the graph publisher. Code/model changes conservatively invalidate
all stages; layer options and environment changes invalidate only their dependants.
"""

from voice_studio.mod_runtime import layer_fingerprint

from contextlib import contextmanager
from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
import os
from threading import Lock
from time import perf_counter

from voice_paths import ensure_temporary_root, workspace_temp
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.core.optional_runtime import runtime_path
from voice_studio.core.storage_cache import use_cache
from voice_studio.graph.media_analysis_revolver import AnalysisRevolver, analysis_fingerprint, file_identity, result_fingerprint
from voice_studio.graph.frame_change_graph import pilot_ocr_incomplete
from voice_studio.graph.media_stage_selection import StageSelection
from voice_studio.vision.recognition_input_policy import OCR_FRAME_SELECTION_ENV, RECOGNITION_INPUT_ENV
from voice_studio.vision.spatial_color import SPATIAL_COLOR_ENV
from voice_studio.vision.video_activity_chunks import STEP

DECODER_ENV = ("AG_DAG_CURSOR", "AG_DAG_FRAME_SLOTS", "AG_DAG_RSS_MIB",
               "AG_DAG_SELECTIVE", "AG_DAG_GPU_BGR", "AG_DAG_ASYNC_BGR",
               "AG_DAG_DECODER_TRIAL", "AG_DAG_WINDOW_DECODER", "AG_MEDIA_PILOT_DEVICE")

LAYER_ENV = {
    "object_review": (RECOGNITION_INPUT_ENV, "AG_DAG_PARTIAL"),
    "voice": ("VOICE_SPEAKER_EMBEDDING_MODE", "VOICE_SPEAKER_EMBEDDING_TIMEOUT_SECONDS"),
    "speaker-review": (*DECODER_ENV, "VOICE_SPEAKER_EMBEDDING_MODE", "VOICE_SPEAKER_EMBEDDING_TIMEOUT_SECONDS"),
    "speech": ("VOICE_ASR_PARALLEL", "VOICE_WHISPER_CLI", "AG_WHISPER_REUSE"),
    "audio": ("VOICE_AUDIO_CLASSIFIER", "VOICE_PITCH_BACKEND", "VOICE_SOUND_STREAM_CHUNK_MS"),
    "visual": (*DECODER_ENV, "VOICE_YUNET_SAMPLING", "VOICE_PERSON_FACE_PILOT", "VOICE_CLOTHING_PROFILE", RECOGNITION_INPUT_ENV, SPATIAL_COLOR_ENV),
    "people": ("VOICE_CLOTHING_PROFILE", RECOGNITION_INPUT_ENV),
    "scene": (*DECODER_ENV, "AG_DAG_OCR_PRIME", "VOICE_SCENE_OCR", "VOICE_SCENE_OCR_WORKERS", "VOICE_VIDEO_PARALLEL", RECOGNITION_INPUT_ENV,
              SPATIAL_COLOR_ENV, OCR_FRAME_SELECTION_ENV, "AG_MEDIA_ADAPTIVE_FRAMES", "AG_MEDIA_OCR_REUSE",
              "AG_DAG_GUARD", "AG_DAG_EARLY", "AG_DAG_DELTA", "AG_DAG_POOL", "AG_DAG_SHARE",
              "AG_DAG_UI", "AG_DAG_VISION", "AG_DAG_WINDOWS",
              "AG_DAG_UI_LANE", "AG_DAG_AUTO",
              "AG_MEDIA_SCENE_REUSE", "AG_MEDIA_FRAME_POOL_MIB", "AG_MEDIA_FLOW_METAL"),
}


def source_digest(source):
    """Stream the source without retaining a second copy of its bytes in RAM."""
    digest = sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class IncrementalStages:
    """Checkpoint successful JSON reports and expose actual read/compute timings."""

    def __init__(self, revolver, revision, selection=None):
        self.revolver = revolver
        self.revision = revision
        self.selection = selection or StageSelection()
        self.pointer_lock = Lock()
        manifest = revolver.load("layer-pointers", required=("layers",))
        if manifest:
            # Metadata reads are not completed worker/checkpoint reuse.
            revolver.add_count("reused", -1)
        self.manifest = manifest if manifest and isinstance(manifest.get("layers"), dict) else {"layers": {}}
        if not isinstance(self.manifest.get("retryScenes"), dict):
            self.manifest.pop("retryScenes", None)

    def run(self, name, settings, upstream, operation, valid, *, publish=None, emit=None, fallback=None,
            selection_layer=None, retain=None):
        """
        Load a validated completed result or run the identical production operation.

        The upstream value must contain every measured input consumed by this stage.
        Failed or unavailable results stay usable by callers but never become cache hits.
        An internal stage may share another layer's selection and force policy.
        """
        started = perf_counter()
        environment = {key: os.environ.get(key) for key in LAYER_ENV[name]}
        environment["mods"] = layer_fingerprint(name)
        if name == "speech":
            from voice_studio.speech.gigaam import gigaam_ready

            environment["gigaamReady"] = gigaam_ready()
        if name == "scene":
            from voice_studio.vision.depth_anything import model_stamp

            if (depth := model_stamp()) is not None:
                environment["depthAnything"] = depth
        if name in {"visual", "people"}:
            # Installing MediaPipe also enables hair and appearance sampling in the face pass.
            marker = runtime_path("mediapipe") / ".studio-ready"
            try:
                environment["mediapipe"] = file_identity(marker)
            except FileNotFoundError:
                pass
        key = result_fingerprint([self.revision, settings, environment, upstream])
        requested_key, requested_settings = key, settings
        pointer = self.manifest["layers"].get(name)
        if not isinstance(pointer, dict) or not isinstance(pointer.get("key"), str) or len(pointer["key"]) != 64 or any(character not in "0123456789abcdef" for character in pointer["key"]):
            pointer = None
        layer = selection_layer or name
        active = self.selection.runs(layer)
        input_hash = result_fingerprint([self.revision, environment, upstream])
        dependency_only = self.selection.requested is not None and layer not in self.selection.requested
        if (not active or dependency_only) and pointer and pointer.get("inputHash") == input_hash:
            key = pointer["key"]
            settings = pointer.get("settings", settings)
        checkpoint = self.revolver.child(name).child(key)
        forced = layer in self.selection.forced
        retry = name == "scene" and key in self.manifest.get("retryScenes", {})
        saved = None if forced or retry else checkpoint.load("complete", required=("result", "digest"))
        digest = None
        reused = False
        if saved and isinstance(saved["result"], dict):
            try:
                digest = result_fingerprint(saved["result"])
                reused = saved["digest"] == digest and valid(saved["result"])
                if reused and retain is not None:
                    reused = retain(saved["result"])
            except (TypeError, ValueError):
                reused = False
        if saved and not reused:
            self.revolver.add_count("reused", -1)
        if reused:
            result = saved["result"]
            complete = retained = True
        elif not active:
            state = "invalidated" if pointer else "pending"
            if layer == name:
                self.selection.mark(name, state)
            if emit is not None:
                emit({"cacheLayer": name, "state": state, "selected": False})
            return deepcopy(fallback) if fallback is not None else {}
        else:
            # A dependency pointer can be corrupt: its old settings describe only
            # a valid reused result, never the current operation closure.
            key, settings = requested_key, requested_settings
            checkpoint = self.revolver.child(name).child(key)
            if emit is not None:
                # Report a cache miss independently of the real worker stage events.
                emit({"cacheLayer": name, "cacheHit": False})
            result = operation()
            digest = result_fingerprint(result)
            complete = valid(result)
            retained = complete and (retain is None or retain(result))
            if name == "scene":
                check_cancelled()
                if forced and not retained and pointer:
                    # A failed refinement leaves the last good checkpoint intact
                    # for rollback, but the next active request must retry this key.
                    with self.pointer_lock:
                        self.manifest.setdefault("retryScenes", {})[key] = True
                        self.revolver.save("layer-pointers", self.manifest)
            if retained:
                checkpoint.save("complete", {"result": result, "digest": digest})
        if complete and not retained:
            # Serve the repaired response, but do not learn speed from degraded OCR.
            from voice_studio import inference_pilot, runtime_policy
            runtime_policy.mark_layer(False, False)
            inference_pilot.event("dag_quality", layer=name, admitted=False, reason="degraded-ocr")
        # Some providers return partial evidence without emitting a terminal UI event.
        if reused or not complete:
            from voice_studio.runtime_policy import mark_layer
            mark_layer(reused, complete)
        if layer == name:
            self.selection.mark(name, "reused" if reused else ("done" if complete else "failed"))
        if retained:
            with self.pointer_lock:
                if retry:
                    self.manifest["retryScenes"].pop(key, None)
                self.manifest["layers"][name] = {"key": key, "inputHash": input_hash, "settings": settings}
                self.revolver.save("layer-pointers", self.manifest)
        elapsed = round((perf_counter() - started) * 1000)
        self.revolver.counts.setdefault("layers", {})[name] = {
            "reused": reused, "elapsedMs": elapsed, "key": key, "resultHash": digest,
        }
        if reused and emit is not None:
            replay_progress(name, settings, result, emit, elapsed)
        if reused and publish is not None:
            publish(result)
        return result

    def scene(self, view, sampling, work, operation, publish_mosaic, emit):
        """Retain mosaic bytes with the scene and republish generation-owned URLs on hits."""
        def measure():
            mosaics = []

            def capture(index, path, markdown=None):
                """Keep the image before the worker removes its temporary directory."""
                mosaics.append({"index": index, "png": b64encode(path.read_bytes()).decode("ascii")})
                return None

            scene = operation(capture if publish_mosaic else None)
            # A cached report must not point at an expired earlier UI generation.
            scene = deepcopy(scene)
            for page in scene.get("interfaceScrolls", []):
                page.pop("previewUrl", None)
            return {"scene": scene, "mosaics": mosaics}

        saved = self.run("scene", {"sampling": sampling, "mosaic": publish_mosaic is not None}, scene_inputs(view),
                         measure, lambda report: usable_scene(report.get("scene") or {}), emit=emit,
                         retain=retain_scene if os.environ.get("AG_DAG_GUARD") == "1" else None)
        scene = saved.get("scene")
        if scene is None:
            return None
        if publish_mosaic:
            for image in saved["mosaics"]:
                index = image["index"]
                path = work / f"cached-scroll-{index}.png"
                path.write_bytes(b64decode(image["png"], validate=True))
                pages = scene.get("interfaceScrolls", [])
                if not 0 <= index < len(pages):
                    continue
                page = pages[index]
                from voice_studio.vision.scene.mosaics import mosaic_markdown

                markdown = mosaic_markdown(page)
                url = publish_mosaic(index, path, markdown) if markdown else publish_mosaic(index, path)
                if url:
                    page["previewUrl"] = url
        return scene


@contextmanager
def incremental_stages(root, source, revolver=None, selection=None):
    """Share protected external scratch storage between file/UI and MCP callers."""
    digest = None
    if revolver is None:
        ensure_temporary_root()
        digest = source_digest(source)
        directory = workspace_temp(root) / "analysis-checkpoints" / "short-v1" / digest
        revolver = AnalysisRevolver(directory)
    # Unknown resource/environment switches are conservative shared dependencies.
    layer_keys = {key for keys in LAYER_ENV.values() for key in keys}
    # The delay only schedules the same scan; changing it leaves completed evidence valid.
    common_keys = sorted(key for key in os.environ if key.startswith(("VOICE_", "AG_PRIVACY_"))
                         and key not in layer_keys and key != "VOICE_SCENE_SCAN_DELAY")
    revision = analysis_fingerprint("short-v1", {}, environment_names=common_keys)
    if digest is not None:
        from voice_studio.runtime_policy import bind
        bind(digest, revision, selection is not None and selection.selective)
    if revolver.directory is None:
        yield IncrementalStages(revolver, revision, selection)
    else:
        group = workspace_temp(root) / "analysis-checkpoints"
        with use_cache(group, revolver.directory):
            yield IncrementalStages(revolver, revision, selection)


def complete_activity(coverage, *, require_tail=False):
    """
    Require contiguous measured windows on the local video clock in milliseconds.

    Older reports may omit coveredEndMs and durationMs. Where present, these
    bounds must agree with each window and the final duration respectively.
    A worker reporting a partial result must have a sub-frame tail to explain it.
    """
    windows = coverage.get("windows") if isinstance(coverage, dict) else None
    if not isinstance(windows, list) or not windows:
        return False
    cursor = 0
    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            return False
        start, end = window.get("startMs"), window.get("endMs")
        if type(start) is not int or type(end) is not int or start != cursor or start >= end:
            return False
        status = window.get("status")
        if status != "ok":
            # Only a final remainder shorter than one 25 fps proxy frame is harmless.
            if status != "no-video" or index == 0 or index != len(windows) - 1 or end - start >= STEP:
                return False
        expected = end if status == "ok" else start
        if window.get("coveredEndMs", expected) != expected:
            return False
        cursor = end
    if require_tail and windows[-1]["status"] != "no-video":
        return False
    return cursor == coverage.get("durationMs", cursor)


def usable_visual(result):
    """
    Check face coverage independently of whether active-speaker scoring ran.

    Silence skips scoring but still requires every measured face window. Some
    older providers publish only successful stage statuses without window data.
    """
    evidence = result.get("videoEvidence")
    stages = evidence.get("stages") if isinstance(evidence, dict) else None
    if not isinstance(stages, dict) or not stages:
        return False
    if (result.get("speakerReview") or {}).get("status") == "failed":
        return False
    partial = False
    for stage, status in stages.items():
        if status == "ok" or (status == "no-phrases" and stage in ("light-asd", "yunet")):
            continue
        if status != "partial" or stage not in ("light-asd", "facial-expressions"):
            return False
        partial = True
    if "activityCoverage" in evidence:
        return complete_activity(evidence["activityCoverage"], require_tail=partial)
    return not partial


def usable_window_visual(result):
    """
    Validate a window's saved face evidence before restoring its speaker bindings.
    """
    return (isinstance(result.get("segments"), list)
            and usable_visual({"videoEvidence": result.get("evidence")}))


def retain_scene(report):
    """Keep transient OCR repairs out of trusted checkpoints, including UI-only failures.

    A normal Tesseract-only run remains eligible on a machine without Vision.
    A valid blank reading is also eligible. No reference text or count is assumed.
    """
    scene = report["scene"]
    changes = (scene.get("frameChanges") or {}).get("recognition") or {}
    groups = (scene.get("stages"), scene.get("interfaceOcrStatuses"), changes.get("ocr"))
    return all(value == "ok" for statuses in groups if statuses for value in statuses.values())


def usable_scene(result):
    """Cache complete detection and OCR, including crops recovered by the fallback."""
    stages = result.get("stages", {})
    ocr_recovered = stages.get("apple-vision") == "partial" and stages.get("tesseract") == "ok"
    workers_complete = all(status == "ok" or (name == "apple-vision" and ocr_recovered)
                           for name, status in stages.items())
    changes = result.get("frameChanges") or {}
    return (result.get("status") == "ok" and result.get("interfaceStatus", "ok") == "ok"
            and workers_complete and not pilot_ocr_incomplete(result)
            and (result.get("depthAssist") or {}).get("status") not in ("failed", "partial")
            and changes.get("status", "ok") == "ok"
            and (result.get("frameChangeObjects") or {}).get("status", "ok") == "ok")


def usable_speech(result):
    """
    Retry provider failures while keeping silence and completed recovery with uncertain cues.
    """
    if not isinstance(result, dict) or not isinstance(result.get("segments"), list) or result.get("speakerWarning"):
        return False
    fallback = result.get("recognitionFallback")
    if fallback is not None and (not isinstance(fallback, dict) or fallback.get("reason") == "recognition-failed"):
        return False
    recovery = result.get("recognitionRecovery")
    return recovery is None or (isinstance(recovery, dict) and recovery.get("status") == "done")


def usable_window_speech(result):
    """
    Require a finished PCM window and the same recognition guarantees as a short upload.
    """
    for key in ("offset", "audioMs"):
        if type(result.get(key)) is not int or result[key] < 0:
            return False
    return result.get("status") in ("ok", "empty") and usable_speech(result.get("local"))


def scene_inputs(evidence):
    """Return the face timeline and shot cuts actually consumed by review_scene.

    Figure/gaze worker timings, portraits and speech bindings are not scene-detector
    inputs. Keep their unrelated changes out of the scene key in both execution modes.
    """
    evidence = evidence or {}
    return {"timeline": evidence.get("timeline") or {},
            "shots": (evidence.get("editorTimeline") or {}).get("shots", [])}


def replay_progress(name, settings, result, emit, elapsed):
    """
    Replay completed or skipped UI stages from a short report or its window wrapper.
    """
    names = {"object_review": ["object-review"], "audio": ["audio-layers"], "scene": ["scene"], "people": ["person-layer"], "voice": ["voice-profiles"],
             "speaker-review": ["speaker-review"],
             "visual": ["light-asd", "yunet"],
             "speech": ["whisper", "dialogue-pauses"]}[name]
    speech = result.get("local", result)
    if name == "speech":
        emit({"durationMs": speech.get("durationMs", result.get("audioMs", 0))})
        if settings.get("speakers"):
            names.append("diarization")
        if speech.get("recognitionRecovery"):
            names.append("whisper-recovery")
    if name == "visual" and "evidence" not in result and not settings.get("separateSpeakerReview"):
        names.append("speaker-review")
    for stage_name in names:
        state = "done"
        reason = None
        detail = None
        if stage_name == "whisper":
            from voice_studio.speech.gigaam import GIGAAM_MODEL

            if speech.get("recognitionModel") == GIGAAM_MODEL:
                detail = "GigaAM-v4"
        if name == "speech" and result.get("status") == "empty":
            state = "skipped"
        if name in ("visual", "speaker-review"):
            measured = (result.get("videoEvidence") or result.get("evidence") or {}).get("stages", {})
            if stage_name == "speaker-review":
                review = result.get("speakerReview") or {}
                if not review or review.get("status") == "skipped":
                    state = "skipped"
                    reason = review.get("reason") or "Причина пропуска отсутствует в сохранённом анализе"
            elif measured.get(stage_name) in ("no-phrases", "no-video"):
                state = "skipped"
            elif measured.get(stage_name) == "partial":
                state = "partial"
        emit({"stage": stage_name, "state": state, "reused": True, "cacheHit": True,
              "cacheLayer": name, "elapsedMs": elapsed, **({"reason": reason} if reason else {}),
              **({"detail": detail} if detail else {})})
