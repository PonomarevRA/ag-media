"""Collect visual proposals without rewriting the audio transcript or speaker labels."""

from voice_studio.core import container_sdk
from voice_studio.core.analysis_cancel import analysis_check_output
from voice_studio.mod_runtime import model_provider, is_replacement, current_snapshot

from voice_studio.mod_runtime import worker_environment

from contextlib import closing
import json
import os
from pathlib import Path
from math import isfinite
import subprocess
import sys
from threading import BoundedSemaphore
from time import monotonic, perf_counter
from voice_studio.inference_pilot import event as pilot_event
from voice_studio.vision.activity_proxies import signature as proxy_signature

from voice_studio.core.worker_process import worker_command
from voice_studio.core.optional_runtime import runtime_environment, runtime_ready
from voice_studio.vision.activity_window_pool import ordered_windows
from voice_studio.vision.facial_expressions import finalize_expressions
from voice_studio.vision.local_visible_speech import local_visible_speech
from voice_studio.vision.video_activity_chunks import STEP, ActivityTimeline, activity_windows

from voice_studio.core.analysis_stages import MAX_ACTIVITY_CUES, ignore_progress, queued_stage_slot, stage
from voice_studio.synthesis.engines import ROOT, ffmpeg
from voice_paths import dependency_path, model_path, temporary_directory

MODEL = model_path("vision", "yunet.onnx")
SFACE = model_path("vision", "sface-int8.onnx")
VISION = dependency_path("vision")
ASD = dependency_path("light-asd")
ASD_WEIGHTS = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
ASD_LEGACY_WEIGHTS = ASD / "upstream/weight/pretrain_AVA_CVPR.model"
if not ASD_WEIGHTS.is_file() and ASD_LEGACY_WEIGHTS.is_file():
    ASD_WEIGHTS = ASD_LEGACY_WEIGHTS
LEGACY_PYTHON = ROOT / ".engines/coqui/bin/python"
PYTHON = LEGACY_PYTHON if LEGACY_PYTHON.is_file() else Path(sys.executable)
MAX_PHRASES = 24
VISUAL_SLOT = BoundedSemaphore(1)


@model_provider('vision.visual-batch', 'builtin.visual-batch')
def review_video(source, wav, phrases, audio_start_ms, formats, *, emit=ignore_progress, duration_ms=None,
                 publish=None, people_count=None, people_origin=None):
    """Run optional visual stages against local files on the video playback clock."""
    result = {"version": "video-revolver-1", "stages": {}, "phrases": {}}
    video, video_end_ms = probe_video(source, formats, timing=True)
    if video is False:
        result["stages"]["yunet"] = "no-video"
        return result
    if not (video_end_ms or duration_ms or phrases):
        result["stages"]["yunet"] = "unavailable"
        return result
    current_snapshot().selected('vision.faces', default='builtin.yunet')
    if (not MODEL.is_file() and not is_replacement('vision.faces', 'builtin.yunet')) or not PYTHON.is_file():
        result["stages"]["yunet"] = "unavailable"
        return result

    from voice_studio.runtime_policy import protect_asd
    with queued_stage_slot(VISUAL_SLOT, emit, "light-asd"), protect_asd():
        return collect_evidence(source, wav, phrases, audio_start_ms, formats, result, emit,
                                duration_ms=duration_ms, video_end_ms=video_end_ms, publish=publish,
                                people_count=people_count, people_origin=people_origin)


def collect_evidence(source, wav, phrases, audio_start_ms, formats, result, emit, *, duration_ms=None,
                     video_end_ms=None, publish=None, people_count=None, people_origin=None):
    """
    Connect the activity proposal to its exact crop and retain independent YuNet photos.

    A silent clip still measures faces. Report gaps even when there is no phrase to score.
    """
    sampled = select_phrases(phrases)
    if len(sampled) < len(phrases):
        result["sampledPhrases"] = len(sampled)
    observations, photos = {}, None
    clock = video_end_ms or max(duration_ms or 0, phrases[-1]["endMs"] if phrases else 0)
    with stage(emit, "light-asd") as progress:
        replacement = is_replacement('vision.active-speaker', 'builtin.light-asd')
        runtime_available = LEGACY_PYTHON.is_file() or runtime_ready("light-asd")
        missing = None
        if not replacement and not ASD_WEIGHTS.is_file():
            missing = "Нет весов Light-ASD. Установите модель в разделе «Моды и модели»."
        elif not replacement and not runtime_available:
            missing = "Нет библиотек Light-ASD. Установите модель в разделе «Моды и модели»."
        weights_ready = missing is None
        try:
            activity_cues = [(row["startMs"], row["endMs"]) for row in phrases] if weights_ready and wav else []
            observations, visual = score_visible_faces(
                source, wav, audio_start_ms, activity_cues, formats, photo_phrases=sampled,
                duration_ms=clock, emit=emit, publish=publish, people_count=people_count, people_origin=people_origin)
            photos = visual.pop("phrasePhotos", None)
            result.update(visual)
            coverage = visual.get("activityCoverage") or {}
            partial = any(row["status"] != "ok" for row in coverage.get("windows", ()))
            if not weights_ready or not activity_cues:
                result["stages"]["light-asd"] = "unavailable" if not weights_ready else "no-phrases"
                reason = missing or "Нет реплик с аудио для оценки говорящего в кадре."
                progress.update(state="partial" if partial else "skipped", reason=reason)
                result["activityReason"] = reason
            else:
                result["stages"]["light-asd"] = "partial" if partial else "ok"
                if partial:
                    progress["state"] = "partial"
                confirm_profile_face_links(source, formats, phrases, observations, result)
        except (OSError, ValueError, subprocess.SubprocessError):
            result["stages"]["light-asd"] = "failed"
            reason = "Light-ASD не обработал кадры. Проверьте установку модели и повторите анализ."
            progress.update(state="failed", reason=reason)
            result["activityReason"] = reason
    with stage(emit, "yunet") as progress:
        try:
            # The original-source photos are collected by the same worker when ASD succeeds.
            if not sampled:
                result["phrases"] = {}
                progress["state"] = "skipped"
            elif photos is not None:
                result["phrases"] = photos
                progress["reused"] = True
            else:
                result["phrases"] = run_worker("voice_studio.speech.speaker_photos", [source, MODEL, formats, json.dumps(sampled)],
                                               [VISION], timeout=100)
            result["stages"]["yunet"] = "ok" if sampled else "no-phrases"
        except (OSError, ValueError, subprocess.SubprocessError):
            result["stages"]["yunet"] = "failed"
            progress.update(state="failed", reason="YuNet не смог подготовить фото говорящих. Проверьте модели обработки лиц.")
    for start, observation in observations.items():
        entry = result["phrases"].setdefault(start, {})
        photo = observation.get("sample", {}).pop("jpeg", None)
        if photo:
            entry["activePhoto"] = photo
        reference = observation.get("referenceCandidate")
        if reference:
            photo = reference["sample"].pop("jpeg", None)
            if photo:
                entry["referencePhoto"] = photo
        entry["activity"] = observation
    expression_layer = finalize_expressions(result, phrases, clock)
    result["stages"]["facial-expressions"] = expression_layer["status"]
    return result


def confirm_profile_face_links(source, formats, phrases, observations, visual):
    """Recheck isolated face changes in Assist mode before building voice profiles."""
    from voice_studio.vision.frame_changes import assist_settings
    from voice_studio.vision.speaker_face_recheck import boundary_pairs, run_native_review

    if not assist_settings():
        return
    pairs = boundary_pairs(phrases, observations, visual)
    if not pairs:
        return
    matches = run_native_review(source, formats, pairs)
    visual["faceTracking"]["profileFaceReview"] = {"compared": len(pairs), "confirmed": len(matches)}
    for match in matches:
        activity = observations[str(match["cueMs"])]
        activity.update(profileFace=match["face"], faceEvidence="original-head-crops", identitySimilarity=match["similarity"])


def classify_span(span, identity_cuts=()):
    """Require strong coverage from one track and abstain on competing or partial activity."""
    total = (span["end_ms"] + 39) // 40 - (span["start_ms"] + 39) // 40
    candidates = span["candidates"]
    positive = [track for track in candidates if track["positive_frames"] >= 5
                and track["positive_frames"] * 4 >= track["frames"] * 3]
    if len(positive) == 1:
        track = positive[0]
        if track["representative"] and total >= 10 and track["positive_frames"] * 5 >= total * 4:
            return {"state": "visible-active", **activity_metadata(track, total)}
    if positive and any(span["start_ms"] < cut < span["end_ms"] for cut in identity_cuts):
        ranked = sorted(positive, key=lambda row: -row["positive_frames"])
        track, *others = ranked
        if (track["representative"] and total >= 12 and track["positive_frames"] * 4 >= total * 3
                and confirmed_cut_candidates(track, others, total)):
            return {"state": "visible-active", "basis": "verified-track-cut", **activity_metadata(track, total)}
    observation = {"state": "partial-or-ambiguous" if positive else "unconfirmed", "phraseFrames": total}
    # Retain partial evidence for an independently confirmed editorial cue only.
    partial = [track for track in candidates if track["positive_frames"] >= 5]
    if len(partial) == 1:
        track = partial[0]
        if track["representative"] and total >= 12 and track["positive_frames"] * 10 >= total * 7:
            observation["referenceCandidate"] = activity_metadata(track, total)
    return observation


def confirmed_cut_candidates(track, others, total):
    """Allow a short non-concurrent face after a verified cut, never simultaneous speakers."""
    return all(other["positive_frames"] * 5 <= total and
               (track["track_end_ms"] <= other["track_start_ms"]
                or other["track_end_ms"] <= track["track_start_ms"]) for other in others)


def activity_metadata(track, total):
    """Record the exact activity track, its grouped face and a representative frame."""
    result = {"activeFrames": track["positive_frames"], "phraseFrames": total, "track": track["track"],
              "face": track.get("face", track["track"]), "sample": track["representative"]}
    for key in ("faceEvidence", "changeReview"):
        if key in track:
            result[key] = track[key]
    return result


def select_phrases(phrases, limit=MAX_PHRASES):
    """Sample evenly throughout a long transcript and pass only waveform offsets."""
    if len(phrases) > limit:
        step = (len(phrases) - 1) / (limit - 1)
        phrases = [phrases[round(index * step)] for index in range(limit)]
    return [[phrase["startMs"], phrase["endMs"]] for phrase in phrases]


def probe_video(source, formats, *, timing=False):
    """Check the moving video stream and optionally its endpoint on the playback clock."""
    if timing:
        from voice_studio.vision.geometry_reuse import verified_video_end
        end_ms = verified_video_end(source)
        if end_ms is not None:
            pilot_event("verified_video_clock", duration_ms=end_ms)
            return True, end_ms
    try:
        raw = analysis_check_output(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
             "-format_whitelist", formats, "-select_streams", "V:0", "-show_entries",
             "stream=index,start_time,duration:format=start_time:format_tags=AG_SOURCE_DURATION", "-of", "json", str(source)],
            stderr=subprocess.DEVNULL, timeout=10,
        )
        metadata = json.loads(raw)
        streams = metadata["streams"]
        if not timing:
            return bool(streams)
        if not streams:
            return False, None
        stream = streams[0]
        duration = float(stream.get("duration", "nan"))
        if Path(source).name == "shared-frames.mkv" and not isfinite(duration):
            duration = float(metadata["format"].get("tags", {}).get("AG_SOURCE_DURATION", "nan"))
        start_text = stream.get("start_time")
        origin_text = metadata.get("format", {}).get("start_time")
        offset = float(start_text) - float(origin_text) if start_text and origin_text else 0
        end = duration + max(0, offset)
        return True, round(end * 1000) if isfinite(end) and end > 0 else None
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return (None, None) if timing else None


def vision_environment(module, imports):
    """Build isolated dependency paths identically for cold and prefetched workers."""
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, imports))}
    extra_groups = ()
    if module in {"voice_studio.vision.video_scene", "voice_studio.vision.background_scene"}:
        from voice_studio.vision.depth_anything import RUNTIME, model_stamp

        if model_stamp() is not None:
            extra_groups = (RUNTIME,)
    from voice_studio.vision.nano_endpoint import MODES, server_directory
    if not container_sdk.allowed(environment) and environment.get("AG_MEDIA_TEMPORAL") in MODES:
        environment.pop("AG_MEDIA_TEMPORAL")
    resident = (os.name == "posix" and module == "voice_studio.vision.video_scene" and environment.get("AG_MEDIA_PILOT") == "1"
                and environment.get("AG_MEDIA_TEMPORAL") in MODES)
    if resident:
        environment["AG_MEDIA_GPU_SOCKET_DIR"] = server_directory()
    # Scene workers deliberately replace PYTHONPATH. Add only the requested local
    # ONNX wheel directory, without affecting the audio and geometry processes.
    if resident or (module == "voice_studio.vision.video_scene" and environment.get("AG_MEDIA_PILOT") == "1"
            and environment.get("AG_MEDIA_TEMPORAL") in ("features", "windows", "shadow", "metal", "full-auto", "full-gpu")):
        deps = Path(environment.get("AG_MEDIA_TEMPORAL_ONNX", ""))
        if deps.is_absolute() and (deps / "onnx" / "__init__.py").is_file():
            environment["PYTHONPATH"] = os.pathsep.join([*map(str, imports), str(deps)])
        if "gigaam" not in extra_groups:
            extra_groups += ("gigaam",)
        if resident or environment["AG_MEDIA_TEMPORAL"] in ("full-auto", "full-gpu"):
            environment["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
            extra_groups += ("light-asd",)
    if resident or (module == "voice_studio.vision.video_scene" and environment.get("AG_MEDIA_PILOT") == "1"
            and environment.get("AG_CONTAINER_ADAPTIVE") in ("auto", "on", "off")):
        # Only a local SDK path from the operator environment may extend this isolated worker.
        from voice_studio.core.container_sdk import worker_path
        sdk = worker_path(environment, "adaptive")
        if sdk and sdk not in environment["PYTHONPATH"].split(os.pathsep):
            environment["PYTHONPATH"] += os.pathsep + sdk
    if module in {"voice_studio.vision.video_scene", "voice_studio.vision.background_scene"}:
        from voice_studio import service_pool
        if service_pool.enabled("ocr"):
            service_pool.prepare(environment)
    return runtime_environment("vision", worker_environment(environment), extra_groups=extra_groups)


def preload_gpu():
    """Overlap cold device initialization with scene preparation, never wait on it here."""
    from voice_studio.vision.nano_endpoint import MODES, server_directory
    if (os.name != "posix" or os.getenv("AG_MEDIA_GPU_PRELOAD") != "1"
            or os.getenv("AG_MEDIA_PILOT") != "1" or os.getenv("AG_MEDIA_TEMPORAL") not in MODES):
        return
    from voice_studio.model_manager import MANAGER
    from threading import Thread
    plan = MANAGER.plan()
    if not plan.gpu or plan.vision_batch < 2 or is_replacement("vision.objects", "builtin.nanodet"):
        return
    try:
        folder = Path(server_directory())
        if (folder/"gpu.sock").exists():
            return
        env = vision_environment("voice_studio.vision.video_scene", [VISION])
        command = worker_command(PYTHON, "voice_studio.vision.nano_service",
                                 folder, model_path("vision", "nanodet.onnx"), "preload")
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        Thread(target=child.wait, daemon=True).start()
    except (OSError, ValueError, RuntimeError) as exc:
        pilot_event("nano_preload_unavailable", reason=type(exc).__name__)


def run_worker(module, arguments, imports, timeout):
    """Try a leased geometry worker, keeping the original deadline for one-shot recovery."""
    worker_env = vision_environment(module, imports)
    if module == "voice_studio.vision.geometry_track" and len(arguments) == 1 and imports == [VISION]:
        from voice_studio.vision.geometry_resident import try_geometry

        deadline = monotonic() + timeout
        rows = try_geometry(PYTHON, arguments[0], worker_env, deadline)
        if rows is not None:
            return rows
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(module, timeout)
        timeout = remaining
    raw = analysis_check_output(
        worker_command(PYTHON, module, *arguments),
        env=worker_env, stderr=subprocess.DEVNULL, timeout=timeout,
    )
    return json.loads(raw)


def window_cues(phrases, start, end, scan_start):
    """Score fragments only once and retain the original cue denominator for merging."""
    fragments = [(max(a, start) - scan_start, min(b, end) - scan_start, (a, b))
                 for a, b in phrases if a < end and b > start]
    if len(fragments) > MAX_ACTIVITY_CUES:
        stride = (len(fragments) - 1) / (MAX_ACTIVITY_CUES - 1)
        fragments = [fragments[round(index * stride)] for index in range(MAX_ACTIVITY_CUES)]
    spans = [{"start_ms": a, "end_ms": b} for a, b, _ in fragments]
    return spans, {a: original for a, _, original in fragments}


def raw_activity_window(source, wav, audio_start_ms, formats, scan_start, scan_end, spans, photo_phrases, worker,
                        *, people_count=None, people_origin=None, prepare=False):
    """Prepare one clock-aligned proxy and cap temporary files to the local window."""
    with temporary_directory() as folder:
        proxy = Path(folder) / "video.mp4"
        aligned = Path(folder) / "audio.wav"
        seconds = str((scan_end - scan_start) / 1000)
        from voice_studio.vision.proxy_ahead import encode
        ahead = getattr(worker, "proxy_ahead", None) if prepare else None
        window = (str(source), formats, scan_start, scan_end, people_count)
        # Only pooled workers own prepared windows. A stateless worker always decodes.
        prepared = getattr(worker, "prepared", None)
        ready = not prepare and not people_origin and isinstance(prepared, set) and window in prepared
        key = f"{scan_start}-{scan_end}"
        source_key = proxy_signature(source) if prepare else None
        before = perf_counter()
        reused = ready and worker.proxies.take(window, proxy)
        if ahead is not None:
            reused = ahead.take(window, proxy)
        if not reused:
            encode(ffmpeg, window, proxy)
        if ahead is not None:
            ahead.start(ffmpeg, window)
        pilot_event("asd_proxy", prepared=prepare, reused=reused, elapsed_ms=round((perf_counter() - before) * 1000))
        if spans:
            if scan_start > audio_start_ms:
                audio_seek = ["-ss", str((scan_start - audio_start_ms) / 1000)]
            else:
                audio_seek = []
            delay = max(0, audio_start_ms - scan_start)
            ffmpeg([*audio_seek, "-i", str(wav), "-af", f"adelay={delay}:all=1,apad",
                    "-t", seconds, "-c:a", "pcm_s16le", str(aligned)], timeout=10)
        photo_args = ["--photo-source", source, "--photo-formats", formats,
                      "--photo-phrases", json.dumps(photo_phrases)] if photo_phrases else []
        sampling = os.environ.get("VOICE_YUNET_SAMPLING", "dense")
        pilot_args = []
        enabled = os.environ.get("VOICE_PERSON_FACE_PILOT", "1") == "1" if people_count is None else people_count
        if enabled:
            original, origin_ms = people_origin or (source, 0)
            pilot_args = ["--person-pilot-source", original, "--person-pilot-formats", formats,
                          "--person-pilot-offset", origin_ms + scan_start,
                          "--person-pilot-model", model_path("vision", "nanodet.onnx")]
            if sampling == "adaptive":
                pilot_args.append("--person-pilot-count-only")
        expression_args = ["--expressions-model", model_path("vision", "facial_expression_recognition_mobilefacenet_2022july.onnx")]
        from voice_studio.vision.frame_changes import assist_settings
        settings = assist_settings()
        changes = []
        if spans and settings:
            changes = ["--activity-change-threshold", settings["pixelThreshold"]]
        arguments = ["--video", proxy, "--audio", aligned, "--yunet", MODEL, "--sface", SFACE,
                     "--yunet-sampling", sampling,
                     "--weights", ASD_WEIGHTS, "--spans-ms", json.dumps(spans), *photo_args, *pilot_args,
                     *expression_args, *changes]
        if prepare:
            report = worker.request([*arguments,"--prepare",key], 60)
            if report.get("prepared") == key:
                try:
                    worker.proxies.save(window, proxy, source_key)
                except (OSError, ValueError):
                    worker.close_child()
                    raise
                worker.prepared.add(window)
            return report
        if ready:
            worker.prepared.remove(window)
            try:
                worker.proxies.verify_tracks(window)
                return worker.request([*arguments,"--consume",key], 100)
            except (OSError,ValueError,subprocess.SubprocessError):
                # If a prepared child exited, retry the normal stateless window once.
                worker.prepared.clear()
                worker.close_child()
                return raw_activity_window(source, wav, audio_start_ms, formats, scan_start, scan_end,
                                           spans, photo_phrases, worker, people_count=people_count)
        return worker.request(arguments, 100 if photo_args or pilot_args else 60)


def sampled_window_end(start, end, measured_end, *, final):
    """Treat a final sub-frame remainder as EOF quantization on the 25 fps proxy."""
    if final and start < measured_end < end and end - measured_end < STEP:
        return end
    return measured_end


def score_visible_faces(source, wav, audio_start_ms, phrases, formats, *, photo_phrases=None,
                        duration_ms=None, emit=ignore_progress, publish=None, people_count=None, people_origin=None):
    """Accumulate bounded windows, preserving available time ranges across failures."""
    duration = duration_ms or phrases[-1][1]
    plan = list(activity_windows(duration))
    accumulated = ActivityTimeline(duration)
    coverage = []
    photos = None
    published = False
    imports = [VISION]
    command = worker_command(PYTHON, "voice_studio.workers.light_asd_worker")

    def measure(window, worker):
        """Keep recoverable decode errors local to their window, including in parallel."""
        start, end, scan_start, scan_end = window
        spans, cue_starts = window_cues(phrases, start, end, scan_start)
        try:
            report = raw_activity_window(source, wav, audio_start_ms, formats, scan_start, scan_end,
                                         spans, photo_phrases if len(plan) == 1 else None, worker,
                                         people_count=people_count, people_origin=people_origin)
        except (OSError, ValueError, subprocess.SubprocessError):
            report = None
        return start, end, scan_start, cue_starts, report

    with closing(ordered_windows(plan, command, imports, measure)) as results:
        for index, (start, end, scan_start, cue_starts, report) in enumerate(results, 1):
            try:
                if report is None:
                    raise ValueError("Activity window failed")
                photos = report.get("phrasePhotos", photos)
                measured = accumulated.add(report, start, end, scan_start, cue_starts)
                scanned = sampled_window_end(start, end, measured, final=index == len(plan))
                status = "ok" if scanned >= end else "partial" if scanned > start else "no-video"
            except (OSError, ValueError, subprocess.SubprocessError):
                scanned, status = start, "failed"
            coverage.append({"startMs": start, "endMs": end, "coveredEndMs": scanned, "status": status})
            if len(plan) > 1:
                emit({"stage": "light-asd", "state": "running", "chunk": index, "totalChunks": len(plan)})
            if publish is not None and scanned > start and index < len(plan) and (not published or index % 3 == 0):
                view = accumulated.data(duration, available_end=end)
                view["activityCoverage"] = {"durationMs": duration, "windows": list(coverage)}
                publish(view)
                published = True
    if not any(row["coveredEndMs"] > row["startMs"] for row in coverage):
        raise ValueError("No decodable activity windows")
    visual = accumulated.data(duration)
    visual["activityCoverage"] = {"durationMs": duration, "windows": coverage}
    if photos is not None:
        visual["phrasePhotos"] = photos
    identity_cuts = visual["faceTracking"]["identityCutTimesMs"]
    observations = {}
    for span in accumulated.spans.values():
        span["candidates"] = list(span["candidates"].values())
        observations[str(span["start_ms"])] = classify_span(span, identity_cuts)
    if intervals := local_visible_speech(phrases, visual, observations):
        visual["visibleSpeechIntervals"] = intervals
    return observations, visual
