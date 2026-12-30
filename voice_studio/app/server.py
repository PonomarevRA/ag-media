"""Serve the single-user ag-media-studio on loopback."""

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
from hashlib import file_digest
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import webbrowser

from voice_paths import ensure_temporary_root, temporary_directory, workspace_temp
from voice_studio.core.workspace_lock import workspace_lock
from urllib.parse import parse_qs, urlsplit

from voice_studio.core.analysis_stages import ignore_progress, serialized_progress, stage
from voice_studio.core.analysis_runs import AnalysisRuns
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation, check_cancelled
from voice_studio.synthesis.engines import MAX_AUDIO, ROOT
from voice_studio.speech.transcription_languages import CLIP_LANGUAGES, STUDIO_LANGUAGES, WHISPER_LANGUAGES
from voice_studio.speech.media_transcript import FORMATS, MAX_MEDIA_BYTES, compatibility_preview, transcribe_media, transcribe_stream
from voice_studio.app.http_transport import LoopbackRequestHandler
from voice_studio.app import container_settings, interface_language, listening
from voice_studio.app.media_pipeline import analyze_contours, transcribe_uploaded_media
from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.vision.video_export import MAX_METADATA, export_video
from voice_studio.app.live_capture import EXTENSION_ORIGIN, MAX_BYTES as MAX_LIVE_BYTES, LiveBusy, LiveCapture
from voice_studio.app.studio import Studio, require_text
from voice_studio.prosody.reference_take_matching import transcribe_reference_window
from voice_studio.prosody.revolver import review_prosody
from voice_studio.synthesis.pronunciation import preview as preview_pronunciation
from voice_studio.mods.import_progress import ImportProgress
from voice_studio.provision.jobs import ModelInstalls
from voice_studio.core.storage_cache import cache_lock, mark_cache_used
from voice_studio.app.studio_storage import StudioStorage
from voice_studio.app.transcript_editor import MAX_DOCUMENT_BYTES, MAX_REVIEW_BODY_BYTES
from voice_studio.mcp.web_graph import read_graph
from voice_studio.mods import ModError
from voice_studio.app.ui_bridge import UIBridge, handle_bridge
from voice_studio.app import http_analysis, http_assets, http_dubbing, http_models, http_recordings

# Keep the services used by existing embedders available through the server module.
from voice_studio.app.http_analysis import DEFAULT_OBJECT_SAMPLING, OBJECT_SAMPLING, export_clothing_masks, music_sample
from voice_studio.app.http_assets import MARKDOWN_PATH, PREVIEW_PATH, STATIC, ScrollPreviews, wiki_asset
from voice_studio.app.http_dubbing import (
    AUDIO_ROUTE, build_video_dub, comparison_audio, comparison_labels, public_comparisons, suggest_english,
)
from voice_studio.app.http_models import mod_operation
from voice_studio.app.http_recordings import (
    ASR_CONTEXT_VERSION, corrections, process_wave, recognize,
)

TRANSCRIPT_ROUTES = frozenset({
    "/api/transcript-materials", "/api/transcript-material", "/api/transcript-material-delete",
    "/api/transcript-cue", "/api/video-export",
})


class StudioServer(ThreadingHTTPServer):
    """Accept a browser's initial burst of module and stylesheet requests."""

    request_queue_size = 64

    def __init__(self, *args, **kwargs):
        """Give native and browser servers the same independent, ephemeral page broker."""
        self.ui_bridge = UIBridge()
        self.model_installs = ModelInstalls()
        self.model_import = ImportProgress()
        self.model_trial = Lock()
        self.analysis_runs = AnalysisRuns()
        super().__init__(*args, **kwargs)

    def server_close(self):
        """Release long polls before waiting for ordinary HTTP request threads."""
        self.ui_bridge.close()
        super().server_close()


class Handler(LoopbackRequestHandler):
    """Expose same-origin studio operations and authorized local audio."""

    def language(self, query, *, transcript=False):
        """Resolve the language for the workspace or for a clip transcript route."""
        language = query.get("lang", ["ru"])[0]
        supported = CLIP_LANGUAGES if transcript else STUDIO_LANGUAGES
        if language not in supported:
            if transcript:
                raise ValueError("Выбери язык транскрипции из списка.")
            raise ValueError("Выберите русский или английский язык.")
        return language

    def transcription_language(self, query, fallback, *, clip=False):
        """Separate explicit speech language from the workspace and captured mod defaults."""
        language = query.get("speech_lang", [fallback])[0]
        if language == "default":
            return None
        supported = CLIP_LANGUAGES if clip else STUDIO_LANGUAGES
        if language != "auto" and language not in supported:
            if clip:
                raise ValueError("Выбери язык транскрипции из списка.")
            raise ValueError("Выбери автоопределение, русский или английский язык.")
        return language

    def do_HEAD(self):
        """Check availability for older browser tabs without transferring the PNG."""
        with self.request_scope() as allowed:
            if not allowed:
                return
            preview = PREVIEW_PATH.fullmatch(urlsplit(self.path).path)
            path = self.server.scroll_previews.path(preview[1], int(preview[2])) if preview else None
            self.send_response(200 if path and path.is_file() else 404)
            self.end_headers()

    def do_GET(self):
        """
        Serve the studio and local media, scoping listening data to the requested language.
        """
        with self.request_scope() as allowed:
            if not allowed:
                return
            url = urlsplit(self.path)
            if url.path == "/api/interface-language":
                self.reply(200, interface_language.read(self.server.studio.root))
            elif url.path == "/api/ag-container":
                self.reply(200, container_settings.read())
            elif url.path.startswith("/api/face-motion-export/"):
                http_analysis.face_motion_export(self, url.path.removeprefix("/api/face-motion-export/"))
            elif http_assets.serve_asset(self, url, wiki_asset):
                return
            elif url.path == "/api/video-dub-text-translation":
                http_dubbing.translation_status_request(self, parse_qs(url.query))
            elif http_models.read_models(self, url.path, mod_operation):
                return
            elif url.path == "/api/storage":
                self.reply(200, self.server.storage.inventory())
            elif url.path == "/api/transcription-languages":
                self.reply(200, {"languages": WHISPER_LANGUAGES})
            elif url.path == "/api/state":
                self.reply(200, self.server.studio.state(self.language(parse_qs(url.query))))
            elif url.path == "/api/listening-metrics":
                query = parse_qs(url.query, keep_blank_values=True)
                key = query.get("id", [None])[0]
                self.reply(*listening.metrics(self.server.studio, self.language(query), key))
            elif url.path == "/api/listening-history":
                language = self.language(parse_qs(url.query, keep_blank_values=True))
                self.reply(200, listening.history(self.server.studio, language))
            elif http_dubbing.serve_comparison(self, url, public_comparisons, comparison_labels, comparison_audio):
                return
            elif url.path == "/api/inference-queue":
                from voice_studio.inference_queue import snapshot
                self.reply(200, snapshot())
            elif url.path == "/api/analysis-status":
                run_id = parse_qs(url.query).get("id", [None])[0]
                self.reply(200, self.server.analysis_runs.status(run_id))
            elif url.path == "/api/voice-reference-profiles":
                self.reply(200, {"profiles": self.server.studio.list_dub_profiles(self.language(parse_qs(url.query)))})
            elif url.path == "/api/voice-catalog":
                query = parse_qs(url.query)
                self.reply(200, {"profiles": self.server.studio.list_voice_catalog(
                    self.language(query), dubbing=query.get("purpose") == ["dubbing"])})
            elif url.path == "/api/voice-accent-preview":
                version = int(parse_qs(url.query).get("version", ["0"])[0])
                path = self.server.studio.accent_preview(version)
                if path is None:
                    self.reply(404, {"error": "Образец акцента не найден."})
                else:
                    self.file(path, "audio/wav", seekable=True)
            elif url.path in {"/api/transcript-materials", "/api/transcript-material"}:
                query = parse_qs(url.query, keep_blank_values=True)
                language = self.language(query, transcript=True)
                editor = self.server.studio.transcripts
                if url.path == "/api/transcript-materials":
                    limit = min(100, max(1, int(query.get("limit", ["100"])[0])))
                    offset = min(2**63 - 1, max(0, int(query.get("offset", ["0"])[0])))
                    items = editor.list(language, limit + 1, offset)
                    self.reply(200, {"items": items[:limit],
                                     "nextOffset": offset + limit if len(items) > limit else None})
                else:
                    self.reply(200, editor.get(language, query.get("id", [None])[0]))
            elif url.path == "/api/voice-job":
                query = parse_qs(url.query, keep_blank_values=True)
                key = query.get("id", [None])[0]
                jobs = self.server.studio.rows(
                    "SELECT id, model, status, seconds, error, word_error_rate, speaker_cosine, speaker_encoder, "
                    "clone_check, delivery_comparison, voice_sequence, external_tts, external_quality, spoken_text AS spokenText FROM jobs "
                    "WHERE id=? AND language=? AND demo=? AND kind='synthesis'",
                    (key, self.language(query), int(self.server.studio.demo)))
                if jobs:
                    from voice_studio.builtin_mods.synthesis import synthesis_provenance
                    job = jobs[0]
                    self.server.studio.unpack_external_job(job)
                    job["deliveryComparison"] = json.loads(job.pop("delivery_comparison") or "null")
                    job["cloneCheck"] = json.loads(job.pop("clone_check") or "null")
                    job["voiceSequence"] = json.loads(job.pop("voice_sequence") or "null")
                    self.reply(200, {**job, **synthesis_provenance(self.server.studio.media, key)})
                else:
                    self.reply(404, {"error": "Задание синтеза не найдено."})
            elif re.fullmatch(r"/media/[a-f0-9]{32}\.wav", url.path):
                key = url.path.rsplit("/", 1)[-1][:-4]
                path = self.media_path(key)
                if path:
                    self.file(path, "audio/wav", seekable=True)
                else:
                    self.reply(404, {"error": "Аудио не найдено."})
            else:
                self.reply(404, {"error": "Страница не найдена."})

    def media_path(self, key, language=None):
        """Resolve a visible recording or a finished synthesis in this workspace."""
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
            return None
        studio = self.server.studio
        scope, parameters = (" AND language=?", (language,)) if language else ("", ())
        recording = studio.rows("SELECT 1 FROM recordings WHERE id=?" + scope, (key, *parameters))
        job = studio.rows("SELECT 1 FROM jobs WHERE id=? AND status='done' AND demo=? AND kind!='training'" + scope,
                          (key, int(studio.demo), *parameters))
        path = studio.media / f"{key}.wav"
        return path if (recording or job) and path.is_file() else None

    def compare_recognizers(self, language, data):
        """Benchmark two enabled recognizers on one visible recording without changing routing."""
        return http_recordings.compare_recognizers(self, language, data)


    def process_audio(self, language, data):
        """Stream an isolated processed copy of an existing visible recording."""
        http_recordings.process_audio(self, language, data, process_wave)


    @contextmanager
    def uploaded_media(self, limit=MAX_MEDIA_BYTES, *, overlay=False):
        """Stream one bounded upload into a temporary workspace."""
        remaining = int(self.headers.get("Content-Length", "0"))
        if not 0 < remaining <= limit + (MAX_METADATA + 4 if overlay else 0):
            raise ValueError(f"Размер файла должен быть не больше {limit // (1024 * 1024)} МиБ.")
        studio = self.server.studio
        self.connection.settimeout(30)
        layer = None
        if overlay:
            size = int.from_bytes(self.rfile.read(4), "big")
            if not 0 < size <= MAX_METADATA or not 0 < remaining - 4 - size <= limit:
                raise ValueError("Некорректный размер технического слоя.")
            layer = json.loads(self.rfile.read(size))
            if not isinstance(layer, dict):
                raise ValueError("Некорректные данные технического слоя.")
            remaining -= 4 + size
        ensure_temporary_root()
        group = workspace_temp(studio.root) / "temporary-media"
        group.mkdir(mode=0o700, parents=True, exist_ok=True)
        with cache_lock(group), TemporaryDirectory(prefix="upload-", dir=group) as folder:
            directory = Path(folder)
            mark_cache_used(directory)
            path = directory / "media"
            with path.open("wb") as target:
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError("Файл загружен не полностью.")
                    target.write(chunk)
                    remaining -= len(chunk)
            self.connection.settimeout(None)
            yield (path, layer) if overlay else path

    def receive_media(self, language, limit=MAX_UPLOAD_BYTES, allow_empty=False, *,
                      progress=False, context=False, track_run=True, contours_only=False, **settings):
        """Transcribe an upload through the JSON or streaming client contract."""
        registry = getattr(self.server, "analysis_runs", None) if track_run else None
        scope = registry.track() if registry is not None else nullcontext()
        with scope as run, Handler.media_analysis_upload(self, limit, run) as path:
            def perform(emit):
                """Apply one analysis and send its measured status independently of partial media."""
                studio = self.server.studio
                digest = None

                def record_progress(event):
                    """Record stage state before forwarding the original progressive event."""
                    if not run.committing:
                        check_cancelled()
                    run.observe(event)
                    try:
                        emit(event)
                    except (BrokenPipeError, ConnectionResetError):
                        # After commit, finish the run before attempting terminal delivery.
                        # Storage exceptions still propagate from remember_profiles.
                        if not run.committing:
                            raise

                notify = record_progress if run is not None else emit

                def source_digest():
                    """Hash this upload once, when the first editable report needs its identity."""
                    nonlocal digest
                    if digest is None:
                        with path.open("rb") as source:
                            digest = file_digest(source, "sha256").hexdigest()
                    return digest

                def publish(phase, report):
                    """Send a detached report view for the current layer over NDJSON."""
                    if phase == "base":
                        if context:
                            report = {**report, "sourceDigest": source_digest()}
                        emit({"partial": {"phase": "base", "report": report}})
                    else:
                        emit({"partial": {"phase": "detail", "layer": phase, "report": report}})

                previews = self.server.scroll_previews.analysis() if settings.get("scene") else nullcontext()
                with previews as publish_mosaic:
                    if contours_only:
                        result = {"faceMotion": analyze_contours(studio.root, path, notify)}
                    else:
                        result = transcribe_uploaded_media(
                            studio.root, language, path, allow_empty=allow_empty, emit=notify,
                            publish=publish if progress else None, publish_mosaic=publish_mosaic, **settings)
                    check_cancelled()
                    if context:
                        with stage(notify, "speaker-context") as progress_stage:
                            digest = source_digest()
                            detected = result["language"]
                            graph = studio.transcripts.recover(detected, digest, result)
                            check_cancelled()
                            if run is not None:
                                run.begin_commit()
                            try:
                                studio.transcripts.remember_profiles(detected, digest, result)
                            except sqlite3.Error:
                                result["speakerProfileWarning"] = "Не удалось закрепить профили в локальной истории."
                            if not graph["decisions"] and not result.get("speakerProfileIndex"):
                                progress_stage["state"] = "skipped"
                    if run is not None:
                        if not context:
                            run.begin_commit()
                        run.finish(layers=result.get("analysisStages"))
                        result = {**result, "pipeline": run.snapshot()}
                    return result

            def analyze(emit=ignore_progress):
                """Bind both transports after upload so even an early stop has a terminal record."""
                event = run.cancel_event if run is not None else None
                with analysis_cancellation(event, connection=getattr(self, "connection", None)):
                    try:
                        return perform(emit)
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception as error:
                        if run is not None:
                            run.finish(error)
                            if run.snapshot()["status"] == "cancelled":
                                raise AnalysisCancelled("Анализ отменён.") from error
                        raise

            if progress:
                if run is None:
                    self.stream_analysis(analyze)
                else:
                    self.stream_analysis(analyze, run)
                return
            try:
                result = analyze()
            except AnalysisCancelled as error:
                if run is None:
                    raise
                run.finish(error)
                self.reply(409, {"cancelled": True, "error": str(error), "pipeline": run.snapshot()})
            else:
                self.reply(200, result)

    @contextmanager
    def media_analysis_upload(self, limit, run):
        """Expose upload timing before reading the HTTP body and preserve stream errors."""
        timing = stage(run.observe, "upload") if run is not None else nullcontext()
        with ExitStack() as stack:
            with timing:
                path = stack.enter_context(self.uploaded_media(limit))
            yield path

    def stream_analysis(self, analyze, run=None):
        """Flush stage records as NDJSON and finish with one result or error record."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        def write_record(event):
            """Flush one complete NDJSON record from any analysis stage."""
            payload = json.dumps(event, ensure_ascii=False).encode()
            try:
                self.wfile.write(payload + b"\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                if run is not None:
                    run.request_cancel()
                raise

        notify = serialized_progress(write_record)
        if run is None:
            notify({"stage": "upload", "state": "done"})
        else:
            upload = run.snapshot()["stages"][0]
            notify({**upload, "runId": run.run_id})

        def failed(error, message):
            """Flush the terminal snapshot before the client displays the error."""
            if run is None:
                notify({"error": message})
            else:
                run.finish(error)
                notify({"error": message, "pipeline": run.snapshot()})

        try:
            result = analyze(emit=notify)
            check_cancelled()
        except AnalysisCancelled as error:
            if run is not None:
                run.finish(error)
                notify({"cancelled": True, "pipeline": run.snapshot()})
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (ValueError, ModError) as exc:
            failed(exc, str(exc)[:300])
        except Exception as exc:
            print(f"Analysis failure: {exc}", flush=True)
            failed(exc, "Ошибка анализа видео. Подробности в терминале.")
        else:
            notify({"result": result})

    def check_live_origin(self, *, preflight=False):
        """Apply a separate, loopback-only credential policy for the extension route."""
        origin = self.headers.get("Origin", "")
        local = self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
        if not local or (origin and not EXTENSION_ORIGIN.fullmatch(origin)) or (preflight and not origin):
            self.reply(403, {"error": "Запрос анализа вкладки не разрешён."})
            return False
        self._live_cors_origin = origin
        return True

    def do_OPTIONS(self):
        """Allow the custom authorization header on the extension route only."""
        if urlsplit(self.path).path != "/api/live-chunk":
            self.reply(404, {"error": "Операция не найдена."})
            return
        if not self.check_live_origin(preflight=True):
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Voice-Live-Token")
        if self.headers.get("Access-Control-Request-Private-Network") == "true":
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()

    def receive_live(self, query):
        """Analyze one authorized tab fragment without persisting source data."""
        if not self.check_live_origin():
            return
        service = self.server.live_capture
        if not service.authorized(self.headers.get("X-Voice-Live-Token", "")):
            self.reply(403, {"error": "Неверный ключ доступа расширения."})
            return
        if self.headers.get_content_type() != "video/webm":
            self.reply(415, {"error": "Ожидался фрагмент WebM."})
            return
        try:
            language = self.language(query)
            start_ms = int(query.get("start_ms", [""])[0])
            session = query.get("session", [""])[0]
            with self.uploaded_media(MAX_LIVE_BYTES) as path:
                self.reply(200, service.process(path, session, start_ms, language))
        except (BrokenPipeError, ConnectionResetError):
            return
        except LiveBusy as exc:
            self.reply(429, {"error": str(exc)})
        except (ValueError, TimeoutError, ModError) as exc:
            self.reply(400, {"error": str(exc)[:300]})

    def render_video_upload(self, language, *, export):
        """Stop this upload's preview/export child when the editor drops its HTTP request."""
        with self.uploaded_media(overlay=export) as upload:
            try:
                with analysis_cancellation(Event(), connection=self.connection):
                    if export:
                        path, layer = upload
                        output = path.with_name("technical.mp4")
                        export_video(path, layer, output, language)
                        self.file(output, "video/mp4", attachment="video-technical.mp4")
                    else:
                        preview = upload.with_suffix(".webm")
                        compatibility_preview(upload, preview)
                        self.file(preview, "video/webm")
            except AnalysisCancelled:
                self.close_connection = True

    def do_POST(self):
        """
        Handle same-origin workspace changes, including bounded updates to listening history.
        """
        url = urlsplit(self.path)
        if url.path.startswith("/api/ui-bridge/"):
            handle_bridge(self, url.path.rsplit("/", 1)[1])
            return
        if url.path == "/api/live-chunk":
            self.receive_live(parse_qs(url.query))
            return
        with self.request_scope(write=True) as allowed:
            if not allowed:
                return
            if url.path == "/api/ag-container":
                if self.headers.get_content_type() != "application/json":
                    self.reply(415, {"error": "Expected application/json."})
                    return
                payload = self.body(container_settings.MAX_BYTES)
                self.reply(200, container_settings.update(self.server.studio.root, payload))
                return
            if url.path == "/api/interface-language":
                if self.headers.get_content_type() != "application/json":
                    self.reply(415, {"error": "Expected application/json."})
                    return
                payload = self.body(interface_language.MAX_REQUEST_BYTES)
                self.reply(200, interface_language.update(self.server.studio.root, payload))
                return
            query = parse_qs(url.query, keep_blank_values=True)
            language = self.language(query, transcript=url.path in TRANSCRIPT_ROUTES)
            studio = self.server.studio
            if url.path == "/api/listening-history":
                if self.headers.get_content_type() != "application/json":
                    self.reply(415, {"error": "Expected application/json."})
                    return
                self.reply(200, listening.update_history(studio, language, self.body(4096)))
                return
            if url.path == "/api/analysis-cancel":
                http_analysis.cancel_analysis(self)
                return
            if url.path == "/api/analyze-image":
                http_analysis.analyze_still(self, query)
                return
            if url.path == "/api/model-install":
                http_models.install_model(self)
                return
            if url.path.startswith("/api/mods/"):
                http_models.update_mod(self, url.path, mod_operation)
                return
            if url.path == "/api/dialogue-audit":
                http_analysis.audit_dialogue(self, query)
                return
            if url.path in {"/api/transcribe-media", "/api/transcribe-capture"}:
                http_analysis.transcribe_upload(self, query, language, clip=url.path == "/api/transcribe-media")
                return
            if url.path == "/api/music-sample":
                http_analysis.sample_music(self, query, music_sample)
                return
            if url.path in {"/api/video-preview", "/api/video-export"}:
                self.render_video_upload(language, export=url.path == "/api/video-export")
                return
            if url.path in ("/api/video-dub", "/api/video-dub-preview"):
                http_dubbing.render_dub(self, url.path == "/api/video-dub-preview", build_video_dub)
                return
            if url.path == "/api/voice-accent-profile":
                with self.uploaded_media(MAX_AUDIO, overlay=True) as (path, options):
                    self.reply(201, studio.import_accent_profile(path, options))
                return
            if url.path == "/api/video-dub-text-translation":
                http_dubbing.translate_request(self)
                return
            if url.path == "/api/subtitles/simplify":
                http_dubbing.simplify_subtitles(self)
                return
            if url.path == "/api/video-dub-translate":
                http_dubbing.translate_upload(self, suggest_english)
                return
            if url.path == "/api/face-motion-page":
                http_analysis.face_motion_page(self)
                return
            if url.path == "/api/face-motion":
                http_analysis.face_motion(self)
                return
            if url.path == "/api/person-masks":
                http_analysis.person_masks(self, export_clothing_masks)
                return
            if url.path == "/api/transcribe-chunk":
                self.receive_media(self.transcription_language(query, language), limit=4 * 1024 * 1024,
                                   allow_empty=True, track_run=False)
                return
            if url.path == "/api/transcribe":
                http_recordings.transcribe(self, language, recognize, corrections)
                return
            if url.path == "/api/reference-live":
                self.reply(200, {"text": transcribe_reference_window(language, self.body(512 * 1024))})
                return
            if url.path == "/api/record":
                http_recordings.record(self, language, query)
                return
            if url.path == "/api/record-reference-batch":
                http_recordings.record_reference_batch(self, language, query)
                return
            limit = {
                "/api/transcript-material": MAX_DOCUMENT_BYTES,
                "/api/transcript-cue": MAX_REVIEW_BODY_BYTES,
            }.get(url.path, 64 * 1024)
            data = json.loads(self.body(limit))
            if not isinstance(data, dict):
                raise ValueError("Ожидался JSON-объект.")
            if url.path == "/api/compare-recognizers":
                self.reply(200, self.compare_recognizers(language, data))
            elif url.path == "/api/storage-delete":
                self.reply(200, self.server.storage.remove(data.get("id"), data.get("revision")))
            elif url.path == "/api/storage-clean":
                self.reply(200, self.server.storage.clean_caches(data.get("revision")))
            elif url.path == "/api/graph-read":
                self.reply(200, read_graph(studio.root / "media-graphs", data))
            elif url.path == "/api/transcribe-stream":
                self.reply(200, transcribe_stream(studio.root, self.transcription_language(query, language),
                                                     data.get("url"), data.get("seconds"),
                                                     speakers=data.get("speakers") is True,
                                                     speaker_count=data.get("speaker_count"),
                                                     audio_classifier=data.get("audio_classifier", "auto")))
            elif url.path == "/api/transcript-material":
                self.reply(201, studio.transcripts.create(
                    language, data.get("title"), data.get("segments"), data.get("sourceDigest"),
                    data.get("dialoguePauses"),
                ))
            elif url.path == "/api/transcript-material-delete":
                studio.transcripts.delete(language, data.get("id"), data.get("revision"))
                self.reply(200, {"id": data["id"]})
            elif url.path == "/api/transcript-cue":
                self.reply(200, studio.transcripts.patch(language, data))
            elif url.path == "/api/process":
                self.process_audio(language, data)
            elif url.path == "/api/word-graph":
                self.reply(200, studio.inspect_words(language, data.get("id")))
            elif url.path == "/api/fragment-score":
                self.reply(200, studio.fragment_score(language, data.get("id"), data.get("index")))
            elif url.path == "/api/retry-words":
                ids = studio.retry_words(language, data.get("id"), data.get("index"), data.get("count"),
                                         data.get("context", "short"))
                self.reply(202, {"ids": ids})
            elif url.path == "/api/prosody":
                self.reply(200, review_prosody(require_text(data.get("text"), 500), language))
            elif url.path == "/api/auto-synthesize":
                self.reply(202, {"id": studio.automatic.start(language, data)})
            elif url.path == "/api/auto-stop":
                studio.automatic.stop(language, data.get("id"))
                self.reply(200, {"ok": True})
            elif url.path == "/api/transcribe-recording":
                path = self.media_path(data.get("id"), language)
                if path is None:
                    raise ValueError("Выбранная запись недоступна.")
                self.reply(200, transcribe_media(studio.root, self.transcription_language(query, language), path,
                                                 speakers=data.get("speakers") is True,
                                                 speaker_count=data.get("speaker_count"),
                                                 audio_classifier=data.get("audio_classifier", "auto")))
            elif url.path == "/api/compare-lapshi":
                self.reply(202, {"ids": studio.compare_lapshi(language, data)})
            elif url.path == "/api/pronunciation-preview":
                self.reply(200, preview_pronunciation(data.get("text"), language, data.get("pronunciation", [])))
            elif url.path == "/api/external-tts-catalog":
                self.reply(200, studio.external_catalog())
            elif url.path == "/api/synthesize":
                self.reply(202, {"ids": studio.synthesize(language, data)})
            elif url.path == "/api/voice-sources":
                state = studio.state(language)
                recordings = [{key: item[key] for key in ("id", "seconds", "created")}
                              for item in state["recordings"] if not item["evaluation_only"]]
                self.reply(200, {"demo": state["demo"], "engines": state["engines"], "recordings": recordings,
                                 "reviewedProfiles": studio.list_dub_profiles(language),
                                 "voiceCatalog": state["voiceCatalog"]})
            elif url.path == "/api/profile":
                self.reply(201, {"version": studio.save_profile(language, data.get("refs"), name=data.get("name"))})
            elif url.path == "/api/voice-profile-check":
                self.reply(200, studio.check_voice_profile(language, data.get("refs"),
                                                           save=data.get("save", False), name=data.get("name")))
            elif url.path == "/api/voice-profile-rename":
                self.reply(200, {"name": studio.rename_voice_profile(language, data.get("version"), data.get("name"))})
            elif url.path == "/api/voice-library":
                self.reply(200, studio.archive_voice_library(language, data.get("action")))
            elif url.path == "/api/rate":
                studio.rate(language, data.get("id"), data.get("score"))
                self.reply(200, {"ok": True})
            elif url.path == "/api/rate-prosody-pair":
                studio.rate_prosody_pair(language, data.get("id"), data.get("choice"))
                self.reply(200, {"ok": True})
            elif url.path == "/api/assemble-blocks":
                self.reply(201, {"id": studio.assemble_blocks(language, data.get("blocks"))})
            elif url.path == "/api/assemble":
                self.reply(201, {"id": studio.assemble(language, data.get("ids"))})
            elif url.path == "/api/train":
                self.reply(202, {"id": studio.train(language, data.get("model"), data.get("profile"))})
            elif url.path == "/api/delete":
                kind, key = data.get("kind"), data.get("id")
                valid = type(key) is int and key > 0 if kind == "profile" else (
                    isinstance(key, str) and re.fullmatch(r"[a-f0-9]{32}", key))
                if not valid:
                    raise ValueError("Некорректный идентификатор.")
                studio.delete(language, kind, key)
                self.reply(200, {"ok": True})
            elif url.path == "/api/export":
                with temporary_directory() as folder:
                    archive = Path(folder) / "voice-corpus.zip"
                    studio.export(language, data.get("refs"), archive)
                    self.file(archive, "application/zip", "voice-corpus.zip")
            else:
                self.reply(404, {"error": "Операция не найдена."})


def main():
    """Start a real or isolated demo workspace on the chosen loopback port."""
    from voice_studio.inference_pilot import configure_studio
    parser = argparse.ArgumentParser(prog="ag-media-studio", description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--demo", action="store_true", help="Generate labeled test tones in a separate workspace.")
    parser.add_argument("--open-browser", action="store_true", help="Open the local Studio URL.")
    options = parser.parse_args()
    root = options.data or ROOT / "data" / ("demo" if options.demo else "studio")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with workspace_lock(root):
        container_settings.configure(root)
        configure_studio()
        with StudioServer(("127.0.0.1", options.port), Handler) as server:
            server.studio = Studio(root, options.demo)
            server.scroll_previews = ScrollPreviews(workspace_temp(root) / "scroll-previews")
            server.live_capture = LiveCapture(root)
            production_data = ROOT / "data"
            project_data = production_data if not options.demo and root.resolve() == (production_data / "studio").resolve() else root
            server.storage = StudioStorage(root, project_data)
            stop_storage = server.storage.start()
            address = f"http://127.0.0.1:{server.server_port}"
            print(f"ag-media-studio: {address}", flush=True)
            if options.open_browser:
                Thread(target=webbrowser.open, args=(address,), daemon=True).start()
            try:
                server.serve_forever()
            finally:
                stop_storage.set()
                server.live_capture.close()


if __name__ == "__main__":
    main()
