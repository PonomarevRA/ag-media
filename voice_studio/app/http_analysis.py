"""Translate validated media requests into analysis options and bounded uploads."""

from hashlib import file_digest
import json
import re

from voice_studio.audio.music_sample import music_sample
from voice_studio.core.analysis_stages import ignore_progress
from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.speech.media_transcript import FORMATS
from voice_studio.vision.person_layers import export_clothing_masks
from voice_studio.vision.scene_sampling import DEFAULT_OBJECT_SAMPLING, OBJECT_SAMPLING


def cancel_analysis(handler):
    """
    Cancel a tracked analysis using a validated run ID from handler.

    Raise ValueError for a malformed ID before contacting the registry.
    """
    payload = json.loads(handler.body(1024))
    run_id = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Некорректный идентификатор анализа.")
    handler.reply(200, handler.server.analysis_runs.cancel(run_id))


def analyze_still(handler, query):
    """
    Analyze one still image uploaded via handler with options from query.

    Stream progress only for an explicit request and never start speech processing.
    """
    from voice_studio.app.image_analysis import analyze_image, image_options
    from voice_studio.vision.image_input import MAX_SCREENSHOT_BYTES
    options = image_options(query)
    with handler.uploaded_media(MAX_SCREENSHOT_BYTES) as path:
        def analyze(emit=ignore_progress):
            """Forward progress from image analysis only."""
            return analyze_image(path, options, emit=emit)

        if query.get("progress") == ["1"]:
            handler.stream_analysis(analyze)
        else:
            handler.reply(200, analyze())


def audit_dialogue(handler, query):
    """
    Check the uploaded dialogue report against its source within handler's workspace.

    The rerun and progress flags in query apply to this transient upload only.
    """
    from voice_studio.app.dialogue_audit_service import audit_media, atomic_json

    studio = handler.server.studio
    with handler.uploaded_media(MAX_UPLOAD_BYTES, overlay=True) as (path, report):
        report_path = path.with_name('audit-report.json')
        atomic_json(report_path, report)

        def operation(emit=ignore_progress):
            """Stream a separate check while preserving the uploaded speech material."""
            return audit_media(studio.root, path, report_path, rerun=query.get('rerun') == ['1'],
                               transient_source=True, emit=emit)

        if query.get('progress') == ['1']:
            handler.stream_analysis(operation)
        else:
            handler.reply(200, operation())


def transcribe_upload(handler, query, language, *, clip):
    """
    Select analysis layers from query before handler consumes the upload.

    Use language as the fallback speech language and allow clip-only options for
    uploaded media. Reject invalid sampling or people counts with ValueError.
    """
    # A rerun owns only the overlay. An empty stage list on a normal upload
    # still has its existing meaning and may recover a cached transcript.
    if "contours_only" in query:
        if not clip or query.get("contours_only") != ["1"] or query.get("face_contours") != ["1"]:
            raise ValueError("Контуры доступны только для видео.")
        handler.receive_media(language, progress=query.get("progress") == ["1"],
                              context=False, contours_only=True)
        return
    count = query.get("speaker_count", [None])[0]
    object_sampling = query.get("object_sampling", [DEFAULT_OBJECT_SAMPLING])[0]
    if object_sampling not in OBJECT_SAMPLING:
        raise ValueError("Неизвестная частота поиска предметов.")
    people_count = query.get("people_count")
    if people_count is not None and people_count not in (["0"], ["1"]):
        raise ValueError("Для подсчёта людей выбери 0 или 1.")
    from voice_studio.graph.media_stage_selection import query_stage_names
    handler.receive_media(
        handler.transcription_language(query, language, clip=clip),
        selected_stages=query_stage_names(query, "selected_stages"),
        force_stages=query_stage_names(query, "force_stages"),
        object_reconciliation=query.get("object_reconciliation") == ["1"],
        clip_languages=clip, speakers=query.get("speakers") == ["1"],
        speaker_count=int(count) if count is not None else None,
        merge_similar=query.get("merge_similar") == ["1"],
        quality=query.get("quality") == ["1"], visual=query.get("visual") == ["1"],
        body=query.get("body") == ["1"], gaze=query.get("gaze") == ["1"],
        scene=query.get("scene") == ["1"], object_sampling=object_sampling,
        face_contours=clip and query.get("face_contours") == ["1"],
        geometry=clip and query.get("geometry") == ["1"],
        rhythm=clip and query.get("rhythm") == ["1"],
        backtrack=clip and query.get("backtrack") == ["1"],
        people_count=None if people_count is None else people_count == ["1"],
        audio_classifier=query.get("audio_classifier", ["auto"])[0],
        progress=query.get("progress") == ["1"], context=True,
    )


def sample_music(handler, query, sample=music_sample):
    """
    Run sample on handler's upload at the start time in milliseconds from query.
    """
    start_ms = int(query.get("start_ms", ["0"])[0])
    with handler.uploaded_media() as path:
        handler.reply(200, sample(path, path.parent, start_ms, FORMATS))


def face_motion_page(handler):
    """Look up a single time in a completed local analysis, without re-uploading the source."""
    from voice_studio.vision.face_motion_store import read_page

    if handler.headers.get_content_type() != "application/json":
        handler.reply(415, {"error": "Expected application/json."})
        return
    options = json.loads(handler.body(1024))
    if not isinstance(options, dict) or set(options) != {"handle", "timeMs"}:
        raise ValueError("Укажите идентификатор контуров и позицию.")
    handler.reply(200, read_page(handler.server.studio.root, options["handle"], options["timeMs"]))


def face_motion_export(handler, filename):
    """Allow the browser to save a complete JSON without building a large in-memory blob."""
    from voice_studio.vision.face_motion_store import export_json

    if not filename.endswith(".json"):
        raise ValueError("Неизвестный формат контуров.")
    with export_json(handler.server.studio.root, filename[:-5]) as (length, chunks):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(length))
        handler.send_header("Content-Disposition", 'attachment; filename="face-motion.json"')
        handler.end_headers()
        for chunk in chunks:
            handler.wfile.write(chunk)


def face_motion(handler):
    """Use only the request upload as input, never a filesystem path from the browser."""
    from voice_studio.vision.face_motion import measure_video

    with handler.uploaded_media(overlay=True) as (path, options):
        handler.reply(200, measure_video(path, options))


def person_masks(handler, export=export_clothing_masks):
    """
    Check the upload digest before calling export and stream the archive via handler.

    Raise ValueError if the face track belongs to a different source.
    """
    with handler.uploaded_media(overlay=True) as (path, spec):
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != spec.get("sourceDigest"):
                raise ValueError("Файл отличается от исходника трека лиц.")
        output = path.with_name("clothing-masks.zip")
        export(path, spec, output, FORMATS)
        handler.file(output, "application/zip", attachment="clothing-masks.zip")
