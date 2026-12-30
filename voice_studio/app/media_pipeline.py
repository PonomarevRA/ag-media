"""Reuse the graph's bounded source pipeline for long uploads instead of truncating audio."""

from contextlib import ExitStack
from pathlib import Path

from voice_paths import ensure_temporary_root, workspace_temp
from voice_studio.flow_timeline import profile_upload
from voice_studio.core.analysis_stages import ignore_progress, stage
from voice_studio.core.storage_cache import use_cache
from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
from voice_studio.graph.media_graph_ingest import analyze_source, probe_source
from voice_studio.graph.media_stage_cache import source_digest
from voice_studio.speech.media_transcript import MAX_MEDIA_SECONDS, transcribe_media
from voice_studio.speech.recognition import SMALL_MODEL, ready, resolve_whisper_language
from voice_studio.vision.geometry_reuse import MAX_CONTINUOUS_MS, geometry_scope


@profile_upload
def transcribe_uploaded_media(root, language, source, *, allow_empty=False, emit=ignore_progress,
                               publish=None, publish_mosaic=None, geometry=False, rhythm=False, backtrack=False,
                               face_contours=False, **settings):
    """Keep short-clip frames available through geometry and bound long uploads by window."""
    source = Path(source)
    if allow_empty:
        return transcribe_media(root, language, source, allow_empty=True, emit=emit, publish=publish, **settings)
    with stage(emit, "source-probe"):
        metadata = probe_source(source)
    is_video = metadata.get('kind') == 'video'
    with_geometry = (geometry or rhythm) and is_video
    with_backtrack = backtrack and is_video
    from voice_studio.compute_schedule import schedule_upload
    eligible = with_geometry and metadata['durationMs'] <= MAX_CONTINUOUS_MS
    from voice_studio.media_dispatch import dispatch_upload
    active = is_video and metadata.get("hasAudio") and metadata["durationMs"] <= MAX_CONTINUOUS_MS
    from voice_studio.load_monitor import observe_load
    with observe_load(is_video), dispatch_upload(active), geometry_scope(source, eligible), schedule_upload(
            source, metadata, eligible and settings.get("scene") and metadata.get("hasAudio"), geometry, rhythm):
        if metadata['durationMs'] <= MAX_MEDIA_SECONDS * 1000 and (
            not (with_geometry or with_backtrack or (face_contours and is_video)) or metadata['hasAudio']
        ):
            report = transcribe_media(root, language, source, emit=emit, publish=publish,
                                      publish_mosaic=publish_mosaic, **settings)
        else:
            report = transcribe_bounded_media(root, language, source, metadata, emit, publish, settings)
        if with_geometry:
            add_geometry_layers(source, metadata, report, geometry=geometry, rhythm=rhythm,
                                emit=emit, publish=publish)
    if with_backtrack:
        from voice_studio.speech.media_transcript import FORMATS
        from voice_studio.vision.track_clarity import refine_video_tracks

        with stage(emit, "track-refinement") as outcome:
            refinement = refine_video_tracks(source, FORMATS, metadata['durationMs'], report, emit=emit)
            if refinement["status"] == "no-anchors":
                outcome.update(state="skipped", reason="Нет опорных наблюдений в выбранных слоях.")
            elif refinement["status"] == "unavailable":
                outcome.update(state="failed", reason="Не удалось проверить ранние кадры.")
            elif refinement["status"] == "partial":
                outcome.update(state="partial", reason="Часть интервалов не удалось проверить.")
            report["trackRefinement"] = refinement
            if publish is not None:
                publish("track-refinement", {"trackRefinement": refinement})
    if face_contours and is_video:
        report["faceMotion"] = analyze_contours(root, source, emit, metadata)
    return report


def analyze_contours(root, source, emit, metadata=None):
    """Reuse probed metadata on upload or measure only contours for a rerun."""
    from voice_studio.vision.face_motion import preview_contours

    if metadata is None:
        with stage(emit, "source-probe"):
            metadata = probe_source(source)
            if metadata.get("kind") != "video":
                raise ValueError("Контуры доступны только для видео.")
    with stage(emit, "face-motion") as outcome:
        layer = preview_contours(source, metadata, root)
        if layer["status"] == "unavailable":
            outcome.update(state="failed", reason=layer["reason"])
        return layer


def add_geometry_layers(source, metadata, report, *, geometry, rhythm, emit, publish):
    """Run the requested visual measurements once and attach their separate reports."""
    from voice_studio.speech.media_transcript import FORMATS
    from voice_studio.vision.geometry_track import measure_video_geometry
    from voice_studio.vision.scene_object_motion import add_scene_object_motion

    enabled = []
    if geometry:
        enabled.append(('geometry', 'frameGeometry'))
    if rhythm:
        enabled.append(('rhythm', 'visualRhythm'))
    with ExitStack() as stack:
        statuses = {name: stack.enter_context(stage(emit, name)) for name, _ in enabled}
        video = next((stream for stream in metadata.get('streams', ()) if stream['kind'] == 'video'), {})
        source_size = video.get('width'), video.get('height')
        layers = measure_video_geometry(source, FORMATS, metadata['durationMs'], report,
                                        geometry=geometry, rhythm=rhythm, emit=emit, source_size=source_size)
        if geometry:
            add_scene_object_motion(layers["frameGeometry"], report, source_size)
        for name, field in enabled:
            result = layers[field]
            if result['status'] == 'unavailable':
                statuses[name].update(state='failed', reason='Не удалось обработать кадры для этого слоя.')
            elif result['status'] == 'partial':
                statuses[name].update(state='partial', reason='Часть кадров не удалось обработать.')
            if publish is not None:
                publish(name, {field: result})
    report.update(layers)


def transcribe_bounded_media(root, language, source, metadata, emit, publish, settings):
    """Use the window engine for long files and optional analysis of silent video."""
    if language is None:
        small_model = SMALL_MODEL if settings.get('quality') and ready(SMALL_MODEL) else None
        language = resolve_whisper_language(None, small_model, clip_languages=settings.get('clip_languages', False))
    digest = source_digest(source)
    key = 'bounded-v2/' + digest
    ensure_temporary_root()
    group = workspace_temp(root) / 'analysis-checkpoints'
    directory = group / key
    with use_cache(group, directory):
        report = analyze_source(root, source, metadata['kind'], language,
                                visual=settings.get('visual', False), scene=settings.get('scene', False),
                                speaker_count=settings.get('speaker_count'), speakers=settings.get('speakers', False),
                                object_sampling=settings.get('object_sampling', 'small-detail'),
                                audio_classifier=settings.get('audio_classifier', 'auto'),
                                people_count=settings.get('people_count'), quality=settings.get('quality', False),
                                merge_similar=settings.get('merge_similar', False), body=settings.get('body', False),
                                gaze=settings.get('gaze', False), revolver=AnalysisRevolver(directory),
                                selected_stages=settings.get('selected_stages'), force_stages=settings.get('force_stages'),
                                object_reconciliation=settings.get('object_reconciliation', False),
                                publish=publish, emit=emit)
    report['sourceDigest'] = digest
    return report
