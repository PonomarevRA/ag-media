"""Expose comparison audio, translation and dubbing within a validated Studio request."""

import json
from urllib.parse import parse_qs

from voice_studio.app.dub_comparison import AUDIO_ROUTE, comparison_audio, comparison_labels, public_comparisons
from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.speech.media_transcript import MAX_MEDIA_BYTES
from voice_studio.synthesis.video_dub import build_video_dub, suggest_english


def translation_status_request(handler, query):
    """
    Reply through handler with translation availability for the source and target in query.
    """
    from voice_studio.synthesis.dub_text_translation import translation_status

    handler.reply(200, translation_status(query.get("source", [None])[0], query.get("target", [None])[0]))


def serve_comparison(handler, url, listing=public_comparisons, labels_for=comparison_labels, audio=comparison_audio):
    """
    Return True after serving a comparison request or reporting missing comparison audio.

    Resolve url against the validated handler's workspace using listing, labels_for or audio.
    """
    if url.path == "/api/dub-comparison":
        comparisons = listing(handler.server.studio.root)
        handler.reply(200, {"comparison": next(iter(comparisons), None), "comparisons": comparisons})
    elif url.path == "/api/dub-comparison/reveal":
        key = parse_qs(url.query).get("id", [None])[0]
        if labels := labels_for(handler.server.studio.root, key):
            handler.reply(200, {"labels": labels})
        else:
            handler.reply(404, {"error": "Сравнение дубляжа недоступно."})
    elif track := AUDIO_ROUTE.fullmatch(url.path):
        path = audio(handler.server.studio.root, *track.groups())
        if path:
            handler.file(path, "audio/wav", seekable=True)
        else:
            handler.reply(404, {"error": "Дорожка сравнения недоступна."})
    else:
        return False
    return True


def render_dub(handler, preview, build=build_video_dub):
    """
    Stream a short WAV preview or a full archive produced by build.

    Read one bounded overlay from handler and keep voice prompts inside the upload
    workspace until the response has been sent.
    """
    studio = handler.server.studio
    with handler.uploaded_media(MAX_UPLOAD_BYTES if preview else MAX_MEDIA_BYTES, overlay=True) as (path, dub):
        assignments = dub.get("speakerProfiles", {})
        prompts = {}
        if assignments != {}:
            prompts = studio.copy_dub_prompts(dub.get("dubLanguage", "en"), assignments, path.parent)
        if preview:
            from voice_studio.synthesis.dub_preview import build_dub_preview

            sample = build_dub_preview(path, dub, path.parent, voice_prompts=prompts)
            handler.file(sample, "audio/wav")
            return
        output = path.with_name("dub.zip")
        from voice_studio.synthesis.russian_references import RussianReferences
        history = RussianReferences(studio.connect) if dub.get("dubLanguage") == "ru" else None
        report = build(path, dub, path.parent, output, voice_prompts=prompts, history=history)
        filename = "russian-dub.zip" if report["dubLanguage"] == "ru" else "english-dub.zip"
        handler.file(output, "application/zip", attachment=filename)


def translate_request(handler):
    """
    Read a bounded translation request from handler and return its translated text.
    """
    from voice_studio.synthesis.dub_text_translation import MAX_REQUEST_BYTES, translate_text

    handler.reply(200, translate_text(json.loads(handler.body(MAX_REQUEST_BYTES))))


def simplify_subtitles(handler):
    """
    Read a bounded subtitle script from handler and send the simplified export.
    """
    from voice_studio.speech.subtitle_script import MAX_EXPORT_BYTES, simplified_subtitles

    handler.reply(200, simplified_subtitles(json.loads(handler.body(MAX_EXPORT_BYTES))))


def translate_upload(handler, suggest=suggest_english):
    """
    Use suggest for the uploaded dub and send translations through handler.
    """
    with handler.uploaded_media(overlay=True) as (path, dub):
        handler.reply(200, {"translations": suggest(path, dub, path.parent)})
