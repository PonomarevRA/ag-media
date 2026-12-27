"""Verify route admission, dispatch and compatibility through the original Handler."""

from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.app import server


class StudioRouteContract(TestCase):
    """Exercise the actual request scope and handlers without listening on a port."""

    def setUp(self):
        """Prepare an admitted same-origin request with observable body reads and responses."""
        handler = self.handler = object.__new__(server.Handler)
        handler.server = SimpleNamespace(server_port=8766, studio=SimpleNamespace(root=Path(".")))
        handler.headers = {"Host": "127.0.0.1:8766", "Origin": "http://127.0.0.1:8766", "X-Voice-Studio": "1"}
        handler.body = Mock()
        handler.reply = Mock()

    def test_media_options_reject_untrusted_or_ambiguous_uploads_before_reading(self):
        """
        Keep the original origin check and validate object sampling and people counts before upload.
        """
        handler = self.handler
        handler.receive_media = Mock()
        for query in ("object_sampling=invalid", "people_count=1&people_count=0"):
            handler.path = "/api/transcribe-media?" + query
            handler.do_POST()
            self.assertEqual(handler.reply.call_args.args[0], 400)
        handler.path = "/api/transcribe-media?geometry=1"
        with patch.dict(handler.headers, Origin="https://example.invalid"):
            handler.do_POST()
        self.assertEqual(handler.reply.call_args.args[0], 403)
        handler.receive_media.assert_not_called()
        handler.body.assert_not_called()

    def test_capture_and_clip_keep_distinct_stage_selection(self):
        """
        The same options enable geometry, rhythm and backtracking only for a media clip.
        """
        handler = self.handler
        handler.receive_media = Mock()
        for route, clip in (("media", True), ("capture", False)):
            handler.path = (f"/api/transcribe-{route}?lang=en&speech_lang=default&speaker_count=2"
                            "&geometry=1&rhythm=1&backtrack=1&people_count=0&progress=1&scene=1")
            handler.do_POST()
            call = handler.receive_media.call_args
            self.assertEqual(call.args, (None,))
            for option in ("geometry", "rhythm", "backtrack", "clip_languages"):
                self.assertIs(call.kwargs[option], clip)
            self.assertIs(call.kwargs["people_count"], False)
            self.assertEqual(call.kwargs["speaker_count"], 2)
            self.assertTrue(call.kwargs["progress"] and call.kwargs["scene"])
        self.assertEqual(handler.receive_media.call_count, 2)
        handler.body.assert_not_called()

    def test_model_routes_preserve_status_and_payload_limits(self):
        """
        Separate mod validation errors from a model cancellation and reject extra fields.
        """
        handler = self.handler
        handler.server.model_installs = Mock()
        handler.server.model_installs.inventory.return_value = {"status": "pending"}
        handler.path = "/api/model-install"
        handler.body.return_value = b'{"id":"vision","cancel":true}'
        handler.do_POST()
        handler.body.assert_called_once_with(1024)
        handler.server.model_installs.cancel.assert_called_once_with("vision")
        handler.reply.assert_called_once_with(202, {"status": "pending"})
        handler.body.return_value = b'{"id":"vision","extra":2}'
        handler.do_POST()
        handler.server.model_installs.start.assert_not_called()
        self.assertEqual(handler.reply.call_args.args[0], 400)
        handler.path = "/api/mods/configure"
        with patch.object(server, "mod_operation", side_effect=ValueError("x" * 600)) as operation:
            handler.do_POST()
        operation.assert_called_once_with("configure", json.loads(handler.body.return_value))
        handler.body.assert_called_with(256 * 1024)
        handler.reply.assert_called_with(400, {"error": "x" * 500})

    def test_speech_and_dub_service_bindings_still_resolve_on_server(self):
        """
        Use injected server services and consume exactly one body or overlay per request.
        """
        handler = self.handler
        handler.path = "/api/transcribe?lang=en"
        handler.body.return_value = b"abc"
        with (patch.object(server, "recognize", return_value={"text": "test"}) as recognize,
              patch.object(server, "corrections", return_value=[]) as corrections):
            handler.do_POST()
        recognize.assert_called_once_with(Path("."), "en", b"abc")
        corrections.assert_called_once_with("test", "en")
        handler.body.assert_called_once_with(server.MAX_AUDIO)
        handler.path = "/api/video-dub-translate"
        source = Path("upload/media")
        handler.uploaded_media = Mock(return_value=nullcontext((source, {"lang": "en"})))
        with patch.object(server, "suggest_english", return_value=["ok"]) as suggest:
            handler.do_POST()
        handler.uploaded_media.assert_called_once_with(overlay=True)
        suggest.assert_called_once_with(source, {"lang": "en"}, source.parent)
        handler.reply.assert_called_with(200, {"translations": ["ok"]})

    def test_wiki_policy_is_scoped_even_when_the_client_disconnects(self):
        """
        A failed wiki transfer must reset the temporary HTML policy before the next response.
        """
        handler = self.handler
        handler.path = "/wiki/Home.html?ui=en"
        handler.file = Mock(side_effect=BrokenPipeError())
        with patch.object(server, "wiki_asset", return_value=(Path("Home.html"), "text/html")) as resolve:
            handler.do_GET()
        resolve.assert_called_once_with("/wiki/Home.html", "en")
        handler.file.assert_called_once_with(Path("Home.html"), "text/html")
        self.assertFalse(handler._wiki_document)
        handler.path = "/unknown"
        handler.do_GET()
        handler.reply.assert_called_once_with(404, {"error": "Страница не найдена."})
