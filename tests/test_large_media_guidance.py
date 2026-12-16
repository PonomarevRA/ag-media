"""Check local speech routing advice without a running Studio or large fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.app import dialogue_audit_service
from voice_studio.mcp import voice_mcp


class UploadGuidanceTests(TestCase):
    """Keep validation local and avoid duplicate requests after transfer errors."""

    def setUp(self):
        """Scale the byte limit down so the same file tests both sides of the boundary."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / "source.wav"
        self.source.write_bytes(b"test")
        self.client = voice_mcp.StudioClient(12345, root)
        self.enterContext(patch.object(voice_mcp, "MAX_UPLOAD_BYTES", 4))
        self.http = self.enterContext(patch("http.client.HTTPConnection"))

    def test_oversize_guides_agent_without_upload(self):
        """An oversized source can still supply time-coded speech via a graph job."""
        self.source.write_bytes(b"large")
        with self.assertRaises(ValueError) as raised:
            self.client.transcript(self.source, "ru")
        self.http.assert_not_called()
        for clue in ("media_graph_build", 'selected_stages=["speech"]', "media_graph_job", "2 часов"):
            self.assertIn(clue, str(raised.exception))

    def test_empty_file_is_not_routed_to_graph(self):
        """Reject empty input before offering alternative analysis."""
        self.source.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "пуст"):
            self.client.transcript(self.source, "ru")
        self.http.assert_not_called()

    def test_timeout_after_upload_at_limit(self):
        """A missing response does not mean the server discarded the input."""
        connection = self.http.return_value
        connection.getresponse.side_effect = TimeoutError()
        with self.assertRaisesRegex(ValueError, "Истекло.*media_pipeline_status") as raised:
            self.client.transcript(self.source, "ru")
        self.assertIsInstance(raised.exception.__cause__, TimeoutError)
        connection.request.assert_called_once()
        connection.close.assert_called_once()

    def test_connection_failure_has_separate_guidance(self):
        """Retain the transport cause and suggest checking the configured port."""
        connection = self.http.return_value
        connection.request.side_effect = ConnectionRefusedError()
        with self.assertRaisesRegex(ValueError, "порт Studio.*media_pipeline_status") as raised:
            self.client.transcript(self.source, "ru")
        self.assertIsInstance(raised.exception.__cause__, ConnectionRefusedError)
        connection.request.assert_called_once()
        connection.close.assert_called_once()

    def test_audit_needs_matching_audio_report(self):
        """Reject a large audit input before hashing and explain the source binding."""
        with patch.object(dialogue_audit_service, "MAX_UPLOAD_BYTES", 3):
            with patch.object(dialogue_audit_service, "file_hash") as digest:
                with self.assertRaisesRegex(ValueError, "speakers=true.*analysisPath"):
                    dialogue_audit_service.identify_source(self.source, lambda: None)
                digest.assert_not_called()
