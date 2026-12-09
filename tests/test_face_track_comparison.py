"""Check the diagnostic face comparison and suppression of private measurements."""

import json
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from mcp.server.fastmcp import FastMCP

from voice_studio.core.media_limits import MAX_UPLOAD_BYTES
from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.mcp.face_comparison_mcp import register_face_comparison
from voice_studio.vision.face_track_comparison import (
    compare_face_tracks, compare_measurements, measure_views, validated_views,
)


BOX = [.1, .1, .2, .3]
OTHER_BOX = [.6, .1, .2, .3]


class FaceComparisonTests(TestCase):
    def test_only_cross_frame_pairs_count_as_similarity(self):
        """A simultaneous pair can corroborate box separation without doubling similarity evidence."""
        left = [({"timeMs": 40, "detectedBox": BOX}, (1., 0.))]
        right = [({"timeMs": 40, "detectedBox": OTHER_BOX}, (1., 0.)),
                 ({"timeMs": 80, "detectedBox": BOX}, (.8, .6)),
                 ({"timeMs": 120, "status": "unqualified-face"}, None)]
        report = compare_measurements(left, right)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["qualifiedPairs"], 1)
        self.assertEqual(report["aboveThresholdPairs"], 1)
        self.assertEqual(report["medianScore"], .8)
        self.assertEqual(report["coVisibleDistinctPairs"], 1)
        self.assertNotIn("score", report["pairs"][0])
        self.assertNotIn("vector", json.dumps(report))

    def test_duplicate_frames_and_unknown_faces_are_suppressed(self):
        """Reusing a held frame cannot manufacture a second identity check."""
        views = [{"requestedMs": 40, "timeMs": 40, "box": BOX, "frame": "first"},
                 {"requestedMs": 61, "timeMs": 40, "box": BOX, "frame": "first"},
                 {"requestedMs": 80, "timeMs": None, "box": BOX, "frame": None}]
        matcher = Mock()
        matcher.measure_view.return_value = ((.8, .6), BOX)
        measured = measure_views(views, {"first": object()}, matcher)
        self.assertEqual([row["status"] for row, _ in measured], ["measured", "duplicate-frame", "no-frame"])
        matcher.measure_view.assert_called_once()
        self.assertEqual(compare_measurements(measured, measured)["qualifiedPairs"], 0)
        self.assertEqual(compare_measurements(measured, measured)["pairs"][0]["relation"], "same-detection")

    def test_views_use_a_bounded_video_clock_and_normalized_box(self):
        """Reject a timestamp outside the presented video or invalid box dimensions."""
        with self.assertRaisesRegex(ValueError, "Таймкод"):
            validated_views([{"time_ms": 100, "box": BOX}], 30, 100)
        with self.assertRaisesRegex(ValueError, "рамка"):
            validated_views([{"time_ms": 40, "box": [.8, .3, .9, .4]}], 30, 100)
        self.assertEqual(validated_views([{"time_ms": 30, "box": BOX}], 30, 100),
                         [{"requestedMs": 30, "box": BOX}])

    def test_a_changed_source_is_rejected_before_decoding(self):
        """An evidence anchor must stay attached to the source bytes it was measured on."""
        views = [{"time_ms": 40, "box": BOX}]
        with patch("voice_studio.graph.media_graph_store.identify", return_value={"sha256": "ca" * 32}), \
                patch("voice_studio.graph.media_graph_ingest.probe_source") as probe:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                compare_face_tracks("/clips/fixture.mp4", views, views, "ab" * 32)
        probe.assert_not_called()

    def test_oversized_source_is_rejected_before_hashing(self):
        """Marked face review stays within the standard source size limit."""
        views = [{"time_ms": 40, "box": BOX}]
        with patch("voice_studio.graph.media_graph_store.signature", return_value=[0, 0, MAX_UPLOAD_BYTES + 1]), \
                patch("pathlib.Path.open") as read:
            with self.assertRaisesRegex(ValueError, "Размер исходника"):
                compare_face_tracks("/clips/fixture.mp4", views, views)
        read.assert_not_called()


class FaceComparisonMcpTests(IsolatedAsyncioTestCase):
    async def test_tool_uses_the_existing_lane_and_passes_the_source_digest(self):
        """The MCP entry point forwards typed views and the existing source binding."""
        server = FastMCP("face-compare-test")
        lane = AsyncWorkLane("test-character-lane")
        self.addCleanup(lane.close)
        register_face_comparison(server, lane)
        left = [{"time_ms": 40, "box": BOX}]
        right = [{"time_ms": 80, "box": OTHER_BOX}]
        digest = "ab" * 32
        with patch("voice_studio.mcp.face_comparison_mcp.compare_face_tracks", return_value={"qualifiedPairs": 1}) as worker:
            response = await server.call_tool("media_compare_face_tracks", {
                "file_path": "/clips/fixture.mp4", "left_views": left, "right_views": right,
                "expected_sha256": digest,
            })
        result = response[1] if isinstance(response, tuple) else json.loads(response[0].text)
        self.assertEqual(result["qualifiedPairs"], 1)
        worker.assert_called_once_with("/clips/fixture.mp4", left, right, digest)
