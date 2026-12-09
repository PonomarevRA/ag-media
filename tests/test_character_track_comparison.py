"""Check bounded, source-clock comparison through the registered MCP tool."""

import json
from copy import deepcopy
from unittest import IsolatedAsyncioTestCase, TestCase

from mcp.server.fastmcp import FastMCP

from voice_studio.mcp.character_tracking_mcp import register_character_tracking
from voice_studio.vision.character_track_comparison import compare_character_tracks


def _report(*times, profile_id="a" * 24, source="0" * 64, box=None, step=500):
    """Build a source-mode response with one explicit anchor and sparse measured frames."""
    box = box or [.2, .1, .3, .4]
    return {"coordinateSpace": "normalized-oriented-video",
            "profile": {"id": profile_id, "kind": "appearance", "sourceSha256": source},
            "scan": {"startMs": 0, "endMs": 3000, "firstSampleMs": 40, "lastSampleMs": 2540,
                     "stepMs": step, "sampledFrames": 6},
            "samples": [{"timeMs": 0, "basis": "anchor", "box": box},
                        *({"timeMs": time, "basis": "profile-reidentified", "box": box} for time in times)]}


class TrackComparisonTests(TestCase):
    def test_ab_preserves_inputs_and_joins_only_exact_pts(self):
        """A one-ms offset is unpaired, the upper bound is excluded, and anchors stay out."""
        left = _report(540, 1040, 1840, 2540)
        right = _report(541, 1040, 2040, 2540, step=501)
        saved = deepcopy((left, right))
        result = compare_character_tracks(left, right, end_ms=2040, limit=2, offset=1)
        self.assertEqual((left, right), saved)
        self.assertEqual(result["counts"], {"leftMeasurements": 3, "rightMeasurements": 2,
                                           "sharedMeasurements": 1, "onlyLeft": 2, "onlyRight": 1,
                                           "potentialDuplicateGeometry": 0})
        self.assertEqual(result["totalRows"], 4)
        self.assertEqual(result["nextOffset"], 3)
        self.assertEqual([x["timeMs"] for x in result["rows"]], [541, 1040])
        self.assertIsNone(result["rows"][0]["leftBox"])
        self.assertIsNone(result["rows"][0]["iou"])
        self.assertEqual(result["rows"][1]["iou"], 1)
        self.assertFalse(result["scanMetadataMatch"])

    def test_co_visibility_only_lists_shared_measurements_and_flags_geometry(self):
        """Different profile IDs can share a box measurement without proving identity."""
        left = _report(540, 1040)
        right = _report(540, 1540, profile_id="b" * 24)
        result = compare_character_tracks(left, right, mode="co-visibility")
        self.assertTrue(result["scanMetadataMatch"])
        self.assertEqual(result["counts"]["onlyLeft"], 1)
        self.assertEqual(result["counts"]["onlyRight"], 1)
        self.assertEqual(result["counts"]["potentialDuplicateGeometry"], 1)
        self.assertEqual(result["totalRows"], 1)
        self.assertEqual(result["rows"][0]["timeMs"], 540)
        self.assertTrue(result["rows"][0]["potentialDuplicateGeometry"])

    def test_empty_or_disjoint_rows_do_not_claim_observed_absence(self):
        """An anchors-only report and an empty result page remain valid."""
        left = _report()
        left["scan"].update(firstSampleMs=None, lastSampleMs=None, sampledFrames=0)
        result = compare_character_tracks(left, _report(540), offset=40)
        self.assertEqual(result["counts"]["onlyRight"], 1)
        self.assertEqual(result["totalRows"], 1)
        self.assertEqual(result["rows"], [])
        self.assertIsNone(result["nextOffset"])
        self.assertIn("do not establish absence", result["limits"])

    def test_rejects_different_source_wrong_profile_and_outside_window(self):
        """Comparison cannot silently cross source, profile, or interval boundaries."""
        with self.assertRaisesRegex(ValueError, "same source SHA-256"):
            compare_character_tracks(_report(), _report(source="1" * 64))
        with self.assertRaisesRegex(ValueError, "same profile ID"):
            compare_character_tracks(_report(), _report(profile_id="b" * 24))
        with self.assertRaisesRegex(ValueError, "different profile IDs"):
            compare_character_tracks(_report(), _report(), mode="co-visibility")
        with self.assertRaisesRegex(ValueError, "shared source scan range"):
            compare_character_tracks(_report(), _report(), end_ms=3001)

    def test_rejects_invalid_coordinates_timestamps_and_pages(self):
        """Reject corrupt observations rather than silently changing comparison counts."""
        for bad in (_report(540, 540), _report(40, box=[.9, 0, .8, 1]),
                    _report(True), _report(2600)):
            with self.subTest(report=bad), self.assertRaises(ValueError):
                compare_character_tracks(bad, _report())
        with self.assertRaisesRegex(ValueError, "limit"):
            compare_character_tracks(_report(), _report(), limit=201)


class TrackComparisonMcpTests(IsolatedAsyncioTestCase):
    async def test_registered_tool_returns_read_only_comparison(self):
        """The existing MCP registration exposes the comparison without creating another lane."""
        server = FastMCP("track-compare-test")
        self.addCleanup(register_character_tracking(server).close)
        tool = next(row for row in await server.list_tools() if row.name == "media_compare_character_tracks")
        self.assertTrue(tool.annotations.readOnlyHint)
        response = await server.call_tool("media_compare_character_tracks",
                                          {"left": _report(540), "right": _report(540)})
        result = response[1] if isinstance(response, tuple) else json.loads(response[0].text)
        self.assertEqual(result["counts"]["sharedMeasurements"], 1)
        self.assertEqual(result["rows"][0]["iou"], 1)
