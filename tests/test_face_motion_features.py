"""Verify independent measurement groups and bounded agent interval requests."""

from importlib.util import find_spec
import json
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock, patch

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult

from tests.test_face_motion_geometry import FRONTAL, HEIGHT, WIDTH, landmarks
from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.mcp import face_motion_mcp as tool
from voice_studio.mcp.face_motion_pages import REPLY_BYTES, _reply_size, bounded_page, read_pages
from voice_studio.vision import face_motion_geometry as geometry
from voice_studio.vision.face_motion import MAX_PAYLOAD, validate_options


class FeatureSelection(TestCase):
    def test_independent_features_and_motion(self):
        """No feature should leak another group's metrics, masks, direction or movement."""
        groups = {
            "face": ({"face"}, {"faceCenterX", "faceCenterY", "faceWidth", "faceHeight", "yawDeg", "pitchDeg"}),
            "eyes": ({"leftEye", "leftIris", "rightEye", "rightIris"},
                     {"leftEyeOpen", "rightEyeOpen", "leftIrisX", "leftIrisY", "rightIrisX", "rightIrisY"}),
            "lips": ({"lips"}, {"lipWidth", "lipHeight"}),
            "mouth": ({"mouth"}, {"mouthOpen"}),
            "gaze": (set(), {"gazeYawDeg", "gazePitchDeg"}),
        }
        for feature, (masks, metrics) in groups.items():
            with self.subTest(feature=feature):
                face = geometry.measure_face(landmarks(), WIDTH, HEIGHT, FRONTAL, features=[feature])
                self.assertEqual(set(face["masks"]), masks)
                self.assertEqual(set(face["metrics"]), metrics)
                self.assertEqual(set(geometry.motion_delta(face, face)), metrics)
                self.assertEqual("gaze" in face, feature == "gaze")
                if feature == "gaze":
                    self.assertTrue(face["gaze"]["estimated"])
                if feature == "lips":
                    self.assertEqual(len(face["masks"]["lips"]["holes"]), 1)

    def test_skip_disabled_work_and_preserve_binocular_checks(self):
        """Gaze uses both eyes internally, with no lip measurement or polygon serialization."""
        with patch.object(geometry, "_measure_lips") as lips, patch.object(geometry, "normalized") as rings:
            sample = geometry.measure_face(landmarks(), WIDTH, HEIGHT, FRONTAL, features=["gaze"])
            self.assertIsNotNone(sample["gaze"])
            missing = geometry.measure_face(landmarks()[:468], WIDTH, HEIGHT, FRONTAL, features=["gaze"])
            self.assertIsNone(missing["gaze"])
            self.assertFalse(missing["metrics"])
            lips.assert_not_called()
            rings.assert_not_called()
        with patch.object(geometry, "_measure_eyes") as eyes, patch.object(geometry, "measure_gaze") as gaze:
            sample = geometry.measure_face(landmarks(), WIDTH, HEIGHT, features=["mouth"], detail="metrics")
            self.assertFalse(sample["warnings"])
            self.assertEqual(set(sample["metrics"]), {"mouthOpen"})
            eyes.assert_not_called()
            gaze.assert_not_called()

    def test_parts_limit_output_contours_only(self):
        """Selecting a single eyelid must not silently request lips or disable gaze."""
        request = validate_options({"startMs": 0, "features": ["eyes", "gaze"], "parts": ["lips", "leftEye"]})
        self.assertEqual(request["parts"], ["leftEye"])
        face = geometry.measure_face(landmarks(), WIDTH, HEIGHT, FRONTAL,
                                     features=request["features"], parts=request["parts"])
        self.assertEqual(set(face["masks"]), {"leftEye"})
        self.assertIsNotNone(face["gaze"])
        self.assertIn("rightEyeOpen", face["metrics"])
        self.assertNotIn("lipWidth", face["metrics"])

    @skipUnless(find_spec("cv2"), "Requires the optional vision runtime")
    def test_gaze_only_omits_worker_box_and_masks_in_png_mode(self):
        """Keep the internal tracking state intact while publishing only requested output."""
        from voice_studio.workers import face_motion_raster as raster

        face = geometry.measure_face(landmarks(), WIDTH, HEIGHT, FRONTAL, features=["gaze"])
        with patch.object(raster, "rasterize") as draw:
            reply = raster.encode_masks(face, {"detail": "png", "features": ["gaze"], "parts": []})
            draw.assert_not_called()
        self.assertNotIn("box", reply)
        self.assertNotIn("masks", reply)
        self.assertIn("box", face)
        self.assertIsNotNone(reply["gaze"])


def page(start, end, stamps, size=8):
    """Mock a page with uneven timestamps, keeping a frame active at a non-aligned start."""
    rows = []
    for i, stamp in enumerate(stamps):
        stop = stamps[i + 1] if i + 1 < len(stamps) else end
        rows.append({"timeMs": stamp, "endMs": stop, "faces": [{"pixels": "A" * size}]})
    return {"status": "ok", "startMs": start, "requestedEndMs": end, "endMs": end,
            "sourceDigest": "same-source", "nextStartMs": None, "frames": rows}


class AgentIntervals(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        """Register the actual tool and keep work off the event loop."""
        self.server = FastMCP("face-motion-contract")
        self.lane = AsyncWorkLane("face-motion-contract")
        self.addCleanup(self.lane.close)
        tool.register_face_motion(self.server, self.lane)

    async def call(self, **options):
        """Measure the returned MCP contents and decode the installed server's output format."""
        result = await self.server.call_tool("media_face_motion", {"file_path": "/tmp/fixture.mp4", **options})
        content, structured = result if isinstance(result, tuple) else (result, None)
        encoded = CallToolResult(content=content, structuredContent=structured).model_dump_json()
        self.assertLessEqual(len(encoded.encode()), MAX_PAYLOAD)
        return structured or json.loads(content[0].text)

    async def test_shared_defaults_and_interval_overrides(self):
        """Every interval has an independent page and uses the matching source and options."""
        intervals = [{"start_ms": 100, "duration_ms": 12000, "features": ["gaze"], "detail": "metrics"},
                     {"start_ms": 55000, "features": ["eyes"], "parts": ["leftEye"], "max_frames": 1},
                     {"start_ms": 1200, "max_faces": 1, "region": [.1, .2, .4, .3]}]
        with patch.object(tool, "measure_video", return_value=page(0, 1000, [0])) as run:
            response = await self.call(intervals=intervals, features=["lips", "mouth"], max_frames=90)
        self.assertEqual(len(response["intervals"]), 3)
        self.assertEqual(response["schema"], "face-motion-intervals/v1")
        first, second, third = run.call_args_list
        self.assertTrue(first.kwargs["allow_long"])
        self.assertEqual(first.kwargs["byte_limit"], REPLY_BYTES // 3)
        self.assertEqual(first.args[1]["features"], ["gaze"])
        self.assertEqual(first.args[1]["durationMs"], 12000)
        self.assertEqual(first.args[1]["detail"], "metrics")
        self.assertEqual(first.args[1]["maxFrames"], 30)
        self.assertEqual(second.args[1]["parts"], ["leftEye"])
        self.assertEqual(second.args[1]["maxFrames"], 1)
        self.assertEqual(third.args[1]["features"], ["lips", "mouth"])
        self.assertEqual(third.args[1]["maxFaces"], 1)
        self.assertEqual(third.args[1]["region"], [.1, .2, .4, .3])

    async def test_invalid_interval_is_rejected_before_decoding(self):
        """No expensive inference runs for malformed or ambiguous interval sets."""
        invalid = [{}, {"start_ms": 0, "intervals": [{"start_ms": 8}]},
                   {"intervals": []}, {"intervals": [{"start_ms": 1}] * 9},
                   {"start_ms": True}, {"start_ms": 1, "features": []},
                   {"start_ms": 0, "features": ["face", "face"]},
                   {"intervals": [{"start_ms": 1}, {"start_ms": 2, "features": ["eyes", "eyes"]}]},
                   {"intervals": [{"start_ms": 1}, {"start_ms": 2, "region": [.9, 0, .4, 1]}]},
                   {"intervals": [{"start_ms": 1, "model": "elsewhere"}]},
                   {"intervals": [{"start_ms": 1, "features": ["unknown"]}]}]
        with patch.object(tool, "measure_video") as run:
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(ToolError):
                    await self.call(**args)
            run.assert_not_called()

    async def test_budget_resumes_at_native_frame_boundary(self):
        """Both the byte budget and non-aligned starts keep source PTS and the requested end."""
        stamps = [97, 143, 198, 227, 300]
        first = page(103, 11000, stamps, 400000)
        with patch.object(tool, "measure_video", return_value=first) as run:
            reply = await self.call(start_ms=103, duration_ms=10897, features=["face"])
        self.assertTrue(run.call_args.kwargs["allow_long"])
        self.assertEqual(run.call_args.args[1]["maxFrames"], 8)
        count = len(reply["frames"])
        self.assertTrue(0 < count < len(stamps))
        self.assertEqual(reply["nextStartMs"], stamps[count])
        self.assertEqual(reply["endMs"], reply["frames"][-1]["endMs"])
        self.assertEqual(reply["requestedEndMs"], 11000)
        self.assertEqual(reply["frames"], first["frames"][:count])
        more = page(stamps[count], 11000, stamps[count:])
        with patch.object(tool, "measure_video", return_value=more):
            rest = await self.call(start_ms=reply["nextStartMs"], features=["face"],
                                   duration_ms=11000 - reply["nextStartMs"])
        self.assertEqual([row["timeMs"] for row in reply["frames"] + rest["frames"]], stamps)

    async def test_dense_batch_reserves_space_for_complete_indented_reply(self):
        """Several pages of polygon data must stay bounded after all intervals are nested."""
        sample = page(0, 2000, list(range(0, 400, 40)))
        masks = {part: {"outer": [[.12, .34]] * 36} for part in ("face", "leftEye", "rightEye", "mouth")}
        for frame in sample["frames"]:
            frame["faces"] = [{"masks": masks}] * 4
        intervals = [{"start_ms": 0, "max_frames": 10}] * 8
        with patch.object(tool, "measure_video", return_value=sample):
            result = await self.call(intervals=intervals)
        self.assertEqual(len(result["intervals"]), 8)
        self.assertLessEqual(_reply_size(result), MAX_PAYLOAD)
        for item in result["intervals"]:
            self.assertGreater(len(item["frames"]), 0)
            self.assertLess(len(item["frames"]), len(sample["frames"]))
            self.assertEqual(item["nextStartMs"], item["endMs"])
            self.assertEqual(item["frames"][-1]["endMs"], item["endMs"])

    def test_oversize_single_frame_and_changed_file(self):
        """Reject partial pixels and never combine pages from two different videos."""
        with self.assertRaises(ValueError):
            bounded_page(page(0, 1000, [0], 1000), 320)
        sample = page(0, 1000, [0])
        measure = Mock(side_effect=[sample, dict(sample, sourceDigest="different-source")])
        spec = {"startMs": 0, "durationMs": 1000, "maxFrames": 8}
        with self.assertRaisesRegex(ValueError, "изменилось"):
            read_pages(measure, "/tmp/video.mp4", [spec, spec.copy()], batch=True)
