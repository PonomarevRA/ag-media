"""Keep speaker evidence source-bound and distinguish gaps from measured silence."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from voice_studio.mcp.dialogue_audit_mcp import register_dialogue_tools
from voice_studio.speech.visible_speaker_evidence import evidence_window, project_speaker_evidence


def report_fixture():
    """Make three cues, including a failed chunk with padding and a partial tail."""
    active = [1, .2, .3, .4, .5, 1, 12]
    inactive = [1, .2, .3, .4, .5, 0, 12]
    return {
        "durationMs": 400,
        "segments": [{"startMs": 0, "endMs": 140, "text": "first", "visualFace": "12",
                      "speaker": 7, "rawSpeaker": 3, "overlap": True,
                      "overlaps": [{"startMs": 10, "endMs": 85, "speakers": [3, 6], "embedding": [42]}]},
                     {"startMs": 140, "endMs": 260, "text": "second"},
                     {"startMs": 260, "endMs": 360, "text": "third"}],
        "speechTurns": [{"startMs": 0, "endMs": 80, "speaker": 3},
                        {"startMs": 80, "endMs": 360, "speaker": 6}],
        "videoEvidence": {
            "stages": {"light-asd": "partial"},
            "timeline": {"stepMs": 40, "frames": [[], [inactive], [active], [], [active], [], [], [active], [], []],
                         "estimatedFrames": [4, 7]},
            "activityCoverage": {"windows": [
                {"startMs": 0, "endMs": 120, "coveredEndMs": 120, "status": "ok"},
                {"startMs": 120, "endMs": 240, "coveredEndMs": 200, "status": "failed"},
                {"startMs": 240, "endMs": 400, "coveredEndMs": 360, "status": "partial"},
            ]},
            "visibleSpeechIntervals": [{"startMs": 160, "endMs": 200, "track": 2, "faceId": 20,
                                        "cueStartMs": 140, "basis": "light-asd-local", "photo": "private"}],
        },
    }


class VisibleSpeakerEvidenceTests(TestCase):
    def test_projection_preserves_source_labels_clip_and_failed_coverage(self):
        result = project_speaker_evidence(report_fixture(), "a" * 64, 20, 380, 1, 0)
        self.assertEqual((result["cueCount"], result["cuesWithVisualAttribution"], result["nextOffset"]), (3, 2, 1))
        self.assertEqual(result["timeline"], {
            "status": "partial", "stepMs": 40, "expectedFrames": 9, "sampledFrames": 4, "unknownFrames": 5,
            "noFaceFrames": 2, "faceWithoutActiveFrames": 1, "activeFaceFrames": 1, "unscoredFaceFrames": 0,
        })
        first = result["cues"][0]
        self.assertEqual((first["startMs"], first["windowStartMs"], first["speaker"], first["rawSpeaker"]), (0, 20, 7, 3))
        self.assertEqual(first["audioTurns"], [
            {"startMs": 20, "endMs": 80, "rawSpeaker": 3}, {"startMs": 80, "endMs": 140, "rawSpeaker": 6},
        ])
        self.assertEqual(first["audioOverlaps"], [{"startMs": 20, "endMs": 85, "rawSpeakers": [3, 6]}])
        self.assertEqual(first["timeline"]["unknownFrames"], 1)
        self.assertEqual((first["activeFaceSample"]["timeMs"], first["activeFaceSample"]["faceId"]), (80, 12))

        remaining = project_speaker_evidence(report_fixture(), "a" * 64, 20, 380, 2, 1)
        self.assertIsNone(remaining["nextOffset"])
        second, third = remaining["cues"]
        self.assertEqual(second["visibleSpeechIntervals"], [
            {"startMs": 160, "endMs": 200, "faceId": 20, "track": 2, "basis": "light-asd-local"},
        ])
        self.assertNotIn("activeFaceSample", second)
        self.assertNotIn("activeFaceSample", third)

    def test_unverified_empty_or_unscored_frames_are_not_called_silence(self):
        report = report_fixture()
        report["videoEvidence"]["stages"]["light-asd"] = "unavailable"
        result = project_speaker_evidence(report, "a" * 64, 0, 120, 10, 0)["timeline"]
        self.assertEqual((result["noFaceFrames"], result["unscoredFaceFrames"], result["faceWithoutActiveFrames"]), (1, 2, 0))
        report["videoEvidence"].pop("activityCoverage")
        result = project_speaker_evidence(report, "a" * 64, 0, 120, 10, 0)["timeline"]
        self.assertEqual((result["noFaceFrames"], result["unknownFrames"]), (0, 3))
        report.pop("videoEvidence")
        result = project_speaker_evidence(report, "a" * 64, 0, 120, 10, 0)["timeline"]
        self.assertEqual(result["status"], "unavailable")

    def test_request_window_defaults_to_one_bounded_section(self):
        report = {"durationMs": 900_000, "segments": []}
        self.assertEqual(evidence_window(report, 40_000, None, 50, 0), (40_000, 160_000))
        self.assertEqual(evidence_window(report, 899_999, None, 50, 0), (899_999, 900_000))
        with self.assertRaises(ValueError):
            evidence_window(report, 0, 120_001, 50, 0)


class VisibleSpeakerEvidenceMcpTests(IsolatedAsyncioTestCase):
    async def test_source_hash_required_and_output_excludes_photos_and_vectors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "clip.mp4"
            source.write_bytes(b"stable local bytes, no native decoding needed")
            analysis = root / "analysis.json"
            report = report_fixture()
            server = FastMCP("visible-speaker-test")
            for resource in register_dialogue_tools(server, root):
                self.addCleanup(resource.close)
            kwargs = {"file_path": str(source), "analysis_path": str(analysis)}
            analysis.write_text(json.dumps(report))
            with self.assertRaisesRegex(ToolError, "SHA-256"):
                await server.call_tool("media_speaker_evidence", kwargs)
            report["sourceDigest"] = "a" * 64
            analysis.write_text(json.dumps(report))
            with self.assertRaisesRegex(ToolError, "другому исходнику"):
                await server.call_tool("media_speaker_evidence", kwargs)
            report["sourceDigest"] = sha256(source.read_bytes()).hexdigest()
            analysis.write_text(json.dumps(report))
            raw = await server.call_tool("media_speaker_evidence", kwargs)
            actual = raw[1] if isinstance(raw, tuple) else json.loads(raw[0].text)
            self.assertEqual(actual["sourceSha256"], report["sourceDigest"])
            self.assertNotIn("embedding", json.dumps(actual))
            self.assertNotIn("photo", json.dumps(actual))
