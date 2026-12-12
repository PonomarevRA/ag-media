"""Exercise native timestamps, bounded comparisons and optional local re-recognition."""

import asyncio
from io import BytesIO
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import wave

from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.media_recheck import agreement, recheck_region, validate_region
from voice_studio.graph.media_recheck_audio import compare_audio, levels


class RecheckLogicTests(TestCase):
    def test_multiple_readings_in_one_frame_do_not_vouch_for_each_other(self):
        """Check duplicate labels, case folding, missing frames and conflicts."""
        observations = [{"imageIndex": 0, "ocr": [{"text": "OK"}, {"text": "ok"}]}]
        self.assertEqual(agreement(observations, "ocr")["status"], "single")
        observations.extend([{"imageIndex": 1, "ocr": []}, {"imageIndex": 2, "ocr": [{"text": "Ok"}]}])
        self.assertEqual(agreement(observations, "ocr")["imagesByLabel"], {"ok": [0, 2]})
        self.assertEqual(agreement(observations, "ocr")["status"], "agreement")
        observations.append({"imageIndex": 3, "ocr": [{"text": "0K"}]})
        self.assertEqual(agreement(observations, "ocr")["status"], "conflict")
        self.assertEqual(agreement(observations, "objects")["status"], "unavailable")

    def test_conflicting_predictions_survive_across_frames(self):
        """Do not promote stable but spatially conflicting object predictions to agreement."""
        objects = [{"label": "car", "box": [0, 0, .8, 1]}, {"label": "truck", "box": [.1, 0, .8, 1]}]
        review = agreement([{"imageIndex": index, "objects": objects} for index in range(3)], "objects")
        self.assertEqual(review["status"], "conflict")
        self.assertEqual(len(review["overlappingLabels"]), 3)

    def test_phrase_support_preserves_decimals_and_distinct_locations(self):
        """Only group matching words at a stable position, retaining differing punctuation."""
        frames = []
        for index, words in enumerate(("Natural, Dye Workshops.", "Natural. Dye Workshops")):
            frames.append({"imageIndex": index, "ocr": [
                {"text": words, "box": [.1, .2, .5, .2]},
                {"text": ("1.5", "1,5")[index], "box": [.1, .5, .2, .1]},
                {"text": "Click", "box": [.1 + index * .5, .8, .2, .1]},
            ]})
        review = agreement(frames, "ocr")
        self.assertEqual(review["status"], "conflict")
        self.assertEqual([row["normalized"] for row in review["repeatedReadings"]], ["natural dye workshops"])

    def test_invalid_box_and_silence(self):
        """Reject invalid normalized coordinates; represent silence without infinities."""
        for box in (None, [True, 0, .1, .2], [0, 1, 0, .2], [0, 0, .2, float("nan")], [.3, 0, 1, .5]):
            with self.assertRaises(ValueError):
                validate_region(box)
        self.assertEqual(levels(b"\0\0" * 10), {"silent": True, "rmsDbfs": None, "peakDbfs": None})


@skipUnless(which("ffmpeg"), "FFmpeg required")
class RecheckMediaTests(TestCase):
    @classmethod
    def setUpClass(cls):
        """Synthesize two PCM tracks, one offset 250 ms, and a 10 FPS video stream."""
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.source = Path(temp.name) / "clip.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x200:rate=10:d=2",
                        "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=16000:duration=2",
                        "-itsoffset", "0.25", "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=16000:duration=1",
                        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "ffv1", "-c:a", "pcm_s16le",
                        str(cls.source)], check=True, timeout=15)
        cls.store = MediaGraphStore(Path(temp.name) / "graphs")
        nodes = [{"id": name, "kind": "audio_track", "startMs": 0, "endMs": 2000, "label": name,
                  "data": {"index": index}} for index, name in enumerate(("master", "later"), 1)]
        nodes.extend([
            {"id": "shot", "kind": "shot", "startMs": 200, "endMs": 500, "label": "shot", "data": {}},
            {"id": "word", "kind": "text_observation", "startMs": 220, "endMs": 400,
             "label": "Sign", "data": {"box": [.1, .1, .4, .4]}},
        ])
        cls.key = cls.store.publish(identify(cls.source), {"kind": "video", "durationMs": 2000},
                                    {"nodes": nodes, "edges": []}, "en", {})["snapshotId"]

    def test_track_offsets_and_exclusive_end(self):
        """Preserve leading silence and clip both WAVs to the same exact sample count."""
        meta, clips = compare_audio(self.store, self.key, 100, 400, ["master", "later"])
        self.assertAlmostEqual(meta["tracks"][1]["deltaRmsDb"], -3.01, delta=.06)
        with wave.open(BytesIO(clips[1])) as stream:
            self.assertEqual(stream.getnframes(), 4800)
            self.assertEqual(stream.readframes(2400), bytes(4800))
            self.assertNotEqual(stream.readframes(2400), bytes(4800))
        meta, clips = compare_audio(self.store, self.key, 500, 1500, ["master", "later"], False)
        self.assertFalse(clips)
        self.assertEqual(meta["tracks"][1]["tailPaddingSamples"], 4000)

    def test_invalid_track_requests(self):
        """Only immutable indexed tracks and bounded source-clock intervals can be compared."""
        for start, end, tracks in ((0, 2100, ["master", "later"]), (100, 100, ["master", "later"]),
                                   (0, 500, ["master", "master"]), (0, 500, ["master", "word"])):
            with self.assertRaises(ValueError):
                compare_audio(self.store, self.key, start, end, tracks)

    def test_mcp_returns_audio_only_once(self):
        """The structured MCP response must not duplicate binary attachments."""
        from mcp.server.fastmcp import FastMCP
        from voice_studio.core.mcp_lanes import AsyncWorkLane
        from voice_studio.mcp.recheck_tools import register_recheck_tools

        server = FastMCP()
        lane = AsyncWorkLane("recheck", capacity=2)
        self.addCleanup(lane.close)
        register_recheck_tools(server, self.store, lane)
        result = asyncio.run(server.call_tool("media_audio_compare", {
            "snapshot_id": self.key, "start_ms": 100, "end_ms": 400, "track_ids": ["master", "later"]
        }))
        self.assertEqual([item.type for item in result], ["text", "audio", "audio"])

    @patch("voice_studio.graph.media_recheck.run_worker", side_effect=OSError)
    def test_shot_and_native_frames(self, worker):
        """One native PTS counts once, and the known cut excludes both neighboring shots."""
        meta, images = recheck_region(self.store, self.key, node_id="word", frame_count=5, step_ms=20)
        self.assertEqual(meta["outsideWindow"], 1)
        self.assertEqual(meta["original"]["label"], "Sign")
        self.assertEqual([frame["actualMs"] for frame in meta["frames"]], [200, 300])
        self.assertEqual(meta["frames"][0]["width"], 128)
        self.assertEqual(meta["frames"][1]["requestedMs"], [220, 240, 260])
        self.assertEqual(len(images), 2)
        self.assertEqual(meta["review"]["objects"]["status"], "unavailable")
        worker.assert_called_once()

    @patch("voice_studio.graph.media_recheck.checked_source")
    @patch("voice_studio.graph.media_recheck.run_worker", side_effect=OSError)
    def test_replaced_source_discards_batch(self, worker, check):
        """Fail closed if the source changes while models are running."""
        check.side_effect = [self.source, ValueError("changed")]
        with self.assertRaisesRegex(ValueError, "changed"):
            recheck_region(self.store, self.key, 420, [.1, .1, .5, .5])
        worker.assert_called_once()
