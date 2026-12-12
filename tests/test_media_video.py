"""Exercise native timestamps and local review without any cloud or model credentials."""

from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from adapters.ag_media_trial import run_trial
from voice_studio.graph.media_graph_store import MediaGraphStore, identify
from voice_studio.graph.media_video import _decode_streams, analysis_budget, read_media, recheck_candidate


class StreamDecodeTests(TestCase):
    """Exercise spare-slot admission without launching a decoder or timing thread speed."""

    def decode(self):
        """Request both streams, including the valid first stream index zero."""
        return _decode_streams("source", [{"atMs": 100}], 100, 350, [0, 0, 1, 1], 320, 0)

    def test_spare_slot_overlaps_decoding(self):
        """Both decoders must enter before either can finish."""
        started = Event()
        release = Event()

        def audio(*args):
            """Signal that the background decode has begun."""
            started.set()
            self.assertTrue(release.wait(5))
            return b"pcm"

        def video(*args):
            """Unblock audio once overlap is observed."""
            self.assertTrue(started.wait(5))
            release.set()
            return [], [b"png"]

        slots = BoundedSemaphore(1)
        with patch("voice_studio.graph.media_video.FRAME_SLOT", slots), \
                patch("voice_studio.graph.media_video.aligned_pcm", audio), \
                patch("voice_studio.graph.media_video.decode_images", video):
            self.assertEqual(self.decode(), ([], [b"png"], b"pcm"))
        self.assertTrue(slots.acquire(blocking=False))

    def test_busy_slot_uses_serial_path(self):
        """A concurrent consumer must not cause the audio track to be dropped."""
        with patch("voice_studio.graph.media_video.FRAME_SLOT", BoundedSemaphore(0)), \
                patch("voice_studio.graph.media_video.ThreadPoolExecutor") as pool, \
                patch("voice_studio.graph.media_video.decode_images", return_value=([], [])), \
                patch("voice_studio.graph.media_video.aligned_pcm", return_value=b"pcm") as audio:
            self.assertEqual(self.decode(), ([], [], b"pcm"))
            audio.assert_called_once_with("source", 0, 100, 250)
            pool.assert_not_called()

    def test_decoder_failures_return_spare_slot(self):
        """Both worker and caller exceptions must leave capacity for the next request."""
        for failing in ("audio", "video"):
            slots = BoundedSemaphore(1)
            with self.subTest(failing=failing), patch("voice_studio.graph.media_video.FRAME_SLOT", slots), \
                    patch("voice_studio.graph.media_video.decode_images", return_value=([], [])) as video, \
                    patch("voice_studio.graph.media_video.aligned_pcm", return_value=b"pcm") as audio:
                decoder = audio if failing == "audio" else video
                decoder.side_effect = ValueError(failing)
                with self.assertRaisesRegex(ValueError, failing):
                    self.decode()
                self.assertTrue(slots.acquire(blocking=False))


class VideoBudgetTests(TestCase):
    def test_strict_limits_and_budget(self):
        """Protect the decoder from invalid schedules and report over-budget requests."""
        self.assertFalse(analysis_budget(550, fps=60)["withinTimeAndFrameLimits"])
        self.assertTrue(analysis_budget(1000, fps=30)["suggestedMaxSide"] < 400)
        for rate in [False, 0, float("nan"), 61]:
            with self.assertRaises(ValueError):
                analysis_budget(100, fps=rate)

    def test_review_uses_only_suspect_areas_inside_crop(self):
        """A narrow region must not trigger review of a different part of the frame."""
        area = {"group": "objects", "reasons": ["brief-track"], "box": [.1, .2, .2, .2]}
        details = {"snapshotId": "clip", "startMs": 400, "endMs": 500, "region": [.5, 0, .5, 1],
                   "plan": [{"atMs": 440, "regions": [area]}]}
        with patch("voice_studio.graph.media_video.recheck_region") as check:
            self.assertEqual(recheck_candidate(None, details)["status"], "no-candidate")
            check.assert_not_called()
            details["region"] = [0, 0, .5, 1]
            check.return_value = ({"review": {"objects": {"status": "conflict"}}}, [])
            self.assertEqual(recheck_candidate(None, details)["status"], "conflict")
            self.assertEqual(check.call_args.kwargs["window"], (400, 500))


@skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg and ffprobe required")
class VideoReadTests(TestCase):
    def setUp(self):
        """Build a 23.976 fps recording with a measurement rounded from 208.542 ms."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        source = root / "clock.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc=size=320x200:rate=24000/1001:duration=1", "-c:v", "mpeg4",
                        "-video_track_timescale", "24000", str(source)], timeout=15, check=True)
        self.store = MediaGraphStore(root / "graphs")
        nodes = [{"id": "sign", "kind": "text_observation", "label": "sign",
                  "startMs": 209, "endMs": 210, "data": {"box": [.1, .1, .1, .1]}}]
        self.key = self.store.publish(identify(source), {"kind": "video", "durationMs": 1000},
                                      {"nodes": nodes, "edges": []}, "en", {})["snapshotId"]

    def test_rounded_source_stamp_and_strict_window_start(self):
        """208.542 ms is saved as 209; never substitute the following frame or read before start."""
        for start, expected in [(200, 208.542), (209, 250.25)]:
            details, images, _ = read_media(self.store, self.key, start, 260, selection="adaptive", frame_count=1)
            self.assertEqual(len(images), 1)
            self.assertAlmostEqual(details["samples"][0]["actualMs"], expected, places=3)

    def test_local_replay(self):
        """Use a local transport stub, real decoding and exact call replay in both experiment arms."""
        def respond(**request):
            """Request media only on the first turn and inspect the second turn."""
            history = request["input"]
            if len(history) == 1:
                return {"output": [{"type": "video_read_call", "video_id": "clip", "call_id": "read",
                                    "execution": "client", "status": "completed", "compression": .05,
                                    "modalities": ["frames", "audio"], "start_seconds": 0, "end_seconds": 1,
                                    "frames": {"fps": 2}}]}
            self.assertEqual(history[1]["compression"], .05)
            self.assertEqual(history[2]["call_id"], "read")
            self.assertEqual(len(history[2]["output"]["frames"]), 2)
            self.assertNotIn("audio", history[2]["output"])
            self.assertEqual("Local candidates" in history[0]["content"][1]["text"], guided)
            return {"output": [{"type": "message", "content": []}]}

        for guided in (False, True):
            report = run_trial(self.store, self.key, "When?", (0, 1000), respond, guided=guided)
            self.assertEqual(report["status"], "completed")
            self.assertGreater(report["reads"][0]["urlChars"], 0)
