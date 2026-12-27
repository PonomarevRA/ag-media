"""Check isolation and ordered recovery in the optional Vision queue."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio.vision import ocr_batch as batch
from voice_studio.vision.ocr_session import Lane


class DispatchTests(TestCase):
    """Use real local files with a stand-in for Vision."""

    def setUp(self):
        """Allocate disposable regular files and two independent native lanes."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.paths = []
        for i in range(24):
            path = self.root / f"{i:032x}"
            path.write_bytes(bytes([i]))
            self.paths.append(path)
        pool = self.enterContext(ThreadPoolExecutor(2))
        self.dispatch = batch.Dispatcher(self.root, None, [self, self], pool, None)

    @staticmethod
    def read(pool, binary, paths, deadline):
        """Return one distinguishable value per crop, including duplicate inputs."""
        return [Path(p).read_bytes()[0] for p in paths]

    starts = 1
    startup_stalled = False

    def request(self, indices):
        """Build a valid ordered message as received by the SDK dispatch callback."""
        packet = json.dumps([monotonic() + 2, [self.paths[i].name for i in indices]]).encode()
        session = {}
        self.assertEqual(batch.cost(session, packet), len(indices))
        return session, packet

    def test_group_splits_and_unavailable_client(self):
        """A missing middle request never shifts another client's result indices."""
        self.paths[-1].unlink()
        packets = [self.request([2, 0, 2]), self.request([23]), self.request(range(4, 15))]
        left, missing, right = self.dispatch(packets)
        self.assertIsNone(missing)
        self.assertEqual(json.loads(left)["rows"], [2, 0, 2])
        self.assertEqual(json.loads(right)["rows"], list(range(4, 15)))
        self.assertEqual(json.loads(right)["native_calls"], 2)

    def test_no_user_paths_or_symlinks(self):
        """Reject malformed requests before opening Vision inputs."""
        for tokens in ([], ["../crop"], [None], ["f"*32]*25):
            with self.assertRaises(ValueError):
                batch.cost({}, json.dumps([monotonic() + 1, tokens]).encode())
        self.paths[1].unlink()
        self.paths[1].symlink_to(self.paths[0])
        self.assertEqual(self.dispatch([self.request([1])]), [None])

    def test_expired_request(self):
        """Do not launch native work on an already expired deadline."""
        state, packet = self.request([0])
        state["deadline"] = monotonic() - 1
        self.assertEqual(self.dispatch([(state, packet)]), [None])

    def test_timeout_preserves_completed_prefix(self):
        """Drop only the failed chunk and release every temporary crop link."""
        remote = batch.Remote()
        remote.folder = self.root
        remote.client = Mock()
        remote.client.request.side_effect = [json.dumps(dict(rows=[[]]*12)).encode(), TimeoutError()]
        with patch.object(remote, "connect"):
            rows = remote.prefix(None, self.paths[:14], 1, monotonic() + 2)
        self.assertEqual(rows, [[]]*12)
        self.assertTrue(remote.disabled)
        self.assertEqual(set(self.root.iterdir()), set(self.paths))

    def test_service_accepts_a_slow_first_exchange(self):
        """Both sides allow compilation while preserving each caller's absolute deadline."""
        remote = batch.Remote()
        remote.folder = self.root
        remote.client = Mock()
        seen = []

        def exchange(packet, timeout):
            """Pass one real metadata packet through the dispatcher with a simulated cold lane."""
            self.assertGreater(timeout, 17.5)
            session = {}
            batch.cost(session, packet)
            return self.dispatch([(session, packet)])[0]

        def cold_read(pool, binary, paths, deadline):
            """Report how much budget reaches the native lane after transport."""
            seen.append(deadline - monotonic())
            return [[] for _ in paths]

        remote.client.request.side_effect = exchange
        with patch.object(remote, "connect"), patch.object(self, "read", side_effect=cold_read):
            rows = remote.prefix(None, self.paths[:2], 1, monotonic() + 25)
        self.assertEqual(rows, [[], []])
        self.assertGreater(seen[0], 17.5)
        self.assertLessEqual(seen[0], 25)
        self.assertEqual(set(self.root.iterdir()), set(self.paths))

    def test_stalled_service_keeps_only_the_answered_group(self):
        """A real lane timeout must stop this client's next group, even after queue admission."""
        remote = batch.Remote()
        remote.folder = self.root
        remote.client = Mock()
        lane = Lane()
        self.dispatch.lanes = [lane]
        self.dispatch.io = Mock()
        self.dispatch.io.submit.return_value.result.side_effect = TimeoutError()

        def exchange(packet, timeout):
            """Use the service's packet validation and deadline propagation."""
            session = {}
            batch.cost(session, packet)
            return self.dispatch([(session, packet)])[0]

        remote.client.request.side_effect = exchange
        with patch.object(remote, "connect"), patch("subprocess.Popen"):
            rows = remote.prefix(None, self.paths, 1, monotonic() + 40)
        self.assertEqual(rows, [None] * 12)
        self.assertEqual(lane.starts, 1)
        self.assertTrue(lane.startup_stalled)
        self.assertTrue(remote.startup_stalled)
        self.assertEqual(remote.client.request.call_count, 1)
        self.assertEqual(set(self.root.iterdir()), set(self.paths))


@skipUnless(sys.platform == "darwin" and os.getenv("AG_MEDIA_OCR_REAL") == "1", "Needs Vision and SDK")
class VisionTests(TestCase):
    """Prove grouping on the real helper with two independent AGC1 sockets."""

    def test_shared_vision(self):
        """Match exact line order, scores, text, boxes and blank and unreadable slots."""
        import cv2
        import numpy as np

        root = Path(self.enterContext(TemporaryDirectory(dir="/tmp")))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_OCR_BATCH="1",
                                    AG_MEDIA_SERVICE_ROOT=str(root), AG_MEDIA_PILOT_IDLE_SECONDS="2"))
        images = []
        for text in ("ALPHA 2459", "BRAVO 7921", ""):
            file = root / f"{len(images)}.png"
            image = np.full((128, 600, 3), 255, dtype=np.uint8)
            cv2.putText(image, text, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
            self.assertTrue(cv2.imwrite(str(file), image))
            images.append(str(file))
        bad = root / "bad.png"
        bad.write_bytes(b"invalid")
        paths = [[images[0], images[2]], [images[1], str(bad)]]
        binary = batch.pilot.ROOT / "bin/scene-ocr"
        reference = Lane()
        self.addCleanup(reference.close)
        with ThreadPoolExecutor(2) as pool:
            expected = [reference.read(pool, binary, group, monotonic()+8) for group in paths]
            self.assertTrue(expected[0][0] and expected[1][0])
            self.assertEqual(expected[0][1], [])
            self.assertIsNone(expected[1][1])
            clients = [batch.Remote(), batch.Remote()]
            for client in clients:
                self.addCleanup(client.close)
                client.connect(binary, 2, monotonic()+5)
            ready = Barrier(2)

            def request(i):
                """Release two sessions into the same collection window."""
                ready.wait(timeout=5)
                return clients[i].prefix(binary, paths[i], 2, monotonic()+8)

            with patch.object(batch.pilot, "event") as event:
                for _ in range(3):
                    self.assertEqual(list(pool.map(request, (0, 1))), expected)
            stats = [call.kwargs for call in event.call_args_list if call.args[0] == "ocr_batch"]
            self.assertEqual(len(stats), 6)
            self.assertEqual(len({s["pid"] for s in stats}), 1)
            self.assertTrue(any(s["clients"] == 2 and s["native_calls"] == 1 for s in stats))

    def test_transient_labels_in_decoded_clip(self):
        """Check two 40 ms labels against the source timeline after real video decoding."""
        import cv2
        import numpy as np
        from voice_studio import hardware_profile, hardware_schedule
        from voice_studio.model_manager import Plan
        from voice_studio.vision import ocr_session, scene_ocr, video_scene

        root = Path(self.enterContext(TemporaryDirectory(dir="/tmp")))
        path = root / "labels.avi"
        # Switch labels around both stream chunk boundaries. Blank frames are negatives.
        labels = {3: "2459", 12: "7921"}
        movie = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (600, 128))
        self.assertTrue(movie.isOpened())
        try:
            for index in range(16):
                image = np.full((128, 600, 3), 255, dtype=np.uint8)
                if index in labels:
                    cv2.putText(image, labels[index], (80, 85), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
                movie.write(image)
        finally:
            movie.release()
        stream = cv2.VideoCapture(str(path))
        jobs = []
        try:
            for index in range(16):
                ok, image = stream.read()
                self.assertTrue(ok)
                target = root / f"frame-{index}.png"
                self.assertTrue(cv2.imwrite(str(target), image))
                # The fixture supplies an exhaustive frame clock, bypassing sample selection.
                sample = dict(timeMs=index * 40, peak=True)
                jobs.extend(video_scene.ocr_jobs(image, target, sample, {}))
        finally:
            stream.release()
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_OCR_STREAM="1"))
        os.environ.pop("AG_MEDIA_OCR_BATCH", None)
        tuning = hardware_profile.Tuning(False, False, False, 4096, 2048, 2, 4, 192)
        plan = Plan(12, 32768, 8192, 4, True, True)
        self.enterContext(patch.object(hardware_profile, "read", return_value=tuning))
        self.enterContext(patch.object(hardware_schedule.MANAGER, "plan", return_value=plan))
        self.enterContext(patch.object(hardware_schedule.os, "getloadavg", return_value=(1, 1, 1)))
        self.enterContext(patch.object(scene_ocr, "vision_binary", side_effect=AssertionError("Vision fallback")))
        expected = {index * 40: label for index, label in labels.items()}
        for free, width in ((16000, 12), (256, 4)):
            with patch.object(hardware_schedule, "available_mib", return_value=free), ocr_session.scene_sessions():
                schedule = ocr_session.ACTIVE.get().schedule
                self.assertEqual(schedule.batch, width)
                rows = scene_ocr.native_readings(jobs, schedule.workers, False, False)
                self.assertEqual(len(rows), len(jobs))
                actual = {}
                for job, lines in zip(jobs, rows):
                    self.assertIsNotNone(lines)
                    if lines:
                        actual[job[0]] = "".join(row["text"] for row in lines)
                self.assertEqual(actual, expected)
