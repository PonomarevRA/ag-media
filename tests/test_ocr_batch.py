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
