"""Exercise verified source time, job separation and view ownership."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from fractions import Fraction
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from voice_studio.vision import resident_video as native
from voice_studio.vision.activity.frames import GrayFrames
from voice_studio.vision.frame_pool import SceneFrames
from voice_studio.vision.scene.frame_pages import inherit_pages, open_pages
from voice_studio.vision.source_clock import SourceClock, validate


class ReaderTests(unittest.TestCase):
    def setUp(self):
        """Use a different root for each job, including the optional page store."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_DAG_GRAY_VIEW="1",
                                    AG_DAG_MODEL_VIEWS="1", AG_DAG_CURSOR="1", AG_DAG_PAGES="1"))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.folder / "source.mp4"
        self.file.write_bytes(b"fixture")
        self.clock = SourceClock(4, 2, 1440, Fraction(24000, 1001))

    def test_clock(self):
        """Respect fractional tick boundaries and EOF without clamping."""
        stamps = [-1, 0, 40, 1000, 1001, 1002, 60018, 60019]
        self.assertEqual([self.clock.ordinal(t) for t in stamps], [None, 0, 1, 24, 24, 25, 1439, None])

    def test_reject_vfr_and_rotation(self):
        """A reported average rate alone is insufficient."""
        stream = dict(width=4, height=2, r_frame_rate="25", avg_frame_rate="25",
                      start_time="0", time_base="1/1000", field_order="progressive",
                      codec_name="h264", pix_fmt="yuv420p", sample_aspect_ratio="1:1", nb_frames=3)
        data = dict(streams=[stream], format=dict(start_time="0"),
                    packets=[dict(pts=t) for t in (80, 0, 40)])
        self.assertEqual(validate(data).count, 3)
        for invalid in [dict(side_data_list=[{}]), dict(start_time=".01"), dict(avg_frame_rate="30")]:
            with self.assertRaises(ValueError):
                validate(dict(data, streams=[dict(stream, **invalid)]))
        data["packets"][0]["pts"] = 81
        with self.assertRaises(ValueError):
            validate(data)

    def test_lease(self):
        """Never serve a foreign source, propagated thread, or request after cleanup."""
        with native.native_scope(self.file, "mov") as reader:
            with patch.object(reader, "read", return_value=42):
                self.assertEqual(native.native_view(self.file, "mov", 0), 42)
                self.assertIsNone(native.native_view(self.file, "avi", 0))
                self.assertIsNone(native.native_view(self.folder, "mov", 0))
                with ThreadPoolExecutor(1) as pool:
                    result = pool.submit(copy_context().run, native.native_view, self.file, "mov", 0)
                    self.assertIsNone(result.result())
        self.assertIsNone(native.native_view(self.file, "mov", 0))
        self.assertTrue(reader.disabled)

    def test_cursor(self):
        """Decode into new allocations only on advance. Partial frames cannot be served."""
        if os.name != "posix":
            self.skipTest("POSIX pipe")
        r, w = os.pipe()
        with os.fdopen(w, "wb") as writer:
            writer.write(bytes(range(49)))
        child = unittest.mock.Mock(stdout=os.fdopen(r, "rb", buffering=0))
        child.poll.return_value = None
        with native.native_scope(self.file, "mov") as reader:
            reader.clock = self.clock
            with patch.object(subprocess, "Popen", return_value=child) as start:
                a = reader.read(0)
                b = reader.read(40)
                self.assertIs(reader.read(40), b)
                self.assertFalse(a.flags.writeable)
                self.assertEqual(int(a[0, 0, 0]), 0)
                self.assertEqual(int(b[0, 0, 0]), 24)
                self.assertIsNone(reader.read(0))
                self.assertIsNone(reader.read(80))
                self.assertIsNone(reader.read(120))
                self.assertEqual(start.call_count, 1)
        child.kill.assert_called_once()
        child.wait.assert_called_once()
        self.assertTrue(child.stdout.closed)

    def test_forward_rollover(self):
        """A jump past the window reaps the idle process, then serves the next requests."""
        if os.name != "posix":
            self.skipTest("POSIX pipe")
        children = []
        for fill in (3, 7):
            r, w = os.pipe()
            with os.fdopen(w, "wb") as writer:
                writer.write(bytes([fill]) * 48)
            child = unittest.mock.Mock(stdout=os.fdopen(r, "rb", buffering=0))
            child.poll.return_value = None
            children.append(child)
        with native.native_scope(self.file, "mov") as reader:
            reader.clock = SourceClock(4, 2, 1000, Fraction(25))
            with patch.object(subprocess, "Popen", side_effect=children) as start:
                first = reader.read(0)
                second = reader.read(16000)
                children[0].wait.assert_called_once()
                self.assertFalse(children[1].stdout.closed)
                self.assertEqual(int(reader.read(16040)[0, 0, 0]), 7)
                self.assertEqual(int(second[0, 0, 0]), 7)
                self.assertEqual(int(first[0, 0, 0]), 3)
                self.assertEqual(start.call_count, 2)
        children[1].wait.assert_called_once()

    def test_slot_stability(self):
        """Budget drops may deny a new publication, never change an existing address."""
        if os.name != "posix":
            self.skipTest("POSIX scratch")
        from hashlib import sha256
        from voice_studio.vision.scene.frame_pages import SLOTS

        path = self.folder / "0001.jpg"
        rng = np.random.default_rng(114)
        for _ in range(1024):
            image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
            data = cv2.imencode(".jpg", image)[1].tobytes()
            if int.from_bytes(sha256(data).digest()[:4], "little") % SLOTS == 7:
                path.write_bytes(data)
                break
        self.assertTrue(path.exists())
        usage = SimpleNamespace(free=5 << 30)
        with patch("shutil.disk_usage", return_value=usage):
            before = open_pages(self.folder)
            self.assertEqual(before.writable, 8)
            first = before.decode(path, cv2)
            self.assertEqual(before.published, 1)
            usage.free -= first.nbytes
            after = open_pages(self.folder)
            self.assertEqual(after.writable, 7)
            np.testing.assert_array_equal(after.decode(path, cv2), first)
            self.assertEqual(after.mapped, 1)

    def test_timeout(self):
        """A stalled decoder is stopped without retrying the same request."""
        with native.native_scope(self.file, "mov") as reader:
            reader.clock = self.clock
            with patch.object(reader, "_start", side_effect=subprocess.TimeoutExpired("ffmpeg", 4)):
                with self.assertRaises(subprocess.TimeoutExpired):
                    reader.read(100)
            self.assertTrue(reader.disabled)

    def test_spool(self):
        """Retained crops survive spool closure. Non-file storage uses scratch."""
        image = np.arange(24, dtype=np.uint8).reshape(4, 6)
        scratch = SimpleNamespace(frame=np.empty_like(image))
        scratch.frame_bytes = memoryview(scratch.frame).cast("B")
        for spool, expected in [(TemporaryFile(), 1), (io.BytesIO(), 0)]:
            with spool:
                frames = GrayFrames(spool, 6, 4)
                frames.append(image)
                with frames.scoring():
                    view = frames.borrow(0, scratch)
                    self.assertEqual(frames.views, expected)
                    if expected:
                        self.assertFalse(view.flags.writeable)
            np.testing.assert_array_equal(view, image)

    def test_pages(self):
        """Renumbered early images retain their bytes. A replacement is a cache miss."""
        early, final = self.folder / "early", self.folder / "resolved"
        early.mkdir()
        final.mkdir()
        path = early / "0010.jpg"
        self.assertTrue(cv2.imwrite(str(path), np.full((32, 32, 3), 57, np.uint8)))
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=32 << 30)):
            pages = open_pages(early)
            if pages is None:
                self.skipTest("POSIX and Container SDK required")
            first = pages.decode(path, cv2)
            new_path = final / "0000.jpg"
            os.link(path, new_path)
            inherit_pages(early, final)
            pool = SceneFrames(final, 1 << 20)
            try:
                borrowed = pool.read(new_path)
                self.assertEqual(pool.pages.mapped, 1)
                self.assertFalse(borrowed.flags.writeable)
                new_path.unlink()
                self.assertTrue(cv2.imwrite(str(new_path), first + 10))
                self.assertEqual(int(pool.read(new_path)[0, 0, 0]), 67)
            finally:
                pool.finish()
            np.testing.assert_array_equal(first, borrowed)
