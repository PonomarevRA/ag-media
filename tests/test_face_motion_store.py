"""Regression tests for page boundaries, continuous tracking and direct downloads."""

from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch, Mock

from voice_studio.app.http_analysis import face_motion_export, face_motion_page
from voice_studio.vision import face_motion_store as store


def _frames(count):
    """Generate variable presentation intervals without storing a frame list."""
    stamp = 0
    for index in range(count):
        end = stamp + (41 if index % 2 else 39)
        yield {"timeMs": stamp, "endMs": end, "faces": [{"trackId": "f1"}] if index >= 48 else []}
        stamp = end


@contextmanager
def _stored(count=2200):
    """Publish a disposable profile containing more than a minute of observations."""
    with tempfile.TemporaryDirectory() as folder:
        with store.pending_store(folder) as (handle, path):
            header = store.write_pages(path, dict(startMs=0, endMs=count * 40), _frames(count))
        yield folder, handle, header


class ContourPages(TestCase):
    def test_boundary_at_48_and_late_seek(self):
        """Query exact half-open endpoints including an empty page and a partial final page."""
        with _stored() as (root, handle, header):
            self.assertEqual(header["frameCount"], 2200)
            self.assertEqual(header["firstFaceMs"], 1920)
            self.assertNotIn("frames", header)
            empty = store.read_page(root, handle, 1919)
            self.assertEqual((empty["status"], empty["endMs"]), ("no-faces", 1920))
            second = store.read_page(root, handle, 1920)
            self.assertEqual(second["startMs"], 1920)
            self.assertEqual(second["status"], "ok")
            final = store.read_page(root, handle, 87999)
            self.assertIsNone(final["nextStartMs"])
            self.assertEqual(final["frames"][-1]["endMs"], 88000)
            self.assertLessEqual(final["frameCount"], store.PAGE_FRAMES)
            for stamp in (88000, -1, 1.1, "1999", True):
                with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                    store.read_page(root, handle, stamp)

    def test_reject_foreign_expired_and_malformed_handles(self):
        """No arbitrary file path and no visibility into another Studio profile."""
        with _stored() as (root, handle, _), tempfile.TemporaryDirectory() as other:
            with self.assertRaises(ValueError):
                store.read_page(other, handle, 0)
            for name in (None, "../" + handle, handle + ".partial", "g" * 32):
                with self.assertRaises(ValueError):
                    store.read_page(root, name, 0)
            folder = store._directory(root)
            (folder / "notes").write_bytes(b"keep")
            os.utime(folder / (handle + ".sqlite"), (0, 0))
            store.cleanup(root)
            self.assertEqual((folder / "notes").read_bytes(), b"keep")
            with self.assertRaises(ValueError):
                store.read_page(root, handle, 0)

    def test_byte_cap_and_streaming_json(self):
        """A byte-limited page can split before the frame cap without losing a measurement."""
        with patch.object(store, "PAGE_BYTES", 400), _stored(120) as (root, handle, info):
            self.assertGreater(info["pageCount"], 3)
            with store.export_json(root, handle) as (length, chunks):
                parts = list(chunks)
            body = b"".join(parts)
            self.assertEqual(len(body), length)
            self.assertLessEqual(max(map(len, parts[1:])), 400)
            self.assertEqual(json.loads(body)["frames"], list(_frames(120)))
            self.assertNotIn(handle.encode(), body)

    def test_real_page_request_and_download_handlers(self):
        """Decode the raw JSON request and stream a byte-exact attachment with a known length."""
        with _stored(100) as (root, handle, _):
            handler = Mock()
            handler.server.studio.root = root
            handler.headers.get_content_type.return_value = "application/json"
            handler.body.return_value = json.dumps(dict(handle=handle, timeMs=2000)).encode()
            face_motion_page(handler)
            self.assertEqual(handler.reply.call_args.args[1]["startMs"], 1920)
            handler.wfile = BytesIO()
            face_motion_export(handler, handle + ".json")
            data = handler.wfile.getvalue()
            handler.send_header.assert_any_call("Content-Length", str(len(data)))
            self.assertEqual(json.loads(data)["frames"], list(_frames(100)))

    def test_no_publish_on_gap_or_disk_pressure(self):
        """Do not expose corrupt or incomplete measurements as a finished video."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError), store.pending_store(folder) as (_, path):
                store.write_pages(path, dict(startMs=0, endMs=100), _frames(2))
            with (patch.object(store, "disk_usage", return_value=Mock(free=1)),
                  self.assertRaises(OSError), store.pending_store(folder) as (_, path)):
                store.write_pages(path, dict(startMs=0, endMs=80), _frames(2))
            self.assertFalse(any(store._directory(folder).iterdir()))
