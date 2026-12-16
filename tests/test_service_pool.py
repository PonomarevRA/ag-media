"""Verify private endpoint ownership and propagation into isolated Studio workers."""
import os
from pathlib import Path
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch

from voice_studio import service_pool
from voice_studio.vision.activity_worker_session import ActivityWorkerSession


@skipUnless(os.name == "posix", "Unix sockets only")
class ServicePoolTests(TestCase):
    """Check that services can be reused only inside the selected Studio profile."""

    def setUp(self):
        """Give each test a short private endpoint and no inherited pilot flags."""
        root = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp"))
        self.base = Path(root)
        self.enterContext(patch.dict(os.environ, AG_MEDIA_SERVICE_ROOT=root,
                                     AG_MEDIA_PILOT="1", AG_MEDIA_ASD_BATCH="1",
                                     AG_MEDIA_OCR_BATCH="0", AG_MEDIA_WHISPER_BATCH="0"))

    def test_queue_identity(self):
        """A repeated request reuses one directory without putting a model path in it."""
        first = service_pool.directory("asd", "/tmp/weights")
        self.assertEqual(first, service_pool.directory("asd", "/tmp/weights"))
        self.assertEqual(first.parent, self.base)
        self.assertEqual(first.stat().st_mode & 0o777, 0o700)
        self.assertNotIn("weights", first.name)
        self.assertNotEqual(first, service_pool.directory("asd", "another"))
        self.assertNotEqual(first, service_pool.directory("ocr", "/tmp/weights"))
        for kind, profile in (("invalid", "v1"), ("ocr", "")):
            with self.assertRaises(ValueError):
                service_pool.directory(kind, profile)

    def test_disabled(self):
        """The pilot flag and a matching lane are both mandatory."""
        self.assertTrue(service_pool.enabled("asd"))
        self.assertFalse(service_pool.enabled("ocr"))
        env = {"AG_MEDIA_ASD_BATCH": "1"}
        self.assertEqual(service_pool.prepare(env), {"AG_MEDIA_ASD_BATCH": "1"})

    def test_unsafe_root(self):
        """Refuse relative paths, links and directories readable by other users."""
        link = self.base / "link"
        link.symlink_to(self.base)
        public = self.base / "public"
        public.mkdir()
        public.chmod(0o755)
        for path in (link, public, Path("relative")):
            env = dict(os.environ, AG_MEDIA_SERVICE_ROOT=str(path))
            self.assertEqual(service_pool.prepare(env)["AG_MEDIA_ASD_BATCH"], "0")

    def test_worker_imports(self):
        """A rewritten worker path still includes the SDK exactly once."""
        package = self.base / "ag_container"
        package.mkdir()
        (package / "resident_batch.py").touch()
        env = dict(os.environ, PYTHONPATH="vision", AG_CONTAINER_SDK=str(self.base))
        with ActivityWorkerSession(["worker"], [], environment=env) as worker:
            prepared = service_pool.prepare(worker.env)
            self.assertEqual(prepared["PYTHONPATH"].split(os.pathsep), ["vision", str(self.base)])
            self.assertEqual(prepared["AG_MEDIA_SERVICE_ROOT"], str(self.base))
        self.assertEqual(env["PYTHONPATH"], "vision")
