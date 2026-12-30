"""Exercise the offline PP-OCRv5 contract without installing third-party wheels."""

from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voice_studio.core import optional_runtime
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.provision import assets, jobs, runtime
from voice_studio.vision import pp_ocr, pp_ocr_worker

JOB = (0, Path("crop.jpg"), (.2, .4, .3, .5), 100, 50)


class PpOcrTests(TestCase):
    """Check readiness, crop projection, failure alignment and worker lifecycle."""

    def test_group_readiness_and_cold_verification(self):
        """Both sizes suffice for polling. Corrupt weights fail before engine import."""
        group = jobs.GROUPS["pp-ocrv5"]
        self.assertEqual(group.assets, assets.PP_OCRV5)
        self.assertEqual(group.runtime, pp_ocr.RUNTIME)
        self.assertIn("rapidocr==3.10.1", runtime.PACKAGES[group.runtime][0])
        with TemporaryDirectory() as folder, patch.object(assets, "model_path", side_effect=Path(folder).joinpath), \
                patch.object(optional_runtime, "runtime_path", return_value=Path(folder)), \
                patch.object(assets, "urlopen") as download:
            for asset in group.assets:
                self.assertFalse(pp_ocr.ready())
                asset.path.parent.mkdir(parents=True, exist_ok=True)
                with asset.path.open("wb") as stream:
                    stream.truncate(asset.size)
            self.assertFalse(pp_ocr.ready())
            Path(folder, ".studio-ready").touch()
            self.assertTrue(pp_ocr.ready())
            self.assertTrue(jobs.group_ready("pp-ocrv5", group))
            with self.assertRaisesRegex(ValueError, "Existing file differs"):
                pp_ocr_worker._model()
            download.assert_not_called()

    def test_missing_or_expired_never_launches(self):
        """Do not start a worker or install dependencies while reading a crop."""
        with patch.object(pp_ocr, "_start") as start, patch.object(pp_ocr, "ready", return_value=False) as ready:
            self.assertEqual(pp_ocr.read_batch([JOB] * 2, deadline=monotonic() + 1), [None, None])
            ready.return_value = True
            self.assertEqual(pp_ocr.read_batch([JOB], deadline=monotonic() - 1), [None])
            start.assert_not_called()

    def test_crop_local_coordinates_and_blank(self):
        """Use crop dimensions once and distinguish a valid blank from missing pixels."""
        quad = Mock()
        quad.min.return_value.tolist.return_value = [10, 20]
        quad.max.return_value.tolist.return_value = [90, 35]
        output = SimpleNamespace(txts=["Привет"], scores=[.91], boxes=[quad])
        model, cv2 = Mock(return_value=output), Mock()
        cv2.imread.return_value.shape = (50, 100, 3)
        self.assertEqual(pp_ocr_worker._read(model, cv2, "crop.jpg", 100, 50),
                         [{"box": [.1, .4, .8, .3], "text": "Привет", "score": .91}])
        output.txts = None
        self.assertEqual(pp_ocr_worker._read(model, cv2, "crop.jpg", 100, 50), [])
        self.assertIsNone(pp_ocr_worker._read(model, cv2, "crop.jpg", 100, 51))
        cv2.imread.return_value = None
        self.assertIsNone(pp_ocr_worker._read(model, cv2, "missing.jpg", 100, 50))

    def test_worker_reuse_then_timeout_reaps_and_preserves_prefix(self):
        """A stalled third crop cannot consume the next call or erase completed slots."""
        code = ("import sys, time\n"
                "for i, request in enumerate(sys.stdin):\n"
                "    if i == 2: time.sleep(30)\n"
                "    print('[null]' if i == 0 else '[[]]', flush=True)")
        lane = pp_ocr.Lane()
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", code],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(lane.close)
        with patch.object(pp_ocr, "_LANE", lane), patch.object(pp_ocr, "ready", return_value=True), \
                patch.object(pp_ocr, "_start", return_value=child) as start, \
                patch.object(pp_ocr.MANAGER, "lease", side_effect=lambda *_: nullcontext(True)):
            self.assertEqual(pp_ocr.read_batch([JOB], deadline=monotonic() + 4), [None])
            self.assertEqual(pp_ocr.read_batch([JOB] * 3, deadline=monotonic() + .4), [[], None, None])
            self.assertIsNotNone(child.poll())
            self.assertIsNone(lane.process)
            start.assert_called_once()

    def test_cancelled_request_is_not_a_blank_result(self):
        """Propagate cancellation even when no images have reached the worker yet."""
        event = Event()
        with analysis_cancellation(event), patch.object(pp_ocr, "ready", return_value=True), \
                patch.object(pp_ocr, "_start") as start:
            event.set()
            with self.assertRaises(AnalysisCancelled):
                pp_ocr.read_batch([JOB], deadline=monotonic() + 1)
            start.assert_not_called()
