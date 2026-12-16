"""Test native geometry reuse, cancellation, timeout and one-shot recovery."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Timer
from time import monotonic
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.model_manager import ModelManager, Plan
from voice_studio.vision import geometry_resident as resident, video_revolver as vr


@unittest.skipUnless(os.name == "posix", "POSIX process groups required")
class GeometryResidentTests(unittest.TestCase):
    """Exercise the actual private pipes with an independent model registry."""

    def setUp(self):
        """Keep Studio leases isolated and use a fresh per-test scratch folder."""
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_GEOMETRY_RESIDENT="1"))
        self.worker = resident.GeometryWorker()
        self.manager = ModelManager()
        self.addCleanup(self.manager.close_idle)
        self.enterContext(patch.object(resident, "WORKER", self.worker))
        self.enterContext(patch.object(resident, "MANAGER", self.manager))
        self.enterContext(patch.object(self.manager, "plan", return_value=Plan(12, 16384, 4096, 2, True, False)))

    def run_geometry(self, timeout=10):
        """Use the same invocation as the frame sampler."""
        return vr.run_worker("voice_studio.vision.geometry_track", [self.folder], [vr.VISION], timeout)

    def test_real_reuse(self):
        """Change timestamps across calls, then retire the interpreter through its lease."""
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("requires vision runtime")
        image = np.zeros((100, 200, 3), np.uint8)
        self.assertTrue(cv2.imwrite(str(self.folder / "0000.png"), image))
        processes = []
        for stamp in (123, 456):
            request = dict(samples=[dict(timeMs=stamp)], geometry=True, rhythm=True, lossless=True)
            (self.folder / "geometry.json").write_text(json.dumps(request))
            rows = self.run_geometry()
            self.assertEqual([row["timeMs"] for row in rows], [stamp])
            self.assertIsNotNone(self.worker.child)
            processes.append(self.worker.child)
        self.assertIs(processes[0], processes[1])
        self.manager.close_idle()
        self.assertIsNotNone(processes[0].poll())

    def test_crash_and_disabled_fallback(self):
        """Retry once with the remaining budget and avoid spawning on opt-out."""
        with patch.object(resident, "worker_command", return_value=[sys.executable, "-c", "pass"]), \
                patch.object(vr, "analysis_check_output", return_value=b"[]") as direct:
            self.assertEqual(self.run_geometry(), [])
            self.assertIsNone(self.worker.child)
            self.assertLess(direct.call_args.kwargs["timeout"], 10)
            with patch.dict(os.environ, AG_MEDIA_GEOMETRY_RESIDENT="0"), patch.object(self.worker, "request") as req:
                self.assertEqual(self.run_geometry(), [])
                req.assert_not_called()
            self.assertEqual(direct.call_count, 2)

    def test_blocked_decoder(self):
        """Cancel a waiting interpreter together with its inherited subprocess group."""
        event = Event()
        child = [sys.executable, "-c", "import time; time.sleep(10)"]
        boot = f"import subprocess; subprocess.run({child!r})"
        command = [sys.executable, "-B", "-c", boot]
        timer = Timer(.3, event.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with patch.object(resident, "worker_command", return_value=command), \
                patch.object(vr, "analysis_check_output") as direct, \
                patch.object(os, "killpg", wraps=os.killpg) as kill, analysis_cancellation(event):
            with self.assertRaises(AnalysisCancelled):
                self.run_geometry()
            direct.assert_not_called()
            kill.assert_called_once()
        self.assertIsNone(self.worker.child)

    def test_deadline(self):
        """Avoid granting a second timeout to a stalled resident."""
        command = [sys.executable, "-B", "-c", "import time; time.sleep(10)"]
        start = monotonic()
        with patch.object(resident, "worker_command", return_value=command), \
                patch.object(vr, "analysis_check_output") as direct:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_geometry(.15)
            direct.assert_not_called()
        self.assertLess(monotonic() - start, 3)
        self.assertIsNone(self.worker.child)
