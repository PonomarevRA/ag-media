"""Check adaptive retry eligibility, coordinate recovery and exact-pixel reuse."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class TextureRetryTests(TestCase):
    def test_skips_upright_line_and_maps_a_supported_tilt(self):
        """A supported rotation keeps the source region and does not alter upright input."""
        import cv2
        import numpy as np
        from voice_studio.vision.ocr_texture_retry import align_retry, restore_retry_lines, text_tilt

        patch = np.full((74, 309), 225, dtype=np.uint8)
        cv2.putText(patch, "Harborview Park", (19, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.05, 35, 2, cv2.LINE_AA)
        self.assertIsNone(text_tilt(patch))
        tilted, _ = align_retry(patch, -9.)
        self.assertAlmostEqual(text_tilt(tilted), 9., delta=2.)
        _, inverse = align_retry(tilted, 9.)
        corrected, = restore_retry_lines([{"box": [.4, .4, .2, .2], "text": "Harborview Park"}], inverse)
        x, y, w, h = corrected["box"]
        self.assertAlmostEqual(x + w / 2, .5, delta=.005)
        self.assertAlmostEqual(y + h / 2, .5, delta=.005)
        self.assertEqual(corrected["text"], "Harborview Park")

    def test_reuses_exact_retry_results_with_original_evidence_times(self):
        """One retry of identical pixels retains both time-separated crop observations."""
        import cv2
        import numpy as np
        from voice_studio.vision.scene_ocr import FULL
        from voice_studio.vision.track_text_verification import verify_text_tracks

        image = np.full((64, 160), 220, dtype=np.uint8)
        cv2.putText(image, "Exit 17", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, .8, 10, 2)
        with TemporaryDirectory() as root:
            folder = Path(root)
            checks = []
            for index, crop in enumerate((image, image, np.full_like(image, 220))):
                path = folder / f"{index}.png"
                cv2.imwrite(str(path), crop)
                job = (index, path, FULL, 160, 64)
                checks.append((0, 100 + index * 70, job, [.1, .1, .8, .7]))
            native = ({}, {"tesseract": "ok"})
            retry = ({0: [{"text": "Exit 17", "box": [.1, .1, .8, .7]}]}, {"tesseract": "ok"})
            track = {"kind": "text", "label": "Exit 17", "firstObservedMs": 100}
            with patch.dict("os.environ", {"VOICE_OCR_TEXTURE_RETRY": "1"}), patch(
                "voice_studio.vision.track_text_verification.recognize", side_effect=(native, retry)
            ):
                verified, stats = verify_text_tracks([track], checks)
            self.assertEqual(stats["contrastRetries"], 1)
            self.assertEqual(stats["textureRetry"], {"flatSkipped": 1, "reused": 1, "deskewed": 0})
            self.assertEqual(verified[0]["ocrVerification"]["confirmedAtMs"], [100, 170])
