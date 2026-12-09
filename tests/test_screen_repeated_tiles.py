"""Protect detailed UI geometry independently of platform OCR models."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from voice_studio.vision.scene_ocr import ISOLATED_LINE_MODE, merge_lines
from voice_studio.vision.screen_repeated_tiles import read_repeated_tiles


def repeated_labels():
    """Draw three status tiles and a separate unrelated highlight."""
    frame = np.full((260, 480, 3), 40, dtype=np.uint8)
    for index, x in enumerate((100, 155, 210)):
        cv2.rectangle(frame, (x, 72), (x + 49, 141), (238, 238, 238), -1)
        cv2.putText(frame, chr(65 + index), (x + 6, 95), cv2.FONT_HERSHEY_SIMPLEX, .55, (12, 12, 12), 2)
        cv2.circle(frame, (x + 13, 107), 4, (12, 12, 12), -1)
    cv2.rectangle(frame, (236, 74), (259, 141), (120, 120, 120), -1)
    cv2.rectangle(frame, (365, 83), (397, 116), (230, 230, 230), -1)
    return frame


class RepeatedTileTests(TestCase):
    def test_partial_outline_and_labels_keep_source_coordinates(self):
        """A selected crop preserves global geometry and does not invent missing OCR."""
        frame = repeated_labels()
        scope = (.15, .15, .55, .65)
        with TemporaryDirectory() as folder, patch(
            "voice_studio.vision.screen_repeated_tiles.recognize",
            return_value=({0: [{"text": "A"}], 2: [{"text": "C"}]}, {"tesseract": "ok"}),
        ) as ocr:
            tiles, statuses, jobs = read_repeated_tiles(frame, scope, Path(folder))
        self.assertEqual([entry.get("text") for entry in tiles], ["A", None, "C"])
        self.assertEqual([entry["partialOutline"] for entry in tiles], [False, False, True])
        self.assertEqual([entry["marks"][1]["shapeGroup"] for entry in tiles], [1, 1, 1])
        self.assertEqual([entry["column"] for entry in tiles], [1, 2, 3])
        self.assertAlmostEqual(tiles[0]["box"][0], 100 / 480, places=5)
        self.assertAlmostEqual(tiles[2]["box"][1], 72 / 260, places=5)
        self.assertGreater(tiles[2]["marks"][0]["box"][0], tiles[2]["box"][0])
        self.assertEqual(statuses, {"tiles-tesseract": "ok"})
        self.assertEqual(jobs, 3)
        self.assertEqual(ocr.call_args.kwargs["page_mode"], ISOLATED_LINE_MODE)

    def test_blank_aligned_tiles_are_not_ui_label_evidence(self):
        """Repeating geometry alone cannot trigger extra OCR work."""
        frame = repeated_labels()
        for x in (100, 155, 210):
            frame[76:114, x + 4:x + 24] = 238
        with TemporaryDirectory() as folder:
            tiles, statuses, count = read_repeated_tiles(frame, (0, 0, 1, 1), Path(folder))
        self.assertEqual((tiles, statuses, count), ([], {}, 0))

    def test_single_letter_filter_is_opt_in(self):
        """Short isolated labels do not weaken the main OCR pass."""
        lines = [{"text": "A", "score": .90, "box": [.2, .2, .1, .1]}]
        self.assertEqual(merge_lines(lines, keep_numbers=True), [])
        self.assertEqual(merge_lines(lines, keep_numbers=True, min_alnum=1)[0]["text"], "A")
