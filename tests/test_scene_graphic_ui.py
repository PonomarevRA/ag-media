"""Protect native graphic components and their explicit hierarchy."""

from collections import Counter
import json
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from voice_studio.graph.media_graph_model import build_graph
from voice_studio.vision.graphic_ui_details import graphic_ui_elements, measure_graphic_ui


class GraphicUiTests(TestCase):
    def test_overlapping_tiles_keep_label_and_icon_separately_selectable(self):
        frame = np.full((560, 720, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (150, 180), (282, 269), (239, 239, 239), -1)
        for index, x in enumerate((163, 189, 215, 241)):
            cv2.putText(frame, str(index + 1), (x, 216), cv2.FONT_HERSHEY_SIMPLEX, .86, (12, 12, 12), 2)
            cv2.circle(frame, (x + 8, 231), 7, (12, 12, 12), -1)
        entries, avatars = measure_graphic_ui(frame, [])
        self.assertFalse(avatars)
        self.assertEqual(len(entries), 4)
        entries[0][0]["marks"][0]["text"] = "1"
        components = graphic_ui_elements(entries, avatars, [])
        self.assertEqual(Counter(row["role"] for row in components),
                         {"repeated_tile": 4, "tile_label": 4, "pictogram": 4})
        self.assertTrue(all(row["partialOutline"] for row in components if row["role"] == "repeated_tile"))
        self.assertEqual(components[1]["text"], "1")
        self.assertEqual(components[2]["parentElement"], 0)
        self.assertEqual(components[2]["shapeGroup"], components[5]["shapeGroup"])

    def test_captioned_avatars_are_json_safe_and_require_two_supported_circles(self):
        frame = np.full((400, 600, 3), 30, dtype=np.uint8)
        lines = [{"text": "Orchid", "box": [.13, .42, .09, .03]},
                 {"text": "Moss", "box": [.73, .42, .09, .03]}]
        circles = np.array([[[105, 132, 32], [465, 132, 32]]], dtype=np.float32) * .9
        with patch("voice_studio.vision.graphic_ui_details.cv2.HoughCircles", return_value=circles):
            tiles, avatars = measure_graphic_ui(frame, lines)
        elements = json.loads(json.dumps(graphic_ui_elements(tiles, avatars, lines), allow_nan=False))
        self.assertEqual([row.get("text") for row in elements], [None, "Orchid", None, "Moss"])
        self.assertEqual(elements[1]["parentElement"], 0)
        self.assertFalse(measure_graphic_ui(frame, lines[:1])[1])

    def test_graph_keeps_parent_link_without_reclassifying_objects(self):
        signature = "a1" * 72
        panel = {"box": [0, 0, 1, 1], "basis": "frame-layout", "panelType": "graphic-ui", "elements": [
            {"role": "repeated_tile", "basis": "repeated-filled-contour", "box": [.4, .4, .1, .16]},
            {"role": "pictogram", "basis": "repeated-filled-contour", "box": [.42, .45, .02, .03],
             "shapeGroup": 1, "shapeSignature": signature, "parentElement": 0},
        ]}
        scene = {"status": "ok", "frames": [{"timeMs": 800, "interfaces": [panel], "objects": [
            {"label": "book", "score": .8, "box": [.7, .7, .16, .18]}]}]}
        report = build_graph({"sceneEvidence": scene}, kind="video", duration_ms=1500)
        self.assertIn(("ui_element:800:0:1", "in_ui_component", "ui_element:800:0:0"), report["edges"])
        self.assertIn(("ui_element:800:0:1", "contained_in", "ui_element:800:0:0"), report["edges"])
        nodes = {row["id"]: row for row in report["nodes"]}
        self.assertEqual(nodes["ui_element:800:0:1"]["data"]["shapeSignature"], signature)
        obj, = (row for row in report["nodes"] if row["kind"] == "object_observation" and row["label"] == "book")
        self.assertFalse(any(edge[0] == obj["id"] and edge[1] == "contained_in" for edge in report["edges"]))
