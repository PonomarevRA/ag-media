"""Verify repeated symbol links and inverse lookup from bounded screenshot reports."""

from unittest import TestCase

from voice_studio.vision.screen_mark_profiles import build_mark_profiles


def report(source, tiles):
    """Build tile observations whose marks share a position within the tile."""
    elements = []
    for index, (label, signature) in enumerate(tiles):
        x = .15 + .2 * index
        elements.append({
            "elementId": str(index), "role": "repeated_tile", "box": [x, .2, .12, .2],
            "marks": [{"text": label, "box": [x + .01, .22, .03, .03]},
                      {"shapeSignature": signature, "box": [x + .01, .27, .03, .03]}],
        })
    return {"source": {"sha256": source}, "interface": {"elements": elements}}


class MarkProfileTests(TestCase):
    def test_distinct_frames_confirm_links_without_merging_ambiguous_labels(self):
        """One shape can have several labels and one label can keep two shapes."""
        first_shape = "f0" * 72
        similar_shape = first_shape[:-2] + "e0"
        second_shape = "0f" * 72
        first = report("one", [("4", first_shape), ("3", first_shape), ("4", second_shape)])
        second = report("two", [("4", similar_shape), ("3", similar_shape)])
        profiles = build_mark_profiles([first, first, second])
        self.assertEqual(profiles["imageCount"], 2)
        self.assertEqual(profiles["shapeIdsByLabel"], {"4": [1, 2], "3": [1]})
        shared = profiles["shapes"][0]["labels"]
        self.assertEqual([(label["text"], label["imageSupport"], label["status"]) for label in shared],
                         [("4", 2, "repeated"), ("3", 2, "repeated")])
        self.assertEqual(shared[0]["placements"], {"below": 2})
        self.assertEqual([item["sourceSha256"] for item in shared[0]["examples"]], ["one", "two"])
        self.assertEqual(profiles["shapes"][1]["labels"][0]["status"], "observed")
