"""Exercise saved-event tools on a pinned graph without the original video."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.graph.media_events import change_timeline, event_search, scene_relations
from voice_studio.graph.media_events_tracks import track_compare
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


def node(key, kind, start, end, label, **data):
    """Build a timed source observation or track fixture."""
    return dict(id=key, kind=kind, startMs=start, endMs=end, label=label, data=data)


class EventTests(TestCase):
    def setUp(self):
        """Freeze two shots, a contested vehicle and a time-aligned UI text sample."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        source = Path(folder.name) / "clip.mov"
        source.write_bytes(b"fixture")
        self.store = MediaGraphStore(Path(folder.name) / "graphs")
        red = [{"hex": "#cc0000", "share": .8}]
        car = [.2, .2, .2, .2]
        witness = dict(timeMs=100, box=car, label="Car", basis="orb-local-parts", inliers=16,
                       inlierFraction=.8, sourceCoverage=.4, targetCoverage=.4, sourceCells=5, targetCells=5)
        nodes = [
            node("first", "shot", 0, 1000, "One"),
            node("second", "shot", 1000, 2000, "Two"),
            node("ref", "object_observation", 100, 101, "Car", box=car, objectPalette=red),
            node("last", "object_observation", 200, 201, "Car", box=[.3, .2, .3, .3], objectPalette=red),
            node("sign", "text_observation", 200, 201, "Выезд", box=[.67, .2, .12, .12]),
            node("other", "object_observation", 1200, 1201, "Truck", box=car, objectPartMatches=[witness]),
            node("talk", "utterance", 201, 1400, "Speech"),
            node("left", "object_track", 100, 201, "Car"),
            node("right", "object_track", 1200, 1201, "Truck"),
            node("profile", "object_profile", 100, 1201, "Car",
                 labels=[{"label": "Car"}, {"label": "Truck"}], hasLabelConflict=True),
        ]
        edges = [("ref", "sample_of", "left"), ("last", "sample_of", "left"), ("other", "sample_of", "right"),
                 ("left", "in_shot", "first"), ("right", "in_shot", "second"),
                 ("left", "part_of_profile", "profile"), ("right", "part_of_profile", "profile")]
        self.key = self.store.publish(identify(source), {"kind": "video", "durationMs": 2000},
                                      {"nodes": nodes, "edges": edges}, "en", {})["snapshotId"]
        source.unlink()

    def test_conjunction_has_source_witnesses_and_excludes_endpoint(self):
        """The candidate needs color, box growth, proximity and the next speech onset."""
        filters = dict(label="car", color="red", motion="approaching", near="ВЫЕЗД", before_event="utterance")
        result = event_search(self.store, self.key, 0, 202, **filters)
        item, = result["items"]
        self.assertEqual(item["motionMatch"]["fromId"], "ref")
        self.assertEqual(item["nearMatch"]["boxGap"], .07)
        self.assertEqual(item["beforeMatch"]["id"], "talk")
        self.assertFalse(event_search(self.store, self.key, 0, 201, **filters)["items"])
        self.assertFalse(event_search(self.store, self.key, 200, 202, **filters)["items"])
        self.assertFalse(event_search(self.store, self.key, 0, 202, **dict(filters, color="blue"))["items"])

    def test_cursors_respect_ties_and_filtered_empty_pages(self):
        """A scan cap may return a cursor before the first matching item."""
        with patch("voice_studio.graph.media_events.SCAN_LIMIT", 1):
            first = event_search(self.store, self.key, 0, 2000, motion="right")
            self.assertEqual(first["items"], [])
            second = event_search(self.store, self.key, 0, 2000, motion="right", after=first["nextAfter"])
            self.assertEqual(second["items"][0]["id"], "last")
        markers = change_timeline(self.store, self.key, 201, 1201)
        self.assertEqual([item["id"] for item in markers["items"]], ["talk", "second", "right"])
        result = event_search(self.store, self.key, 200, 201, limit=3)
        tail = event_search(self.store, self.key, 200, 201, after=result["nextAfter"])
        self.assertEqual([item["id"] for item in result["items"] + tail["items"]], ["first", "left", "last", "sign"])

    def test_exact_words_for_object_labels(self):
        """A substring like 'car' inside 'carrot' is not a class match."""
        self.assertFalse(event_search(self.store, self.key, 0, 2000, label="ca")["items"])

    def test_relations_separate_stored_from_coincidental(self):
        """A nearby text is not a stored edge and touching intervals do not overlap."""
        data = scene_relations(self.store, self.key, "last")
        self.assertEqual([row["id"] for row in data["stored"]["neighbors"]], ["left"])
        self.assertEqual([row["id"] for row in data["nearby"]], ["sign"])
        self.assertNotIn("talk", [row["id"] for row in data["overlapping"]])

    def test_parts_cross_shots_but_track_label_conflict_survives(self):
        """Cross-shot part witnesses remain verifiable in either request order."""
        data = track_compare(self.store, self.key, "right", "left")
        self.assertTrue(data["sameStoredProfile"])
        self.assertTrue(data["differentTrackLabels"])
        self.assertIsNone(data["dominantCropConflictDetected"])
        self.assertIsNone(data["sharedCropColors"])
        self.assertEqual(data["partWitness"]["fromObservationId"], "ref")
        self.assertEqual(data["left"]["shotId"], "second")
        self.assertEqual(len(data["right"]["views"]), 2)

    def test_invalid_queries_rejected_before_use(self):
        """Do not silently remove restrictive filters or coerce invalid bounds."""
        for options in ({"motion": "jumping"}, {"kind": "shot", "color": "red"}, {"after": 9999},
                        {"limit": 51}, {"near": ""}, {"color": "#00ZZ00"}):
            with self.assertRaises(ValueError):
                event_search(self.store, self.key, 0, 2000, **options)
        with self.assertRaises(ValueError):
            event_search(self.store, self.key, False, 2000)
        with self.assertRaises(ValueError):
            track_compare(self.store, self.key, "ref", "left")
        with self.assertRaises(ValueError):
            scene_relations(self.store, self.key, "missing")
