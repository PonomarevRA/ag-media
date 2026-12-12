"""Adaptive requests use pinned graph evidence even when the interval packet truncates it."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.media_attention import _event_times, attention_map
from voice_studio.graph.media_graph_interval import summarize_interval
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


def observation(kind, stamp, duration=1, **data):
    """Build a source-clock node with a stable fixture ID."""
    return {"id": f"{kind}:{stamp}", "kind": kind, "label": kind,
            "startMs": stamp, "endMs": stamp + duration, "data": data}


class AttentionTests(TestCase):
    def setUp(self):
        """Use the production SQLite format without requiring a decoder or models."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.store = MediaGraphStore(root / "graphs")
        self.source = root / "example.mp4"
        self.source.write_bytes(b"fixture")

    def snapshot(self, nodes, edges=(), **extra):
        """Publish immutable evidence with explicit coverage or an unknown layer."""
        graph = {"nodes": nodes, "edges": edges, **extra}
        media = {"kind": "video", "durationMs": 70000}
        return self.store.publish(identify(self.source), media, graph, "en", {})["snapshotId"]

    def test_brief_object_beyond_truncation(self):
        """Use the actual representative of a brief track despite many earlier readings."""
        nodes = [observation("object_observation", index * 100, score=.45) for index in range(50)]
        box = [.61, .22, .1, .2]
        nodes += [observation("object_observation", stamp, box=box) for stamp in (7880, 7920)]
        nodes.append(observation("object_track", 7880, 41, sampleCount=2,
                                 representative={"timeMs": 7920, "box": box}))
        key = self.snapshot(nodes)
        self.assertTrue(summarize_interval(self.store, key, 0, 10000)["sections"]["objects"]["omitted"])
        data = attention_map(self.store, key, 0, 10000)
        self.assertEqual(len(data["samples"]), 4)
        sample = next(row for row in data["samples"] if "brief-track" in row["reasons"])
        self.assertEqual(sample["atMs"], 7920)
        self.assertEqual(sample["regions"][0]["box"], box)
        self.assertEqual(data["candidateCount"], 52)

    def test_focus_half_open_and_unknown_coverage(self):
        """Respect half-open bounds and a narrower OCR focus without leaking stale geometry."""
        key = self.snapshot([observation("text_observation", 100), observation("text_observation", 200),
                             observation("frame_change", 50, 140), observation("overlap", 125, 30)])
        self.source.unlink()
        self.assertEqual(attention_map(self.store, key, 100, 200, 1)["samples"][0]["atMs"], 125)
        data = attention_map(self.store, key, 100, 200, 1, ["text"])
        self.assertEqual(data["samples"][0]["atMs"], 100)
        self.assertEqual(data["candidateCount"], 2)
        self.assertEqual(data["coverage"]["modalities"]["scene"]["unknownMs"], 100)
        self.assertEqual(data["tiles"], [])

    def test_diversity_includes_audio_and_text(self):
        """Repeated brief tracks must not crowd every other modality out of the default view."""
        nodes = [observation("object_track", stamp, 200, sampleCount=2,
                             representative={"timeMs": stamp}) for stamp in (50, 1300, 2500)]
        nodes.extend([observation("text_observation", 5300), observation("audio_music", 8000, 900)])
        key = self.snapshot(nodes)
        samples = attention_map(self.store, key, 0, 10000)["samples"]
        selected = {row["atMs"] for row in samples}
        self.assertTrue({5300, 8000}.issubset(selected), selected)

    def test_speaker_change_and_nearby_repeats(self):
        """Only linked speakers establish a change, and a suppressed cue does not consume a slot."""
        nodes = [observation("speaker", 0), observation("speaker", 1),
                 observation("utterance", 100, 100), observation("utterance", 250, 100),
                 observation("utterance", 5000, 100), observation("dialogue_issue", 200, 200)]
        edges = [("utterance:100", "spoken_by", "speaker:0"),
                 ("utterance:250", "spoken_by", "speaker:0"),
                 ("utterance:5000", "spoken_by", "speaker:1")]
        key = self.snapshot(nodes, edges)
        samples = attention_map(self.store, key, 0, 10000, 3, ["speech"])["samples"]
        self.assertIn("speaker-change", next(item for item in samples if item["atMs"] == 5000)["reasons"])
        self.assertEqual(len([item for item in samples if item["atMs"] < 1000]), 1)

    def test_dense_repeats_reach_the_end_of_the_window(self):
        """A continuous series of equal motion hints must not exhaust the budget at the start."""
        key = self.snapshot([observation("frame_change", stamp) for stamp in range(0, 10000, 200)])
        samples = attention_map(self.store, key, 0, 10000)["samples"]
        self.assertTrue(any(row["atMs"] >= 9000 and row["nodeIds"] for row in samples))

    def test_large_repeat_budget_preserves_ties_and_spacing(self):
        """Compare incremental distances to exhaustive selection, including ties and saturation."""
        stamps = list(range(0, 2049, 8))
        candidates = {stamp: {"motion": (3, [], None, None)} for stamp in stamps}
        for budget, separation in [(32, 1), (32, 128), (3, 1024), (1, 1)]:
            expected = [0]
            while len(expected) < budget:
                gap, stamp = max((min(abs(t - chosen) for chosen in expected), t) for t in stamps)
                if gap < separation:
                    break
                expected.append(stamp)
            self.assertEqual(_event_times(candidates, separation, budget), expected)

    def test_motion_and_refinement(self):
        """Split crowded spatial bins, ignore invalid boxes and prefer actual crop times."""
        nodes = [observation("frame_change", 50, 120, box=[0, 0, .1, .1],
                             recognition={"sampleTimeMs": 100, "text": [{"text": "OK"}]}),
                 observation("ui_element", 150, box=[.13, .1, .1, .1]),
                 observation("object_observation", 300, box=[1, 0, .2, .5])]
        motion = {"status": "ok", "events": [{"evidence": "confirmed", "representativeMs": 700,
                                              "box": [.5, .5, .2, .2]}]}
        key = self.snapshot(nodes, motionEvidence=motion)
        data = attention_map(self.store, key, 0, 800, 8)
        self.assertEqual(sorted(row["box"][2] for row in data["tiles"]), [.125, .125, .25])
        self.assertEqual(attention_map(self.store, key, 0, 800, 1, ["motion"])["samples"][0]["atMs"], 700)
        self.assertEqual(attention_map(self.store, key, 0, 800, 1, ["text"])["samples"][0]["atMs"], 100)

    def test_same_track_color_and_axial_changes(self):
        """Opposite near-vertical texture directions differ by 2°, not 178°."""
        box = [.3, .2, .5, .5]
        nodes = [observation("object_track", 100, 200)]
        edges = []
        for stamp, color, angle in [(100, "#000000", -89), (200, "#ffffff", 89)]:
            axes = [{"cell": cell, "angleDeg": angle, "strength": .9, "coherence": .9} for cell in range(4)]
            nodes.append(observation("object_observation", stamp, box=box,
                                     objectPalette=[{"hex": color, "share": .8}],
                                     objectEdgeProfile={"columns": 4, "rows": 4, "axes": axes}))
            edges.append((nodes[-1]["id"], "sample_of", nodes[0]["id"]))
        nodes[-1]["data"]["objectMatches"] = [
            {"timeMs": 100, "label": "object_observation", "box": [.1, .1, .2, .2], "edgeSimilarity": 1},
            {"timeMs": 100, "label": "object_observation", "box": box, "edgeSimilarity": .4}]
        nodes.append(observation("object_observation", 250, objectPalette=[{"hex": "#000000", "share": 1}]))
        data = attention_map(self.store, self.snapshot(nodes, edges), 0, 1000)
        metrics = data["profileChanges"]["metrics"]
        self.assertEqual(metrics["dominantRgbDistance"]["pairs"], 1)
        self.assertEqual(metrics["dominantRgbDistance"]["max"]["value"], 1)
        self.assertEqual(metrics["edgeCorrelationDistance"]["max"]["value"], .3)
        self.assertEqual(metrics["textureAxisDeltaDeg"]["max"]["value"], 2)
        self.assertIsNone(metrics["personDepthChanged"]["max"])

    def test_relative_person_depth_respects_shots(self):
        """Ordinal comparisons must stay on the same identity, shot, track and measurement basis."""
        nodes = [observation("shot", 0, 300), observation("shot", 300, 200)]
        edges = []
        for stamp, depth in [(100, "background"), (200, "foreground"), (300, "background")]:
            nodes.append(observation("person_motion", stamp, 100, track=1, faceId=2,
                                     depth=depth, depthBasis="relative-face-scale"))
            edges.append((nodes[-1]["id"], "in_shot", "shot:0" if stamp < 300 else "shot:300"))
        changes = attention_map(self.store, self.snapshot(nodes, edges), 0, 500)["profileChanges"]
        self.assertEqual(changes["metrics"]["personDepthChanged"]["pairs"], 1)
        self.assertEqual(changes["metrics"]["personDepthChanged"]["max"]["value"], 1)

    def test_limits_and_no_events(self):
        """Fill available milliseconds without duplicates or unsupported observations."""
        key = self.snapshot([])
        data = attention_map(self.store, key, 77, 80, 32)
        self.assertEqual([row["atMs"] for row in data["samples"]], [77, 78, 79])
        self.assertEqual(data["candidateCount"], 0)
        self.assertEqual(data["motionStatus"], "unavailable")
        for args in ((0, 60001), (0, 4, True), (0, 4, 33), (0, 4, 1, ["missing"]), (1, 1)):
            with self.assertRaises(ValueError):
                attention_map(self.store, key, *args)
