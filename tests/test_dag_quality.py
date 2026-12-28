"""A repaired response can be useful without becoming evidence of a faster engine."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
from voice_studio.graph.media_stage_cache import IncrementalStages, retain_scene
from voice_studio import runtime_policy


class QualityTests(TestCase):
    @patch.dict(os.environ, {"AG_DAG_GUARD":"1"})
    def test_fallback_is_not_promoted(self):
        """Retry the failed scene once on the next request and reuse a clean result thereafter."""
        fallback = {"status":"ok", "stages":{"apple-vision":"partial", "tesseract":"ok"}}
        good = {"status":"ok", "stages":{"apple-vision":"ok"}}
        calls = []

        def measure(_capture):
            """Simulate a timeout followed by restored native OCR."""
            calls.append(True)
            return fallback if len(calls) == 1 else good

        with TemporaryDirectory() as root:
            cache = IncrementalStages(AnalysisRevolver(Path(root)), "revision")
            with runtime_policy.profile(0, None, {}) as active:
                self.assertEqual(cache.scene({}, "full", root, measure, None, None), fallback)
                self.assertTrue(active.partial)
            for _ in range(2):
                self.assertEqual(cache.scene({}, "full", root, measure, None, None), good)
            self.assertEqual(len(calls), 2)

    def test_ui_and_targeted(self):
        """All successful engine choices are valid, including Tesseract alone and empty text."""
        blank = {"stages":{"tesseract":"ok"}, "frames":[{"text":[]}]}
        self.assertTrue(retain_scene({"scene":blank}))
        for details in ({"interfaceOcrStatuses":{"controls-apple-vision":"partial"}},
                        {"frameChanges":{"recognition":{"ocr":{"tesseract":"failed"}}}}):
            self.assertFalse(retain_scene({"scene":{**blank, **details}}))


class TrialTests(TestCase):
    def test_rejects_unseen_text_change_and_reordered_coordinates(self):
        """Reject semantic changes despite a stable line count and all stages complete."""
        import gzip
        import json
        from scripts.check_dag_trial import check

        def write(folder, box, text, elapsed):
            """Provide a small complete desktop response with a private, arbitrary route."""
            folder.mkdir(exist_ok=True)
            (folder / "route.txt").write_text("same")
            report = dict(sourceDigest="one", segments=[{}], speechTurns=[], videoEvidence={},
                          frameGeometry={}, visualRhythm={}, objectReconciliationEvidence={},
                          audioLayers=[], voiceProfiles={}, sceneEvidence={
                              "frames":[{"timeMs":20, "text":[{"text":text, "box":box}]}],
                              "stages":{"tesseract":"ok"}, "status":"ok", "elapsedMs":elapsed},
                          pipeline={"stages":[{"state":"done","stage":str(i)} for i in range(18)]})
            with gzip.open(folder / "report.json.gz", "wt") as file:
                json.dump(report, file)

        with TemporaryDirectory() as root:
            first, second = Path(root)/"before", Path(root)/"after"
            write(first, [2,1], "13", 50)
            write(second, [2,1], "13", 5)
            self.assertTrue(check(first, second)["passed"])
            write(second, [2,1], "18", 5)
            self.assertFalse(check(first, second)["passed"])
            write(second, [1,2], "13", 5)
            self.assertFalse(check(first, second)["passed"])
