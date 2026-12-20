"""Boundary tests for the Studio-only comparison route."""

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from voice_studio.app.server import Handler


class RecognizerTrialTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.studio = SimpleNamespace(media=Path(folder.name), rows=Mock(return_value=[(1,)]))
        self.handler = object.__new__(Handler)
        self.handler.server = SimpleNamespace(studio=self.studio, model_trial=threading.Lock())
        self.key = "a" * 32
        self.path = self.studio.media / f"{self.key}.wav"
        self.path.touch()
        self.body = dict(recording=self.key, reference="Сегодня",
                         candidates=[dict(id=name, capability="speech.asr") for name in ("one", "two")])

    def test_rejects_paths_ineligible_clips_and_non_recognizers(self):
        for change in (dict(recording="../outside"), dict(reference="   "), dict(reference="x" * 501),
                       dict(candidates=[{"id": "other", "capability": "vision.faces"}] * 2),
                       dict(candidates=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.handler.compare_recognizers("ru", self.body | change)
        self.studio.rows.return_value = []
        with self.assertRaises(ValueError):
            self.handler.compare_recognizers("ru", self.body)
        sql, values = self.studio.rows.call_args.args
        self.assertEqual(values, (self.key, "ru"))
        self.assertIn("archived=0", sql)
        self.assertIn("seconds<=30", sql)

    def test_excludes_concurrent_trials(self):
        with self.handler.server.model_trial, self.assertRaisesRegex(ValueError, "уже"):
            self.handler.compare_recognizers("ru", self.body)

    @patch("voice_studio.mod_runtime.registry")
    @patch("voice_studio.mods.benchmark.compare_models")
    def test_returns_transcripts_and_releases_on_failure(self, compare, registry):
        compare.side_effect = [RuntimeError("test"), {"results": []}]
        with self.assertRaises(RuntimeError):
            self.handler.compare_recognizers("ru", self.body)
        self.assertEqual(self.handler.compare_recognizers("ru", self.body), {"results": []})
        compare.assert_called_with(registry.return_value, "speech.asr", self.body["candidates"],
                                   self.path, "Сегодня", language="ru", include_transcript=True)
        self.assertFalse(self.handler.server.model_trial.locked())
