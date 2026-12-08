"""The human-approved batch writes exactly once and supports a single revision-checked undo."""

from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.app.transcript_editor import RevisionConflict, TranscriptEditor


class TranscriptReviewBatchTests(TestCase):
    def test_commit_undo_and_conflicts_cover_the_entire_batch(self):
        folder = self.enterContext(TemporaryDirectory())

        def connect():
            db = sqlite3.connect(Path(folder) / "review.sqlite")
            db.row_factory = sqlite3.Row
            return db

        store = TranscriptEditor(connect)
        material = store.create("ru", "Сцена", [
            {"startMs": 0, "endMs": 1500, "text": "Было раз."},
            {"startMs": 1500, "endMs": 3000, "text": "Было два.", "speaker": 2},
        ])
        metadata = {"id": material["id"], "revision": material["revision"]}
        edits = [
            {"startMs": 0, "before": "Было раз.", "text": "Стало раз."},
            {"startMs": 1500, "before": "Было два.", "text": "Стало два."},
        ]
        with self.assertRaises(RevisionConflict):
            store.patch("ru", {**metadata, "edits": [edits[0], {**edits[1], "before": "Устарело."}]})
        unchanged = store.get("ru", material["id"])
        self.assertEqual((unchanged["revision"], unchanged["segments"]), (1, material["segments"]))
        batch = store.patch("ru", {**metadata, "edits": edits})
        self.assertEqual(batch["revision"], 2)
        self.assertEqual([cue["text"] for cue in batch["segments"]], ["Стало раз.", "Стало два."])
        self.assertIn("Стало два.", batch["srt"])
        with self.assertRaises(RevisionConflict):
            store.patch("ru", {**metadata, "edits": edits})
        undo = [{"startMs": edit["startMs"], "before": edit["text"], "text": edit["before"]} for edit in edits]
        restored = store.patch("ru", {**metadata, "revision": 2, "edits": undo})
        self.assertEqual((restored["revision"], restored["segments"]), (3, material["segments"]))
        self.assertEqual(restored["srt"], material["srt"])
