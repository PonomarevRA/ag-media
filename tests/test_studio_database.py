"""Exercise Studio startup against old and interrupted workspaces."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

from voice_studio.app.studio import Studio
from voice_studio.app.studio_database import initialize_database
from voice_studio.synthesis import russian_references


class StudioDatabaseTests(TestCase):
    def setUp(self):
        """
        Keep the real database on disk across restarts without an external tracker.
        """
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.tracking = self.enterContext(patch("voice_studio.app.studio.Tracking")).return_value

    def reopen(self):
        """
        Open the same workspace and return its facade for database operations only.
        """
        studio = Studio(self.root, demo=True)
        studio.worker.shutdown()
        return studio

    def test_upgrade_preserves_legacy_data_and_new_fields_on_reopen(self):
        """
        Add missing columns and the clone index without resetting existing values.
        """
        with closing(sqlite3.connect(self.root / "studio.db")) as db:
            db.executescript("""
                CREATE TABLE recordings (id TEXT PRIMARY KEY, language TEXT, text TEXT, seconds REAL, created TEXT);
                CREATE TABLE profiles (version INTEGER PRIMARY KEY, language TEXT, refs TEXT, created TEXT);
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, kind TEXT, model TEXT, status TEXT, language TEXT, text TEXT,
                    refs TEXT, demo INTEGER, run_id TEXT, seconds REAL, score INTEGER, error TEXT,
                    profile INTEGER, created TEXT, seed INTEGER
                );
                INSERT INTO recordings(id, language, text) VALUES('take', 'ru', 'Фраза');
                INSERT INTO profiles(version, language, refs) VALUES(7, 'ru', '["take"]');
                INSERT INTO jobs(id, status, seed) VALUES('job', 'done', 42);
            """)

        studio = self.reopen()
        take, = studio.references("ru", ["take"])
        self.assertEqual((take["text"], take["prompt_number"], take["reference_prompt"]), ("Фраза", None, None))
        profile, = studio.rows("SELECT refs, name, reference_report FROM profiles WHERE version=7")
        self.assertEqual(profile, {"refs": '["take"]', "name": "", "reference_report": None})
        studio.write("UPDATE jobs SET clone_control='verified', archived=1 WHERE id='job'")

        reopened = self.reopen()
        job, = reopened.rows("SELECT seed, checkpoint_id, clone_control, archived FROM jobs")
        self.assertEqual(job, {"seed": 42, "checkpoint_id": None, "clone_control": "verified", "archived": 1})
        indexes = reopened.rows("PRAGMA index_list(jobs)")
        self.assertIn("clone_controls", [row["name"] for row in indexes if row["partial"]])

    def test_profile_deletion_removes_only_its_saved_prompts(self):
        """
        The trigger installed at startup must leave unrelated voice history intact.
        """
        studio = self.reopen()
        studio.write("INSERT INTO profiles(version) VALUES(1), (2)")
        studio.write("""
            INSERT INTO russian_prompts(identity, phrase, transcript, source_hash, digest,
                                        audio, quality, cosine, band_error)
            SELECT 'saved:' || version, 'word', 'Word', 'source', 'hash', X'00', 1, 1, 0
            FROM profiles
        """)
        studio.write("DELETE FROM profiles WHERE version=1")
        self.assertEqual(studio.rows("SELECT identity FROM russian_prompts"), [{"identity": "saved:2"}])

    def test_restart_fails_active_jobs_once_across_demo_and_live_history(self):
        """
        Interrupt each pending run while preserving terminal results and their errors.
        """
        studio = self.reopen()
        studio.write("""
            INSERT INTO jobs(id, status, run_id, demo, error) VALUES
                ('a', 'queued', NULL, 1, NULL), ('b', 'running', 'live', 0, NULL),
                ('c', 'done', 'complete', 1, NULL), ('d', 'failed', 'old', 0, 'original')
        """)

        self.reopen()
        reopened = self.reopen()
        self.assertCountEqual(self.tracking.interrupt.call_args_list, [call(None), call("live")])
        interrupted = {"status": "failed", "error": "Работа прервана при перезапуске."}
        self.assertEqual(reopened.rows("SELECT status, error FROM jobs ORDER BY id"), [
            interrupted, interrupted, {"status": "done", "error": None}, {"status": "failed", "error": "original"}
        ])

    def test_tracker_failure_closes_connection_and_leaves_job_for_retry(self):
        """
        A failed notification must not hide an unfinished run from the next startup.
        """
        studio = self.reopen()
        studio.write("INSERT INTO jobs(id, status, run_id) VALUES('job', 'running', 'run')")
        db = studio.connect()
        self.tracking.interrupt.side_effect = RuntimeError("tracker unavailable")
        with self.assertRaisesRegex(RuntimeError, "tracker unavailable"):
            initialize_database(
                lambda: db,
                initialize_prompts=russian_references.initialize,
                interrupt=self.tracking.interrupt,
            )

        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
        self.assertEqual(studio.rows("SELECT status FROM jobs"), [{"status": "running"}])

        self.tracking.interrupt.side_effect = None
        self.assertEqual(self.reopen().rows("SELECT status FROM jobs"), [{"status": "failed"}])
        self.assertEqual(self.tracking.interrupt.call_args_list, [call("run"), call("run")])
