"""Prepare the local voice workspace schema and recover interrupted jobs at startup."""

from contextlib import closing

_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
  id TEXT PRIMARY KEY, language TEXT, text TEXT, seconds REAL,
  prompt_number INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT, model TEXT, status TEXT, language TEXT, text TEXT,
  refs TEXT, demo INTEGER, run_id TEXT, seconds REAL, score INTEGER, error TEXT,
  profile INTEGER, checkpoint_id TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS profiles (
  version INTEGER PRIMARY KEY AUTOINCREMENT, language TEXT, refs TEXT,
  created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS checkpoints (
  id TEXT PRIMARY KEY, model TEXT, language TEXT, profile INTEGER, path TEXT, config TEXT
);
CREATE TABLE IF NOT EXISTS listening_history (
  id TEXT PRIMARY KEY, language TEXT NOT NULL, demo INTEGER NOT NULL,
  ids TEXT NOT NULL, kind TEXT NOT NULL, winner TEXT,
  position REAL NOT NULL, matched INTEGER NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
"""

# Keep the historical ALTER order so old and new workspaces retain their column layout.
_COLUMN_UPGRADES = {
    "recordings": {
        "prompt_number": "INTEGER",
        "evaluation_only": "INTEGER NOT NULL DEFAULT 0",
        "reference_prompt": "TEXT",
        "archived": "INTEGER NOT NULL DEFAULT 0",
    },
    "profiles": {
        "reference_report": "TEXT",
        "name": "TEXT NOT NULL DEFAULT ''",
    },
    "jobs": {
        "checkpoint_id": "TEXT",
        "archived": "INTEGER NOT NULL DEFAULT 0",
        "comparison_id": "TEXT",
        "seed": "INTEGER",
        "word_error_rate": "REAL",
        "speaker_cosine": "REAL",
        "variant": "TEXT",
        "baseline_id": "TEXT",
        "comparison_start": "INTEGER",
        "retry_focus": "INTEGER",
        "retry_stress": "INTEGER",
        "batch_id": "TEXT",
        "accent_mode": "TEXT",
        "speaker_encoder": "TEXT",
        "delivery_comparison": "TEXT",
        "voice_sequence": "TEXT",
        "clone_check": "TEXT",
        "clone_control": "TEXT",
        "clone_revision": "TEXT",
        "external_tts": "TEXT",
        "external_quality": "TEXT",
        "spoken_text": "TEXT",
    },
}


def _upgrade_columns(db):
    """
    Add missing columns without rewriting existing values.

    Args:
        db: Open SQLite connection with named rows.

    Raises:
        sqlite3.Error: A table could not be inspected or altered.
    """
    # SQL identifiers and definitions come only from the fixed migration list above.
    for table, upgrades in _COLUMN_UPGRADES.items():
        existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
        for name, definition in upgrades.items():
            if name not in existing:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def initialize_database(connect, *, initialize_prompts, interrupt):
    """
    Prepare the Studio schema and mark unfinished jobs as failed before new work starts.

    The caller must own the workspace exclusively. Recovery covers both demo and live
    jobs because neither queue survives a process restart. Exceptions from interrupt
    propagate before the job status update, allowing a later startup to retry.

    Args:
        connect: Open a new SQLite connection with named rows. This function closes it.
        initialize_prompts: Install prompt history and its profile deletion trigger
            on the same connection once the profiles table is ready.
        interrupt: Notify tracking for each queued or running job in either mode.
            The run ID can be None if tracking had not started.

    Raises:
        sqlite3.Error: Opening, upgrading or updating the database failed.
    """
    with closing(connect()) as db, db:
        db.executescript(_BASE_SCHEMA)
        _upgrade_columns(db)
        db.execute("CREATE INDEX IF NOT EXISTS clone_controls ON jobs(clone_control) WHERE clone_control IS NOT NULL")
        initialize_prompts(db)

        # Notify tracking before changing the statuses used to identify interrupted runs.
        for row in db.execute("SELECT run_id FROM jobs WHERE status IN ('queued', 'running')"):
            interrupt(row["run_id"])
        db.execute("""UPDATE jobs SET status='failed', error='Работа прервана при перезапуске.'
                      WHERE status IN ('queued', 'running')""")
