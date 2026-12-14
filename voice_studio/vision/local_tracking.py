"""Persist the Studio subset of experiment records in workspaces without MLflow."""
from contextlib import closing
import sqlite3
from types import SimpleNamespace
from uuid import uuid4


class LocalTracking:
    """One local experiment per workspace, one append-only history of values."""

    def __init__(self, path):
        """Keep this store separate from all MLflow databases."""
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS events (run TEXT, kind TEXT, name TEXT, value TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS run_events ON events(run, kind)")

    def record(self, run_id, kind, key, value):
        """Commit a complete observation independently of worker thread lifetime."""
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute("INSERT INTO events VALUES(?,?,?,?)", (run_id, kind, key, str(value)))

    def create_run(self, experiment, tags):
        """Create a stable job ID before the first parameter is logged."""
        run_id = uuid4().hex
        self.record(run_id, "status", experiment, "RUNNING")
        for key, value in tags.items():
            self.set_tag(run_id, key, value)
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id))

    def get_run(self, run_id):
        """Return the most recent listener choices after a restart."""
        with closing(sqlite3.connect(self.path)) as db:
            tags = dict(db.execute("SELECT name,value FROM events WHERE run=? AND kind='tag' ORDER BY rowid",
                                   (run_id,)))
        return SimpleNamespace(data=SimpleNamespace(tags=tags))

    def set_tag(self, run_id, key, value):
        """Retain listener choices and automatic scoring metadata."""
        self.record(run_id, "tag", key, value)

    def log_param(self, run_id, key, value):
        """Record a generation parameter."""
        self.record(run_id, "parameter", key, value)

    def log_metric(self, run_id, key, value):
        """Record a measured score or duration."""
        self.record(run_id, "metric", key, value)

    def set_terminated(self, run_id, status):
        """Record a completed or interrupted execution."""
        self.record(run_id, "status", "end", status)
