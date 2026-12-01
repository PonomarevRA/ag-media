"""Archive loose voice material without breaking saved profiles or comparisons."""

import json


def linked_ids(value):
    """Read both simple references and the interval references in an assembly."""
    return {item.get("id") if isinstance(item, dict) else item for item in json.loads(value or "[]")}


def library_counts(db, language, demo):
    """Return the number of recoverable entries in the language's archive."""
    recordings = db.execute("SELECT count(*) FROM recordings WHERE language=? AND archived=1", (language,))
    jobs = db.execute("SELECT count(*) FROM jobs WHERE language=? AND demo=? AND archived=1", (language, demo))
    return {"recordings": recordings.fetchone()[0], "results": jobs.fetchone()[0]}


def loose_items(db, language, demo):
    """Find work without a profile after retaining dependencies of visible work."""
    jobs = {row["id"]: row for row in db.execute("SELECT * FROM jobs WHERE archived=0")}
    auto_jobs = {row[0] for row in db.execute("SELECT job_id FROM auto_attempts")}
    loose_jobs = {key for key, row in jobs.items() if row["language"] == language and row["demo"] == demo
                  and row["kind"] == "synthesis" and row["status"] in ("done", "failed")
                  and not row["profile"] and key not in auto_jobs}
    keep = list(set(jobs) - loose_jobs)
    for key in keep:
        row = jobs[key]
        dependencies = linked_ids(row["refs"]) | {row["baseline_id"]}
        linked = loose_jobs.intersection(dependencies)
        loose_jobs.difference_update(linked)
        keep.extend(sorted(linked))
    protected = set()
    for row in db.execute("SELECT refs FROM profiles"):
        protected.update(json.loads(row["refs"]))
    for row in db.execute("SELECT refs, original_id FROM auto_runs"):
        protected.update(json.loads(row["refs"]))
        protected.add(row["original_id"])
    for key in keep:
        row = jobs[key]
        protected.update(linked_ids(row["refs"]))
        protected.add(row["comparison_id"])
    loose_recordings = {row["id"] for row in db.execute(
        "SELECT id FROM recordings WHERE language=? AND archived=0", (language,)) if row["id"] not in protected}
    return loose_recordings, loose_jobs


def update_library(db, language, demo, action):
    """Archive loose entries or restore the language's archive in one transaction."""
    if action == "archive":
        recordings, jobs = loose_items(db, language, demo)
        db.executemany("UPDATE recordings SET archived=1 WHERE id=?", [(key,) for key in recordings])
        db.executemany("UPDATE jobs SET archived=1 WHERE id=?", [(key,) for key in jobs])
    elif action == "restore":
        recordings = [row[0] for row in db.execute("SELECT id FROM recordings WHERE language=? AND archived=1", (language,))]
        jobs = [row[0] for row in db.execute("SELECT id FROM jobs WHERE language=? AND demo=? AND archived=1", (language, demo))]
        db.executemany("UPDATE recordings SET archived=0 WHERE id=?", [(key,) for key in recordings])
        db.executemany("UPDATE jobs SET archived=0 WHERE id=?", [(key,) for key in jobs])
    else:
        raise ValueError("Неизвестное действие с библиотекой.")
    return {"recordings": sorted(recordings), "results": sorted(jobs)}
