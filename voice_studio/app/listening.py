"""Read local WAV metrics and save listening decisions without copying speech or scripts."""

from contextlib import closing
import json
import re
from stat import S_ISREG
import sys
from uuid import uuid4


HISTORY_LIMIT = 30
KINDS = ("trial", "full", "comparison", "audition")


def _valid_id(key):
    """
    Accept only Studio's lowercase UUID format for job, recording and history keys.
    """
    return isinstance(key, str) and re.fullmatch(r"[0-9a-f]{32}", key) is not None


def _wav_path(studio, key):
    """
    Resolve a regular WAV under the workspace media directory, excluding symlinks.

    Return None if key is invalid or the file has disappeared since the database read.
    """
    if not _valid_id(key) or studio.media.is_symlink():
        return None
    path = studio.media / f"{key}.wav"
    try:
        return path if S_ISREG(path.lstat().st_mode) else None
    except OSError:
        return None


def _available_jobs(db, studio, language, ids):
    """
    Map a bounded batch of eligible job IDs to regular WAV files in the current workspace.
    """
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    jobs = db.execute(f"""SELECT id FROM jobs WHERE language=? AND demo=? AND archived=0
                          AND kind='synthesis' AND status='done' AND id IN ({placeholders})""",
                      (language, int(studio.demo), *ids))
    available = {}
    for row in jobs:
        if path := _wav_path(studio, row["id"]):
            available[row["id"]] = path
    return available


def metrics(studio, language, key):
    """
    Return HTTP status and waveform metrics for a visible recording or finished take.

    An unknown key and a hidden track both return 404. Analysis failures return 422
    without exposing file paths or interfering with ordinary playback.
    """
    if not _valid_id(key):
        return 404, {"error": "Аудио не найдено."}
    with closing(studio.connect()) as db:
        recording = db.execute("SELECT 1 FROM recordings WHERE id=? AND language=? AND archived=0",
                               (key, language)).fetchone()
        if recording:
            path = _wav_path(studio, key)
        else:
            path = _available_jobs(db, studio, language, [key]).get(key)
    if path is None:
        return 404, {"error": "Аудио не найдено."}
    try:
        from voice_studio.audio.listening_metrics import analyze_wav
        return 200, analyze_wav(path)
    except Exception:
        return 422, {"error": "Не удалось проанализировать WAV."}


def _validate(data):
    """
    Reject invalid comparison metadata with ValueError before opening a write transaction.

    Position is a finite, nonnegative playback time in seconds. A null or absent winner
    means that a background save has no new vote.
    """
    if not isinstance(data, dict):
        raise ValueError("Некорректное сравнение.")
    if "remove" in data:
        if set(data) != {"remove"} or not _valid_id(data["remove"]):
            raise ValueError("Некорректный идентификатор сравнения.")
        return
    if set(data) - {"ids", "kind", "winner", "position", "matched"} or data.get("kind") not in KINDS:
        raise ValueError("Некорректное сравнение.")
    ids = data.get("ids")
    if not isinstance(ids, list) or not 2 <= len(ids) <= 16:
        raise ValueError("Выберите от 2 до 16 дублей.")
    if not all(_valid_id(key) for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("Выберите разные дубли.")
    winner = data.get("winner")
    if winner not in (None, "all", "none") and winner not in ids:
        raise ValueError("Выбранный дубль не входит в сравнение.")
    position = data.get("position")
    if type(position) not in (int, float) or not 0 <= position <= sys.float_info.max:
        raise ValueError("Некорректная позиция воспроизведения.")
    if not isinstance(data.get("matched"), bool):
        raise ValueError("Некорректный режим выравнивания громкости.")


def _save(db, scope, data):
    """
    Move a validated group to the front of its language and demo history in this transaction.

    Shuffling a blind round keeps its identity. Store the latest presentation order
    but preserve the previous vote unless the listener explicitly makes another choice.
    """
    ids = data["ids"]
    members = set(ids)
    winner = data.get("winner")
    key = uuid4().hex
    previous = db.execute("SELECT id, ids, winner FROM listening_history WHERE language=? AND demo=? AND kind=?",
                          (*scope, data["kind"]))
    for row in previous:
        if set(json.loads(row["ids"])) == members:
            key = row["id"]
            if winner is None:
                winner = row["winner"]
            break
    # A fresh rowid orders saves even when SQLite timestamps fall in the same millisecond.
    db.execute("""INSERT OR REPLACE INTO listening_history(id, language, demo, ids, kind, winner, position, matched)
                  VALUES(?,?,?,?,?,?,?,?)""",
               (key, *scope, json.dumps(ids), data["kind"], winner, float(data["position"]), data["matched"]))
    db.execute("""DELETE FROM listening_history WHERE rowid IN (
                    SELECT rowid FROM listening_history WHERE language=? AND demo=?
                    ORDER BY rowid DESC LIMIT -1 OFFSET ?)""", (*scope, HISTORY_LIMIT))


def history(studio, language):
    """
    Return newest comparisons first, hiding a whole group if any take is unavailable.

    Recheck the workspace on each read so an archive can be reversed without changing votes.
    """
    with closing(studio.connect()) as db:
        rows = db.execute("""SELECT id, ids, kind, winner, position, matched, created_at AS createdAt
                             FROM listening_history WHERE language=? AND demo=? ORDER BY rowid DESC LIMIT ?""",
                          (language, int(studio.demo), HISTORY_LIMIT))
        groups = []
        ids = set()
        for row in rows:
            item = dict(row)
            item["ids"] = json.loads(item["ids"])
            item["matched"] = bool(item["matched"])
            ids.update(item["ids"])
            groups.append(item)
        visible = set(_available_jobs(db, studio, language, ids))
    return {"items": [group for group in groups if visible.issuperset(group["ids"])]}


def update_history(studio, language, payload):
    """
    Apply one bounded JSON save or removal and return the refreshed history.

    Serialize validation against job deletion and competing votes in the same workspace.
    Invalid groups raise ValueError and never modify files or saved choices.
    """
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Некорректное сравнение.") from exc
    _validate(data)
    scope = (language, int(studio.demo))
    with closing(studio.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if "remove" in data:
            db.execute("DELETE FROM listening_history WHERE language=? AND demo=? AND id=?",
                       (*scope, data["remove"]))
        else:
            if len(_available_jobs(db, studio, language, data["ids"])) != len(data["ids"]):
                raise ValueError("Выберите доступные готовые дубли.")
            _save(db, scope, data)
    return history(studio, language)
