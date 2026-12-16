"""Keep a bounded set of synthetic Russian prompts separate from human recordings."""

from contextlib import closing
from hashlib import file_digest, sha256
from io import BytesIO
import logging
from pathlib import Path
import re
import sqlite3
import subprocess
from time import monotonic
import wave

from voice_studio.mods import ModError
from voice_studio.synthesis.speech_metrics import speaker_cosine

LIMIT = 6
MAX_BYTES = 600_000
ERRORS = (OSError, sqlite3.Error, ValueError, TypeError, EOFError, wave.Error, ModError, subprocess.SubprocessError)


def initialize(db):
    """Attach the prompt history to this workspace and honor deletion of saved profiles."""
    db.execute("""CREATE TABLE IF NOT EXISTS russian_prompts (
        identity TEXT NOT NULL, phrase TEXT NOT NULL, transcript TEXT NOT NULL,
        source_hash TEXT NOT NULL, digest TEXT NOT NULL, audio BLOB NOT NULL,
        quality REAL NOT NULL, cosine REAL NOT NULL, band_error REAL NOT NULL,
        PRIMARY KEY(identity, phrase))""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS delete_profile_prompts AFTER DELETE ON profiles
        BEGIN DELETE FROM russian_prompts WHERE identity='saved:' || OLD.version; END""")


def phrase_key(text):
    """Deduplicate equivalent readings even when punctuation or stress marks differ."""
    words = re.findall(r"\w+", text.casefold().replace("ё", "е").replace("\u0301", ""))
    return sha256(" ".join(words).encode()).hexdigest()


def valid_clip(audio):
    """Only keep complete dry 24 kHz mono PCM takes between two and twelve seconds."""
    if not 0 < len(audio) <= MAX_BYTES:
        return False
    with wave.open(BytesIO(audio)) as stream:
        frames = stream.getnframes()
        return ((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 24000)
                and 48000 <= frames <= 288000 and len(stream.readframes(frames)) == frames * 2)


def bindings(cues, references):
    """Prefer a saved version or an unambiguous source identity. Never persist speaker numbers."""
    identities = {}
    for cue in cues:
        identities.setdefault(cue["speaker"], set()).add(cue.get("voiceProfileId"))
    result = {}
    for speaker, ids in identities.items():
        ref = references[speaker]
        if ref.get("accentStyle") == "anime":
            # This style is judged after an explicit pitch shift, unlike the stored raw WAV.
            continue
        try:
            with Path(ref["path"]).open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        except OSError:
            continue
        if version := ref.get("profileVersion"):
            key = f"saved:{version}"
        elif ids == {None}:
            key = "audio:" + digest
        elif len(ids) == 1 and re.fullmatch("[a-f0-9]{32}", next(iter(ids)) or ""):
            key = "source:" + next(iter(ids))
        else:
            continue
        result[speaker] = (key, digest)
    return result


class RussianReferences:
    """Snapshot prior prompts per export and publish qualified originals after success."""

    def __init__(self, connect):
        self.connect = connect
        self.keys = {}
        self.pending = {}

    def prepare(self, cues, references, staging, deadline):
        """Materialize one verified prompt per speaker in the disposable job directory."""
        self.pending.clear()
        self.keys = bindings(cues, references)
        prompts = {}
        for speaker, (key, digest) in self.keys.items():
            source = references[speaker]
            try:
                with closing(self.connect()) as db:
                    rows = db.execute("""SELECT transcript,source_hash,digest,audio FROM russian_prompts
                        WHERE identity=? AND length(audio)<=? ORDER BY quality DESC, phrase LIMIT ?""",
                                      (key, MAX_BYTES, LIMIT)).fetchall()
                for text, original_hash, checksum, audio in rows:
                    if not text or sha256(audio).hexdigest() != checksum or not valid_clip(audio):
                        continue
                    path = staging / f"prior-{speaker}.wav"
                    path.write_bytes(audio)
                    # Source-scoped identities may now use different clean dialogue spans.
                    if original_hash != digest:
                        similarity = speaker_cosine(Path(source["path"]), path, deadline=deadline)
                        if not .50 <= similarity <= 1:
                            continue
                    prompts[speaker] = {**source, "path": str(path), "text": text,
                                        "russianProfileReference": True, "fallback": source}
                    break
            except ERRORS as error:
                logging.info("Russian reference unavailable (%s)", type(error).__name__)
        return prompts

    def standalone(self, source, raw, text, folder, deadline):
        """Check a standalone baseline against its saved voice when there is no video clock."""
        from voice_studio.synthesis import dub_take_selection as rank

        try:
            if not rank.available() or raw.stat().st_size > MAX_BYTES or not valid_clip(raw.read_bytes()):
                return
            with wave.open(str(source["path"])) as original:
                duration = min(18000, original.getnframes() * 1000 // original.getframerate())
            with wave.open(str(raw)) as audio:
                take = rank.Take((audio.readframes(audio.getnframes()),), b"", 0, False)
            end = min(deadline or float("inf"), monotonic() + 45)
            row, = rank.evaluate(folder, Path(source["path"]), (0, duration), [take], end)
            self.retain(1, source, raw, text, rank.measure(text, row), end)
        except ERRORS + (LookupError,):
            logging.info("Standalone Russian reference could not be verified")

    def consider(self, cue, source, raw, selection, deadline):
        """Only unmodified winners of a complete ranking can enter the profile."""
        from voice_studio.synthesis.omni_dub import spoken

        speaker = cue["speaker"]
        if (speaker not in self.keys or selection.get("status") != "ranked" or selection.get("needsReview", True)
                or "tempo" in cue or cue.get("pitchSemitones") or cue.get("dubLanguage") != "ru"):
            return
        best = selection["candidates"][selection["selected"] - 1]
        self.retain(speaker, source, raw, spoken(cue), best, deadline)

    def retain(self, speaker, source, raw, text, best, deadline):
        """Recheck the untrimmed WAV with Whisper and the original speaker encoder."""
        from voice_studio.synthesis.omni_dub import verify_reference

        if speaker not in self.keys:
            return
        words = re.findall(r"[а-яё]+", text.casefold().replace("\u0301", ""))
        if (not 4 <= len(words) <= 24 or best["wordErrorRate"] or best.get("whisperErrorRate")
                or not .50 <= best["speakerCosine"] <= 1 or not 0 <= best["bandErrorDb"] <= 4):
            return
        key, digest = self.keys[speaker]
        group = self.pending.setdefault(key, {})
        phrase = phrase_key(text)
        score = best["quality"]
        if phrase in group and group[phrase][0] >= score:
            return
        if len(group) >= LIMIT and score <= min(row[0] for row in group.values()):
            return
        try:
            if raw.stat().st_size > MAX_BYTES:
                return
            audio = raw.read_bytes()
            if not valid_clip(audio) or not verify_reference(source, raw, text, deadline):
                return
        except ERRORS as error:
            logging.info("Russian sample skipped (%s)", type(error).__name__)
            return
        group[phrase] = (score, text, digest, sha256(audio).hexdigest(), audio, best["speakerCosine"], best["bandErrorDb"])
        if len(group) > LIMIT:
            del group[min(group, key=lambda p: group[p][0])]

    def publish(self):
        """Merge without downgrading an existing phrase or reviving a deleted character."""
        if not any(self.pending.values()):
            return
        try:
            with closing(self.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                for key, group in self.pending.items():
                    if key.startswith("saved:") and not db.execute(
                            "SELECT 1 FROM profiles WHERE version=?", (key[6:],)).fetchone():
                        continue
                    for phrase, record in group.items():
                        db.execute("""INSERT INTO russian_prompts
                            (identity,phrase,quality,transcript,source_hash,digest,audio,cosine,band_error)
                            VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(identity,phrase) DO UPDATE SET
                            quality=excluded.quality, transcript=excluded.transcript, source_hash=excluded.source_hash,
                            digest=excluded.digest, audio=excluded.audio, cosine=excluded.cosine,
                            band_error=excluded.band_error WHERE excluded.quality > russian_prompts.quality""",
                                   (key, phrase, *record))
                    db.execute("""DELETE FROM russian_prompts WHERE rowid IN
                        (SELECT rowid FROM russian_prompts WHERE identity=? ORDER BY quality DESC, phrase LIMIT -1 OFFSET ?)""",
                               (key, LIMIT))
        except sqlite3.Error as error:
            logging.warning("Russian references not saved (%s)", type(error).__name__)
        finally:
            self.pending.clear()
