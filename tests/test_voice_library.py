"""Check reversible cleanup and saved voice dependencies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.app.studio import Studio


class VoiceLibraryTests(TestCase):
    def test_archive_keeps_profiles_and_assembly_dependencies(self):
        with TemporaryDirectory() as work:
            studio = Studio(Path(work), demo=True)
            self.addCleanup(studio.worker.shutdown)
            for key in ("profile-take", "base-take", "loose-take"):
                studio.write("INSERT INTO recordings(id,language,text,seconds) VALUES(?,'ru','Проба',1)", (key,))
                (studio.media / f"{key}.wav").write_bytes(b"take")
            version = studio.save_profile("ru", ["profile-take"], name="Голос")
            jobs = [
                ("base", "synthesis", 0, ["base-take"], None),
                ("linked", "synthesis", version, ["profile-take"], "base"),
                ("part", "synthesis", 0, ["base-take"], None),
                ("assembly", "assembly", 0, [{"id": "part", "startMs": 0, "endMs": 200}], None),
                ("loose", "synthesis", 0, ["loose-take"], None),
            ]
            for key, kind, profile, refs, baseline in jobs:
                studio.write("""INSERT INTO jobs(id,kind,model,status,language,text,refs,demo,profile,baseline_id)
                                VALUES(?,?,'qwen','done','ru','Проба',?,1,?,?)""",
                             (key, kind, json.dumps(refs), profile, baseline))
            archived = {"recordings": ["loose-take"], "results": ["loose"]}
            self.assertEqual(studio.archive_voice_library("ru", "archive"), archived)
            self.assertEqual(studio.archive_voice_library("ru", "archive"), {"recordings": [], "results": []})
            self.assertTrue((studio.media / "loose-take.wav").exists())
            self.assertEqual(studio.state("ru")["voiceArchive"], {"recordings": 1, "results": 1})
            self.assertEqual({row["id"] for row in studio.state("ru")["jobs"]}, {"base", "part", "linked", "assembly"})
            with self.assertRaises(ValueError):
                studio.references("ru", ["loose-take"])
            self.assertEqual(studio.archive_voice_library("ru", "restore"), archived)
            self.assertEqual(studio.references("ru", ["loose-take"])[0]["id"], "loose-take")
            self.assertEqual(studio.state("ru")["voiceArchive"], {"recordings": 0, "results": 0})
