"""The desktop comparison must keep source times, worker failures and coverage visible."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.studio_evidence import differences, evidence, summarize
from tools.studio_replay import isolated_env, sample_tree, submit


def report():
    """Return one synthetic run with a cache hit, incomplete coverage and a timed OCR box."""
    return {"sourceDigest": "a" * 64, "pipeline": {"elapsedMs": 1200, "status": "done", "runId": "run",
            "stages": [{"stage": "scene", "state": "done", "cacheHit": True}]},
            "voiceProfiles": {"profiles": [{"number": 1, "id": "profile-a"}]},
            "segments": [{"text": "sample speech", "startMs": 13, "speakerProfileId": "profile-a"}],
            "sceneEvidence": {"stages": {"apple-vision": "partial"},
                              "frames": [{"timeMs": 57, "text": [{"box": [1, 2], "text": "sample UI"}]}]}}


def test_evidence_preserves_content_changes_and_ignores_workspace_profile_ids():
    """The summary contains hashes instead of transcript text and retains failures."""
    control = report()
    result = summarize(control, [{"event": "whisper_selected", "backend": "cpu", "prompt": "sample"}])
    assert "sample" not in json.dumps(result)
    assert result["workers"]["apple-vision"] == "partial"
    assert result["hits"] == ["scene"]
    changed = report()
    changed["voiceProfiles"]["profiles"][0]["id"] = "local-2"
    changed["segments"][0]["speakerProfileId"] = "local-2"
    assert result["evidence"] == evidence(changed)
    changed["sceneEvidence"]["frames"][0]["text"][0]["box"][0] += 1
    assert result["evidence"]["frames.text"] != evidence(changed)["frames.text"]
    changed["segments"][0]["startMs"] += 1
    assert result["evidence"]["segments"] != evidence(changed)["segments"]
    with pytest.raises(ValueError, match="Different source"):
        differences({"sha256": "a"}, {"sha256": "b"})


@pytest.mark.parametrize("field", ["interfaces", "depthMeasured", "depthPairs"])
def test_scene_coverage_detects_missing_fields_even_if_empty(field):
    """Distinguish a negative observation from a skipped measurement at the same timestamp."""
    control = report()
    frame = control["sceneEvidence"]["frames"][0]
    frame.update(interfaces=[], depthMeasured=False, depthPairs=[])
    before = evidence(control)
    del frame[field]
    after = evidence(control)
    assert before["frames." + field] != after["frames." + field]
    assert before["sceneEvidence"] != after["sceneEvidence"]


def test_scene_evidence_covers_nested_geometry_and_new_observations():
    """Unchanged OCR text must not mask moved panels, elements or other scene changes."""
    control = report()
    scene = control["sceneEvidence"]
    panel = {"box": [1, 2, 3, 4], "elements": [{"box": [2, 3, 1, 1], "text": "private"}]}
    scene["frames"][0]["interfaces"] = [panel]
    before = evidence(control)
    assert "private" not in json.dumps(before)
    scene["ocrMs"] = 100
    assert before == evidence(control)
    for item in (panel, panel["elements"][0]):
        item["box"][0] += 1
        after = evidence(control)
        assert after["frames.interfaces"] != before["frames.interfaces"]
        assert after["sceneEvidence"] != before["sceneEvidence"]
        assert after["frames.text"] == before["frames.text"]
        item["box"][0] -= 1
    scene["uiActivity"] = [{"timeMs": 15}]
    assert evidence(control)["sceneEvidence"] != before["sceneEvidence"]


def test_audit_ignores_only_local_keys_and_preserves_the_report():
    """Runs in distinct workspaces still compare visual evidence and review decisions."""
    control = report()
    audit = {"cacheKey": "a", "inputHashes": {"report": "a", "visual": "x"}, "candidates": []}
    control["dialogueAudit"] = audit
    before = evidence(control)
    assert audit["cacheKey"] == audit["inputHashes"]["report"] == "a"
    audit["cacheKey"] = audit["inputHashes"]["report"] = "b"
    assert evidence(control) == before
    audit["inputHashes"]["visual"] = "y"
    assert evidence(control)["dialogueAudit"] != before["dialogueAudit"]
    audit["inputHashes"]["visual"] = "x"
    audit["candidates"].append({"timeMs": 10})
    assert evidence(control)["dialogueAudit"] != before["dialogueAudit"]


def test_resource_overrides_are_isolated(tmp_path, monkeypatch):
    """Never inherit a test budget accidentally or modify the user's calibration."""
    base = tmp_path / "base"
    (base / "Acceleration/v1").mkdir(parents=True)
    (base / "MediaMods").mkdir()
    (base / "MediaMods/state.json").write_text("{}")
    monkeypatch.setenv("VOICE_CPU_BUDGET", "99")
    for name in ("auto", "limited"):
        root = tmp_path / name
        env = isolated_env(base, root, name)
        assert env.get("VOICE_CPU_BUDGET") == (None if name == "auto" else "4")
        assert Path(env["VOICE_MEDIA_MODS_DIR"]).parent == root
        assert Path(env["AG_MEMORY_BUDGET_DIR"]).parent == root


def test_process_samples_exclude_unrelated_workers():
    """Include workers and grandchildren regardless of process listing order."""
    rows = b"4 3 1024 20.0\n1 0 2048 10\n9 0 16384 500\n3 1 1024 30.0"
    with patch("tools.studio_replay.subprocess.check_output", return_value=rows):
        assert sample_tree(1) == (4, 60)


def test_stopped_stream_cannot_be_reported_as_a_success():
    """A cancelled request ends the replay even if a base layer was delivered."""
    with patch("tools.studio_replay.HTTP.open") as call:
        call.return_value.__enter__.return_value = [b'{"partial":{"phase":"base"}}', b'{"cancelled":true}']
        with pytest.raises(RuntimeError, match="cancelled"):
            submit("http://127.0.0.1:1", b"clip", "full")
