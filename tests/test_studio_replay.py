"""Exercise the public AppKit replay contract without launching a desktop or loading media."""

from contextlib import contextmanager
from copy import deepcopy
import io
import json
import plistlib
from unittest.mock import patch

import pytest

from tools import studio_replay as replay


@pytest.fixture
def app(tmp_path):
    """Build only the release manifests consumed by replay, with no private SDK or local overlay."""
    bundle = tmp_path / "Studio.app"
    resources = bundle / "Contents/Resources"
    resources.mkdir(parents=True)
    manifest = {"appId": "ag-media-studio", "bundleId": "studio.test", "version": "1.2.3"}
    (resources / "desktop-product.json").write_text(json.dumps(manifest))
    info = {"CFBundleShortVersionString": manifest["version"], "CFBundleIdentifier": manifest["bundleId"]}
    (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    return bundle


@pytest.fixture
def clip(tmp_path):
    """Use a dummy upload with a stable digest and an uncalibrated workspace."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"clip")
    return path


def reply(enabled, backend):
    """Return a fresh response body for each call to the settings API."""
    return io.BytesIO(json.dumps({"enabled": enabled, "backend": backend}).encode())


@pytest.fixture
def desktop(monkeypatch):
    """Keep real event parsing and evidence hashing around a simulated desktop and two samples."""
    host = {"origin": "http://127.0.0.1:12345", "hostPid": 123}
    state = {"phases": []}

    @contextmanager
    def start(app, root, env):
        """Remember the disposable root and child environment for assertions."""
        state.update(root=root, env=env)
        (root / "events").write_text('{"event":"graph_phase","backend":"startup"}\n')
        yield host

    def submit(origin, raw, mode):
        """Append one run's events to the shared log and return a minimal successful analysis."""
        assert origin == host["origin"] and raw == b"clip"
        with (state["root"] / "events").open("a") as stream:
            for backend in state["phases"].pop(0):
                row = {"event": "graph_phase", "phase": "geometry", "backend": backend,
                       "parallel": True, "elapsed_us": 14, "private": "never-print"}
                print(json.dumps(row), file=stream)
        report = {"pipeline": {"elapsedMs": 2000, "stages": [{"stage": "scene", "state": "done"}]},
                  "sceneEvidence": {"stages": {"ocr": "done"}}, "text": "never-print"}
        return report, 0.5, 2.1

    @contextmanager
    def monitor(pid):
        """Use process tree CPU percentages greater than a single core."""
        assert pid == host["hostPid"]
        yield [(80, 250), (64, 150)]

    monkeypatch.setattr(replay, "desktop", start)
    monkeypatch.setattr(replay, "submit", submit)
    monkeypatch.setattr(replay, "monitor", monitor)
    return state


@pytest.mark.parametrize("backend,actual", [("open", "ag-container-open"), ("local", "local")])
def test_public_replay_checks_api_and_each_run(app, clip, desktop, monkeypatch, backend, actual):
    """Only the chosen workspace may change, with cache and budget events kept distinct per run."""
    monkeypatch.setenv("AG_CONTAINER_SDK", "/unwanted")
    monkeypatch.setenv("AG_MEDIA_GRAPH_BACKEND", "resident")
    desktop["phases"] = [["budget", actual], []]
    enabled = backend == "open"
    with patch.object(replay.HTTP, "open", side_effect=[reply(enabled, backend) for _ in range(3)]) as call:
        result = replay.measure(app, clip, "auto", ["full", "repeat"], clip.parent, backend=backend)
    assert result["version"] == "1.2.3"
    assert result["revision"] is None and result["sdk"] is None
    assert result["backend"] == backend
    assert "AG_CONTAINER_SDK" not in desktop["env"]
    assert "AG_MEDIA_GRAPH_BACKEND" not in desktop["env"]
    assert not desktop["root"].exists()
    assert call.call_count == 3
    post = call.call_args_list[0].args[0]
    assert post.full_url == "http://127.0.0.1:12345/api/ag-container"
    assert post.get_method() == "POST"
    assert json.loads(post.data) == {"enabled": enabled}
    assert post.get_header("Origin") == "http://127.0.0.1:12345"
    assert post.get_header("X-voice-studio") == "1"
    assert post.get_header("Content-type") == "application/json"
    assert all(c.args[0] == post.full_url for c in call.call_args_list[1:])
    full, repeat = result["runs"]
    assert [phase["backend"] for phase in full["graphPhases"]] == ["budget", actual]
    assert full["backendVerified"] is True and full["settings"] == {"enabled": enabled, "backend": backend}
    assert repeat["graphPhases"] == [] and repeat["backendVerified"] is None
    assert full["treePeakMiB"] == 80 and full["sampleCPU"] == 200 and full["peakCPU"] == 250
    assert full["samples"] == 2 and "never-print" not in json.dumps(result)


def test_local_build_legacy_call_does_not_require_settings_api(app, clip, desktop):
    """The old positional signature, overlay revisions and private full report are still supported."""
    build = app / "Contents/Resources/local-build.json"
    build.write_text(json.dumps({"studioRevision": "a" * 40, "sdkRevision": "b" * 40}))
    target = clip.parent / "raw.json"
    desktop["phases"] = [["ag-container-resident"]]
    with patch.object(replay.HTTP, "open") as call:
        result = replay.measure(app, clip, "limited", ["full"], clip.parent, target)
    call.assert_not_called()
    assert (result["revision"], result["sdk"]) == ("a" * 40, "b" * 40)
    assert json.loads(target.read_text())["text"] == "never-print"
    assert target.stat().st_mode & 0o777 == 0o600
    assert "never-print" not in json.dumps(result)


def test_public_backend_rejects_private_sdk_or_wrong_manifest(app, clip, desktop):
    """An absent local marker alone cannot qualify a public bundle."""
    sdk = app / "Contents/Resources/studio/ag_container"
    sdk.mkdir(parents=True)
    with pytest.raises(ValueError, match="SDK"):
        replay.measure(app, clip, "auto", ["full"], clip.parent, backend="open")
    sdk.rmdir()
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleShortVersionString": "2"}))
    with pytest.raises(ValueError, match="identity"):
        replay.measure(app, clip, "auto", ["full"], clip.parent, backend="open")
    assert "root" not in desktop


@pytest.mark.parametrize("enabled,backend", [(True, "local"), (False, "open"), (1, "open")])
def test_wrong_setting_stops_before_upload(app, clip, desktop, enabled, backend):
    """The enabled flag is boolean and the configured backend must agree before any media is sent."""
    with patch.object(replay.HTTP, "open", return_value=reply(enabled, backend)):
        with pytest.raises(RuntimeError, match="backend"):
            replay.measure(app, clip, "auto", ["full"], clip.parent, backend="open")


@pytest.mark.parametrize("phases,reported,verified", [
    (["ag-container-open-cache"], "open", True),
    (["ag-container-open", "local"], "open", False),
    (["ag-container-open"], "local", False),
    (["budget"], "open", None),
    ([], "open", None),
])
def test_cli_keeps_unverified_backend_evidence(app, clip, desktop, monkeypatch, capsys, phases, reported, verified):
    """Never claim a full open run on fallback, missing planner decisions or a changed setting."""
    desktop["phases"] = [phases]
    monkeypatch.setattr("sys.argv", ["replay", str(app), str(clip), "--base", str(clip.parent), "--backend", "open"])
    with patch.object(replay.HTTP, "open", side_effect=[reply(True, "open"), reply(True, reported)]):
        if verified:
            replay.main()
        else:
            with pytest.raises(SystemExit) as error:
                replay.main()
            assert error.value.code == 1
    run = json.loads(capsys.readouterr().out)["runs"][0]
    assert run["backendVerified"] is verified
    assert [p["backend"] for p in run["graphPhases"]] == phases
    assert run["settings"]["backend"] == reported


def test_compare_detects_late_changes_and_reports_every_pair(app, clip, desktop, monkeypatch, capsys):
    """Content mismatches and changed worker or stage states on reruns must fail the CLI."""
    desktop["phases"] = [[] for _ in range(8)]
    previous = replay.measure(app, clip, "auto", list(replay.RUNS), clip.parent)
    previous["runs"][1]["evidence"].pop("text")
    previous["runs"][2]["workers"]["ocr"] = "partial"
    previous["runs"][3]["stages"]["scene"] = "skipped"
    path = clip.parent / "control.json"
    path.write_text(json.dumps(previous))
    monkeypatch.setattr("sys.argv", ["replay", str(app), str(clip), "--base", str(clip.parent),
                                     "--sequence", "--compare", str(path)])
    with pytest.raises(SystemExit) as error:
        replay.main()
    assert error.value.code == 1
    comparison = json.loads(capsys.readouterr().out)["comparison"]
    assert not comparison["qualityMatch"]
    assert comparison["changed"] == ["text"]
    assert not comparison["stagesMatch"] and not comparison["workersMatch"]
    assert [row["mode"] for row in comparison["runs"]] == list(replay.RUNS)
    assert comparison["runs"][0]["qualityMatch"]
    assert comparison["runs"][1]["changed"] == ["text"]
    assert comparison["runs"][1]["matchedFields"] == comparison["runs"][1]["totalFields"] - 1
    assert not comparison["runs"][2]["workersMatch"]
    assert not comparison["runs"][3]["stagesMatch"]


def test_compare_checks_run_identity_and_keeps_timing_deltas(app, clip, desktop):
    """Compare every corresponding mode on the same bytes, retaining legacy cold-run deltas."""
    desktop["phases"] = [[], []]
    control = replay.measure(app, clip, "auto", ["full", "repeat"], clip.parent)
    candidate = deepcopy(control)
    candidate["runs"][0].update(wall=1.5, treePeakMiB=70, sampleCPU=210)
    comparison = replay.compare_runs(control, candidate)
    assert comparison["qualityMatch"]
    assert comparison["passed"]
    assert comparison["wallDelta"] == -0.6 and comparison["rssDeltaMiB"] == -10
    assert comparison["runs"][0]["cpuDelta"] == 10
    candidate["runs"][1]["mode"] = "selected"
    with pytest.raises(ValueError, match="sequence"):
        replay.compare_runs(control, candidate)
    candidate["runs"].pop()
    with pytest.raises(ValueError, match="sequence"):
        replay.compare_runs(control, candidate)
    candidate["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Different source"):
        replay.compare_runs(control, candidate)


@pytest.mark.parametrize("verified", [None, False])
def test_invalid_control_cannot_qualify_matching_content(app, clip, desktop, verified):
    """A previous fallback or inconclusive planner result does not qualify a speed comparison."""
    desktop["phases"] = [[]]
    candidate = replay.measure(app, clip, "auto", ["full"], clip.parent)
    control = deepcopy(candidate)
    control["backend"] = "open"
    control["runs"][0]["backendVerified"] = verified
    result = replay.compare_runs(control, candidate)
    assert result["qualityMatch"]
    assert not result["passed"] and not result["runs"][0]["controlValid"]
    control["runs"][0]["failed"] = ["scene"]
    assert not replay.compare_runs(control, candidate)["qualityMatch"]
