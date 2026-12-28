"""Keep HTTP, streaming progress and the agent run registry consistent at commit."""

from contextlib import nullcontext
from io import BytesIO
import json
from socket import socketpair
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from voice_studio.app.server import Handler
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.core.analysis_runs import AnalysisRuns
from voice_studio.core import voice_registry_lock as locks


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("when", ["upload", "recover", "write", "disconnect", "failed"])
def test_commit_boundary(tmp_path, stream, when):
    """Inject a stop at each boundary and compare the client reply to the stored status."""
    registry = AnalysisRuns()
    transcripts = Mock()
    path = tmp_path / "clip"
    path.write_bytes(b"fixture")
    handler = Mock(wfile=BytesIO())
    handler.server = SimpleNamespace(studio=SimpleNamespace(root=tmp_path, transcripts=transcripts),
                                     analysis_runs=registry)
    handler.stream_analysis.side_effect = lambda analyze, run: Handler.stream_analysis(handler, analyze, run)
    stops = []

    def interrupt(at):
        """Address this run just as the real cancellation route would."""
        if when == at:
            stops.append(registry.cancel(registry.status()["runId"])["cancelAccepted"])

    def upload(limit):
        """Expose a run even before its upload is completely read."""
        interrupt("upload")
        return nullcontext(path)

    def recover(*args):
        """Stop immediately before committing, including an unrelated error racing the stop."""
        if when == "disconnect":
            peer.close()
        interrupt("recover")
        if when == "failed":
            interrupt("failed")
            raise ValueError("worker stopped")
        return {"decisions": []}

    handler.uploaded_media.side_effect = upload
    transcripts.recover.side_effect = recover
    transcripts.remember_profiles.side_effect = lambda *args: interrupt("write")
    server, peer = socketpair()
    handler.connection = server
    with server, peer, patch("voice_studio.app.server.transcribe_uploaded_media",
                             return_value={"language": "en"}) as transcribe:
        Handler.receive_media(handler, "en", progress=stream, context=True)
    committed = when == "write"
    assert transcribe.call_count == int(when != "upload")
    assert stops == ([] if when == "disconnect" else [not committed])
    assert transcripts.remember_profiles.call_count == int(committed)
    if stream:
        terminal = json.loads(handler.wfile.getvalue().splitlines()[-1])
        assert ("result" in terminal) == committed
        payload = terminal.get("result", terminal)
    else:
        status, payload = handler.reply.call_args.args
        assert status == (200 if committed else 409)
    assert payload.get("cancelled", False) == (not committed)
    assert payload["pipeline"] == registry.status()
    assert registry.status()["status"] == ("done" if committed else "cancelled")


@pytest.mark.parametrize("fallback", [False, True])
def test_stop_while_waiting_for_voice_writer(tmp_path, monkeypatch, fallback):
    """A waiting analysis can stop without unlocking a neighbouring writer."""
    if fallback:
        monkeypatch.setattr(locks, "fcntl", None)
    target = tmp_path / "registry"
    event = Event()
    with locks.registry_writer(target):
        with analysis_cancellation(event):
            if locks.fcntl is not None:
                monkeypatch.setattr(locks, "sleep", lambda _: event.set())
            else:
                event.set()
            with pytest.raises(AnalysisCancelled), locks.registry_writer(target, timeout=1):
                pytest.fail("unexpected writer")
        with pytest.raises(TimeoutError), locks.registry_writer(target, timeout=0):
            pytest.fail("owner lost lock")
    with locks.registry_writer(target, timeout=0):
        pass


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("write_fails", [True, False])
def test_disconnect_after_commit_does_not_rewrite_outcome(tmp_path, stream, write_fails):
    """A broken terminal write is a delivery problem. A failed profile write still fails."""
    registry = AnalysisRuns()
    transcripts = Mock()
    path = tmp_path / "media"
    path.write_bytes(b"fixture")
    handler = Mock()
    handler.server = SimpleNamespace(studio=SimpleNamespace(root=tmp_path, transcripts=transcripts),
                                     analysis_runs=registry)
    handler.uploaded_media.return_value = nullcontext(path)
    handler.stream_analysis.side_effect = lambda analyze, run: Handler.stream_analysis(handler, analyze, run)
    transcripts.recover.return_value = {"decisions": []}

    def save(*args):
        """Let profile storage win the race against a late cancel."""
        assert not registry.cancel(registry.status()["runId"])["cancelAccepted"]
        if write_fails:
            raise RuntimeError("profile write failed")
        handler.wfile.write.side_effect = BrokenPipeError
        handler.reply.side_effect = BrokenPipeError

    transcripts.remember_profiles.side_effect = save
    layers = {"scene": {"state": "done"}}
    report = {"language": "en", "analysisStages": layers}
    with patch("voice_studio.app.server.transcribe_uploaded_media", return_value=report):
        if write_fails and stream:
            Handler.receive_media(handler, "en", progress=True, context=True)
        else:
            with pytest.raises(RuntimeError if write_fails else BrokenPipeError):
                Handler.receive_media(handler, "en", progress=stream, context=True)
    transcripts.remember_profiles.assert_called_once()
    assert registry.status()["status"] == ("failed" if write_fails else "done")
    if not write_fails:
        assert registry.status()["layers"] == layers
