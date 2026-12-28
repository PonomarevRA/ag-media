"""Verify failed jobs retain a stable diagnostic without their input reports."""

import gc
from threading import Event
from weakref import ref

import pytest

from voice_studio.core.media_event_bus import MediaEventBus, media_event_scope
from voice_studio.mcp.media_graph_mcp import GraphBuildQueue


class Report(dict):
    """Weak-referenceable stand-in for media graph payloads."""


@pytest.mark.parametrize("mode", [None, "sync", "fifo", "priority"])
@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_failed_job_releases_report_before_eviction(mode, error, caplog):
    """Poll one failed job a hundred times without losing the last committed snapshot."""
    reports = []
    queue = GraphBuildQueue()

    def operation(publication=None):
        """Fail after publishing a useful partial snapshot on graph paths."""
        report = Report(frames=bytearray(65536))
        reports.append(ref(report))

        def fail(_):
            """Hold the report in the failed callback frame."""
            raise error(f"failure {len(report['frames'])}")

        if mode is None:
            return fail(None)
        publication.publish("base", lambda _: {"snapshotId": "saved"})
        publication.event_bus = MediaEventBus(publication.job_id, mode=mode)
        with media_event_scope(publication.event_bus) as bus:
            bus.bind_source("a" * 64)
            bus.submit(fail, topic="graph-partial")

    try:
        job = queue.submit(operation, progressive=mode is not None)["jobId"]
        future, _ = queue.jobs[job]
        complete = Event()
        future.add_done_callback(lambda _: complete.set())
        assert complete.wait(5)
        expected = queue.status(job)
        assert expected["status"] == "failed"
        assert ("failure 65536" in expected["error"]) == (error is ValueError)
        if mode:
            assert expected["snapshot"] == {"snapshotId": "saved"}
            assert expected["pipeline"]["status"] == "failed"
            assert expected["eventBus"]["failed"] == 1
        for _ in range(100):
            assert queue.status(job) == expected
        assert future.exception() is None
        assert sum(job in record.getMessage() for record in caplog.records) == int(error is RuntimeError)
        gc.collect()
        assert reports[0]() is None
        assert job in queue.jobs
    finally:
        queue.close()
