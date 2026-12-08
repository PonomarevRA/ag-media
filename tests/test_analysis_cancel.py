"""Exercise addressed cancellation and reaping of a real analysis process."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from socket import socketpair
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest

from voice_studio.core.analysis_cancel import (
    AnalysisCancelled, analysis_cancellation, check_cancelled, run_analysis_process,
)
from voice_studio.core.analysis_runs import AnalysisRuns


class AnalysisCancelTest(unittest.TestCase):
    def test_only_addressed_active_run_is_cancelled(self):
        runs = AnalysisRuns()
        with runs.track() as first, runs.track() as second:
            first.observe({"stage": "scene", "state": "running"})
            self.assertEqual(runs.cancel(first.run_id)["status"], "cancelling")
            self.assertEqual(runs.status(second.run_id)["status"], "running")
            first.finish()
            snapshot = runs.status(first.run_id)
            self.assertEqual(snapshot["status"], "cancelled")
            self.assertEqual(snapshot["stages"][0]["state"], "cancelled")
            self.assertEqual(snapshot["failedStages"], [])
        self.assertEqual(runs.cancel(second.run_id)["status"], "done")

    def test_socket_eof_cancels_work_without_an_id_or_discarding_data(self):
        cancellation = Event()
        server, browser = socketpair()
        with server, browser, analysis_cancellation(cancellation, connection=server):
            browser.sendall(b"queued")
            check_cancelled()
            self.assertEqual(server.recv(6), b"queued")
            browser.close()
            with self.assertRaises(AnalysisCancelled):
                check_cancelled()
        self.assertTrue(cancellation.is_set())

    def test_cancellation_stops_a_started_worker_before_it_finishes(self):
        with TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as executor:
            ready = Path(folder) / "started"
            cancellation = Event()
            command = [sys.executable, "-c",
                       "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(10)",
                       str(ready)]

            def worker():
                """Prepare the cancellation context in the request worker thread."""
                with analysis_cancellation(cancellation):
                    return run_analysis_process(command, timeout=12)

            future = executor.submit(worker)
            deadline = monotonic() + 4
            while not ready.exists() and monotonic() < deadline:
                sleep(.01)
            self.assertTrue(ready.exists())
            cancellation.set()
            with self.assertRaises(AnalysisCancelled):
                future.result(timeout=2)


if __name__ == "__main__":
    unittest.main()
