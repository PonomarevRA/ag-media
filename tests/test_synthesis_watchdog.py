"""TTS workers distinguish synchronization stalls from useful work and recover the queue."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from voice_studio.app.studio import Studio
from voice_studio.synthesis.worker_watchdog import run_worker


class WorkerWatchdogTests(TestCase):
    def child(self, operation, timeout=8):
        """Exercise real isolated children with a shortened idle threshold."""
        source = """
import threading
import time
from voice_studio.synthesis.worker_watchdog import monitor_worker

def compute():
    end = time.thread_time() + .8
    while time.thread_time() < end:
        pass

with monitor_worker(seconds=.35, interval=.02):
""" + operation
        return run_worker([sys.executable, "-B", "-c", source], model_name="Test", timeout=timeout)

    def test_stalled_wait_is_distinct_from_deadline_and_next_worker_succeeds(self):
        with self.assertRaisesRegex(ValueError, "в ожидании"):
            self.child("    threading.Event().wait()")
        with self.assertRaisesRegex(ValueError, "превысила время"):
            self.child("    time.sleep(3)", timeout=.2)
        self.assertEqual(self.child("    time.sleep(.6)").returncode, 0)

    def test_repeated_short_waits_are_progress(self):
        """Repeated polls may use the same instruction and recycled frame addresses."""
        result = self.child("""    event = threading.Event()
    for _ in range(30):
        event.wait(.03)
""")
        self.assertEqual(result.returncode, 0)

    def test_join_on_blocked_thread_is_detected(self):
        with self.assertRaisesRegex(ValueError, "в ожидании"):
            self.child("""    worker = threading.Thread(target=threading.Event().wait)
    worker.start()
    worker.join()
""")

    def test_join_on_computing_thread_is_not_idle(self):
        result = self.child("""    worker = threading.Thread(target=compute)
    worker.start()
    worker.join()
""")
        self.assertEqual(result.returncode, 0)


class QueueTests(TestCase):
    def setUp(self):
        """Use a real serial pool and database without MLflow or model downloads."""
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch("voice_studio.app.studio.Tracking"):
            self.studio = Studio(root, demo=True)
        self.addCleanup(self.studio.worker.shutdown)

    def enqueue(self):
        """Queue one synthetic take without invoking a provider during validation."""
        jobs = [("qwen", None, 1, "baseline", [("test", 0)])]
        return self.studio.enqueue_synthesis("en", "test", [], 0, jobs, None)[0]

    def job(self, key):
        """Read only the terminal fields visible in Studio."""
        return self.studio.rows("SELECT status,error FROM jobs WHERE id=?", (key,))[0]

    def test_worker_exception_before_execute_and_late_provenance_failure(self):
        def crash(key, *args):
            """Simulate a failure after the WAV was published successfully."""
            self.studio.write("UPDATE jobs SET status='done' WHERE id=?", (key,))
            raise RuntimeError("late failure")

        with patch.object(self.studio, "run_synthesis", side_effect=RuntimeError("sensitive")):
            first = self.enqueue()
        with patch.object(self.studio, "run_synthesis", side_effect=crash):
            second = self.enqueue()
        self.studio.worker.shutdown()
        self.assertEqual(self.job(first)["status"], "failed")
        self.assertNotIn("sensitive", self.job(first)["error"])
        self.assertEqual(self.job(second)["status"], "done")
        self.assertEqual(self.job(self.enqueue())["status"], "failed")

    def test_cancelled_queued_take_is_terminal(self):
        release = Event()
        self.studio.worker.submit(release.wait, 5)
        try:
            key = self.enqueue()
            self.studio.worker.shutdown(wait=False, cancel_futures=True)
            self.assertIn("отменён", self.job(key)["error"])
        finally:
            release.set()

    def test_expiry_visible_while_executor_busy_and_late_start_is_ignored(self):
        studio = self.studio
        for key, status in (("expired", "queued"), ("active", "running")):
            studio.write("""INSERT INTO auto_runs(id,language,demo,text,refs,original_id,target,max_attempts,
                          created,deadline,status) VALUES (?, 'ru',1,'test','[]','original',85,5,0,60,?)""",
                         (key, status))
        states = {r["id"]: r for r in studio.automatic.state("ru")}
        self.assertEqual(states["expired"]["reason"], "time_limit")
        self.assertEqual(states["active"]["status"], "running")
        with patch.object(studio, "run_synthesis") as run:
            studio.automatic.work("expired", "ru", {}, [], [], {}, 85, 5, 60)
            run.assert_not_called()
