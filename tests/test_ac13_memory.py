"""Exercise cooperative PP-OCR admission with private lock files and tiny workers."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voice_studio import model_manager
from voice_studio.core import inference_memory, memory_budget, pp_memory
from voice_studio.core.analysis_cancel import AnalysisCancelled, analysis_cancellation
from voice_studio.vision import pp_ocr, pp_ocr_worker

_MODULE = "voice_studio.vision.pp_ocr_worker"
_JOB = (0, Path("crop.jpg"), (0, 0, 1, 1), 100, 50)

# Replace only the model and crop work. Exercise a real child, pipes, kernel
# counters, process lifetime and the same reservation as Studio's bootstrap.
_WORKER = """
import sys, time
from voice_studio.core.inference_memory import worker_reservation
from voice_studio.core.pp_memory import observe_pp_peak
with worker_reservation("voice_studio.vision.pp_ocr_worker"):
    observe_pp_peak()
    for line in sys.stdin:
        if "stall" in line:
            time.sleep(20)
        if "crash" in line:
            sys.exit(1)
        observe_pp_peak()
        print("[[]]", flush=True)
"""


def _start():
    """Use a small worker even when the test interpreter has no optional wheels."""
    return subprocess.Popen([sys.executable, "-B", "-c", _WORKER],
                            cwd=Path(__file__).resolve().parents[1],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)


@skipUnless(sys.platform in ("darwin", "linux"), "POSIX RSS counters")
class PpMemoryTests(TestCase):
    """Test a separate registry and shared ledger under a deterministic ceiling."""

    def setUp(self):
        """Never touch a live worker or share the user's budget directory."""
        root = self.enterContext(TemporaryDirectory())
        self.trace = Path(root, "events.jsonl")
        self.enterContext(patch.dict(os.environ, AG_MEMORY_BUDGET_DIR=root,
                                     AG_MEMORY_BUDGET_MIB="640", AC13_MEMORY_MIB="384",
                                     AC13_MEMORY_TRACE=str(self.trace)))
        self.enterContext(patch.object(memory_budget, "_free", return_value=4096))
        self.manager = model_manager.ModelManager()
        self.manager.plan = lambda: SimpleNamespace(resident_mib=640)
        self.lane = pp_ocr.Lane()
        self.enterContext(patch.object(pp_ocr, "MANAGER", self.manager))
        self.enterContext(patch.object(pp_ocr, "_LANE", self.lane))
        self.enterContext(patch.object(pp_ocr, "ready", return_value=True))
        self.enterContext(patch("voice_studio.hardware_schedule.detached_reserve", return_value=0))
        self.enterContext(patch.object(model_manager.policy, "idle_seconds", return_value=60))
        self.addCleanup(self.lane.close)
        self.addCleanup(self.manager.close_idle)

    def test_unset_invalid_and_other_workers(self):
        """Preserve the unprofiled path, and reject malformed profiles before spawn."""
        del os.environ["AC13_MEMORY_MIB"]
        with inference_memory.worker_reservation(_MODULE) as lease:
            pp_memory.observe_pp_peak()
            self.assertEqual(lease.mib, 512)
            self.assertEqual(memory_budget.available_mib(), 128)
        self.assertFalse(self.trace.exists())
        with patch.object(pp_ocr, "_start") as spawn:
            for raw in ("", "0", "-1", "1.2", "2147483648"):
                os.environ["AC13_MEMORY_MIB"] = raw
                self.assertEqual(pp_ocr.read_batch([_JOB], deadline=monotonic() + 1), [None])
                with self.assertRaises(ValueError):
                    inference_memory.worker_reservation(_MODULE)
            spawn.assert_not_called()
        with inference_memory.worker_reservation("voice_studio.speech.gigaam_worker") as lease:
            self.assertEqual(lease.mib, 640)

    def test_round_up_and_charge_overrun_until_release(self):
        """A worker that exceeds the ceiling blocks new grants without being killed."""
        scale = pp_memory.MIB if sys.platform == "darwin" else 1024
        usage = SimpleNamespace(ru_maxrss=640 * scale + 1)
        with patch("resource.getrusage", return_value=usage), \
                inference_memory.worker_reservation(_MODULE) as lease:
            self.assertEqual(memory_budget.available_mib(), 256)
            pp_memory.observe_pp_peak()
            self.assertEqual(lease.mib, 641)
            self.assertEqual(memory_budget.available_mib(), 0)
            with self.assertRaises(memory_budget.MemoryBudgetError):
                memory_budget.reserve(1)
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_worker_must_publish_peak_before_reply(self):
        """A failed ledger update must not leave the worker serving unaccounted work."""
        self.enterContext(patch.dict(sys.modules, cv2=Mock()))
        self.enterContext(patch.object(pp_ocr_worker, "_model", return_value=object()))
        self.enterContext(patch.object(pp_ocr_worker, "_read", return_value=[]))
        request = SimpleNamespace(buffer=BytesIO(b'[["crop",100,50]]\n'))
        self.enterContext(patch.object(sys, "stdin", request))
        replies = self.enterContext(patch.object(sys, "stdout", StringIO()))
        with self.assertRaises(OSError), inference_memory.worker_reservation(_MODULE) as lease:
            observe = self.enterContext(patch.object(lease, "observe_peak",
                                                      side_effect=[None, OSError("closed gate")]))
            pp_ocr_worker.serve()
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(replies.getvalue(), "")
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_concurrent_claimants_share_one_cap(self):
        """Hold each grant until both contenders have attempted atomic admission."""
        start, finish = Barrier(2, timeout=5), Barrier(2, timeout=5)

        def race():
            """Wait at the finish even on denial so an early release cannot hide a race."""
            start.wait()
            try:
                with inference_memory.worker_reservation(_MODULE) as lease:
                    finish.wait()
                    return lease.mib
            except memory_budget.MemoryBudgetError as error:
                finish.wait()
                return -error.available_mib

        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(race) for _ in range(2)]
            self.assertEqual(sorted(f.result(timeout=6) for f in futures), [-256, 384])
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_real_bootstrap_refusal_reaps_worker(self):
        """Exhaust the ledger before the PP module is imported by the real launcher."""
        with memory_budget.reserve(640):
            self.assertEqual(pp_ocr.read_batch([_JOB] * 2, deadline=monotonic() + 5), [None, None])
            event = json.loads(self.trace.read_text())
            self.assertEqual((event["event"], event["available_mib"]), ("refused", 0))
            self.assertIsNone(self.lane.process)
            self.assertFalse(self.manager.entries)
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_idle_reuse_retains_measured_peak_exactly_once(self):
        """Check the worker's real peak, process reuse and explicit idle retirement."""
        os.environ["AC13_MEMORY_MIB"] = "1"
        with patch.object(pp_ocr, "_start", side_effect=_start) as spawn:
            for _ in range(2):
                self.assertEqual(pp_ocr.read_batch([_JOB], deadline=monotonic() + 5), [[]])
            spawn.assert_called_once()
        events = [json.loads(row) for row in self.trace.read_text().splitlines()]
        self.assertEqual([row["event"] for row in events], ["reserved", "peak", "peak", "peak"])
        self.assertEqual(events[-1]["pid"], self.lane.process.pid)
        measured = events[-1]["peak_mib"]
        self.assertGreater(measured, 1)
        self.assertEqual(self.manager.entries[pp_ocr.RUNTIME].mib, 1)
        self.assertEqual(memory_budget.available_mib(), 640 - measured)
        with self.assertRaises(memory_budget.MemoryBudgetError):
            memory_budget.reserve(641 - measured)
        self.assertTrue(self.manager.retire_idle(pp_ocr.RUNTIME))
        self.assertIsNone(self.lane.process)
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_residency_denial_does_not_skip_shared_admission(self):
        """A one-shot worker remains charged until the batch is complete."""
        self.manager.plan = lambda: SimpleNamespace(resident_mib=383)
        with patch.object(pp_ocr, "_start", side_effect=_start):
            self.assertEqual(pp_ocr.read_batch([_JOB], deadline=monotonic() + 5), [[]])
        self.assertEqual(json.loads(self.trace.read_text().splitlines()[0])["charge_mib"], 384)
        self.assertFalse(self.manager.entries)
        self.assertEqual(memory_budget.available_mib(), 640)

    def test_cancel_and_crash_release_real_child(self):
        """Start with a confirmed live reservation before cancelling or losing the child."""
        for mode in ("stall", "crash"):
            with self.subTest(mode=mode), patch.object(pp_ocr, "_start", side_effect=_start):
                self.assertEqual(pp_ocr.read_batch([_JOB], deadline=monotonic() + 5), [[]])
                self.assertEqual(memory_budget.available_mib(), 256)
                job = (0, Path(mode), *_JOB[2:])
                child = self.lane.process
                if mode == "stall":
                    event = Event()
                    with analysis_cancellation(event), patch.object(self.lane, "exchange",
                            side_effect=self._cancel_after_send(event)), self.assertRaises(AnalysisCancelled):
                        pp_ocr.read_batch([job], deadline=monotonic() + 5)
                else:
                    self.assertEqual(pp_ocr.read_batch([job], deadline=monotonic() + 5), [None])
                self.assertIsNotNone(child.poll())
                self.assertFalse(self.manager.entries)
                self.assertEqual(memory_budget.available_mib(), 640)

    def _cancel_after_send(self, event):
        """Signal cancellation only once the stalled request has been flushed."""
        def exchange(child, paths):
            """Block the I/O thread until cancellation kills the worker."""
            child.stdin.write(json.dumps(paths).encode() + b"\n")
            child.stdin.flush()
            event.set()
            return child.stdout.readline()
        return exchange
