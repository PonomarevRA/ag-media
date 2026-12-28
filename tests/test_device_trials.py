"""Exercise CPU, GPU and NPU admission without specific hardware or real weights."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
from threading import Barrier
import os

from voice_studio import graph_runner, graph_service, task_graph
from voice_studio.device_trials import DeviceRun, fastest, qualify, requirements
from voice_studio.media_dispatch import device_graph
from voice_studio.model_manager import Plan


class DeviceTests(TestCase):
    """The planner must preserve real execution limits independently of the backend."""

    def test_same_lane_and_shared_memory(self):
        """Distinct engines overlap while same-engine and total RAM conflicts wait."""
        nodes = [[[], requirements(device, 1, 4), 8] for device in ("gpu", "npu", "npu")]
        graph = [[3, 8, 1, 1], nodes]
        self.assertEqual(task_graph.schedule(graph), [0, 0, 8])
        graph_service.verify(graph, [0, 0, 8])
        with self.assertRaises(ValueError):
            graph_service.verify([[3, 12, 1, 1], nodes], [0, 0, 0])
        self.assertEqual(task_graph.schedule([[3, 7, 1, 1], nodes]), [0, 8, 16])
        with self.assertRaises(ValueError):
            task_graph.schedule([[3, 8, 1, 0], nodes])
        with self.assertRaises(ValueError):
            task_graph.schedule([[3, 8, 1], nodes])

    @patch.dict(os.environ, AG_MEDIA_GRAPH_BACKEND="local")
    def test_live_overlap(self):
        """Both callbacks must start before either is allowed to finish."""
        gate = Barrier(2, timeout=3)
        tasks = [graph_runner.Task(device, (), tuple(requirements(device, 1, 4)), 5,
                                   lambda _: gate.wait()) for device in ("gpu", "npu")]
        self.assertEqual(set(graph_runner.execute(tasks, (2, 8, 1, 1)).values()), {0, 1})

    def test_no_approval_on_partial_or_drift(self):
        """A faster device must pass every matched case including repeats and peak RSS."""
        baseline = DeviceRun("host+model", "A", "cpu", True, "exact", 100, 8)
        trial = replace(baseline, device="npu", elapsed_us=75)
        self.assertTrue(qualify([baseline]*2, [trial]*2, 8))
        self.assertFalse(qualify([baseline], [trial], 8))
        for change in (dict(signature="other"), dict(case="B"), dict(observed=False),
                       dict(quality="drift"), dict(peak_mib=9), dict(elapsed_us=101)):
            self.assertFalse(qualify([baseline]*2, [replace(trial, **change)]*2, 8))

    def test_fastest_observed_device(self):
        """An unconfirmed NPU assignment cannot beat a qualified accelerator."""
        cpu = DeviceRun("trial", "A", "cpu", True, "same", 75, 8)
        gpu = replace(cpu, device="gpu", elapsed_us=49)
        npu = replace(cpu, device="npu", elapsed_us=30)
        self.assertEqual(fastest([cpu]*2, [gpu, npu]*2, 8), "npu")
        self.assertEqual(fastest([cpu]*2, [gpu, replace(npu, observed=False)]*2, 8), "gpu")
        self.assertEqual(fastest([cpu]*2, [gpu, npu]*2, 7), "cpu")

    @patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_DEVICE_GRAPH="1")
    def test_only_the_encoder_gets_the_reservation(self):
        """Host fallback costs and the independent video task remain unchanged."""
        host = Plan(14, 49152, 8192, 3, True, True)
        tasks = [([6, 3072, 0], 10), ([6, 5120, 0], 16)]
        with patch("voice_studio.speech.encoder_probe.requested", return_value=True):
            capacity, stages = device_graph("speech-scene", tasks, host)
        self.assertEqual(capacity, [14, 8192, 1, 1])
        self.assertEqual(stages, [([6, 3072, 0, 1], 10), ([6, 5120, 0, 0], 16)])
        with patch.dict(os.environ, AG_MEDIA_DEVICE_GRAPH="0"):
            self.assertEqual(device_graph("speech-scene", tasks, host), ([14, 8192, 1], tasks))
