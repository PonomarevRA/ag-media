"""Verify resource accounting, dependency order, service isolation and local fallback."""
import io
import json
import os
import threading
import unittest
from unittest.mock import patch

from voice_studio import graph_service, task_graph
from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.graph_runner import Task, execute
from voice_studio.media_dispatch import dispatch_upload, geometry_limit
from voice_studio.model_manager import Plan

GRAPH = [[4, 1024, 1], [[[], [2, 128, 1], 30], [[], [2, 128, 1], 10],
                         [[1], [2, 256, 0], 60], [[0, 2], [1, 512, 0], 10]]]


@patch.dict(os.environ, AG_MEDIA_GRAPH_BACKEND="local", AG_MEDIA_PILOT="1")
class GraphTests(unittest.TestCase):
    """Make the order independent of external load and host discovery."""

    def test_local_profile(self):
        """The optional Docker planner must find its policy in a standalone Studio tree."""
        profile = graph_service.PROFILE
        policy = json.loads(profile.read_text(encoding="utf-8"))
        self.assertEqual(policy["defaultAction"], "SCMP_ACT_ERRNO")
        with patch.object(type(profile), "is_socket", return_value=True), patch.dict(
                os.environ, AG_MEDIA_DOCKER_SOCKET=str(profile.parent / "test.sock")):
            self.assertIn("seccomp=" + str(profile), graph_service.command())

    def test_priority_and_device(self):
        """The shorter GPU operation unlocks a longer dependency chain."""
        result = task_graph.schedule(GRAPH)
        self.assertEqual(result, [10, 0, 10, 70])
        graph_service.verify(GRAPH, result)
        for wrong in ([0, 0, 10, 70], [10, 0, 10, 30], [True, 0, 10, 70], None):
            with self.assertRaises(ValueError):
                graph_service.verify(GRAPH, wrong)

    def test_bad_graphs(self):
        """Reject cycles, noninteger costs, nonexistent resources and empty graphs."""
        for nodes in ([], [[[0], [1, 1, 0], 1]], [[[], [1, 1, 1], 1]],
                      [[[], [1, 0, 0], 0]], [[[], [1, -1, 0], 1]], [[[], [True, 1, 0], 1]]):
            with self.assertRaises(ValueError):
                task_graph.schedule([[1, 1, 0], nodes])

    def test_service_protocol(self):
        """A malformed request leaves the response boundary intact. Oversized input closes it."""
        line = json.dumps(GRAPH).encode() + b"\n"
        source = io.BytesIO(line + b"bad\n" + line + b"x" * 70000 + b"\n" + line)
        out = io.StringIO()
        task_graph.serve(source, out)
        self.assertEqual([json.loads(x) for x in out.getvalue().splitlines()],
                         [[10, 0, 10, 70], None, [10, 0, 10, 70]])

    def test_run_join(self):
        """Real completion gates a join and sibling inputs never enter the numeric graph."""
        barrier = threading.Barrier(2)

        def read(value):
            """Require actual concurrency for the first two tasks."""
            barrier.wait(3)
            return value

        with patch.object(graph_service.PLANNER, "plan", wraps=graph_service.PLANNER.plan) as call:
            rows = execute([Task("first", (), (1, 100, 0), 1, lambda _: read(7)),
                            Task("second", (), (1, 100, 0), 1, lambda _: read(8)),
                            Task("sum", ("first", "second"), (2, 50, 0), 1, lambda x: sum(x.values()))],
                           (2, 200, 0))
        self.assertEqual(rows["sum"], 15)
        self.assertNotIn("first", json.dumps(call.call_args.args))

    def test_failure(self):
        """No dependent callback is submitted after a failed operation."""
        delivered = []
        tasks = [Task("start", (), (1, 1, 0), 2, lambda _: 1/0),
                 Task("next", ("start",), (1, 1, 0), 1, delivered.append)]
        with self.assertRaises(ZeroDivisionError):
            execute(tasks, (2, 8, 0))
        self.assertFalse(delivered)
        with self.assertRaises(ValueError):
            execute(tasks[::-1], (2, 8, 0))

    @unittest.skipUnless(os.name == "posix", "POSIX pipe backend")
    def test_crash_and_cancel(self):
        """Bound reconnection attempts and never convert cancellation into ordinary fallback."""
        planner = graph_service.Planner()
        with patch.dict(os.environ, AG_MEDIA_GRAPH_BACKEND="docker"):
            with patch.object(graph_service, "command", side_effect=OSError) as launch:
                for _ in range(2):
                    self.assertEqual(planner.plan(GRAPH), ([10, 0, 10, 70], "local"))
                self.assertEqual(launch.call_count, 1)
            with patch.object(graph_service, "command", side_effect=AnalysisCancelled):
                with self.assertRaises(AnalysisCancelled):
                    graph_service.Planner().plan(GRAPH)

    def test_geometry_pressure(self):
        """A scarce memory budget shrinks the active fan-out without suppressing layers."""
        host = Plan(14, 16384, 3600, 2, True, True)
        with patch("voice_studio.media_dispatch.MANAGER.plan", return_value=host):
            with dispatch_upload(True):
                self.assertEqual(geometry_limit(3), 1)
            self.assertEqual(geometry_limit(3), 3)

    def test_cancel_at_join(self):
        """A final worker completing concurrently with cancellation must not publish."""
        from voice_studio.core.analysis_cancel import analysis_cancellation
        stop = threading.Event()
        with self.assertRaises(AnalysisCancelled), analysis_cancellation(stop):
            execute([Task("last", (), (1, 1, 0), 1, lambda _: stop.set())], (1, 1, 0))

    def test_timeout_at_shutdown(self):
        """Even a stuck Docker client has two finite waits and both pipes closed."""
        import subprocess
        from unittest.mock import Mock, call
        planner = graph_service.Planner()
        proc = planner.child = Mock()
        proc.wait.side_effect = subprocess.TimeoutExpired("docker", 1)
        planner.close()
        proc.stdin.close.assert_called_once()
        proc.stdout.close.assert_called_once()
        self.assertEqual(proc.wait.call_args_list, [call(timeout=1), call(timeout=1)])
        self.assertIsNone(planner.child)
