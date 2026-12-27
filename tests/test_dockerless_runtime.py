"""Keep Docker out of automatic planning and qualify the private SDK build separately."""
from contextlib import closing
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from voice_studio import graph_service as graph
from voice_studio.core.analysis_cancel import AnalysisCancelled

ROOT = Path(__file__).resolve().parents[1]
SIMPLE = [[2, 4096, 0], [[[], [1, 100, 0], 20]]]


def module(path):
    """Load an audited build or pilot entry point without running its CLI."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class DockerlessTests(unittest.TestCase):
    """Select only trusted launch paths, including when SDK or Linux features are absent."""

    def setUp(self):
        """Do not inherit developer settings or use the machine's Docker daemon."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, AG_MEMORY_BUDGET_DIR=str(self.folder), clear=True))
        self.docker = self.enterContext(patch.object(graph, "command", side_effect=AssertionError("Docker probed")))
        self.planner = self.enterContext(closing(graph.Planner()))

    @unittest.skipUnless((ROOT / "experiments/adaptive/pilot.py").is_file(), "Requires private pilot launcher")
    def test_default_pilot(self):
        """The actual pilot environment must request automatic planning."""
        pilot = module(ROOT / "experiments/adaptive/pilot.py")
        with patch.object(pilot, "STATE", self.folder), patch.object(pilot, "application_data", return_value=self.folder), \
                patch.object(sys, "argv", ["pilot.py", "--no-browser"]), \
                patch.object(pilot.os, "execve") as execute, patch.object(pilot.subprocess, "call") as invoke:
            pilot.main()
            env = invoke.call_args.kwargs["env"] if os.name == "nt" else execute.call_args.args[-1]
            self.assertEqual(env["AG_MEDIA_GRAPH_BACKEND"], "auto")

    def test_no_sdk(self):
        """A plain installation needs neither a socket, a daemon nor a subprocess."""
        with patch.object(graph, "sdk_root", return_value=None), \
                patch.object(graph.subprocess, "Popen", side_effect=AssertionError):
            for key in ("auto", "local", "invalid"):
                os.environ["AG_MEDIA_GRAPH_BACKEND"] = key
                self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))

    @unittest.skipUnless(os.name == "posix", "POSIX SDK")
    def test_bounded_verified_cache(self):
        """Changing budgets invalidates the hit. Returned lists cannot corrupt later plans."""
        os.environ["AG_MEDIA_GRAPH_BACKEND"] = "resident"
        with patch.object(graph, "ResidentPlanner") as sdk:
            request = sdk.return_value.request
            request.side_effect = lambda payload: ([0], 7, False)
            result, backend = self.planner.plan(SIMPLE)
            result[0] = 17
            self.assertEqual(backend, "ag-container-resident")
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "ag-container-resident-cache"))
            for size in range(1, 18):
                self.planner.plan([[2, 4096 + size, 0], SIMPLE[1]])
            self.assertEqual(len(self.planner.verified), 16)
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "ag-container-resident"))
            self.assertEqual(request.call_count, 19)
            os.environ["AG_MEDIA_GRAPH_BACKEND"] = "auto"
            os.environ["AG_MEDIA_PILOT"] = "0"
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            self.assertFalse(self.planner.verified)

    def test_resident_wire_errors(self):
        """Classify invalid JSON shapes as recoverable without accepting bool as a PID."""
        client = Mock()
        endpoint = graph.ResidentPlanner.__new__(graph.ResidentPlanner)
        endpoint._connect = Mock(return_value=client)
        endpoint._path, endpoint._command = self.folder, []
        for payload in (b"null", b"1", b"{}", b"[1]", b"[true,[0]]", b" " * 4097):
            client.request.return_value = payload
            with self.assertRaises(ValueError):
                endpoint.request(b"graph")
        self.assertEqual(client.close.call_count, 6)

    def test_no_posix(self):
        """Windows must not load the Unix SDK even when a package is present."""
        with patch.object(graph.os, "name", "nt"), patch.object(graph, "sdk_root", side_effect=AssertionError):
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))

    @unittest.skipUnless(os.name == "posix", "POSIX SDK")
    def test_invalid_plan_and_recovery(self):
        """Reject bad replies, back off once and clean up the old endpoint on a mode change."""
        with patch.object(graph, "sdk_root", return_value=self.folder), patch.object(graph, "ResidentPlanner") as sdk:
            instance = sdk.return_value
            instance.request.side_effect = [([9], 7, True), ([0], 9, True)]
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            instance.request.assert_called_once()
            instance.close.assert_called_once()
            self.planner.retry_at = 0
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "ag-container-resident"))
            os.environ["AG_MEDIA_GRAPH_BACKEND"] = "local"
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            self.assertEqual(instance.close.call_count, 2)

    @unittest.skipUnless(os.name == "posix", "POSIX SDK")
    def test_cancel_and_busy(self):
        """Contended requests stay local. Cancellation always unwinds the current call."""
        os.environ["AG_MEDIA_GRAPH_BACKEND"] = "resident"
        with patch.object(graph, "ResidentPlanner") as sdk:
            with self.planner.lock:
                self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
                sdk.assert_not_called()
            sdk.return_value.request.side_effect = AnalysisCancelled
            with self.assertRaises(AnalysisCancelled):
                self.planner.plan(SIMPLE)
            sdk.return_value.close.assert_called_once()
            self.assertEqual(self.planner.retry_at, 0)

    @unittest.skipUnless(os.name == "posix", "POSIX pipes")
    def test_native_contract(self):
        """Check the native command without running a Linux binary on another platform."""
        os.environ["AG_MEDIA_CONTAINER_HOME"] = str(self.folder)
        binary = self.folder / "ag-container"
        binary.touch(mode=0o700)
        root = self.folder / "planner"
        python = root / "usr/local/bin/python3"
        python.parent.mkdir(parents=True, mode=0o755)
        python.touch(mode=0o700)
        script = root / "task_graph.py"
        script.write_bytes((ROOT / "voice_studio/task_graph.py").read_bytes())
        with patch.object(sys, "platform", "linux"):
            self.assertEqual(graph.select_backend(), "native")
            self.assertEqual(graph.native_command(),
                             [str(binary), "--netns", "--timeout-ms", "900000", "--memory-mib", "96",
                              str(root), "/usr/local/bin/python3", "-I", "-B", "-S", "-u", "/task_graph.py"])
            script.write_text("wrong")
            with patch.object(graph.subprocess, "Popen", side_effect=AssertionError):
                self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            script.chmod(0o666)
            with self.assertRaises(PermissionError):
                graph.native_command()

    @unittest.skipUnless(os.name == "posix", "POSIX pipes")
    def test_pipe_round_trip(self):
        """Exercise real pipes with a test interpreter. This does not assert kernel isolation."""
        os.environ["AG_MEDIA_GRAPH_BACKEND"] = "native"
        command = [sys.executable, "-I", "-B", "-S", "-u", str(ROOT / "voice_studio/task_graph.py")]
        with patch.object(graph, "native_command", return_value=command) as launch:
            for _ in range(2):
                self.assertEqual(self.planner.plan(SIMPLE), ([0], "ag-container-native"))
            launch.assert_called_once()
            child = self.planner.child
            os.environ["AG_MEDIA_GRAPH_BACKEND"] = "local"
            self.assertEqual(self.planner.plan(SIMPLE), ([0], "local"))
            self.assertEqual(child.poll(), 0)


@unittest.skipUnless(os.name == "posix", "POSIX file modes")
class NativePayloadTests(unittest.TestCase):
    """Validate staged ELF permissions without executing a made-up interpreter."""

    @unittest.skipUnless((ROOT / "runtime/prepare_linux.py").is_file(), "Requires private Linux runtime builder")
    def test_loader_modes(self):
        """The kernel can execute the copied loader. Plain data never gains execute bits."""
        builder = module(ROOT / "runtime/prepare_linux.py")
        base = Path(self.enterContext(TemporaryDirectory()))
        stdlib = base / "python3.12"
        stdlib.mkdir()
        loader = base / "ld-linux.so"
        loader.write_bytes(b"test-loader")
        loader.chmod(0o755)
        library = base / "libexample.so"
        library.write_bytes(b"test-library")
        library.chmod(0o644)
        home = base / "output"
        home.mkdir()
        with patch.object(sys, "executable", str(loader)), \
                patch.object(builder.sysconfig, "get_path", return_value=str(stdlib)), \
                patch.object(builder, "libraries", return_value=[loader, library]):
            builder.stage(home, loader)
        for source, mode in ((loader, 0o755), (library, 0o644)):
            dest = home / "planner" / source.relative_to("/")
            self.assertEqual(dest.read_bytes(), source.read_bytes())
            self.assertEqual(dest.stat().st_mode & 0o7777, mode)


class PrivateBuildTests(unittest.TestCase):
    """Keep private code out of default builds and restrict what a wheel can supply."""

    def test_default_build_input(self):
        """Only a local, pinned input or an explicit builder choice can supply the SDK."""
        build = module(ROOT / "packaging/build_native.py")
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = base / "source"
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        wheel = source / "build/ag-container" / build.SDK_WHEEL
        wheel.parent.mkdir(parents=True)
        adjacent = base / build.SDK_WHEEL
        adjacent.touch()
        self.assertIsNone(build.sdk_wheel(source))
        wheel.write_bytes(b"bad SDK")
        self.assertEqual(build.sdk_wheel(source), wheel)
        with self.assertRaisesRegex(ValueError, "digest"):
            build.bundle_container_sdk(base, build.sdk_wheel(source))
        with patch.dict(os.environ, AG_MEDIA_BUNDLE_SDK_WHEEL="off"):
            self.assertIsNone(build.sdk_wheel(source))
        with patch.dict(os.environ, AG_MEDIA_BUNDLE_SDK_WHEEL=str(adjacent)):
            self.assertEqual(build.sdk_wheel(source), adjacent)
        if os.name == "posix":
            wheel.unlink()
            wheel.symlink_to(adjacent)
            with self.assertRaises(ValueError):
                build.sdk_wheel(source)

    def test_legacy_wheel(self):
        """A prepared a6 installation stays usable, but cannot install observed.py."""
        build = module(ROOT / "packaging/build_native.py")
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, AG_MEDIA_BUNDLE_SDK_WHEEL=""))
        wheel = base / "build" / "ag-container" / build.LEGACY_WHEEL
        wheel.parent.mkdir(parents=True)
        with ZipFile(wheel, "w") as archive:
            for name in build.SDK_MODULES:
                archive.writestr("ag_container/" + name + ".py", name)
        with patch.object(build, "LEGACY_SHA256", sha256(wheel.read_bytes()).hexdigest()):
            build.bundle_container_sdk(base, build.sdk_wheel(base))
        target = base / "ag_container"
        self.assertTrue((target / "resident.py").is_file())
        self.assertFalse((target / "observed.py").exists())
        self.assertFalse((target / "launch.py").exists())

    def test_observed_wheel(self):
        """The previous wheel keeps monitoring, without importing an unpinned planner."""
        build = module(ROOT / "packaging/build_native.py")
        base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        directory = base / "build" / "ag-container"
        directory.mkdir(parents=True)
        (directory / build.LEGACY_WHEEL).touch()
        observed = directory / build.OBSERVED_WHEEL
        with ZipFile(observed, "w") as archive:
            for name in build.SDK_MODULES:
                archive.writestr("ag_container/" + name + ".py", name)
        with patch.object(build, "OBSERVED_SHA256", sha256(observed.read_bytes()).hexdigest()):
            self.assertEqual(build.sdk_wheel(base), observed)
            build.bundle_container_sdk(base, observed)
        target = base / "ag_container"
        self.assertEqual({x.stem for x in target.iterdir()}, {"__init__", *build.OBSERVED_MODULES})
        self.assertFalse((target / "launch.py").exists())
        newest = directory / build.SDK_WHEEL
        newest.touch()
        self.assertEqual(build.sdk_wheel(base), newest)
        with self.assertRaisesRegex(ValueError, "digest"):
            build.bundle_container_sdk(base, newest)

    def test_copy_allowlist(self):
        """Reject digest changes and ignore extra files even in an approved archive."""
        build = module(ROOT / "packaging/build_native.py")
        folder = Path(self.enterContext(TemporaryDirectory()))
        target = folder / "ag_container"
        build.bundle_container_sdk(folder, None)
        self.assertFalse(target.exists())
        wheel = folder / "test.whl"
        with ZipFile(wheel, "w") as archive:
            for name in (*build.SDK_MODULES, "docker_queue", "client", "__init__"):
                archive.writestr("ag_container/" + name + ".py", name)
        with self.assertRaises(ValueError):
            build.bundle_container_sdk(folder, wheel)
        self.assertFalse(target.exists())
        with patch.object(build, "SDK_SHA256", sha256(wheel.read_bytes()).hexdigest()):
            build.bundle_container_sdk(folder, wheel)
        self.assertEqual({x.stem for x in target.iterdir()}, {"__init__", *build.SDK_MODULES})
        self.assertNotEqual((target / "__init__.py").read_text(), "__init__")

    @unittest.skipUnless(os.name == "posix", "POSIX SDK")
    def test_packaged_resident(self):
        """Run with a private wheel, unrelated cwd and no PATH, PYTHONPATH or SDK checkout."""
        build = module(ROOT / "packaging/build_native.py")
        if build.sdk_wheel(ROOT) is None:
            self.skipTest("Private SDK wheel required")
        base = Path(self.enterContext(TemporaryDirectory()))
        app = base / "private studio"
        build.copy_sources(ROOT, app)
        command = [sys.executable, "-I", "-B", str(ROOT / "runtime/check.py"), "auto", "--studio", str(app)]
        run = subprocess.run(command, env={"PATH": "", "HOME": str(base)}, cwd=base, capture_output=True,
                             text=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ["ag-container-resident [30, 0, 40]", "ag-container-resident [0]"])
