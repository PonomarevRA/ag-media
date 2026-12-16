"""Contract and optional real-device tests for independent resident Light-ASD requests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from voice_studio.workers import asd_batch as service


def sample(frames, seed):
    """Produce repeatable independent crops with matching acoustic lengths."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 256, (frames, 112, 112), dtype=np.uint8),
            rng.standard_normal((frames*4, 13), dtype=np.float32))


@skipUnless(np is not None, "Requires vision runtime")
class Contracts(TestCase):
    """Check wire limits, stable response ordering and fail-closed selection."""

    def test_preload(self):
        """Release the probe and recover if a speculative process does not start."""
        route = Mock()
        connect = Mock()
        sdk = Mock(connect_or_start=connect)
        with (patch.object(service, "select", return_value=route),
              patch.dict(sys.modules, {"ag_container.resident": sdk}),
              patch.object(service.policy, "event") as event):
            service.preload(None, None)
            connect.return_value.close.assert_called_once_with()
            connect.side_effect = TimeoutError
            service.preload(None, None)
            event.assert_called_with("asd_service_miss", reason="TimeoutError")
            route.attempt.assert_not_called()

    def test_bounds(self):
        """A malformed packet never changes another track's data."""
        video, audio = sample(24, 531)
        raw = service.encode(video[::-1], audio)
        v, a = service.decode(raw)
        np.testing.assert_array_equal(v, video[::-1])
        np.testing.assert_array_equal(a, audio)
        for packet in (b"", raw[:-1], raw + b"x", b"fake" + raw[4:], raw[:-4] + b"\xff"*4):
            with self.assertRaises(ValueError):
                service.decode(packet)
        for pair in ((video, audio[1:]), (video, audio * np.nan), sample(service.LIMIT + 1, 4)):
            with self.assertRaises(ValueError):
                service.encode(*pair)

    def test_reply_order(self):
        """Keep independent per-client lengths even with one invalid packet."""
        scorer = Mock(merged=1)
        scorer.score.return_value = [np.full(13, .8), np.full(18, -.2)]
        group = [(None, service.encode(*sample(13, 21))), (None, b"!"),
                 (None, service.encode(*sample(18, 31)))]
        dispatch = service.Dispatcher(scorer, startup_ms=100.25)
        a, b, c = dispatch(group)
        first = service.parse(a, 13)[1]
        self.assertEqual(first["startup_ms"], 100.25)
        self.assertEqual(first["group"], service.parse(c, 18)[1]["group"])
        self.assertEqual(first["group"] + 1, service.parse(dispatch(group)[0], 13)[1]["group"])
        self.assertIsNone(b)
        np.testing.assert_array_equal(service.parse(a, 13)[0], np.full(13, .8))
        np.testing.assert_array_equal(service.parse(c, 18)[0], np.full(18, -.2))
        self.assertEqual(service.parse(c, 18)[1]["clients"], 2)
        with self.assertRaises(ValueError):
            service.parse(a, 18)

    def test_disconnect_then_fresh_window(self):
        """Retire a broken client for this window, then accept a new worker connection."""
        packet = sample(13, 92)
        scorer = Mock(merged=0)
        scorer.score.return_value = [np.full(13, .8)]
        response, = service.Dispatcher(scorer)([(None, service.encode(*packet))])
        failed, good = Mock(), Mock()
        failed.request.side_effect = ConnectionResetError
        good.request.return_value = response
        sdk = Mock()
        sdk.connect_or_start.side_effect = [failed, good]
        with patch.dict(sys.modules, {"ag_container.resident": sdk}), \
                patch.object(service.MANAGER, "plan", return_value=Mock(gpu=True)), \
                patch.object(service.service_pool, "directory", return_value=Path("/tmp")), \
                patch.object(service.policy, "event"):
            with closing(service.BatchRoute("mps", "model")) as route:
                self.assertIsNone(route.attempt(*packet))
                self.assertIsNone(route.attempt(*packet))
                failed.close.assert_called_once()
                self.assertEqual(sdk.connect_or_start.call_count, 1)
            with closing(service.BatchRoute("mps", "model")) as next_route:
                np.testing.assert_array_equal(next_route.attempt(*packet), np.full(13, .8))
            good.close.assert_called_once()

    def test_numeric_risks(self):
        """Close speech thresholds, display rounding and ties require the original scorer."""
        self.assertTrue(service.uncertain(np.array([-.000001]), []))
        self.assertTrue(service.uncertain(np.array([.1255]), [(0, 1)]))
        self.assertTrue(service.uncertain(np.array([.1, .10001]), [(0, 2)]))
        self.assertFalse(service.uncertain(np.array([-.2, .1]), [(0, 2)]))

    @patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_BATCH="1")
    def test_forced_cpu(self):
        """Never promote explicit CPU settings to a resident accelerator."""
        for overrides in ({"AG_MEDIA_ASD_DEVICE": "cpu"}, {"AG_MEDIA_PILOT_DEVICE": "cpu"},
                          {"AG_MEDIA_ASD_DEVICE": "cpu-shared"}, {"AG_MEDIA_ASD_BATCH": "0"}):
            with patch.dict(os.environ, overrides):
                self.assertIsNone(service.select(None, None))


@skipUnless(np is not None and (os.getenv("AG_MEDIA_ASD_CPU_REAL") == "1"
                                or os.getenv("AG_MEDIA_ASD_REAL") == "1"), "Requires installed Light-ASD")
class RealCPU(TestCase):
    """Check shape changes and clip isolation independently of GPU availability."""

    @patch.dict(os.environ, AG_MEDIA_ASD_BATCH="1")
    def test_uncertain_retries_on_cpu(self):
        """Bypass an explicit local GPU route after a failed resident attempt."""
        from types import SimpleNamespace
        from voice_studio.workers import asd_routing, light_asd_worker as worker
        samples = np.zeros(13 * 640, dtype=np.int16)
        self.enterContext(patch("scipy.io.wavfile.read", return_value=(16000, samples)))
        args = SimpleNamespace(audio="", weights="")
        batch, local = Mock(), Mock(device="mps")
        batch.attempt.return_value = None
        self.enterContext(patch.object(service, "select", return_value=batch))
        self.enterContext(patch.object(asd_routing, "WindowRoute", return_value=local))
        self.enterContext(patch.object(worker, "is_replacement", return_value=False))
        self.enterContext(patch.object(worker, "model_resource", return_value="pinned"))
        self.enterContext(patch.object(worker, "load_model", return_value=(None, None)))
        self.enterContext(patch.object(worker, "build_features", return_value=sample(13, 71)))
        cpu = self.enterContext(patch.object(worker, "audio_visual_scores", return_value=-np.ones(13)))
        frames = np.zeros((13, 112, 112), np.uint8)
        tracks = [[(n, None) for n in range(13)]]
        spans = [dict(start_ms=0, end_ms=520, candidates=[])]
        worker.score_spans(args, frames, tracks, {1: 1}, spans)
        batch.close.assert_called_once()
        local.attempt.assert_not_called()
        cpu.assert_called_once()
        self.assertEqual(spans[0]["candidates"][0]["positive_frames"], 0)

    def test_short_tail_and_isolation(self):
        """Reuse the same model across batches with a changed peer and a shortened tail."""
        from voice_paths import model_path
        from voice_studio.workers import asd_compute, asd_tensor, light_asd_worker
        weights = model_path("vision", "light-asd", "pretrain_AVA_CVPR.model")
        model, classifier = light_asd_worker.load_model(weights)
        grouped = asd_tensor.TensorScorer(model, classifier, "cpu")
        grouped.qualify(model, classifier, service.MARGIN)
        control = asd_compute.DeviceScorer(model, classifier, "cpu", "fp32")
        keep = sample(53, 116)
        expected = control.score(*keep)
        for other in (sample(53, 322), sample(12, 77), sample(157, 4)):
            a, b = grouped.score([keep, other])
            np.testing.assert_allclose(a, expected, atol=1e-4, rtol=0)
            np.testing.assert_allclose(b, control.score(*other), atol=1e-4, rtol=0)
        only, = grouped.score([keep])
        np.testing.assert_allclose(only, expected, atol=1e-4, rtol=0)


@skipUnless(np is not None and os.getenv("AG_MEDIA_ASD_REAL") == "1", "Requires local Light-ASD and GPU")
class RealDevice(TestCase):
    """Use the installed checkpoint and independent clients over a real socket."""

    @patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_ASD_BATCH="1", AG_MEDIA_ASD_DEVICE="auto",
                AG_MEDIA_PILOT_DEVICE="auto", AG_MEDIA_PILOT_IDLE_SECONDS="3")
    def test_two_tracks(self):
        """Compare independent logits, long block boundaries and a concurrent forward."""
        from voice_paths import model_path
        from voice_studio.workers import asd_compute, light_asd_worker
        root = self.enterContext(TemporaryDirectory(dir="/tmp"))
        self.enterContext(patch.dict(os.environ, AG_MEDIA_SERVICE_ROOT=root))
        weights = Path(model_path("vision", "light-asd", "pretrain_AVA_CVPR.model"))
        net, classifier = light_asd_worker.load_model(weights)
        cpu = asd_compute.DeviceScorer(net, classifier, "cpu", "fp32")
        routes = []
        for _ in range(2):
            route = service.select(asd_compute, weights)
            self.assertIsNotNone(route)
            routes.append(self.enterContext(closing(route)))
        events = self.enterContext(patch.object(service.policy, "event"))
        entries = [sample(24, 103), sample(24, 704)]
        for lane, pair in zip(routes, entries, strict=True):
            np.testing.assert_allclose(lane.attempt(*pair), cpu.score(*pair), atol=1e-4, rtol=0)
        gate = Barrier(2)

        def send(i):
            """Allow both clients to submit a complete independent request."""
            gate.wait(timeout=5)
            return routes[i].attempt(*entries[i])

        with ThreadPoolExecutor(max_workers=2) as pool:
            for entries in (entries, [sample(158, 104), sample(29, 229)], entries):
                actual = list(pool.map(send, range(2)))
                for pair, row in zip(entries, actual, strict=True):
                    np.testing.assert_allclose(row, cpu.score(*pair), atol=1e-4, rtol=0)
        telemetry = [event.kwargs for event in events.call_args_list if event.args[0] == "asd_batch"]
        self.assertEqual(len({entry["pid"] for entry in telemetry}), 1)
        self.assertTrue(any(entry["clients"] == 2 and entry["merged"] for entry in telemetry))
