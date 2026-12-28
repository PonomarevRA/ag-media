"""Regressions for a memory drop after the native scanners have been admitted."""
import os
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from voice_studio.core import memory_budget
from voice_studio.model_manager import Plan
from voice_studio.vision import early_activity as lane, activity_window_pool as pool
from voice_studio.vision import activity_proxies


@patch.dict(os.environ, {"AG_MEDIA_PILOT":"1", "AG_MEDIA_RESIDENT_SCAN":"1"}, clear=True)
class ResidentScanTests(unittest.TestCase):
    """Grant reuse must never create new CPU capacity or ignore a missing reservation."""

    def test_live_owner_only(self):
        """The camera window can continue only with a living child and spare memory."""
        process = Mock()
        process.poll.return_value = None
        worker = SimpleNamespace(admitted_scan=True, process=process)
        plan = Plan(14, 49152, 3344, 2, False, True)
        with patch.object(memory_budget, "available_mib", return_value=5300) as free:
            self.assertTrue(lane.paid_scan(worker, plan))
            process.poll.return_value = 0
            self.assertFalse(lane.paid_scan(worker, plan))
            process.poll.return_value = None
            free.return_value = 4095
            self.assertFalse(lane.paid_scan(worker, plan))
            free.side_effect = memory_budget.MemoryBudgetError()
            self.assertFalse(lane.paid_scan(worker, plan))
            free.assert_called()

    def test_single_scoring_lane_preserves_order(self):
        """Shrinking the scoring lane to one must not lose existing owners."""
        owners = [Mock(), Mock(), Mock()]
        token = lane.CURRENT.set({"scene_requested":True})
        try:
            with patch.object(pool, "activity_lanes", return_value=1), patch.object(lane, "take_workers", return_value=owners):
                results = list(pool.ordered_windows(list(range(7)), [], [], lambda index, owner: (index, owner)))
            self.assertEqual(results, [(i, owners[i % 3]) for i in range(7)])
            for worker in owners:
                worker.close_child.assert_called_once()
        finally:
            lane.CURRENT.reset(token)

    @patch.dict(os.environ, AG_MEDIA_PROXY_PACK="1")
    @patch.object(activity_proxies, "MAX_PROXY_BYTES", 10)
    def test_pack_tail_but_keep_total_cap(self):
        """Three small windows fit, but the same byte budget still rejects a larger tail."""
        with TemporaryDirectory() as folder:
            source = Path(folder) / "input.mp4"
            source.write_bytes(b"source")
            key = activity_proxies.signature(source)
            proxy = Path(folder) / "proxy.mp4"
            cache = activity_proxies.WindowProxies()
            self.addCleanup(cache.close)
            for index, size in enumerate((9, 9, 3, 2, 1)):
                proxy.write_bytes(bytes(size))
                cache.save((source, index), proxy, key)
            self.assertEqual(set(cache.entries), {(source, 0), (source, 1), (source, 3)})
            source.write_bytes(b"changed")
            self.assertFalse(cache.take((source, 3), proxy))
            with self.assertRaises(ValueError):
                cache.verify_tracks((source, 3))
