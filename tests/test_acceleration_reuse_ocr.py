"""Verify scene-local sharing independently of any installed OCR engine."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from voice_studio.core.optional_runtime import runtime_path, runtime_ready
from voice_studio.vision import scene_ocr_reuse as reuse


def words(label):
    """Produce a known box in crop coordinates."""
    return [{"text": label, "score": .99, "box": [.1, .2, .3, .4]}]


class SceneCacheTests(unittest.TestCase):
    """Exercise exact matching, isolation, cache bounds and error handling."""

    def setUp(self):
        """Create distinct frame paths with a transient label between two equal crops."""
        self.enterContext(patch.dict(os.environ, AG_MEDIA_PILOT="1", AG_MEDIA_OCR_REUSE="1"))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = []
        for i, label in enumerate(["SAVE 1", "SAVE 2", "SAVE 1", "SAVE 1"]):
            path = root / str(i)
            path.write_text(label)
            self.jobs.append((33 * i, path, (i / 10, 0, .5, 1), 100, 50))
        self.calls = []

    def engine(self, jobs, **options):
        """Simulate a deterministic provider that only sees encoded crop data."""
        self.calls.append([j[0] for j in jobs])
        return [words(job[1].read_text()) for job in jobs], {"engine": "ok"}

    def test_isolation_and_copies(self):
        """Neither prior results nor mutations of boxes and statuses can escape their slot."""
        with reuse.scene_ocr_run(None, 0) as cache:
            self.assertIsNone(reuse.ACTIVE_SCENE_OCR.get())
            a, status = cache.read_native(self.jobs[:3], self.engine, ())
            status["engine"] = "partial"
            a[0][0]["box"][0] = 9
            self.assertEqual(a[2], words("SAVE 1"))
            b, status = cache.read_native(self.jobs[3:], self.engine, ())
            self.assertEqual(b, [words("SAVE 1")])
            self.assertEqual(status["engine"], "ok")
        self.assertIsNone(reuse.current_scope())
        with reuse.scene_ocr_run(None, 0) as cache:
            cache.read_native(self.jobs[3:], self.engine, ())
        self.assertEqual(self.calls, [[0, 33], [99]])

    def test_failure_does_not_spread(self):
        """Retry duplicate slots after partial backend reads and avoid stale inflight claims."""
        with reuse.scene_ocr_run(None, 0) as cache:
            with self.assertRaises(RuntimeError), cache.request(4):
                cache.read_native(self.jobs, self.fail_read, ())
            self.assertFalse(cache.inflight)
            before = cache.dispatched
            with cache.request(2):
                out, _ = cache.read_native(self.jobs[2:], self.partial, ())
            self.assertEqual(out, [None, None])
            self.assertEqual(cache.dispatched - before, 2)
            self.assertFalse(cache.cache)

    @staticmethod
    def fail_read(jobs):
        """Simulate an aborted worker."""
        raise RuntimeError()

    @staticmethod
    def partial(jobs):
        """Report a backend failure separately for each attempted slot."""
        return [None] * len(jobs), {"engine": "partial"}

    def test_parallel(self):
        """Let independent work proceed while another request owns the shared slot."""
        started = Event()
        release = Event()

        def first(jobs):
            """Occupy one worker until the other claims a second crop."""
            started.set()
            self.assertTrue(release.wait(3))
            return self.engine(jobs)

        def second(jobs):
            """A duplicate must not block the rest of the batch."""
            release.set()
            return self.engine(jobs)

        with reuse.scene_ocr_run(None, 0) as cache, ThreadPoolExecutor(max_workers=2) as pool:
            result = pool.submit(cache.read_native, self.jobs[:1], first, ())
            self.assertTrue(started.wait(3))
            other = pool.submit(cache.read_native, self.jobs[1:3], second, ())
            self.assertEqual(other.result(timeout=4)[0], [words("SAVE 2"), words("SAVE 1")])
            self.assertEqual(result.result(timeout=4)[0], [words("SAVE 1")])
            self.assertEqual(cache.joined, 1)
            self.assertCountEqual(self.calls, [[0], [33]])

    def test_reserve_and_eviction(self):
        """Charge unique crops, keep targeted capacity and evict old entries."""
        pilot = {"limit": 2, "sampling": "baseline"}
        with patch.object(reuse, "MAX_CACHE_ENTRIES", 1), reuse.scene_ocr_run(pilot, 1) as cache:
            with cache.request(3):
                out, _ = cache.read_native(self.jobs[:3], self.engine, ())
            self.assertEqual(out, [words("SAVE 1"), None, words("SAVE 1")])
            with cache.targeted(), cache.request(1):
                cache.read_native(self.jobs[1:2], self.engine, ())
            self.assertEqual(cache.summary()["dropped"], 1)
            self.assertEqual(len(cache.cache), 1)
            self.assertEqual(self.calls, [[0], [33]])

    @unittest.skipUnless(runtime_ready("vision"), "Requires Studio vision dependencies")
    def test_provider_and_projection(self):
        """Preserve one-frame text, offsets, ordering, retry eligibility and recognition settings."""
        sys.path.insert(0, str(runtime_path("vision")))
        try:
            from voice_studio.vision import scene_ocr as ocr
        finally:
            sys.path.pop(0)
        self.enterContext(patch.object(ocr, "execution_scope", nullcontext))
        self.enterContext(patch.object(ocr, "is_replacement", return_value=False))
        self.enterContext(patch.object(ocr, "read_batches", self.engine))
        recognize = ocr.measure_scene_ocr(ocr.recognize.__wrapped__.__wrapped__)
        with patch.dict(os.environ, AG_MEDIA_OCR_REUSE="0"), reuse.scene_ocr_run(None, 0):
            baseline, _ = recognize(self.jobs)
        with reuse.scene_ocr_run(None, 0) as cache:
            current, _ = recognize(self.jobs[:3])
            later, _ = recognize(self.jobs[3:])
            self.assertEqual({**current, **later}, baseline)
            self.assertEqual(current[33][0]["text"], "SAVE 2")
            self.assertEqual(current[66][0]["box"], [.25, .2, .15, .4])
            self.assertEqual(self.calls, [[0, 33, 66, 99], [0, 33]])
            self.assertEqual(cache.summary()["reused"], 2)
            for option in (dict(page_mode=7), dict(tess_language="rus"), dict(tess_min_score=81),
                           dict(backend="tesseract"), dict(compile_vision=False)):
                recognize(self.jobs[:1], **option)
            self.assertEqual(cache.dispatched, 7)
            self.assertEqual(cache.summary()["dropped"], 0)

    @unittest.skipUnless(runtime_ready("vision"), "Requires Studio vision dependencies")
    def test_adaptive_retry_alignment(self):
        """Empty cached slots must participate in each frame's own adaptive verification."""
        sys.path.insert(0, str(runtime_path("vision")))
        try:
            from voice_studio.vision import scene_ocr as ocr
            from voice_studio.vision import recognition_ocr_retry as retry
        finally:
            sys.path.pop(0)
        self.enterContext(patch.object(ocr, "adaptive_inputs_enabled", return_value=True))
        self.enterContext(patch.object(ocr, "read_batches", return_value=([[]], {"engine": "ok"})))
        check = self.enterContext(patch.object(retry, "retry_empty_ocr", return_value=[[], words("FLASH")]))
        with reuse.scene_ocr_run(None, 0):
            result, _ = ocr.recognize.__wrapped__.__wrapped__(self.jobs[2:])
        self.assertEqual(check.call_args.args[:2], (self.jobs[2:], [[], []]))
        self.assertEqual(list(result), [99])


class StreamRecoveryTests(unittest.TestCase):
    """Exercise partial progress and restart without requiring Vision."""

    def test_only_retry_unfinished_crops(self):
        """Preserve valid empty readings and complete later slots in the original order."""
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import scene_ocr, ocr_session
        import json

        sessions = Mock()
        sessions.read.side_effect = [[[]] * 12, None]
        binary = inference_pilot.ROOT / "bin/scene-ocr"
        token = ocr_session.ACTIVE.set(sessions)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        with patch.object(scene_ocr.subprocess, "check_output", return_value='[[{"text":"ok"}]]') as retry:
            rows = scene_ocr.vision_batches(binary, [(i, str(i)) for i in range(13)], 1)
        self.assertEqual(rows, [[]] * 12 + [[{"text": "ok"}]])
        self.assertEqual(json.loads(retry.call_args.kwargs["input"]), ["12"])

    def test_all_null_releases_worker(self):
        """A child with only failed crops must not serve the next request."""
        from time import monotonic
        from unittest.mock import Mock
        from voice_studio.vision.ocr_session import Lane

        lane = Lane()
        child = lane.process = Mock()
        executor = Mock()
        executor.submit.return_value.result.return_value = [None]
        self.assertIsNone(lane.read(executor, "unused", ["image"], monotonic() + 10))
        self.assertIsNone(lane.process)
        child.wait.assert_called_once()

    def test_cold_start_then_warm_and_short_deadlines(self):
        """A slow initial compilation must not cost a second process or extend a caller deadline."""
        from time import monotonic
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import ocr_session, scene_ocr

        pool = Mock()
        waits = []

        def delayed_reply(timeout):
            """Model 17.5 seconds before the first result without sleeping in the suite."""
            waits.append(timeout)
            if len(waits) == 1 and timeout < 17.5:
                raise TimeoutError()
            return [[]]

        pool.submit.return_value.result.side_effect = delayed_reply
        binary = inference_pilot.ROOT / 'bin/scene-ocr'
        with patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0"), patch.object(ocr_session.subprocess, "Popen") as start:
            scope = ocr_session.Sessions(pool)
            for seconds in (25, 40, 6):
                self.assertEqual(scene_ocr.stream_crops(scope, binary, ["a"], monotonic() + seconds), [[]])
            self.assertEqual(start.call_count, 1)
            self.assertGreater(waits[0], 17.5)
            self.assertLessEqual(waits[0], 25)
            self.assertLessEqual(waits[1], 8)
            self.assertLessEqual(waits[2], 6)
            self.assertIsNone(scope.read(binary, ["expired"], monotonic() - 1))
            self.assertEqual(len(waits), 3)

    def test_first_group_avoids_duplicate_compilation(self):
        """Open one stream for the initial group, then permit the regular split."""
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import ocr_session, scene_ocr

        binary = inference_pilot.ROOT / "bin/scene-ocr"
        jobs = [(i, str(i)) for i in range(24)]
        with patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0"):
            scope = ocr_session.Sessions(Mock())
        token = ocr_session.ACTIVE.set(scope)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        with patch.object(scene_ocr, "stream_crops", side_effect=lambda s, b, items, d: items) as send:
            self.assertEqual(scene_ocr.vision_batches(binary, jobs, 2), [j[1] for j in jobs])
            self.assertEqual(send.call_count, 1)
            scope.lanes[0].starts = 1
            self.assertEqual(scene_ocr.vision_batches(binary, jobs, 2), [j[1] for j in jobs])
            self.assertEqual(send.call_count, 3)

    def test_large_batch_warms_one_stream_before_ordered_split(self):
        """Keep one shared deadline, then return both halves in original order."""
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import ocr_session, scene_ocr

        binary = inference_pilot.ROOT / "bin/scene-ocr"
        jobs = [(i, str(i)) for i in range(121)]
        with patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0"):
            scope = ocr_session.Sessions(Mock())
        scope.schedule = None
        token = ocr_session.ACTIVE.set(scope)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        with patch.object(scope, "read", return_value=["0"]) as warm, \
             patch.object(scene_ocr, "stream_crops", side_effect=lambda s, b, items, d: items) as send:
            rows = scene_ocr.vision_batches(binary, jobs, 2, allow_fallback=True)
        self.assertEqual(rows, [job[1] for job in jobs])
        self.assertEqual(warm.call_count, 1)
        self.assertEqual(warm.call_args.args[1], ["0"])
        self.assertEqual(send.call_count, 2)
        for call in send.call_args_list:
            self.assertEqual(call.args[-1], warm.call_args.args[-1])

    def test_large_batch_slow_or_stalled_start_never_launches_two_helpers(self):
        """Preserve the budget, positions and single-lane path under pressure."""
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import ocr_session, scene_ocr

        binary = inference_pilot.ROOT / "bin/scene-ocr"
        jobs = [(i, str(i)) for i in range(121)]
        with patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0"):
            scope = ocr_session.Sessions(Mock())
        token = ocr_session.ACTIVE.set(scope)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        for reply in (["0"], None):
            with patch.object(scene_ocr, "monotonic", side_effect=[1, 1, 21, 21]), \
                 patch.object(scope, "read", return_value=reply) as warm, \
                 patch.object(scope, "startup_stalled", return_value=True), \
                 patch.object(scene_ocr, "stream_crops", side_effect=lambda s, b, items, d: items) as send:
                rows = scene_ocr.vision_batches(binary, jobs, 2, allow_fallback=True)
            self.assertEqual(rows, [job[1] for job in jobs] if reply else [None] * len(jobs))
            self.assertEqual(warm.call_count, 1)
            self.assertEqual(warm.call_args.args[1:], (["0"], 41))
            self.assertEqual(send.call_count, int(bool(reply)))
            if reply:
                self.assertEqual(send.call_args.args[-1], 41)

    def test_cold_timeout_uses_existing_repair_for_each_crop(self):
        """Only automatic OCR can skip repeated cold starts, and only for this scene."""
        from unittest.mock import Mock
        from voice_studio import inference_pilot
        from voice_studio.vision import ocr_session, scene_ocr

        pool = Mock()
        pool.submit.return_value.result.side_effect = TimeoutError()
        binary = inference_pilot.ROOT / 'bin/scene-ocr'
        jobs = [(index, str(index), None, 80, 40) for index in range(3)]
        self.enterContext(patch.dict(os.environ, AG_MEDIA_OCR_BATCH="0", VOICE_SCENE_OCR="auto"))
        self.enterContext(patch.object(scene_ocr.sys, 'platform', 'darwin'))
        self.enterContext(patch.object(inference_pilot, 'enabled', return_value=True))
        self.enterContext(patch.object(inference_pilot, 'bundled_helper', return_value=binary))
        self.enterContext(patch.object(scene_ocr, 'vision_binary', return_value=None))
        self.enterContext(patch("voice_studio.vision.pp_ocr.ready", return_value=False))
        self.enterContext(patch.object(scene_ocr.shutil, "which", return_value="tesseract"))
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.enterContext(patch.object(scene_ocr, "stage_threads", return_value=2))
        self.enterContext(patch.object(scene_ocr.subprocess, "check_output", side_effect=AssertionError("relaunch")))
        start = self.enterContext(patch.object(ocr_session.subprocess, 'Popen'))
        repair = self.enterContext(patch.object(scene_ocr, 'read_tesseract', side_effect=lambda _, path, *a, **k: words(path)))
        scope = ocr_session.Sessions(pool)
        token = ocr_session.ACTIVE.set(scope)
        self.addCleanup(ocr_session.ACTIVE.reset, token)
        for _ in range(2):
            rows, stages = scene_ocr.read_batches(jobs, page_mode=11, compile_vision=True, backend=None)
            self.assertEqual(rows, [words(str(i)) for i in range(3)])
            self.assertEqual(stages, {'apple-vision': 'partial', 'tesseract': 'ok'})
        self.assertEqual(start.call_count, 1)
        self.assertEqual(repair.call_count, 6)
        self.assertTrue(scope.startup_stalled())
        self.assertFalse(ocr_session.Sessions(pool).startup_stalled())
        pool.submit.return_value.result.side_effect = None
        pool.submit.return_value.result.return_value = [[], [], []]
        rows, stages = scene_ocr.read_batches(jobs, page_mode=11, compile_vision=True, backend="apple-ocr")
        self.assertEqual(rows, [[], [], []])
        self.assertEqual(stages, {'apple-vision': 'ok'})
        self.assertEqual(start.call_count, 2)
        self.assertFalse(scope.startup_stalled())
