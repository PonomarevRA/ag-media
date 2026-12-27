"""Validate speculative scene scheduling against the ordinary final visual inputs."""
from concurrent.futures import Future
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voice_studio.core.analysis_cancel import AnalysisCancelled
from voice_studio.vision import scene_overlap as lane
from voice_studio.vision.video_activity_chunks import ActivityTimeline
from voice_studio.vision.video_scene import ScanCancellation


def report(count, starts):
    """Supply just the per-window data needed by the standard and early paths."""
    return dict(timeline=dict(frames=[[[1, .1, .2, .3, .4, 0, 1]] for _ in range(count)], stepMs=40),
                faceTracking={}, editorTimeline=dict(shots=[dict(startMs=t) for t in starts]), spans=[])


class SceneTests(unittest.TestCase):
    """Test prerequisites, actual overlap, staged callbacks and rejection before publication."""

    def setUp(self):
        """Use a private source identity so file replacement can be tested without decoding."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.video = self.folder / 'video.test'
        self.video.write_bytes(b'one')

    def test_source_clock(self):
        """Compare overlap trimming against ActivityTimeline including a fractional final frame."""
        plan = [(0, 1000, 0, 1040), (1000, 1492, 920, 1492)]
        local = {0: report(26, [0, 440, 1000]), 920: report(14, [0, 80, 480])}
        state = dict(tasks=[], plan=plan, workers=[SimpleNamespace(scene_masks=local)])
        view = lane.prepared_view(state)
        timeline = ActivityTimeline(1492)
        for start, end, offset, _ in plan:
            timeline.add(local[offset], start, end, offset, {})
        expected = timeline.data(1492)
        self.assertEqual(lane.scene_signature(view), lane.scene_signature(expected))
        expected['timeline']['frames'][1][0][5] = 1
        self.assertEqual(lane.scene_signature(view), lane.scene_signature(expected))
        local.pop(920)
        self.assertIsNone(lane.prepared_view(state))

    def test_actual_overlap(self):
        """Require the real scene callback to enter before the simulated ASR can return."""
        started, finish = Event(), Event()
        data = [{'rows': [1]}]
        events, previews, outputs = [], [], []

        def review(video, work, formats, evidence, **args):
            """Keep unverified predictions private until the foreground accepts them."""
            lane.SPECULATIVE.get().starts = [400]
            args['prepared_scan']()[0]['rows'].clear()
            args['publish_preview']({'partial': True})
            image = self.folder / 'test.png'
            image.write_bytes(b'image')
            args['publish_mosaic'](0, image, None)
            started.set()
            if not finish.wait(2):
                raise AssertionError('no concurrent foreground')
            return dict(status='ok', interfaceScrolls=[{}])

        def publish(index, path, markdown):
            """Consume the retained file just like the cache capture callback."""
            outputs.append((index, path.read_bytes(), markdown))

        with (patch('voice_studio.vision.video_scene.review_scene', review),
              patch('voice_studio.compute_schedule.scene_ready') as ready,
              patch.object(lane, 'event') as telemetry, ExitStack() as stack):
            job = lane.start_scene(stack, self.video, self.folder, 'f', 'small-detail', False, lambda: data, True, True)
            job.speech_start = perf_counter()
            self.assertTrue(started.wait(2))
            self.assertEqual(data, [{'rows': [1]}])
            self.assertIsNone(lane.start_scene(stack, self.video, self.folder, 'f', 'basic', False, lambda: data, False, False))
            self.assertEqual((previews, outputs), ([], []))
            ready.assert_not_called()
            job.speech_end = perf_counter()
            job.confirm(self.video, {})
            finish.set()
            result = job.consume(self.video, {}, events.append, publish, previews.append)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(previews, [{'partial': True}])
            self.assertEqual(outputs, [(0, b'image', None)])
            ready.assert_called_once_with('f', [400], {})
            self.assertTrue(telemetry.call_args.kwargs['accepted'])
            self.assertEqual([e['state'] for e in events], ['running', 'done'])

    def completed(self):
        """Make an already-finished speculative result with no externally visible artifacts."""
        job = lane.EarlyScene('f', self.folder, ScanCancellation(None))
        job.source_id = lane.identity(self.video)
        job.signature = lane.scene_signature(report(5, [0]))
        job.started, job.finished, job.speech_start, job.speech_end = 1, 4, 0, 3
        job.future = Future()
        return job

    def test_incomplete_prediction(self):
        """A nominally successful scene with failed sublayers must retry without publication."""
        for failure in [dict(interfaceStatus="partial"), dict(stages={"objects":"failed"}),
                        dict(depthAssist={"status":"partial"}), dict(frameChanges={"status":"failed"})]:
            job = self.completed()
            job.preview = {"partial": True}
            job.future.set_result(dict(status="ok", **failure))
            with patch("voice_studio.runtime_policy.reject") as reject:
                self.assertIsNone(job.consume(self.video, report(5,[0]), self.fail, self.fail, self.fail))
                reject.assert_called_once_with("scene","worker")

    def test_rejects_mismatch(self):
        """Never reuse predictions with changed masks, changed cuts or changed source identity."""
        with patch('voice_studio.runtime_policy.reject') as reject:
            for change in ['box', 'cut', 'file']:
                current = report(5, [0])
                job = self.completed()
                job.future.set_result(dict(status='ok'))
                if change == 'box':
                    current['timeline']['frames'][2][0][2] = .8
                elif change == 'cut':
                    current['editorTimeline']['shots'].append(dict(startMs=120))
                else:
                    self.video.write_bytes(b'two longer')
                self.assertIsNone(job.consume(self.video, current, self.fail, self.fail, self.fail))
            self.assertEqual(reject.call_count, 3)

    def test_cancellation_and_failure(self):
        """Propagate cancellation and disconnects, but fall back after speculative failure."""
        for error in [AnalysisCancelled(), BrokenPipeError(), ConnectionResetError(), ValueError()]:
            job = self.completed()
            job.future.set_exception(error)
            if isinstance(error, ValueError):
                self.assertIsNone(job.consume(self.video, {}, self.fail, None, None))
            else:
                with self.assertRaises(type(error)):
                    job.consume(self.video, {}, self.fail, None, None)

    def test_unavailable_inputs(self):
        """No speculative worker may start without its face masks or a scheduled scan."""
        with ExitStack() as stack:
            self.assertIsNone(lane.start_scene(stack, self.video, self.folder, 'f', 'basic', True, lambda: (), False, False))
            self.assertIsNone(lane.start_scene(stack, self.video, self.folder, 'f', 'basic', False,
                                               lane.ignore_progress, False, False))

    def test_real_pipeline_handoff(self):
        """Run foreground control flow, require scene entry during ASR and preserve publication order."""
        from contextlib import nullcontext
        from voice_studio.speech import media_transcript as media
        from voice_studio.model_manager import MANAGER
        from voice_studio import runtime_policy

        started, speech_done = Event(), Event()
        phases = []

        def asr(*args, **kwargs):
            """Leave the recognition boundary only when the full scene model has started."""
            self.assertTrue(started.wait(2))
            result = dict(durationMs=2000, language='en', text='', segments=[])
            kwargs['publish']('base', result)
            speech_done.set()
            return result

        def scene(*args, **kwargs):
            """Return one fake detector result, exercising the real pipeline around it."""
            started.set()
            self.assertTrue(speech_done.wait(2))
            return dict(status='ok', shotColors=[], frames=[])

        class Cache:
            """Model a fresh, nonselective upload without a persistent workspace."""
            manifest = {"layers": {}}

            def run(self, name, settings, key, callback, *args, **kwargs):
                """Force the cache-miss path."""
                return callback()

            def scene(self, view, sampling, work, callback, mosaic, emit):
                """No existing scene or mosaic."""
                return callback(mosaic)

        with (patch.object(media, 'audio_offset', return_value=0),
              patch.object(media, 'ffmpeg'), patch.object(media, 'transcribe_wav', asr),
              patch.object(media, 'schedule_scene_scan', return_value=(0, lambda: ([1], 1))),
              patch.object(media, 'scene_scan_delay', return_value=7),
              patch.object(media, 'analyze_audio_scene', return_value={}),
              patch.object(media, 'graph_active', return_value=True),
              patch.object(media, 'admit_group', return_value=True),
              patch.object(media, 'build_moodbook', return_value=[]),
              patch.object(media, 'select_sound_classifier', return_value='auto'),
              patch.object(MANAGER, 'plan', return_value=SimpleNamespace(overlap=True)),
              patch.object(runtime_policy, 'enabled', return_value=True),
              patch('voice_studio.graph.media_stage_cache.incremental_stages', return_value=nullcontext(Cache())),
              patch('voice_studio.vision.video_scene.review_scene', side_effect=scene) as worker,
              patch.object(media, 'review_scene', side_effect=AssertionError('unexpected second run'))):
            data = media.transcribe_media(self.folder, 'en', self.video, scene=True,
                                          publish=lambda key, detail: phases.append(key))
            self.assertEqual(worker.call_count, 1)
            self.assertEqual(data['sceneEvidence']['status'], 'ok')
            self.assertEqual(phases, ['base', 'audio', 'scene'])

    def test_prepare_worker_limits(self):
        """The optional third window exposes no thumbnail, descriptor, track score or image."""
        try:
            from voice_studio.workers import light_asd_worker as worker
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "numpy"}:
                raise
            self.skipTest(str(exc))
        track = [(i, (1, 2, 3, 4)) for i in range(3)]
        scan = SimpleNamespace(frames=[0]*3, tracks=[track], width=10, height=10,
                               shots=[dict(startMs=0, jpeg='private')])
        for flag, bound in [('0', 2), ('1', 3)]:
            pending = {}
            with (ExitStack() as stack, patch.dict(worker.os.environ, AG_MEDIA_SCENE_MASKS=flag),
                  patch.object(worker, 'prepare_scan', return_value=(None, scan))):
                for index in range(bound):
                    args = SimpleNamespace(prepare=str(index))
                    data = worker.run(args, pending=pending)
                    stack.callback(pending[str(index)][0].close)
                    self.assertEqual(data['prepared'], str(index))
                    if flag == '0':
                        self.assertEqual(list(data), ['prepared'])
                    else:
                        self.assertEqual(data['editorTimeline']['shots'], [dict(startMs=0)])
                        self.assertEqual(lane.scene_signature(data), lane.scene_signature(report(3, [0])))
                with self.assertRaises(ValueError):
                    worker.run(SimpleNamespace(prepare='extra'), pending=pending)

    def test_local_retirement_preserves_upload_cancellation(self):
        """A retired plan may retry, while an explicit upload cancellation must unwind."""
        from voice_studio.core.analysis_cancel import analysis_cancellation

        task = Future()
        task.set_exception(AnalysisCancelled())
        local, upload = Event(), Event()
        local.set()
        state = dict(tasks=[task], cancel=local)
        with analysis_cancellation(upload):
            self.assertIsNone(lane.prepared_view(state))
            upload.set()
            with self.assertRaises(AnalysisCancelled):
                lane.prepared_view(state)


class WarmupTests(unittest.TestCase):
    """Bound the private import hint to an admitted scene worker and its source future."""

    def test_only_complete_a_short_tail_for_an_admitted_scene(self):
        """A final partial window may join a matching plan, never a cancelled one."""
        from voice_studio.vision import early_activity as early
        from voice_studio.vision.video_activity_chunks import activity_windows

        windows = list(activity_windows(60060))[::3]
        worker = SimpleNamespace(scene_masks={0: {}, 1: {}})
        cancel = Event()
        self.assertFalse(early.finish_scene_tail(worker, windows, 2, cancel))
        worker.finish_scene_tail = True
        self.assertTrue(early.finish_scene_tail(worker, windows, 2, cancel))
        self.assertFalse(early.finish_scene_tail(worker, list(activity_windows(69000))[::3], 2, cancel))
        worker.scene_masks.clear()
        self.assertFalse(early.finish_scene_tail(worker, windows, 2, cancel))
        worker.scene_masks.update({0: {}, 1: {}})
        cancel.set()
        self.assertFalse(early.finish_scene_tail(worker, windows, 2, cancel))

    def test_prepares_same_worker(self):
        """The warmup must run before decoding finishes, with zero extra worker instances."""
        from unittest.mock import Mock
        from voice_studio.vision import early_activity as early

        decoded = Future()
        worker = Mock(scene_masks={})

        def ready(args, timeout):
            """Complete the decode only after the worker has been contacted."""
            self.assertEqual(args[0], '--warm-imports')
            self.assertFalse(decoded.done())
            decoded.set_result('verified-video')
            return {'ready': True}

        worker.request.side_effect = ready
        with (patch.dict(early.os.environ, AG_MEDIA_SCENE_WARMUP='1', AG_MEDIA_ASD_PRELOAD='1'),
              patch.object(early.MANAGER, 'plan', return_value=None),
              patch.object(early.flow_schedule, 'can_prepare', return_value=True),
              patch('voice_studio.vision.video_revolver.raw_activity_window', return_value={}) as scan):
            early.prepare(worker, [(0, 100, 0, 100)], 'original', 'fmt', None, Event(), Event(), None, decoded)
            worker.request.assert_called_once()
            self.assertEqual(scan.call_args.args[0], 'verified-video')
            self.assertIs(scan.call_args.args[-1], worker)
            worker.close_child.assert_not_called()

    def test_miss_cancel_and_disable(self):
        """Never retry warmup after timeout or cancellation. Disabled mode emits no request."""
        from unittest.mock import Mock
        from voice_studio.vision import early_activity as early

        worker = Mock(scene_masks={})
        with patch.dict(early.os.environ, AG_MEDIA_SCENE_WARMUP='0'):
            self.assertTrue(early.warm_imports(worker))
            worker.request.assert_not_called()
        with patch.dict(early.os.environ, AG_MEDIA_SCENE_WARMUP='1', AG_MEDIA_ASD_PRELOAD='1'):
            worker.request.side_effect = TimeoutError()
            early.prepare(worker, [], None, 'fmt', None, Event(), Event(), None, Future())
            worker.request.assert_called_once()
            worker.request.side_effect = AnalysisCancelled()
            with self.assertRaises(AnalysisCancelled):
                early.prepare(worker, [], None, 'fmt', None, Event(), Event(), None, Future())
            self.assertEqual(worker.request.call_count, 2)
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(AnalysisCancelled):
                early.prepare(worker, [], None, 'fmt', None, Event(), cancelled, None, Future())
            self.assertEqual(worker.request.call_count, 2)

    def test_import_hint_uses_existing_startup(self):
        """Prepare and warmup share a single import task and do not invoke the model loader."""
        from voice_studio.workers import asd_startup
        try:
            from voice_studio.workers import light_asd_worker as worker
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "numpy"}:
                raise
            self.skipTest(str(exc))
        hint = ['--warm-imports', __file__]
        started = asd_startup.WorkerStartup()
        self.addCleanup(started.close)
        with (patch.dict(worker.os.environ, AG_MEDIA_SCENE_MASKS='1', AG_MEDIA_ASD_PRELOAD='1'),
              patch.object(asd_startup.flow_schedule, 'enabled', return_value=True),
              patch.object(asd_startup.MANAGER, 'plan', return_value=None),
              patch.object(asd_startup, 'can_start', return_value=True),
              patch.object(asd_startup, 'warm_modules') as warm, patch.object(worker, 'load_model') as load):
            self.assertEqual(worker.handle_window(hint, {}, None, started), {'ready': True})
            started.begin(SimpleNamespace(prepare=True))
            started.finish()
            warm.assert_called_once()
            load.assert_not_called()
