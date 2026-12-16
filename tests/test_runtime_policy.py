"""Regression, cancellation and timing contracts independent of actual model weights."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, time
import os
import unittest
from unittest.mock import patch

from voice_studio import regression_guard as guard, runtime_policy as runtime
from voice_studio.core.analysis_cancel import analysis_cancellation, AnalysisCancelled
from voice_studio.flow_timeline import profile_upload, rank


class PolicyTests(unittest.TestCase):
    """Exercise the same guard used by the local upload path with controlled measurements."""

    def setUp(self):
        """Keep state outside actual profiles and emulate one stable host."""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,AG_MEDIA_PILOT="1",AG_MEDIA_RUNTIME_MODE="auto",
                                     AG_MEDIA_PILOT_HOME=str(self.folder),AG_MEDIA_FRAME_SHARE="1",
                                     AG_MEDIA_SCENE_OVERLAP="1",AG_MEDIA_GEOMETRY_EXTRA="0"))
        self.enterContext(patch.object(runtime.pilot,"host",return_value="host-one"))
        self.path = self.folder/"runtime-v2.json"

    def observe(self, milliseconds, *, rejected=False, cached=False, content="file", revision="r1"):
        """Emulate the point after a real source digest and a completed, measured report."""
        with runtime.profile(perf_counter(),"ru",{"scene":True}) as run:
            runtime.bind(content,revision,False)
            if runtime.enabled("scene"):
                runtime.used("scene")
                if rejected:
                    runtime.reject("scene","mismatch")
            run.cached=cached
            run.trial.finish(run,milliseconds,{})
            return run

    def test_abba(self):
        """One slow observation is insufficient, two measured regressions block only the used path."""
        runs=[self.observe(x) for x in (13000,10000,9800,12100)]
        self.assertEqual([r.trial.group for r in runs],["candidate","control","control","candidate"])
        self.assertEqual(self.observe(10000).allowed,{"frames"})
        self.assertIn("scene",self.observe(13000,content="other").allowed)
        self.assertIn("scene",self.observe(12000,revision="r2").allowed)

    def test_one_outlier(self):
        """A single transient slowdown cannot quarantine the faster recheck."""
        for ms in (20000,10000,9800,9400):
            self.observe(ms)
        self.assertIn("scene",self.observe(9200).allowed)

    def test_corrupt_and_expired(self):
        """Recover a fresh baseline after nonnumeric or outdated state."""
        for text in ("[","42",'{"key":{"stamp":1}}'):
            self.path.write_text(text)
            self.assertEqual(guard.history(self.path),{})
        self.assertFalse(guard.valid(dict(stamp=time(),candidate=[True],control=[],blocked=[])))
        self.assertFalse(guard.valid(dict(stamp=time()-90000,candidate=[],control=[],blocked=[])))

    def test_reject_and_cache(self):
        """Keep cached reads out of latency comparisons and quarantine a validated miss."""
        self.observe(10,cached=True)
        self.assertFalse(self.path.exists())
        self.observe(9910,rejected=True)
        self.assertEqual(self.observe(9500).allowed,{"frames"})
        self.assertNotIn("mismatch",self.path.read_text())

    def test_trial_override(self):
        """A controlled benchmark never mutates learned state."""
        with patch.dict(os.environ,AG_MEDIA_RUNTIME_MODE="control"):
            self.assertFalse(self.observe(24000).allowed)
        with patch.dict(os.environ,AG_MEDIA_RUNTIME_MODE="trial",AG_MEDIA_FRAME_SHARE="0"):
            self.assertEqual(self.observe(20000).allowed,{"scene"})
        self.assertFalse(self.path.exists())

    def test_gate(self):
        """Ensure an outstanding speaker blocks geometry even in a different upload."""
        gate=runtime.CpuGate()
        waiting,started=Event(),Event()

        def geometry():
            """Report entering the queue and then starting computation."""
            waiting.set()
            with gate.hold(False):
                started.set()

        with ThreadPoolExecutor(1) as pool:
            with gate.hold(True):
                done=pool.submit(geometry)
                self.assertTrue(waiting.wait(1))
                self.assertFalse(started.wait(.04))
            done.result(timeout=1)
            self.assertTrue(started.is_set())

    def test_cancelled_wait(self):
        """Do not strand a waiting speaker count on cancellation."""
        gate=runtime.CpuGate()
        stop=Event()
        with gate.hold(False), analysis_cancellation(stop):
            stop.set()
            with self.assertRaises(AnalysisCancelled),gate.hold(True):
                self.fail("cancelled work started")
            self.assertEqual(gate.waiting,0)
        self.assertFalse(gate.active)

    def test_timeline(self):
        """Delayed UI publication must not count as a second copy of a worker span."""
        state=runtime.Upload(1,"opts")
        state.span("full_scene",1.1,1.5)
        state.span("geometry",1.4,1.6)
        intervals=state.timeline([("scene",900,1300),("geometry+rhythm",1301,1310),("whisper",0,200)])
        self.assertEqual(len(intervals),3)
        self.assertAlmostEqual(sum(x["share_ms"] for x in rank(intervals)),600)

    def test_reset_on_failure(self):
        """An interrupted upload cannot write tuning data or leak context to another request."""
        @profile_upload
        def crash(*,emit):
            """Fail after the guard was armed, as a real upload may do."""
            runtime.bind("content","revision",False)
            runtime.used("scene")
            raise AnalysisCancelled()

        with self.assertRaises(AnalysisCancelled):
            crash()
        self.assertFalse(self.path.exists())
        self.assertIsNone(runtime._CURRENT.get())

    def test_distinct_combinations(self):
        """Do not quarantine an unrelated optimization based on a prior different candidate."""
        row = guard.update({}, "candidate", 14000, {"frames"}, set())
        for _ in range(2):
            row = guard.update(row, "control", 10000, set(), set())
        row = guard.update(row, "candidate", 15000, {"scene"}, set())
        self.assertEqual(row["blocked"], [])
        self.assertEqual(row["candidate"], [15000])

    def test_scene_clock(self):
        """Only a live, validated scene can justify using a third geometry slot."""
        with runtime.profile(1.0, "hi", {}) as run:
            self.assertEqual(runtime.elapsed_ms("scene"), 0)
            with patch.object(runtime, "perf_counter", return_value=2.0):
                runtime.used("scene")
            with patch.object(runtime, "perf_counter", return_value=12.0):
                self.assertEqual(runtime.elapsed_ms("scene"), 10000)
                runtime.reject("scene", "mismatch")
                self.assertEqual(runtime.elapsed_ms("scene"), 0)
            self.assertEqual(run.rejected, {"scene"})

    def test_signature(self):
        """Separate per-layer options and provider selection even under the same revision."""
        base = self.observe(9200)
        with patch.dict(os.environ,VOICE_SCENE_OCR="off"):
            changed = self.observe(9300)
        with patch('voice_studio.graph.media_stage_cache.layer_fingerprint',return_value="new"):
            other = self.observe(9200)
        self.assertEqual(len({r.trial.name for r in (base,changed,other)}),3)
        self.assertTrue(all(r.trial.group=="candidate" for r in (base,changed,other)))

    def test_incomplete_measurement(self):
        """An unreported validation failure must never train the guard."""
        from voice_studio.graph.media_analysis_revolver import AnalysisRevolver
        from voice_studio.graph.media_stage_cache import IncrementalStages
        with runtime.profile(1.0,"ru",{}) as run:
            runtime.bind("source","revision",False)
            runtime.used("scene")
            cache = IncrementalStages(AnalysisRevolver(),"revision")
            cache.run("audio",{},None,lambda:{},lambda result:False)
            run.trial.finish(run,1500,{})
            self.assertTrue(run.partial)
            self.assertFalse(self.path.exists())

    def test_malformed_future_timestamp(self):
        """A corrupted integer too large for float conversion must invalidate the entry."""
        self.assertFalse(guard.valid(dict(stamp=10**400,candidate=[],control=[],blocked=[])))
