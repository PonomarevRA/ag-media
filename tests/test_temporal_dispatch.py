"""Integration boundaries between the PP worker, line tracking and the SDK graph."""
import os
from unittest import TestCase
from unittest.mock import patch, Mock
from importlib.util import find_spec
from unittest import SkipTest

if not find_spec("rapidocr"):
    raise SkipTest("Requires the managed PP-OCRv5 runtime")

import numpy as np
from voice_studio.vision import pp_ocr, ocr_fallback
from voice_studio.vision.track_sequence import FrameSequence
from voice_studio.vision.track_lines import LineTracks
from voice_studio.vision.pp_ocr_profiles import PilotOCR
from test_track_lines import _crop, _recognizer


class TemporalDispatchTests(TestCase):
    """Require opt-in, bounded intervals and independent recognition after edits."""

    def test_schedule(self):
        """Only adjacent full frames qualify. Region jobs and seeks never share activations."""
        full = (0, 0, 1, 1)
        jobs = [(t, None, full, 512, 512) for t in (0, 40, 900, 880, 1800)]
        jobs.append((1840, None, (0, .1, 1, .5),512,512))
        self.assertEqual([pp_ocr.adjacent(jobs,i) for i in range(len(jobs))],
                         [True, True, False, False, False, False])

    def test_sequence(self):
        """Verify batch boundaries even when prior images are the same shape."""
        seq = FrameSequence('exact')
        seq.begin([1,0,True],(300,300,3))
        old = seq.tracks
        seq.begin([1,40,True],(300,300,3))
        self.assertIs(seq.tracks,old)
        seq.begin([2,80,True],(300,300,3))
        self.assertIsNot(seq.tracks,old)
        seq.begin(None,(300,300,3))
        self.assertFalse(seq.temporal)

    def test_failed_graph(self):
        """A failed SDK must still return ordinary detector output and leave evidence."""
        model=PilotOCR.__new__(PilotOCR)
        model.graph=Mock()
        model.graph.run.side_effect=ValueError("model")
        model.graph_failed=None
        model.row={}
        self.assertEqual(model.temporal_detection(3,lambda x:x+1),4)
        self.assertEqual(model.row["graph"]["mode"],"fallback")

    def test_track(self):
        """Slight translation reuses text, but a moved label or different glyph refreshes."""
        tracks=LineTracks('spatial')
        rec=_recognizer()
        for pos, value, count in [(0,65,0),(2,65,1),(80,65,1),(82,79,1)]:
            tracks.place([np.array([[pos,0],[pos+100,48]])])
            out=tracks.read(rec,[_crop(value)])
            self.assertEqual(tracks.stats['hits'],count)
            self.assertEqual(out.txts,(chr(value),))

    def test_fingerprint(self):
        """Results from the control cannot satisfy the new profile."""
        with patch.dict(os.environ,AC29_UNIFIED="0"):
            old=ocr_fallback.pilot_profile()
        with patch.dict(os.environ,AC29_UNIFIED="1"):
            self.assertNotEqual(old,ocr_fallback.pilot_profile())

    def test_context_boundaries(self):
        """Stay inside the shot, cap a dense run, and skip isolated transitions."""
        from voice_studio.vision.scene.temporal_context import window
        samples=[dict(shot=i//8, timeMs=i*40) for i in range(16)]
        self.assertFalse(window(samples))
        samples[8]["changeRecognitionRegions"]=[{"pulseScore":.9}]
        self.assertEqual(list(window(samples)),list(range(8,14)))
        samples[8]["timeMs"]=0
        self.assertFalse(window(samples))

    def test_guard(self):
        """Check glyph size in detector coordinates including anisotropic scaling."""
        from voice_studio.vision.pp_ocr_profiles import small_text
        boxes=np.array([[[0,0],[150,0],[150,40],[0,40]]])
        self.assertFalse(small_text(boxes,(128,256,3),(1,3,128,256)))
        self.assertTrue(small_text(boxes,(128,256,3),(1,3,64,256)))

    def test_large_digit_change(self):
        """Ensure a large digit on a static panel is not treated as a moving foreground."""
        import cv2
        from voice_studio.vision.short_pulse import local_transitions
        frames=[]
        for code in ('2458', '2459'):
            image=np.zeros((360,640,3),np.uint8)
            cv2.putText(image,code,(160,200),cv2.FONT_HERSHEY_SIMPLEX,2,(245,245,245),4)
            frames.append(cv2.resize(image,(320,320)))
        self.assertTrue(local_transitions(*frames))

    def test_protected_two_frame_edit(self):
        """Do not let one-frame edits consume every slot before a confirmed short state."""
        from voice_studio.vision.frame_change_pulses import prioritize_pulses
        report=dict(rows=[],omittedFrames=0,pulseRows=[],transitionRows=[],
                    droppedPulseRegions=0,droppedTransitionRegions=0)
        for i in range(1,12):
            edit=dict(changeScore=.72 if i==1 else .98,box=[.2,.2,.1,.1],changeFrames=2 if i==1 else 1)
            report['transitionRows'].append(dict(sourceFrame=i,startMs=i*20,regions=[edit]))
        prioritize_pulses(report,dict(enumerate(range(15))),set(),8,4)
        self.assertEqual(report['rows'][0]['sourceFrame'],1)
        self.assertEqual(report['droppedTransitionRegions'],3)

    def test_large_digit_keeps_the_line(self):
        """Retain a label prefix when the final large digit alone changed."""
        from voice_studio.vision.frame_change_recognition import context_bounds
        region=dict(box=[.67,.4,.05,.14],changeScore=.8)
        left,_,right,_=context_bounds(region,640,360)
        self.assertEqual((left,right),(0,640))

    def test_unified_narrow_region(self):
        """Limit narrow inputs, then restore the normal resize policy for the next call."""
        from rapidocr import RapidOCR
        detector = Mock(limit_type="min", limit_side_len=736)
        with patch.dict(os.environ, AC29_UNIFIED="1", AC13_DET_MAX="", AC13_BUFFERS=""):
            engine = PilotOCR({})
            engine.text_det = detector
            engine.full_frame = False
            engine.row = {}
            limits = []

            def capture(img, record):
                """Record the resize setting observed by the native detector."""
                limits.append((detector.limit_type,detector.limit_side_len))

            with patch.object(RapidOCR, "detect_and_crop", side_effect=capture):
                engine.detect_and_crop(np.zeros((50,383,3), np.uint8), {})
                engine.detect_and_crop(np.zeros((200,300,3), np.uint8), {})
            self.assertEqual(limits, [("min",200), ("min",736)])
