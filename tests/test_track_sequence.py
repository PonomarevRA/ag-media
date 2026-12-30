"""Verify pilot reuse boundaries across image sequences, crops and failures."""
from unittest import TestCase
from unittest.mock import Mock
from types import SimpleNamespace
from unittest.mock import patch
import os
from importlib.util import find_spec
from unittest import SkipTest

if not find_spec("rapidocr"):
    raise SkipTest("Requires the managed PP-OCRv5 runtime")

import numpy as np
import cv2
from voice_studio.vision import pp_ocr_worker, ocr_fallback
from voice_studio.vision.track_sequence import FrameSequence


class SequenceTests(TestCase):
    """Confirm that reused frames cannot advance their own lifetime."""

    def setUp(self):
        """Use compact images with explicit return values, independent of native model timing."""
        self.engine=Mock(return_value=SimpleNamespace(txts=["A"],scores=[.99],
                         boxes=[np.array([[2,3],[10,12]])]))
        self.engine.used_rec=True
        self.image=np.full((32,40,3),120,np.uint8)
        self.cache=FrameSequence("exact")

    def read(self, stamp=0, key=1):
        """Send a full-frame tag or an explicitly untracked crop."""
        tag=(key,stamp) if key is not None else None
        return self.cache.read(self.engine,cv2,self.image,tag,0,pp_ocr_worker._lines)

    def test_expiry_on_static_input(self):
        """Force a fresh read after three consecutive exact reuses."""
        expected=self.read()
        for index in range(1,5):
            self.assertEqual(self.read(index*40),expected)
        self.assertEqual(self.engine.call_count,2)
        self.assertEqual(self.engine.trace_reuse.call_count,3)

    def test_seek_cut_gap_and_crop(self):
        """Unordered times, a new clip, a missing tag and a long gap reset reuse."""
        for stamp,key in [(50,1),(50,1),(40,1),(100,2),(2000,2),(2010,None),(2050,2)]:
            self.read(stamp,key)
        self.assertEqual(self.engine.call_count,7)

    def test_single_pixel_and_small_label(self):
        """Never accept a modified input in exact mode, even at the edge of a frame."""
        self.read()
        self.image[0,0,0]+=1
        self.read(40)
        self.assertEqual(self.engine.call_count,2)
        self.cache=FrameSequence("combo")
        self.read()
        self.image[8:12,10:15]=190
        self.read(40)
        self.assertEqual(self.engine.call_count,4)

    def test_unreadable_cache_invalidation(self):
        """A missing file must not bridge two otherwise identical images."""
        self.read()
        with patch.object(cv2,"imread",return_value=None):
            self.assertIsNone(pp_ocr_worker._read(self.engine,cv2,"missing",40,32,sequence=self.cache))
        self.read(40)
        self.assertEqual(self.engine.call_count,2)

    def test_fingerprint(self):
        """Store scene and crop reads under a mode-specific key."""
        with patch.dict(os.environ,AC13_TRACK="exact"):
            first=ocr_fallback.ocr_fingerprint()
        with patch.dict(os.environ,AC13_TRACK="stable"):
            self.assertNotEqual(first,ocr_fallback.ocr_fingerprint())
