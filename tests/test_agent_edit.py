"""Test continuity checks, shot references and missing media via isolated files."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voice_studio.graph.agent_boundaries import SIZE, _correlation, _inspect
from voice_studio.graph.agent_edit import edit_map
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


class EditEvidenceTests(TestCase):
    def setUp(self):
        """Create a reference with narration spanning a picture cut."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'video.mp4'
        self.path.write_bytes(b'fixture')
        self.store = MediaGraphStore(Path(tmp.name) / 'graphs')
        nodes = [dict(id=f'{kind}:{t}',kind=kind,startMs=t,endMs=end,label='sensitive',data={})
                 for kind,t,end in [('shot',0,120),('shot',120,2000),('utterance',30,400),
                                    ('text_observation',65,67),('audio_music',110,500)]]
        self.sid = self.store.publish(identify(self.path),dict(kind='video',durationMs=2000),
                                      dict(nodes=nodes,edges=[],faceFrames=[]),'en',{})['snapshotId']

    def test_clipped_window_retains_true_start(self):
        """Only node references and timings are returned, even for crossing narration."""
        r = edit_map(self.store,self.sid,40,900)
        self.assertEqual([s['startMs'] for s in r['shots']], [0,120])
        self.assertEqual([s['voice'] for s in r['shots']], [['utterance:30']]*2)
        self.assertEqual(r['tracks']['text_observation']['nodes'][0][1],65)
        self.assertIn('audio_music',r['tracks'])
        self.assertNotIn('sensitive',str(r))

    def test_no_flat_or_unaligned_evidence(self):
        """Sparse observations and flat pixels cannot safely invalidate a boundary."""
        self.assertIsNone(_correlation(bytes(SIZE*2),0,1))
        shot = dict(startMs=300,status='candidate')
        _inspect(shot,[5,300],bytes(SIZE*2))
        self.assertEqual(shot['basis'],'insufficient-pts')
        self.assertEqual(shot['status'],'candidate')

    def test_cached_score_is_optional_and_never_hides_originals(self):
        """An unchanged source can be reused, a replaced source cannot."""
        frame = bytes([30,90])*(SIZE//2)
        with patch('voice_studio.graph.agent_boundaries._sample',
                   return_value=([0,40,80,120,160,200],frame*6)) as decode:
            for _ in range(2):
                r = edit_map(self.store,self.sid,0,900,True)
                self.assertEqual(r['shots'][1]['status'],'review')
                self.assertEqual(len(r['shots']),2)
            decode.assert_called_once()
            self.path.write_bytes(b'replaced video')
            r = edit_map(self.store,self.sid,0,900,True)
            self.assertEqual(r['check'],'unavailable')
            self.assertEqual(r['shots'][1]['status'],'candidate')
