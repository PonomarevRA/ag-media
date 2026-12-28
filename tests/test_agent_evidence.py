"""Exercise agent selection and safe pagination against real Studio databases."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.agent_evidence import coverage_summary, select_snapshot, evidence_page
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


class AgentEvidenceTests(TestCase):
    def setUp(self):
        """Use an isolated catalog with two versions of a single clip."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = MediaGraphStore(Path(tmp.name) / 'graphs')
        self.path = Path(tmp.name) / 'clip.mp4'
        self.path.write_bytes(b'original')
        self.base = self.publish([])
        self.rich = self.publish(['shot', 'ui_element', 'utterance'])

    def publish(self, kinds):
        """Publish same-time nodes to verify stable ordering through page breaks."""
        nodes = [dict(id=f"{k}:1", kind=k, startMs=100, endMs=500, label='private', data={})
                 for k in kinds]
        coverage = {'scene': [{'startMs': 0, 'endMs': 500, 'status': 'partial'}]} if kinds else {}
        graph = dict(nodes=nodes, edges=[], coverage=coverage, faceFrames=[])
        return self.store.publish(identify(self.path), dict(kind='video', durationMs=1000),
                                  graph, 'en', {})['snapshotId']

    def test_choice_no_mixing(self):
        """No preference for the most recent snapshot if its observations are missing."""
        for goal in ['ui', 'edit']:
            result = select_snapshot(self.store, [self.rich, self.base], 0, 1000, goal)
            self.assertEqual(self.rich, result['snapshotId'])
            self.assertEqual(['unobserved'], result['candidates'][1]['coverage']['scene']['states'])
        self.path.write_bytes(b'replaced')
        other = self.publish(['shot'])
        with self.assertRaises(ValueError):
            select_snapshot(self.store, [self.rich, other], 0, 1000, 'edit')
        self.assertEqual('signature-changed', evidence_page(self.store, self.rich, 0, 1000, 'ui')['sourceStatus'])

    def test_paging(self):
        """An interval spanning the window start remains visible. No raw text is copied."""
        first = evidence_page(self.store, self.rich, 400, 500, 'ui', 2)
        second = evidence_page(self.store, self.rich, 400, 500, 'ui', 2, first['nextAfter'])
        self.assertEqual(len(set(row[0] for row in first['events'] + second['events'])), 3)
        self.assertIsNone(second['nextAfter'])
        self.assertNotIn('private', str(first) + str(second))
        self.assertFalse(evidence_page(self.store, self.rich, 500, 600, 'ui')['events'])
        with self.assertRaises(ValueError):
            evidence_page(self.store, self.rich, 0, 1001, 'ui')

    def test_intersection(self):
        """Overlaps do not double coverage or hide a failed portion of the interval."""
        spans = [dict(startMs=a, endMs=b, status=s)
                 for a, b, s in [(0, 300, 'ok'), (200, 400, 'sampled'), (400, 600, 'failed')]]
        result = coverage_summary(spans, 100, 600)
        self.assertEqual(300, result['coveredMs'])
        self.assertEqual([[400, 600]], result['gaps'])

    def test_ocr_status_and_safe_context(self):
        """Distinguish disabled OCR and no detections even with identical scene coverage."""
        def publish(status):
            """Supply engine evidence without a text node."""
            span = dict(startMs=0, endMs=1000, status='sampled', interfaceStatus=status,
                        interfaceFrames=1, statuses={'tesseract':status})
            graph = dict(nodes=[], edges=[], coverage={'scene':[span]}, faceFrames=[])
            return self.store.publish(identify(self.path), dict(kind='video', durationMs=1000),
                                      graph, 'en', {})['snapshotId']
        for status in ['ok','disabled']:
            r = evidence_page(self.store, publish(status), 0, 300, 'ui')
            span = r['interface']['sourceSpans'][0]
            self.assertEqual(span['ocr']['statuses/tesseract'], status)
            self.assertEqual(span['spanMs'], [0,1000])
            self.assertFalse(r['events'])

    def test_safe_projection(self):
        """Expose coordinates and overlap warnings but omit arbitrary user content."""
        nodes = [dict(id='t', kind='text_observation', startMs=0, endMs=50, label='secret',
                      data={'box':[0,0,.3,.4], 'text':'secret'}),
                 dict(id='u', kind='utterance', startMs=55, endMs=100, label='secret',
                      data={'overlapUnresolved':True})]
        snapshot = self.store.publish(identify(self.path), dict(kind='video', durationMs=1000),
                                      dict(nodes=nodes, edges=[], faceFrames=[]), 'en', {})
        result = evidence_page(self.store, snapshot['snapshotId'], 0, 100, 'ui')
        self.assertEqual(result['events'][0][4], [0,0,.3,.4])
        self.assertEqual(result['events'][1][-2:], ['uncertain','overlap-unresolved'])
        self.assertNotIn('secret', str(result))
