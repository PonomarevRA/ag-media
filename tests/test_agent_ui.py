"""Regression cases for evidence-only UI path extraction from existing graph nodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from voice_studio.graph.agent_ui import ui_path
from voice_studio.graph.media_graph_store import MediaGraphStore, identify


class ScreenPathTests(TestCase):
    def read(self, frames, *, speech=None, cuts=(), spans=(), override_box=None):
        """Publish a temporary graph with deterministic controls and optional lexical witnesses."""
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        video = root / 'screen.mp4'
        video.write_bytes(b'fixture')
        store = MediaGraphStore(root / 'graphs')
        nodes, edges = [], []
        for stamp, labels in frames:
            for index, label in enumerate(labels):
                box = [0.2, 0.1*index + (stamp/10000 if label.startswith('shift') else 0), .2, .05]
                nodes.append(dict(id=f'button:{stamp}:{index}',kind='ui_element',startMs=stamp,endMs=stamp+1,
                                  label=label,data={'role':'button_candidate','box':override_box or box,'text':label}))
        for cut in cuts:
            nodes.append(dict(id=f'shot:{cut}',kind='shot',startMs=cut,endMs=3000,label='',data={}))
        if speech:
            nodes.append(dict(id='voice',kind='utterance',startMs=50,endMs=800,label='private',data={}))
            edges.append(('voice', 'screen_evidence', speech))
        snap = store.publish(identify(video), {'kind':'video','durationMs':3000},
                             dict(nodes=nodes, edges=edges, faceFrames=[], coverage={'scene':list(spans)}), 'en', {})
        return ui_path(store, snap['snapshotId'], 0, 3000)

    def test_revisit_without_speech(self):
        """Do not merge the two visits or assert that closing a dialog succeeded."""
        view = self.read([(100,['private']), (600,['dialog']), (1100,['private'])])
        self.assertEqual([100,600,1100], [v['firstMs'] for v in view['visits']])
        self.assertEqual(len(view['transitions']),2)
        for step in view['transitions']:
            self.assertEqual(['unknown','unknown',[]], [step['action'],step['outcome'],step['candidates']])
        self.assertNotIn('private',str(view))

    def test_before_link_only(self):
        """A caption match on the new screen never becomes evidence of prior input."""
        frames = [(100,['save']), (600,['confirm'])]
        for speech in ('button:600:0', None):
            self.assertFalse(self.read(frames,speech=speech)['transitions'][0]['candidates'])
        step = self.read(frames,speech='button:100:0')['transitions'][0]
        self.assertEqual(step['candidates'][0]['speechIds'],['voice'])
        self.assertEqual(step['action'],'unknown')
        dup = self.read([(100,['save','save']),(600,['confirm'])],speech='button:100:0')
        self.assertFalse(dup['transitions'][0]['candidates'])

    def test_discontinuity_and_scroll(self):
        """Do not infer navigation across edits, missing frames or a shifted list."""
        for stamp, cuts in [(2500,()), (600,(350,))]:
            view = self.read([(100,['before']),(stamp,['after'])],cuts=cuts)
            self.assertFalse(view['transitions'])
            self.assertEqual(len(view['gaps']),1)
        moved = self.read([(100,['shift1','shift2']),(1100,['shift1','shift2'])])
        self.assertFalse(moved['transitions'])
        self.assertEqual(len(moved['scrolls']),1)

    def test_static_no_action(self):
        """Repeated controls, including a spoken warning, cannot prove a click."""
        view = self.read([(100,['save']), (600,['save'])],speech='button:100:0')
        self.assertFalse(view['transitions'])

    def test_short_missing_interval_breaks_chain(self):
        """Use the entire coverage map even when the public summary has omitted gaps."""
        for offset in (0, 600):
            spans = [dict(startMs=t,endMs=t+10,status='sampled') for t in range(0,offset,30)]
            spans.extend([dict(startMs=offset,endMs=offset+300,status='sampled'),
                          dict(startMs=offset+1000,endMs=offset+1500,status='sampled')])
            view = self.read([(offset+100,['open']), (offset+1100,['closed'])],spans=spans)
            self.assertFalse(view['transitions'])
            self.assertEqual(view['gaps'][0]['basis'],'unobserved-interval')
            self.assertEqual(len(view['visits']),2)

    def test_malformed_coordinates_never_pass_through(self):
        """Prevent invalid imported boxes from leaking strings or breaking scroll checks."""
        for bad in (['PRIVATE TEXT',.3,.1,.1],[-1,0,1,1],[.8,.5,.7,.2],[True,0,.1,.2]):
            view = self.read([(100,['save']), (600,['confirm'])],
                             speech='button:100:0', override_box=bad)
            step = view['transitions'][0]
            self.assertIsNone(step['beforeBox'])
            self.assertIsNone(step['afterBox'])
            self.assertIsNone(step['candidates'][0]['box'])
            self.assertNotIn('PRIVATE',str(view))

    def test_local_number_and_negation(self):
        """A local change is worth reviewing even in an otherwise stable visit."""
        stable = ["board", "header", "option", "footer", "user"]
        for old, new in [("10", "11"), ("save", "do not save")]:
            view = self.read([(50, stable+[old]), (500, stable+[new])])
            self.assertFalse(view["transitions"])
            event, = view["regionChanges"]["items"]
            self.assertEqual((event["beforeMs"], event["afterMs"]), (50, 500))
            self.assertEqual((event["action"], event["outcome"]), ("unknown", "unknown"))
            self.assertTrue(event["beforeBox"] and event["afterBox"])

    def test_short_notice_and_discontinuity(self):
        base = ["screen", "title", "menu"]
        samples = [(100, base), (500, base+["notice"]), (900, base)]
        result = self.read(samples)
        flash, = result["regionChanges"]["items"]
        self.assertEqual(flash["timeMs"], 500)
        self.assertNotIn("notice", str(result))
        self.assertFalse(self.read(samples, cuts=(700,))["regionChanges"]["items"])
        self.assertFalse(self.read(samples, cuts=(200,))["regionChanges"]["items"])

    def test_repeated_visit_and_review_on_partial_coverage(self):
        spans = [{"startMs":0, "endMs":3000, "status":"partial"}]
        result = self.read([(100, ["one"]), (600, ["two"]), (1100, ["one"])], spans=spans)
        self.assertEqual([(e["fromVisit"], e["toVisit"]) for e in result["transitions"]], [(0,1),(1,2)])
        self.assertTrue(all(e["status"] == "review" for e in result["transitions"]))
        self.assertEqual(self.read([])["observationStatus"], "unobserved")

    def test_held_back_visits_with_one_uncertain_input(self):
        """Score a held-back synthetic pair of visits with an independent expected clock."""
        scenes = [(100, ["list"]), (450, ["list"]), (800, ["dialog"]), (1200, ["dialog"])]
        scenes.extend([(1700, ["list"]), (2200, ["list"])])
        for status, expected in (("sampled", [800, 1700]), ("partial", [])):
            samples = [{"startMs":0, "endMs":2600, "status":status}]
            visits = self.read(scenes, spans=samples)["transitions"]
            self.assertEqual([x["afterMs"] for x in visits if x["status"] == "observed"], expected)
            self.assertEqual([x["afterMs"] for x in visits], [800, 1700])
