"""Check frame budget and native-clock boundaries independently of detector inference."""

from unittest import TestCase

from voice_studio.vision.scene.witnesses import witness_frames


class WitnessTests(TestCase):
    def setUp(self):
        """Use nonconsecutive ordinals and uneven source timestamps."""
        self.frames = list(zip(range(101, 121, 2), (0, 22, 70, 99, 115, 190, 202, 230, 295, 420)))
        self.event = dict(onsetFrame=105, peakFrame=107, transient=True, eventEndMs=190)

    def test_before_after_and_peak(self):
        """Find the last frame before onset and the original PTS at the return edge."""
        self.assertEqual(witness_frames(self.frames, [self.event], 1), [107])
        self.assertEqual(witness_frames(self.frames, [self.event], 6), [101, 103, 105, 107, 111, 119])

    def test_no_event_or_out_of_shot(self):
        """Do not spend OCR budget on uncertain motion or data from another shot."""
        for events in ([], [dict(self.event, transient=False)], [dict(self.event, peakFrame=1000)]):
            self.assertEqual(witness_frames(self.frames, events, 3), [101, 109, 119])

    def test_unique_and_bounded(self):
        """Duplicate event hits consume a single slot even under a large requested budget."""
        for n in range(1, 20):
            selected = witness_frames(self.frames, [self.event] * 3, n)
            self.assertEqual(selected, sorted(set(selected)))
            self.assertEqual(len(selected), min(n, len(self.frames)))
        self.assertEqual(witness_frames([], [], 1), [])
        for n in (0, True, -1):
            with self.assertRaises(ValueError):
                witness_frames(self.frames, [], n)
        with self.assertRaises(ValueError):
            witness_frames(self.frames[::-1], [], 3)
