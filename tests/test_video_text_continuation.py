"""Exercise forward text lifetimes using small real OpenCV images."""

import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

from voice_studio.vision.video_text_continuation import continue_text_tracks


@unittest.skipUnless(cv2 is not None, "OpenCV runtime required")
class VideoTextContinuationTests(unittest.TestCase):
    """Separate OCR evidence, visual witnesses and unverified gaps."""

    def setUp(self):
        self.width, self.height = 320, 180
        self.box = [38 / self.width, 38 / self.height, 158 / self.width, 31 / self.height]
        self.reading = {"text": "SYSTEM READY", "box": self.box}
        self.present = self.image()
        self.absent = self.image(text=False)

    def image(self, *, text=True, translation=0):
        raster = np.full((self.height, self.width), 72, np.uint8)
        cv2.rectangle(raster, (15, 15), (290, 120), 97, -1)
        if text:
            cv2.putText(raster, "SYSTEM READY", (41 + translation, 63), cv2.FONT_HERSHEY_SIMPLEX,
                        .62, 234, 2, cv2.LINE_AA)
        return raster

    def analyze(self, times, gray, *, shot_ids=None, readings=None, **options):
        shots = shot_ids or [1] * len(times)
        samples = [{"timeMs": stamp, "shot": shot, "index": i} for i, (stamp, shot) in enumerate(zip(times, shots))]
        return continue_text_tracks(samples, readings if readings is not None else {times[0]: [self.reading]},
                                    lambda sample: gray[sample["index"]], **options)

    def test_disappearance_returns_a_bracket_after_two_negative_samples(self):
        """A fourth sample confirms the first missing frame after the last visual witness."""
        track, = self.analyze([100, 180, 260, 340], [self.present, self.present, self.absent, self.absent])
        self.assertEqual(track["readingMs"], 100)
        self.assertEqual(track["lastReadingMs"], 100)
        self.assertEqual(track["lastVisibleMs"], 180)
        self.assertEqual(track["endMs"], 260)
        self.assertEqual(track["firstMissingMs"], 260)
        self.assertEqual(track["verificationDueMs"], 260)
        self.assertNotIn("verificationBox", track)
        self.assertEqual(track["endEvidence"], "two-local-mismatches")
        self.assertEqual(track["readingCount"], 1)
        self.assertEqual([row["basis"] for row in track["observations"]], ["ocr", "appearance"])

    def test_reciprocal_flow_moves_the_box_without_text_reinference(self):
        """Small camera motion moves the supported rectangle on later frames."""
        track, = self.analyze([0, 80, 160], [self.present, self.image(translation=5), self.image(translation=10)])
        self.assertEqual(track["lastVisibleMs"], 160)
        self.assertGreater(track["observations"][-1]["box"][0], self.box[0] + .02)
        self.assertEqual(track["lastReadingMs"], 0)
        self.assertIsNone(track["endMs"])

    def test_exact_shot_cut_closes_old_lifetime_with_separate_new_reading(self):
        """Identical text across a measured shot cut must make distinct tracks."""
        tracks = self.analyze([0, 80, 160, 240], [self.present] * 4, shot_ids=[1, 1, 2, 2],
                              readings={0: [self.reading], 160: [self.reading]}, shot_bounds={1: 153})
        first, second = tracks
        self.assertEqual(first["lastVisibleMs"], 80)
        self.assertEqual(first["endMs"], 153)
        self.assertEqual(first["endEvidence"], "measured-shot-end")
        self.assertEqual(second["readingMs"], 160)
        self.assertIsNone(second["endMs"])

    def test_sample_gap_and_unavailable_images_do_not_claim_an_end(self):
        """A sparse or failed decode gives no absence evidence."""
        gap, = self.analyze([0, 80, 300], [self.present] * 3)
        unavailable, = self.analyze([0, 80, 160], [self.present, self.present, None])
        self.assertEqual(gap["lastVisibleMs"], 80)
        self.assertEqual(gap["endReason"], "sample-gap")
        self.assertIsNone(gap["endMs"])
        self.assertEqual(unavailable["lastVisibleMs"], 80)
        self.assertEqual(unavailable["endReason"], "frame-unavailable")
        self.assertIsNone(unavailable["endMs"])

    def test_ocr_refresh_delays_recheck_but_no_read_is_invented(self):
        """A real second reading extends the lookahead budget of the existing track."""
        no_refresh, = self.analyze([0, 80, 160, 240], [self.present] * 4, max_visual_ms=110)
        with_refresh, = self.analyze([0, 80, 160, 240], [self.present] * 4, max_visual_ms=110,
                                     readings={0: [self.reading], 160: [self.reading]})
        self.assertEqual(no_refresh["verificationDueMs"], 160)
        self.assertEqual(no_refresh["lastVisibleMs"], 80)
        self.assertIsNone(no_refresh["endMs"])
        self.assertEqual(with_refresh["lastVisibleMs"], 240)
        self.assertEqual(with_refresh["readingCount"], 2)
        self.assertEqual(with_refresh["lastReadingMs"], 160)

    def test_freshness_recheck_uses_predicted_box_without_extending_visibility(self):
        """Pass the next localized crop to OCR without adding a visible sample."""
        track, = self.analyze([0, 80, 160], [self.present, self.image(translation=5), self.image(translation=10)],
                              max_visual_ms=110)
        self.assertEqual(track["lastVisibleMs"], 80)
        self.assertEqual(track["verificationDueMs"], 160)
        self.assertGreater(track["verificationBox"][0], track["observations"][-1]["box"][0] + .01)
        self.assertIsNone(track["endMs"])

    def test_single_miss_at_media_end_remains_unconfirmed(self):
        """A final failed match can indicate blur or occlusion."""
        track, = self.analyze([0, 80, 160], [self.present, self.present, self.absent])
        self.assertEqual(track["lastVisibleMs"], 80)
        self.assertIsNone(track["endMs"])
        self.assertNotIn("firstMissingMs", track)


if __name__ == "__main__":
    unittest.main()
