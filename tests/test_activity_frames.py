"""Check frame ownership at the activity worker's reuse boundary."""

from importlib.util import find_spec
import io
from unittest import TestCase, skipUnless


@skipUnless(find_spec("cv2") and find_spec("numpy"), "optional Studio vision runtime")
class ActivityFramesTests(TestCase):
    def test_spool_returns_owned_representative_beside_reusable_scratch(self):
        """Reading a later frame cannot change an earlier representative or its bytes."""
        import numpy as np

        from voice_studio.vision.activity.frames import GrayFrames

        frames = GrayFrames(io.BytesIO(), 8, 7)
        first = np.arange(56, dtype=np.uint8).reshape(7, 8)
        second = np.flipud(first).copy()
        frames.append(first)
        frames.append(second)

        retained = frames[0]
        scratch = np.empty_like(first)
        target = memoryview(scratch).cast("B")
        frames.read_into(0, target)
        np.testing.assert_array_equal(first, scratch)
        frames.read_into(1, target)
        np.testing.assert_array_equal(second, scratch)
        np.testing.assert_array_equal(first, retained)
        with self.assertRaises(ValueError):
            frames.read_into(0, target[:-1])

    def test_mouth_crop_reuses_exact_constant_border(self):
        """A crop at the image edge retains original pixels and constant padding."""
        import numpy as np

        from voice_studio.workers.light_asd_worker import CropScratch, mouth_crop

        image = np.arange(32 * 24, dtype=np.uint8).reshape(24, 32)
        scratch = CropScratch(image.shape)
        expected = np.full((28, 28), 110, dtype=np.uint8)
        expected[6:, 9:] = image[:22, :19]
        actual = mouth_crop(image, 10, 5, 4, scratch=scratch)
        np.testing.assert_array_equal(actual, expected)
        storage = scratch.padding
        smaller = mouth_crop(image, 8, 5, 4, scratch=scratch)
        np.testing.assert_array_equal(smaller, mouth_crop(image, 8, 5, 4))
        self.assertIs(scratch.padding, storage)

    @skipUnless(find_spec("torch"), "optional Light-ASD runtime")
    def test_model_input_scratch_uses_slices_without_overwriting_previous_logits(self):
        """A subsequent short track reuses inputs and retains the earlier return value."""
        import numpy as np
        import torch

        from voice_studio.workers.light_asd_worker import AudioVisualScratch, audio_visual_scores

        class Network:
            def forward_audio_frontend(self, inputs):
                return inputs[0].reshape(-1, 4, 2).mean(dim=(1, 2))

            def forward_visual_frontend(self, inputs):
                return inputs[0].mean(dim=(1, 2))

            def forward_audio_visual_backend(self, audio, video):
                return (audio + video).numpy()

        def classifier(inputs, labels):
            return inputs

        video = np.arange(55 * 4, dtype=np.uint8).reshape(55, 2, 2)
        audio = np.arange(55 * 8, dtype=np.float64).reshape(220, 2)
        scratch = AudioVisualScratch()
        with torch.inference_mode():
            initial = audio_visual_scores(Network(), classifier, video, audio, scratch=scratch)
            initial_copy = initial.copy()
            pointers = scratch.video.data_ptr(), scratch.audio.data_ptr()
            shorter = audio_visual_scores(Network(), classifier, video[:21] * 2, audio[:84], scratch=scratch)
        self.assertEqual((scratch.video.data_ptr(), scratch.audio.data_ptr()), pointers)
        np.testing.assert_array_equal(initial, initial_copy)
        np.testing.assert_array_equal(shorter, Network().forward_audio_visual_backend(
            torch.from_numpy(audio[:84]).reshape(-1, 4, 2).float().mean(dim=(1, 2)),
            torch.from_numpy(video[:21] * 2).float().mean(dim=(1, 2)),
        ))
