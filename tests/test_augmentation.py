import unittest
from unittest.mock import patch

import torch

from src.training.augmentation import VideoAugmentation


class VideoAugmentationTests(unittest.TestCase):
    def test_shared_parameters_across_frames_and_independent_clips(self) -> None:
        frame = torch.linspace(0, 1, 3 * 12 * 16).reshape(3, 12, 16)
        clips = frame.repeat(2, 100, 1, 1, 1)
        original = clips.clone()
        # Force all four transforms on the first clip and none on the second.
        decisions = torch.tensor([[0.1] * 4, [0.9] * 4])
        parameters = torch.tensor([[0.85, 0.9, 0.95], [0.2, 0.3, 0.4]])
        with patch("src.training.augmentation.torch.rand", side_effect=(decisions, parameters)) as sample:
            result = VideoAugmentation(seed=42)(clips)

        self.assertEqual(sample.call_count, 2)
        self.assertEqual(result.shape, clips.shape)
        self.assertEqual(result.dtype, clips.dtype)
        self.assertEqual(result.device, clips.device)
        self.assertTrue(((0 <= result) & (result <= 1)).all().item())
        torch.testing.assert_close(clips, original, rtol=0, atol=0)
        torch.testing.assert_close(result[0], result[0, :1].expand_as(result[0]))
        torch.testing.assert_close(result[1], clips[1], rtol=0, atol=0)
        self.assertFalse(torch.equal(result[0], clips[0]))

    def test_flip_preserves_temporal_order(self) -> None:
        clips = torch.rand(2, 5, 3, 8, 8)
        decisions = torch.tensor([[0.1, 0.9, 0.9, 0.9]] * 2)
        with patch("src.training.augmentation.torch.rand", side_effect=(decisions, torch.zeros(2, 3))):
            actual = VideoAugmentation(seed=42)(clips)
        torch.testing.assert_close(actual, clips.flip(-1), rtol=0, atol=0)

    def test_seed_reproduces_a_sequence_without_changing_global_rng(self) -> None:
        clips = torch.rand(3, 2, 3, 8, 8)
        first, second = VideoAugmentation(seed=42), VideoAugmentation(seed=42)
        state = torch.random.get_rng_state()
        for _ in range(3):
            torch.testing.assert_close(first(clips), second(clips))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
