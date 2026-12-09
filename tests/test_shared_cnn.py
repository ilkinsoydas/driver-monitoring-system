import unittest

import torch

from src.models import SharedCNN


class SharedCNNTests(unittest.TestCase):
    def test_encodes_each_frame_and_supports_backpropagation(self) -> None:
        model = SharedCNN()
        clips = torch.rand(2, 3, 3, 64, 64)

        features = model(clips)
        self.assertEqual(tuple(features.shape), (2, 3, model.output_dim))

        features.mean().backward()
        self.assertIsNotNone(model.encoder[0].weight.grad)

    def test_rejects_non_rgb_clip(self) -> None:
        model = SharedCNN()
        with self.assertRaisesRegex(ValueError, "3 RGB channels"):
            model(torch.rand(1, 2, 1, 64, 64))


if __name__ == "__main__":
    unittest.main()
