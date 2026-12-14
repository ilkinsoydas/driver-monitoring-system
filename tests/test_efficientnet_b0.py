import unittest

import torch

from src.models.efficientnet_b0 import FrozenEfficientNetB0


class FrozenEfficientNetB0Tests(unittest.TestCase):
    def test_frozen_feature_extraction(self) -> None:
        torch.manual_seed(42)
        model = FrozenEfficientNetB0()
        clips = torch.rand(2, 3, 3, 224, 224)

        self.assertTrue(
            all(not parameter.requires_grad for parameter in model.parameters())
        )

        features_before = model(clips)
        model.train()

        self.assertTrue(all(not module.training for module in model.modules()))

        features_after = model(clips)

        self.assertEqual(tuple(features_after.shape), (2, 3, 1280))
        self.assertTrue(torch.isfinite(features_before).all().item())
        self.assertTrue(torch.isfinite(features_after).all().item())
        self.assertFalse(features_after.requires_grad)
        torch.testing.assert_close(
            features_before, features_after, rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()