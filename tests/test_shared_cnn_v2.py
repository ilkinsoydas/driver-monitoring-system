import unittest

import torch
from torch import nn

from src.models import CNNGRU, SharedCNN
from src.models.shared_cnn_v2 import SharedCNNV2


class SharedCNNV2Tests(unittest.TestCase):
    def test_first_convolution_and_spatial_shapes(self) -> None:
        cnn = SharedCNNV2().eval()
        first = cnn.encoder[0]
        self.assertEqual((first.kernel_size, first.stride, first.padding), ((3, 3), (2, 2), (1, 1)))
        shapes = []

        def capture(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            shapes.append(tuple(output.shape))

        hooks = [layer.register_forward_hook(capture) for layer in cnn.encoder if isinstance(layer, nn.Conv2d)]
        try:
            with torch.inference_mode():
                features = cnn(torch.rand(1, 1, 3, 224, 224))
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(shapes, [(1, 16, 112, 112), (1, 32, 56, 56), (1, 64, 28, 28), (1, 128, 14, 14)])
        self.assertEqual(features.shape, (1, 1, 128))
        original = SharedCNN()
        for name, parameter in original.state_dict().items():
            if name != "encoder.0.weight":
                self.assertEqual(cnn.state_dict()[name].shape, parameter.shape)
        self.assertEqual(sum(p.numel() for p in original.parameters()), 99_600)
        self.assertEqual(sum(p.numel() for p in cnn.parameters()), 97_680)

    def test_v2_forward_and_backward_for_all_pooling_modes(self) -> None:
        clips = torch.rand(2, 4, 3, 32, 32)
        for pooling in ("last", "mean", "attention"):
            with self.subTest(pooling=pooling):
                model = CNNGRU(cnn="v2", pooling=pooling)
                logits = model(clips)
                self.assertEqual(logits.shape, (2, 2))
                self.assertTrue(torch.isfinite(logits).all().item())
                nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)

    def test_original_remains_default_and_accepts_original_state_dict(self) -> None:
        baseline = CNNGRU(cnn="original")
        default = CNNGRU()
        default.load_state_dict(baseline.state_dict(), strict=True)
        self.assertIs(type(default.cnn), SharedCNN)


if __name__ == "__main__":
    unittest.main()
