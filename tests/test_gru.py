import unittest

import torch
from torch import nn

from src.models import CNNGRU


class CNNGRUTests(unittest.TestCase):
    def test_returns_finite_logits_for_different_batch_sizes(self) -> None:
        model = CNNGRU().eval()

        with torch.inference_mode():
            for batch_size in (1, 3):
                with self.subTest(batch_size=batch_size):
                    logits = model(torch.rand(batch_size, 3, 3, 32, 32))
                    self.assertEqual(tuple(logits.shape), (batch_size, 2))
                    self.assertTrue(torch.isfinite(logits).all().item())

    def test_cross_entropy_backpropagates_through_all_components(self) -> None:
        model = CNNGRU()
        clips = torch.rand(2, 3, 3, 32, 32)
        labels = torch.tensor([0, 1])

        loss = nn.CrossEntropyLoss()(model(clips), labels)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_accepts_custom_hidden_size_and_class_count(self) -> None:
        model = CNNGRU(hidden_size=16, num_classes=3).eval()

        with torch.inference_mode():
            logits = model(torch.rand(1, 3, 3, 32, 32))

        self.assertEqual(model.gru.hidden_size, 16)
        self.assertEqual(tuple(logits.shape), (1, 3))

    def test_mean_pooling_averages_only_the_time_axis(self) -> None:
        model = CNNGRU(pooling="mean").eval()
        clips = torch.rand(2, 4, 3, 32, 32)

        with torch.inference_mode():
            sequence, _ = model.gru(model.cnn(clips))
            expected = model.classifier(sequence.sum(dim=1) / clips.shape[1])
            logits = model(clips)

        self.assertEqual(tuple(logits.shape), (2, 2))
        torch.testing.assert_close(logits, expected)

    def test_mean_pooling_propagates_gradients_to_every_gru_step(self) -> None:
        model = CNNGRU(pooling="mean")
        sequences = []

        def retain_sequence(module: nn.Module, inputs: tuple, output: tuple) -> None:
            sequence, _ = output
            sequence.retain_grad()
            sequences.append(sequence)

        with model.gru.register_forward_hook(retain_sequence):
            logits = model(torch.rand(2, 4, 3, 32, 32))
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        gradient = sequences[0].grad
        self.assertTrue((gradient.abs().sum(dim=2) > 0).all().item())
        torch.testing.assert_close(gradient, gradient[:, :1].expand_as(gradient))
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_default_last_behavior_and_parameter_compatibility(self) -> None:
        model = CNNGRU().eval()
        mean_model = CNNGRU(pooling="mean")
        mean_model.load_state_dict(model.state_dict(), strict=True)
        for candidate in (model, mean_model):
            self.assertIsNone(candidate.attention)
            self.assertEqual(sum(p.numel() for p in candidate.parameters() if p.requires_grad), 198_930)

        clips = torch.rand(2, 4, 3, 32, 32)
        with torch.inference_mode():
            _, hidden = model.gru(model.cnn(clips))
            expected = model.classifier(hidden[-1])
            torch.testing.assert_close(model(clips), expected, rtol=0, atol=0)

    def test_attention_weights_and_weighted_sum(self) -> None:
        model = CNNGRU(pooling="attention").eval()
        clips = torch.rand(2, 4, 3, 32, 32)
        with torch.inference_mode():
            logits, weights = model.forward_with_attention(clips)
            sequence, _ = model.gru(model.cnn(clips))
            expected_weights = model.attention(sequence).squeeze(-1).softmax(dim=1)
            expected_features = torch.bmm(expected_weights[:, None, :], sequence).squeeze(1)
            torch.testing.assert_close(weights, expected_weights)
            torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
            torch.testing.assert_close(logits, model.classifier(expected_features))
            torch.testing.assert_close(model(clips), logits, rtol=0, atol=0)
        self.assertEqual(tuple(weights.shape), (2, 4))
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue((weights > 0).all().item())

    def test_attention_parameter_count_and_gradient_flow(self) -> None:
        model = CNNGRU(pooling="attention")
        self.assertEqual(sum(p.numel() for p in model.attention.parameters()), 8_320)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 207_250)
        clips = torch.rand(2, 4, 3, 32, 32)
        loss = nn.CrossEntropyLoss()(model(clips), torch.tensor([0, 1]))
        loss.backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
                if name.startswith("attention."):
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_attention_analysis_requires_attention_pooling(self) -> None:
        for pooling in ("last", "mean"):
            with self.subTest(pooling=pooling):
                with self.assertRaisesRegex(ValueError, "require pooling='attention'"):
                    CNNGRU(pooling=pooling).forward_with_attention(torch.empty(0))

    def test_rejects_invalid_clip_shapes(self) -> None:
        model = CNNGRU()
        cases = (
            ((2, 3, 32, 32), "Expected clips with shape"),
            ((2, 3, 1, 32, 32), "Expected 3 RGB channels"),
            ((2, 0, 3, 32, 32), "dimensions must be non-zero"),
        )

        for shape, message in cases:
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, message):
                    model(torch.empty(shape))


if __name__ == "__main__":
    unittest.main()
