import unittest

import numpy as np
import torch

from src.analysis.feature_separability import fit_linear_probe, frozen_vectors, probe_metrics
from src.models import CNNGRU


class FeatureSeparabilityTests(unittest.TestCase):
    def test_feature_taps_match_cnn_mean_and_classifier_input_for_each_pooling(self) -> None:
        clips = torch.rand(2, 4, 3, 32, 32)
        for pooling in ("last", "mean", "attention"):
            with self.subTest(pooling=pooling):
                model = CNNGRU(pooling=pooling).eval().requires_grad_(False)
                cnn, gru = frozen_vectors(model, clips)
                with torch.inference_mode():
                    expected_cnn = model.cnn(clips).mean(dim=1)
                    expected_logits = model(clips)
                    actual_logits = model.classifier(gru)
                self.assertEqual(cnn.shape, (2, 128))
                self.assertEqual(gru.shape, (2, 128))
                torch.testing.assert_close(cnn, expected_cnn)
                torch.testing.assert_close(actual_logits, expected_logits)
                self.assertFalse(gru.requires_grad)

    def test_probe_scales_with_training_statistics_only(self) -> None:
        training = np.array([[-3., 1.], [-1., 1.], [1., 2.], [3., 2.]])
        validation = np.array([[-10., 1.], [20., 2.]])
        labels = np.array([0, 1])
        probe = fit_linear_probe(training, np.array([0, 0, 1, 1]), seed=42)
        scaler = probe.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, training.mean(axis=0))
        self.assertEqual(int(scaler.n_samples_seen_), len(training))
        self.assertEqual(probe_metrics(probe, validation, labels), {
            "accuracy": 1., "balanced_accuracy": 1., "f1": 1., "roc_auc": 1.,
            "validation_clips": 2,
        })
        np.testing.assert_allclose(scaler.mean_, training.mean(axis=0))


if __name__ == "__main__":
    unittest.main()
