import math
import unittest

import torch

from src.analysis.cnn_gru_features import (
    CLASSES,
    attention_entropy,
    classification_metrics,
    mean_by_correctness,
    temporal_sensitivity,
)
from src.models import CNNGRU


class CNNGRUAnalysisTests(unittest.TestCase):
    def test_classification_metrics_use_positive_score_and_half_credit_for_ties(self) -> None:
        rows = [
            {"truth": CLASSES[truth], "prediction": CLASSES[prediction],
             "drowsiness_probability": score}
            for truth, prediction, score in ((0, 0, .2), (0, 1, .7), (1, 0, .2), (1, 1, .9))
        ]
        metrics = classification_metrics(rows)
        self.assertEqual([metrics[key] for key in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual(metrics["specificity"], .5)
        self.assertEqual(metrics["balanced_accuracy"], .5)
        self.assertEqual(metrics["roc_auc"], .625)

    def test_attention_entropy_and_correctness_profiles(self) -> None:
        weights = torch.tensor([[1., 0.], [.5, .5]], dtype=torch.float64)
        expected = torch.tensor([0., math.log(2)], dtype=weights.dtype)
        torch.testing.assert_close(attention_entropy(weights), expected)
        self.assertEqual(mean_by_correctness(weights, [{"correct": True}, {"correct": False}]), {
            "all": [.75, .25], "correct": [1., 0.], "incorrect": [.5, .5],
        })

    def test_temporal_sensitivity_returns_weights_from_the_attention_forward(self) -> None:
        model = CNNGRU(pooling="attention").eval().requires_grad_(False)
        clips = torch.rand(2, 4, 3, 32, 32)
        with torch.inference_mode():
            expected_logits, expected_weights = model.forward_with_attention(clips)

        gradients, logits, weights = temporal_sensitivity(model, clips)
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(weights, expected_weights)
        self.assertEqual(tuple(gradients.shape), (2, 4))
        torch.testing.assert_close(gradients.sum(dim=1), torch.ones(2, dtype=gradients.dtype))


if __name__ == "__main__":
    unittest.main()
