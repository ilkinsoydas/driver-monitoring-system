import unittest

from src.analysis.attention_cv_report import metrics_from_predictions, verify_coverage
from src.analysis.cnn_gru_features import CLASSES


class AttentionCVReportTests(unittest.TestCase):
    def test_pooled_metrics_from_predictions(self) -> None:
        rows = [
            {"truth": CLASSES[truth], "prediction": CLASSES[prediction],
             "drowsiness_probability": probability}
            for truth, prediction, probability in (
                (0, 0, .1), (0, 1, .7), (0, 1, .8), (1, 0, .5), (1, 1, .9)
            )
        ]
        metrics = metrics_from_predictions(rows)
        self.assertEqual(metrics["confusion_matrix"], [[1, 2], [1, 1]])
        self.assertAlmostEqual(metrics["accuracy"], .4)
        self.assertAlmostEqual(metrics["precision"], 1 / 3)
        self.assertAlmostEqual(metrics["recall"], .5)
        self.assertAlmostEqual(metrics["specificity"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], .4)
        self.assertAlmostEqual(metrics["balanced_accuracy"], (1 / 3 + .5) / 2)
        self.assertAlmostEqual(metrics["roc_auc"], 4 / 6)

    def test_oof_coverage_rejects_duplicate_missing_and_wrong_fold_predictions(self) -> None:
        rows = [{"video": "a.mp4", "fold": 0}, {"video": "b.mp4", "fold": 1}]
        expected = {"a.mp4": 0, "b.mp4": 1}
        verify_coverage(rows, expected)
        for invalid in (rows + rows[:1], rows[:1], [rows[0], {**rows[1], "fold": 2}]):
            with self.subTest(rows=invalid):
                with self.assertRaisesRegex(ValueError, "OOF coverage mismatch"):
                    verify_coverage(invalid, expected)


if __name__ == "__main__":
    unittest.main()
