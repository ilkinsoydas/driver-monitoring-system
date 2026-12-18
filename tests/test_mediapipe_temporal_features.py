import unittest

import numpy as np
import pandas as pd

from src.analysis.mediapipe_temporal_features import (
    METRICS,
    closure_measurements,
    closure_threshold,
    evaluation,
    temporal_measurements,
)


from src.data.mediapipe_temporal import temporal_channels


class MediaPipeTemporalFeaturesTests(unittest.TestCase):
    def test_deltas_and_rolling_windows_restart_after_gap(self) -> None:
        ear = np.arange(9, dtype=float)
        valid = np.ones(9, dtype=bool)
        valid[3] = False
        ear[3] = np.nan
        delta_ear, delta_mar, mean, std = temporal_measurements(np.column_stack((ear, 2 * ear)), valid)
        np.testing.assert_allclose(delta_ear, [np.nan, 1, 1, np.nan, np.nan, 1, 1, 1, 1])
        np.testing.assert_allclose(delta_mar, 2 * delta_ear)
        self.assertTrue(np.isnan(mean[:-1]).all())
        self.assertEqual(mean[-1], 6)
        self.assertAlmostEqual(std[-1], np.sqrt(2))

    def test_causal_window_prefix_gap_and_duration(self) -> None:
        ear = np.r_[0.3, 0.1, 0.1, np.nan, 0.1, np.full(17, 0.3)]
        valid = np.isfinite(ear)
        channels = temporal_channels(ear, valid, 0.2)
        np.testing.assert_allclose(channels[:5, 1], [0, 0.5, 2 / 3, np.nan, 3 / 4])
        np.testing.assert_allclose(channels[:6, 2], [0, 0.1, 0.2, np.nan, 0.1, 0])
        self.assertTrue(np.isnan(channels[:8, 0]).all())
        self.assertAlmostEqual(channels[8, 0], 0.26)
        self.assertAlmostEqual(channels[-1, 1], 2 / 19)
        for stop in (1, 4, 10, 20):
            np.testing.assert_allclose(
                temporal_channels(ear[:stop], valid[:stop], 0.2), channels[:stop],
            )

    def test_closures_do_not_count_invalid_frames_or_unknown_onsets(self) -> None:
        ear = np.array([0.3, 0.1, 0.1, np.nan, 0.1, 0.3, 0.1])
        valid = np.isfinite(ear)
        result = closure_measurements(ear, valid, 0.2)
        self.assertAlmostEqual(result["perclos_proxy"], 4 / 6)
        self.assertEqual(result["longest_closure_s"], 0.2)
        self.assertEqual(result["closed_runs"], 3)
        self.assertEqual(result["censored_runs"], 3)
        self.assertEqual(result["observed_onsets"], 2)
        self.assertEqual(result["observable_transitions"], 4)
        self.assertEqual(result["closure_onsets_per_min"], 300)
        self.assertTrue(np.isnan(closure_measurements(ear, valid & False, 0.2)["perclos_proxy"]))

    def test_threshold_weights_normal_training_drivers_equally(self) -> None:
        training = [
            ("A", 0, np.repeat(0.4, 100)),
            ("B", 0, np.array([0.2])),
            ("C", 1, np.repeat(0.01, 100)),
        ]
        self.assertAlmostEqual(closure_threshold(training), 0.24)

    def test_validation_auc_uses_training_direction_and_reports_missing_clips(self) -> None:
        train = pd.DataFrame({"label": [0, 1], **dict.fromkeys(METRICS, [0.9, 0.1])})
        validation = pd.DataFrame({"label": [0, 1, 1], **dict.fromkeys(METRICS, [0.1, 0.9, np.nan])})
        result = evaluation(validation, train, 2)[0]
        self.assertEqual(result["direction"], -1)
        self.assertEqual(result["validation_auc"], 0)
        self.assertEqual(result["validation_scored"], 2)
        self.assertEqual(result["validation_total"], 3)
