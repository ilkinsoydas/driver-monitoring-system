import csv
import hashlib
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.data.feature_dataset import FEATURE_DIMS, FeatureDataset, relative_ear_measurements
from src.models.feature_gru import FeatureGRU
from src.training.train import parse_args


class FeatureDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.mp_index = []
        self.eff_index = []
        splits, report = [], []
        for fold, (name, level) in enumerate((("not drowsiness", 2.), ("drowsiness", 100.))):
            video = f"{name}/same.mp4"
            driver = f"S{fold}"
            splits.append({"göreli dosya yolu": video, "sınıf": name, "driver_id": driver,
                           "önerilen çekim grubu": driver, "fold": fold, "split": "train_val"})
            report.append({"video_path": video, "quality_status": "passed", "error": ""})

            suffix = Path(video).with_suffix(".npy")
            cache = self.root / "data/efficientnet_b0_features/efficientnet_b0" / suffix
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, np.full((100, 1280), level, dtype=np.float32))
            self.eff_index.append({"video_path": video, "class": name, "driver_id": driver,
                                   "fold": fold, "split": "train_val",
                                   "feature_path": f"data/features/efficientnet_b0/{suffix}"})

            filename = hashlib.sha256(video.encode()).hexdigest() + ".npz"
            relative = Path("feature_cache/version") / filename
            target = self.root / "data/mediapipe_features" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            values = np.full(100, level)
            values[-1] = np.nan
            np.savez(target, video_id=np.repeat(video, 100), frame=np.arange(100),
                     time_s=np.arange(100) / 10, ear_mean=values, mar=values + 1,
                     landmark_ok=np.isfinite(values), source_sha="source", version="version")
            self.mp_index.append({"video_id": video, "fold": fold, "source_sha": "source",
                                  "path": relative.as_posix()})

        self.write("data/metadata/data_splits.csv", splits)
        self.write("data/metadata/preprocessing_results.csv", report)
        self.write("data/efficientnet_b0_features/index.csv", self.eff_index)
        self.write("data/mediapipe_features/index.csv", self.mp_index, ",")

    def write(self, name: str, rows: list[dict], delimiter: str = ";") -> None:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)

    def test_modes_legacy_paths_and_fold_only_scaling(self) -> None:
        for mode, dim in FEATURE_DIMS.items():
            with self.subTest(mode=mode):
                train = FeatureDataset("train", 1, mode, project_root=self.root)
                validation = FeatureDataset("validation", 1, mode, project_root=self.root)
                train_x, train_y = train[0]
                val_x, val_y = validation[0]
                self.assertEqual((train_y, val_y), (0, 1))
                self.assertEqual(val_x.shape, (100, dim))
                if mode != "mediapipe":
                    torch.testing.assert_close(val_x[:, :1280], torch.full((100, 1280), 100.))
                if mode != "efficientnet":
                    np.testing.assert_array_equal(validation.scaler[0], [2., 3.])
                    torch.testing.assert_close(train_x[0, -3:], torch.tensor([0., 0., 1.]))
                    torch.testing.assert_close(val_x[0, -3:], torch.tensor([98., 98., 1.]))
                    torch.testing.assert_close(val_x[-1, -3:], torch.zeros(3))

    def test_mediapipe_ablation_preserves_fold_scaling_and_invalid_frames(self) -> None:
        reference = FeatureDataset("validation", 1, "mediapipe", project_root=self.root)
        for selection, columns in (("ear-mar", (0, 1)), ("ear-landmark-ok", (0, 2)), ("ear", (0,))):
            with self.subTest(selection=selection):
                dataset = FeatureDataset(
                    "validation", 1, "mediapipe", project_root=self.root,
                    mediapipe_features=selection,
                )
                values, label = dataset[0]
                self.assertEqual(label, 1)
                self.assertEqual(values.shape, (100, len(columns)))
                self.assertEqual(dataset.feature_dim, len(columns))
                np.testing.assert_array_equal(dataset.scaler[0], [2., 3.])
                torch.testing.assert_close(values, reference[0][0][:, columns])
                torch.testing.assert_close(values[-1], torch.zeros(len(columns)))
                model = FeatureGRU(dataset.feature_dim, 32, pooling="attention")
                logits = model(values[:4].unsqueeze(0))
                self.assertEqual(logits.shape, (1, 2))
                nn.CrossEntropyLoss()(logits, torch.tensor([label])).backward()
                self.assertTrue(all(
                    p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
                ))

    def test_relative_ear_uses_only_valid_p90_and_keeps_missing_values(self) -> None:
        values = np.array([[1., 3.], [3., 7.], [np.nan, np.nan]])
        valid = np.array([True, True, False])
        result = relative_ear_measurements(values, valid)
        np.testing.assert_allclose(result[:, 0], [1 / 2.8, 3 / 2.8, np.nan])
        np.testing.assert_array_equal(result[:, 1], values[:, 1])
        np.testing.assert_array_equal(values[:, 0], [1., 3., np.nan])
        for edge in (np.array([[0., 1.]]), np.array([[np.nan, np.nan]])):
            np.testing.assert_array_equal(relative_ear_measurements(edge, np.isfinite(edge[:, 0])), edge)

    def test_relative_ear_fits_scaler_on_training_and_preserves_reference_channels(self) -> None:
        options = {"project_root": self.root, "relative_ear": True}
        train = FeatureDataset("train", 1, "mediapipe", **options)
        validation = FeatureDataset("validation", 1, "mediapipe", **options)
        reference = FeatureDataset("validation", 1, "mediapipe", project_root=self.root)
        np.testing.assert_array_equal(train.scaler[0], [1., 3.])
        np.testing.assert_array_equal(validation.scaler[0], train.scaler[0])
        features, label = validation[0]
        torch.testing.assert_close(features[:, 1:], reference[0][0][:, 1:])
        torch.testing.assert_close(features[:, 0], torch.zeros(100))
        self.assertEqual(label, reference[0][1])

    def test_appended_relative_ear_preserves_raw_channels_and_order(self) -> None:
        options = {"project_root": self.root}
        raw = FeatureDataset("validation", 1, "mediapipe", **options)
        relative = FeatureDataset("validation", 1, "mediapipe", relative_ear=True, **options)
        appended = FeatureDataset("validation", 1, "mediapipe", append_relative_ear=True, **options)
        features, label = appended[0]
        self.assertEqual(features.shape, (100, 4))
        self.assertEqual(appended.feature_dim, 4)
        self.assertEqual(label, raw[0][1])
        torch.testing.assert_close(features[:, (0, 2, 3)], raw[0][0], rtol=0, atol=0)
        torch.testing.assert_close(features[:, 1], relative[0][0][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(features[-1], torch.zeros(4))
        np.testing.assert_array_equal(appended.scaler[0], [2., 1., 3.])
        with self.assertRaisesRegex(ValueError, "replace or append"):
            FeatureDataset("validation", 1, "mediapipe", relative_ear=True, append_relative_ear=True, **options)

    def test_temporal_features_use_only_training_fold_calibration(self) -> None:
        options = {"project_root": self.root,
                   "temporal_features": ("rolling-ear-mean", "perclos", "closure-duration")}
        train = FeatureDataset("train", 1, "mediapipe", **options)
        validation = FeatureDataset("validation", 1, "mediapipe", **options)
        self.assertEqual(train.ear_threshold, 1.6)
        self.assertEqual(validation.ear_threshold, train.ear_threshold)
        np.testing.assert_array_equal(validation.temporal_scaler[0], [2, 0, 0])
        np.testing.assert_array_equal(validation.temporal_scaler[1], [1, 1, 1])
        inputs, label = validation[0]
        self.assertEqual(inputs.shape, (100, 6))
        torch.testing.assert_close(inputs[:4, 3:], torch.zeros(4, 3))
        torch.testing.assert_close(inputs[4, 3:], torch.tensor([98., 0., 0.]))
        torch.testing.assert_close(inputs[-1], torch.zeros(6))
        model = FeatureGRU(validation.feature_dim, 32, pooling="attention")
        nn.CrossEntropyLoss()(model(inputs.unsqueeze(0)), torch.tensor([label])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_fusion_rejects_missing_exact_id_and_fold_mismatch(self) -> None:
        self.mp_index[1]["fold"] = 0
        self.write("data/mediapipe_features/index.csv", self.mp_index, ",")
        with self.assertRaisesRegex(ValueError, "MediaPipe metadata mismatch"):
            FeatureDataset("train", 1, "fusion", project_root=self.root)
        self.mp_index[1]["video_id"] = "drowsiness/other.mp4"
        self.write("data/mediapipe_features/index.csv", self.mp_index, ",")
        with self.assertRaisesRegex(ValueError, "cache IDs"):
            FeatureDataset("train", 1, "fusion", project_root=self.root)


class FeatureGRUTests(unittest.TestCase):
    def test_classifier_dropout_is_after_attention_and_inactive_in_eval(self) -> None:
        reference = FeatureGRU(3, 32, pooling="attention").eval()
        model = FeatureGRU(3, 32, pooling="attention", dropout=0.5)
        model.load_state_dict(reference.state_dict(), strict=True)
        self.assertEqual(tuple(model.state_dict()), tuple(reference.state_dict()))
        self.assertEqual(model.gru.dropout, 0)
        clips = torch.rand(8, 4, 3)
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(clips), reference(clips), atol=0, rtol=0)

        pooled_inputs = []
        classifier_inputs = []
        model.train()
        with model.classifier_dropout.register_forward_pre_hook(
            lambda module, args: pooled_inputs.append(args[0].detach())
        ), model.classifier.register_forward_pre_hook(
            lambda module, args: classifier_inputs.append(args[0].detach())
        ):
            logits = model(clips)
        sequence, _ = model.gru(clips)
        weights = model.attention(sequence).softmax(dim=1)
        torch.testing.assert_close(pooled_inputs[0], (weights * sequence).sum(dim=1))
        kept = classifier_inputs[0] != 0
        self.assertTrue(kept.any().item())
        self.assertTrue((~kept).any().item())
        torch.testing.assert_close(classifier_inputs[0][kept], 2 * pooled_inputs[0][kept])
        nn.CrossEntropyLoss()(logits, torch.arange(8) % 2).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_forward_backward_and_parameter_counts_for_all_modes_and_pooling(self) -> None:
        for dim in FEATURE_DIMS.values():
            for pooling in ("last", "mean", "attention"):
                with self.subTest(dim=dim, pooling=pooling):
                    model = FeatureGRU(dim, pooling=pooling)
                    result = model(torch.rand(2, 4, dim))
                    self.assertEqual(result.shape, (2, 2))
                    expected = 3 * 128 * (dim + 128 + 2) + 258
                    if pooling == "attention":
                        expected += 8320
                    self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
                    nn.CrossEntropyLoss()(result, torch.tensor([0, 1])).backward()
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_cli_preserves_default_and_accepts_feature_mode(self) -> None:
        with patch("sys.argv", ["train", "--cnn", "v2", "--pooling", "attention"]):
            args = parse_args()
            self.assertEqual((args.model, args.cnn, args.feature_mode), ("cnngru", "v2", None))
        with patch("sys.argv", ["train", "--model", "featuregru", "--feature-mode", "fusion"]):
            args = parse_args()
            self.assertEqual((args.model, args.feature_mode, args.pooling), ("featuregru", "fusion", "last"))
            self.assertEqual(args.dropout, 0.0)
        with patch("sys.argv", ["train", "--model", "featuregru", "--pooling", "attention", "--dropout", "0.2"]):
            self.assertEqual(parse_args().dropout, 0.2)

    def test_mediapipe_selection_cli(self) -> None:
        base = ["train", "--model", "featuregru"]
        with patch("sys.argv", base):
            self.assertEqual(parse_args().mediapipe_features, "ear-mar-landmark-ok")
        with patch("sys.argv", base + ["--mediapipe-features", "ear"]):
            self.assertEqual(parse_args().mediapipe_features, "ear")
        for args in (["train"], base + ["--feature-mode", "fusion"]):
            with patch("sys.argv", args + ["--mediapipe-features", "ear"]), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args()

    def test_weight_decay_default_matches_previous_adamw_and_accepts_zero(self) -> None:
        model = FeatureGRU(3, 32, pooling="attention")
        legacy = torch.optim.AdamW(model.parameters(), lr=0.001)
        with patch("sys.argv", ["train"]):
            self.assertEqual(parse_args().weight_decay, legacy.param_groups[0]["weight_decay"])
        with patch("sys.argv", ["train", "--model", "featuregru", "--weight-decay", "0"]):
            self.assertEqual(parse_args().weight_decay, 0.0)
        for invalid in ("-0.001", "nan", "inf"):
            with self.subTest(value=invalid):
                with patch("sys.argv", ["train", "--weight-decay", invalid]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit):
                        parse_args()


if __name__ == "__main__":
    unittest.main()
