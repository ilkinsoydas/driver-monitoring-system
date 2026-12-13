"""Reconstruct the training-fold-only MediaPipe missing-landmark control."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.attention_cv_report import development_metadata, metrics_from_predictions, verify_coverage
from src.analysis.cnn_gru_features import CLASSES
from src.data.feature_dataset import FeatureDataset, read_landmarks
from src.experiment_outputs import FEATUREGRU_COMPARISONS
from src.training.reporting import write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root
    _, expected = development_metadata(root)
    samples = []
    for fold in range(4):
        dataset = FeatureDataset("validation", fold, "mediapipe", project_root=root)
        for sample in dataset.samples:
            _, valid = read_landmarks(sample)
            samples.append((sample, float(1 - valid.mean())))

    pooled, folds = [], []
    for fold in range(4):
        train = [(sample, missing) for sample, missing in samples if sample.fold != fold]
        valid = [(sample, missing) for sample, missing in samples if sample.fold == fold]
        probe = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
        probe.fit(np.array([[missing] for _, missing in train]), [sample.label for sample, _ in train])
        inputs = np.array([[missing] for _, missing in valid])
        predictions = [
            dict(fold=fold, video=sample.video_id, truth=CLASSES[sample.label], prediction=CLASSES[pred],
                 drowsiness_probability=float(score), invalid_fraction=missing)
            for (sample, missing), pred, score in zip(valid, probe.predict(inputs), probe.predict_proba(inputs)[:, 1])
        ]
        folds.append(dict(fold=fold, **metrics_from_predictions(predictions)))
        pooled.extend(predictions)
    verify_coverage(pooled, expected)
    parent = root / "outputs" / FEATUREGRU_COMPARISONS
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="landmark-control-", dir=parent))
    write_csv(output / "landmark_ok_oof.csv", pooled)
    write_csv(output / "landmark_ok_fold_metrics.csv", folds)
    write_json(output / "report.json", dict(folds=folds, pooled=metrics_from_predictions(pooled)))
    print(output)


if __name__ == "__main__":
    main()
