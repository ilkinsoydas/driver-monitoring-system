import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, classification_report

from src.data.mediapipe_dataset import MediaPipeFeatureDataset
from src.models.cnn_tcn.model import CNNTCN
from src.models.cnn_tcn.evaluate_thresholds import metrics


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "exp22_optimized_tcn_trial6"
THRESHOLD = 0.45
EXPECTED_DRIVERS = {"S03", "S12", "S16", "S19"}


def load_test_features():

    cnn = pd.read_csv(
        ROOT / "data/metadata/efficientnet_b0_test_features.csv",
        sep=";",
        encoding="utf-8-sig",
    ).rename(columns={"video_path": "video_id"})

    mp = pd.read_csv(
        ROOT / "data/features/mediapipe_test/index.csv"
    ).rename(columns={"feature_path": "mp_path"})

    records = cnn.merge(
        mp,
        on="video_id",
        validate="one_to_one",
    ).sort_values("video_id").reset_index(drop=True)

    assert len(records) == 418
    assert records["split"].eq("test").all()
    assert set(records["driver_id"]) == EXPECTED_DRIVERS

    labels = records["class"].map({
        "not drowsiness": 0,
        "drowsiness": 1,
    })

    assert labels.notna().all()

    cnn_features = []
    mp_values = []
    mp_masks = []

    for row in records.itertuples(index=False):

        features = np.load(
            ROOT / row.feature_path,
            allow_pickle=False,
        )

        assert features.shape == (100, 1280)
        assert np.isfinite(features).all()

        with np.load(
            ROOT / row.mp_path,
            allow_pickle=False,
        ) as z:

            values = np.stack(
                [z["ear_mean"], z["mar"]],
                axis=1,
            )

            valid = z["landmark_ok"].astype(bool)

            assert values.shape == (100, 2)
            assert valid.shape == (100,)
            assert np.isfinite(values[valid]).all()

            np.testing.assert_array_equal(
                z["frame"], np.arange(100)
            )

        cnn_features.append(features)
        mp_values.append(values)
        mp_masks.append(valid)

    records["label"] = labels.astype(int)

    return (
        records,
        np.stack(cnn_features),
        np.stack(mp_values),
        np.stack(mp_masks),
    )


@torch.inference_mode()
def evaluate_fold(run, config, records, cnn, values, valid):

    fold = config["fold"]

    checkpoint = torch.load(
        run / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )

    history = pd.read_csv(
        run / "metrics.csv"
    ).sort_values("epoch")

    best = history.loc[
        history["validation_macro_f1"].idxmax()
    ]

    assert checkpoint["fold"] == fold
    assert checkpoint["epoch"] == best["epoch"]

    model = CNNTCN(
        feature_extractor=config["feature_extractor"],
        tcn_channels=tuple(config["tcn_channels"]),
        dropout=config["dropout"],
        cnn_projection_dim=config["cnn_projection_dim"],
        cnn_projection_dropout=config.get(
            "cnn_projection_dropout", 0.0
        ),
        temporal_pooling=config["model"]["temporal_selection"],
        kernel_size=config.get("kernel_size", 3),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    train_dataset = MediaPipeFeatureDataset(
        split="train",
        fold=fold,
        project_root=ROOT,
        frame_stride=config["frame_stride"],
    )

    assert not (
        set(train_dataset.driver_ids) & EXPECTED_DRIVERS
    )

    assert not (
        set(train_dataset.reader.index)
        & set(records["video_id"])
    )

    mean, std = train_dataset.scaler

    mp_features = np.zeros(
        (len(records), 100, 3),
        dtype=np.float32,
    )

    mp_features[valid, :2] = (
        values[valid] - mean
    ) / std

    mp_features[:, :, 2] = valid

    stride = config["frame_stride"]

    features = np.concatenate(
        [
            cnn[:, ::stride],
            mp_features[:, ::stride],
        ],
        axis=2,
    ).astype(np.float32)

    assert features.shape == (418, 50, 1283)
    assert np.isfinite(features).all()

    scores = []

    for start in range(0, len(features), config["batch_size"]):

        batch = torch.from_numpy(
            features[start:start + config["batch_size"]]
        )

        logits = model(batch)

        assert torch.isfinite(logits).all()

        scores.extend(
            logits.double().softmax(dim=1)[:, 1].tolist()
        )

    print(f"Fold {fold}: 418 test tahmini tamamlandı.")

    return np.asarray(scores)


def main():

    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    runs = {}

    for path in (
        ROOT / "outputs/cnn_tcn" / EXPERIMENT
    ).glob("fold_*/config.json"):

        config = json.loads(path.read_text())
        fold = config["fold"]

        assert fold not in runs
        assert config["experiment_name"] == EXPERIMENT

        runs[fold] = (path.parent, config)

    assert set(runs) == set(range(4))

    records, cnn, values, valid = load_test_features()

    scores = []

    for fold in range(4):

        run, config = runs[fold]

        fold_scores = evaluate_fold(
            run, config, records, cnn, values, valid
        )

        records[f"fold_{fold}_score"] = fold_scores
        scores.append(fold_scores)

    records["drowsy_score"] = np.mean(scores, axis=0)

    records["prediction"] = (
        records["drowsy_score"] > THRESHOLD
    ).astype(int)

    result = metrics(records, THRESHOLD)

    cm = confusion_matrix(
        records["label"],
        records["prediction"],
        labels=[0, 1],
    )

    report = classification_report(
        records["label"],
        records["prediction"],
        labels=[0, 1],
        target_names=["Not drowsiness", "Drowsiness"],
        zero_division=0,
    )

    output = (
        ROOT / "outputs/test_evaluation/experiment22"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    output.mkdir(parents=True, exist_ok=False)

    records.to_csv(
        output / "predictions.csv",
        index=False,
    )

    result["experiment"] = EXPERIMENT
    result["test_videos"] = len(records)
    result["ensemble_size"] = 4
    result["confusion_matrix"] = cm.tolist()

    (output / "metrics.json").write_text(
        json.dumps(
            result,
            indent=4,
            default=lambda x: x.item(),
        )
    )

    (output / "classification_report.txt").write_text(
        report
    )

    print("\nBAĞIMSIZ TEST SONUÇLARI")
    print(json.dumps(
        result,
        indent=4,
        default=lambda x: x.item(),
    ))

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")
    print(report)

    print("\nSonuç dizini:", output)


if __name__ == "__main__":
    main()