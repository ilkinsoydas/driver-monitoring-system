"""Local CPU-only OOF threshold evaluation for experiment 14."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.data.combined_feature_dataset import CombinedFeatureDataset
from src.models.cnn_tcn.model import CNNTCN

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "exp22_optimized_tcn_trial6"


@torch.inference_mode()
def evaluate_fold(run, config):
    fold = config["fold"]
    checkpoint = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    history = pd.read_csv(run / "metrics.csv").sort_values("epoch")
    best = history.loc[history.validation_macro_f1.idxmax()]
    if checkpoint["fold"] != fold or checkpoint["epoch"] != best.epoch:
        raise ValueError(f"Fold {fold}: checkpoint and best epoch disagree")

    model = CNNTCN(
        feature_extractor=config["feature_extractor"],
        tcn_channels=tuple(config["tcn_channels"]),
        dropout=config["dropout"],
        cnn_projection_dim=config["cnn_projection_dim"],
        cnn_projection_dropout=config.get("cnn_projection_dropout", 0.0),
        temporal_pooling=config["model"]["temporal_selection"],
        kernel_size=config.get("kernel_size", 3),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = CombinedFeatureDataset("validation", fold, ROOT, frame_stride=config["frame_stride"])
    scores, labels = [], []
    for x, y in DataLoader(dataset, batch_size=config["batch_size"], shuffle=False):
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Fold {fold}: nonfinite logits")
        scores.extend(logits.double().softmax(dim=1)[:, 1].tolist())
        labels.extend(y.tolist())

    ids = [dataset.mp_dataset.samples[i][0] for _, i in dataset.pairs]
    frame = pd.DataFrame(dict(video_id=ids, driver_id=dataset.driver_ids, fold=fold,
                              label=labels, drowsy_score=scores))
    # argmax selects class 0 on exact ties.
    baseline = frame.drowsy_score > 0.5
    observed = confusion_matrix(labels, baseline, labels=[0, 1]).ravel()
    expected = best[["validation_tn", "validation_fp", "validation_fn", "validation_tp"]]
    np.testing.assert_array_equal(observed, expected.to_numpy(dtype=int))
    np.testing.assert_allclose(f1_score(labels, baseline, average="macro"), best.validation_macro_f1)
    return frame


def metrics(oof, threshold):
    predicted = oof.drowsy_score > threshold

    tn, fp, fn, tp = confusion_matrix(
        oof.label, predicted, labels=[0, 1]
    ).ravel()

    normal = tn / (tn + fp)
    drowsy = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0

    f2 = 5 * tp / (5 * tp + 4 * fn + fp)

    return dict(
        threshold=threshold,
        macro_f1=f1_score(oof.label, predicted, average="macro"),
        accuracy=(tp + tn) / len(oof),
        balanced_accuracy=(normal + drowsy) / 2,
        normal_recall=normal,
        drowsy_recall=drowsy,
        drowsy_precision=precision,
        drowsy_f2=f2,
        fp=fp,
        fn=fn,
    )


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    runs = {}
    for path in (ROOT / "outputs/cnn_tcn" / EXPERIMENT).glob("fold_*/config.json"):
        config = json.loads(path.read_text())
        fold = config["fold"]
        if fold in runs or config["experiment_name"] != EXPERIMENT:
            raise ValueError(f"Unexpected run: {path}")
        runs[fold] = (path.parent, config)
    if set(runs) != set(range(4)):
        raise ValueError("Four unique validation folds required")
    oof = pd.concat([evaluate_fold(*runs[f]) for f in range(4)], ignore_index=True)
    if len(oof) != 1639 or not oof.video_id.is_unique or oof.groupby("driver_id").fold.nunique().max() != 1:
        raise ValueError("Invalid OOF coverage")
    table = pd.DataFrame([metrics(oof, t / 100) for t in range(10, 51)])
    ranked = table.sort_values(["macro_f1", "drowsy_recall", "threshold"], ascending=False)
    best = ranked.iloc[0]
    oof["prediction_050"] = (oof.drowsy_score > 0.50).astype(int)
    oof["prediction_best"] = (oof.drowsy_score > best.threshold).astype(int)
    out = (
        ROOT / "outputs/threshold_analysis/experiment22"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "threshold_metrics.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    print("\nTHRESHOLD KARŞILAŞTIRMASI")

    selected = table[
        table["threshold"].isin([
            0.50, 0.45, 0.40, 0.35,
            0.30, 0.25, 0.20, 0.10
        ])
    ]

    print(selected.to_string(index=False))

    print("\nEN YÜKSEK MACRO-F1")
    print(table.nlargest(1, "macro_f1").to_string(index=False))

    print("\nEN YÜKSEK DROWSY F2")
    print(table.nlargest(1, "drowsy_f2").to_string(index=False))

    print(out)


if __name__ == "__main__":
    main()
