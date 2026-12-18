"""Train the locked MediaPipe FeatureGRU once, and report saved CV checkpoints."""

import argparse
import csv
import hashlib
import math
import random
import statistics
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.experiments.replay_training import CATALOG
from scripts.experiments.report_featuregru import evaluate_fold, figures, pooled_figures, read_json
from src.analysis.attention_cv_report import METRICS, development_metadata, metrics_from_predictions, verify_coverage
from src.analysis.cnn_gru_features import CLASSES
from src.data.feature_dataset import FeatureDataset, read_landmarks
from src.models.feature_gru import FeatureGRU
from src.training.engine import run_phase
from src.training.reporting import plt, write_csv, write_json
from src.training.train import check_split_metadata, resolve_device

THRESHOLD = 0.50
CONFIG = dict(hidden_size=32, attention_size=64, dropout=0.0, pooling="attention",
              optimizer="AdamW", weight_decay=0.01, learning_rate=0.001, seed=42,
              batch_size=16, num_workers=0, device="mps", features=["ear_mean", "mar", "landmark_ok"],
              threshold=THRESHOLD, parameters=5794)
FIELDS = (*METRICS, "loss")
ROOT = Path(".")


def cache_dataset(samples, calibration=None):
    measurements = [read_landmarks(sample) for sample in samples]
    if calibration is None:
        observed = np.concatenate([values[valid] for values, valid in measurements])
        std = observed.std(axis=0)
        calibration = observed.mean(axis=0), np.where(std > 0, std, 1)
    mean, std = calibration
    features = np.zeros((len(samples), 100, 3), dtype=np.float32)
    for clip, (values, valid) in zip(features, measurements):
        clip[valid, :2] = (values[valid] - mean) / std
        clip[:, 2] = valid
    return TensorDataset(torch.from_numpy(features), torch.tensor([s.label for s in samples])), calibration


def scores(model, dataset, samples, device):
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, rows = 0.0, []
    model.eval()
    with torch.inference_mode():
        for clips, targets in DataLoader(dataset, batch_size=CONFIG["batch_size"]):
            logits = model(clips.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite evaluation logits")
            total_loss += criterion(logits, targets.to(device)).item()
            for y, p in zip(targets.tolist(), logits.softmax(dim=1)[:, 1].tolist()):
                sample = samples[len(rows)]
                rows.append(dict(video=sample.video_id, fold=sample.fold, truth=CLASSES[y],
                                 prediction=CLASSES[int(p >= THRESHOLD)], drowsiness_probability=p))
    return rows, dict(loss=total_loss / len(rows), **metrics_from_predictions(rows))


def make_model():
    model = FeatureGRU(3, CONFIG["hidden_size"], pooling=CONFIG["pooling"], dropout=CONFIG["dropout"])
    if sum(p.numel() for p in model.parameters()) != CONFIG["parameters"]:
        raise ValueError("Final architecture changed")
    return model


def archived_reference():
    row, = [r for r in read_json(CATALOG) if "/hidden_32/" in r["run"]]
    return ROOT / "outputs" / row["run"]


def validate_reference_config(config, fold):
    expected = {key: CONFIG[key] for key in ("hidden_size", "pooling", "optimizer", "learning_rate",
                                               "seed", "batch_size", "num_workers", "device")}
    expected.update(model="featuregru", feature_mode="mediapipe", fold=fold, augment=False,
                    epochs=50, patience=10, checkpoint_metric="minimum_validation_loss")
    if (any(config.get(k) != v for k, v in expected.items()) or config.get("dropout", 0.0) != 0
            or config.get("weight_decay", .01) != .01 or config.get("max_batches") is not None
            or any(config.get(k) for k in ("relative_ear", "append_relative_ear", "temporal_features"))
            or config.get("mediapipe_features") not in (None, "ear-mar-landmark-ok")):
        raise ValueError(f"Fold {fold} is not the locked reference configuration")


def summarize(rows):
    return [{"split": split, "metric": key, "mean": statistics.mean(values),
             "sample_std": statistics.stdev(values)}
            for split in ("train", "validation") for key in FIELDS
            for values in [[r[key] for r in rows if r["split"] == split]]]


def evaluate_cv(output, reference, expected):
    pooled, rows, histories, validation = [], [], [], []
    samples = []
    for fold in range(4):
        folder = reference / f"fold_{fold}"
        validate_reference_config(read_json(folder / "config.json"), fold)
        fold_predictions, logged, history = evaluate_fold(ROOT, folder, "reference")
        for row in fold_predictions:
            row["prediction"] = CLASSES[int(row["drowsiness_probability"] >= THRESHOLD)]
        metric = dict(loss=logged["validation_loss"], **metrics_from_predictions(fold_predictions))
        if metric["confusion_matrix"] != logged["confusion_matrix"]:
            raise ValueError(f"Fold {fold} ties change the archived confusion matrix")
        model = make_model()
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        train = FeatureDataset("train", fold, "mediapipe")
        data, _ = cache_dataset(train.samples, train.scaler)
        _, train_metric = scores(model, data, train.samples, torch.device("cpu"))
        rows.extend(dict(split=split, fold=fold, best_epoch=logged["best_epoch"], **entry)
                    for split, entry in (("train", train_metric), ("validation", metric)))
        validation.append(dict(case=f"Fold {fold}", **metric))
        pooled.extend(fold_predictions)
        histories.append(history)
        samples.extend(FeatureDataset("validation", fold, "mediapipe").samples)
        print(f"Fold {fold} checkpoint report ready", flush=True)
    verify_coverage(pooled, expected)
    overall = dict(loss=sum(r["clips"] * r["loss"] for r in validation) / len(pooled),
                   **metrics_from_predictions(pooled))
    best_epochs = [r["best_epoch"] for r in rows if r["split"] == "validation"]
    selected = math.floor(statistics.median(best_epochs) + .5)
    write_csv(output / "fold_metrics.csv", rows)
    write_csv(output / "cv_macro.csv", summarize(rows))
    write_csv(output / "oof_predictions.csv", pooled)
    write_json(output / "cv_report.json", dict(fold_metrics=rows, macro=summarize(rows), pooled_oof=overall,
                                                best_epochs=best_epochs, final_epochs=selected))
    figures(output, {"Reference": (pooled, validation_rows(rows), histories)}, list(range(4)))
    pooled_figures(output, validation)
    plot_training_confusion(output, rows)
    plot_comparison(output, {f"Fold {fold}": [r for r in pooled if r["fold"] == fold] for fold in range(4)},
                    "cv_validation")
    return selected, samples


def plot_training_confusion(output, rows):
    directory = output / "cv_training"
    directory.mkdir(exist_ok=True)
    pooled_figures(directory, [dict(case=f"Fold {row['fold']}", **row) for row in rows if row["split"] == "train"])


def plot_final_history(output, history):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, metric in zip(axes, ("loss", "accuracy")):
        ax.plot([int(row["epoch"]) for row in history], [float(row[metric]) for row in history])
        ax.set(xlabel="Epoch", ylabel=metric.title(), title="Final development training")
    fig.savefig(output / "final_learning_curve.svg")
    plt.close(fig)


def validation_rows(rows):
    return [r for r in rows if r["split"] == "validation"]


def plot_comparison(output, groups, prefix):
    for name in ("roc", "precision_recall"):
        fig, ax = plt.subplots(layout="constrained")
        for label, rows in groups.items():
            truth = [r["truth"] == CLASSES[1] for r in rows]
            probability = [r["drowsiness_probability"] for r in rows]
            if name == "roc":
                x, y, _ = roc_curve(truth, probability)
                score = metrics_from_predictions(rows)["roc_auc"]
                ax.set(xlabel="False positive rate", ylabel="Recall")
            else:
                y, x, _ = precision_recall_curve(truth, probability)
                score = average_precision_score(truth, probability)
                ax.set(xlabel="Recall", ylabel="Precision")
            ax.plot(x, y, label=f"{label} ({score:.3f})")
        ax.legend()
        fig.savefig(output / f"{prefix}_{name}.svg")
        plt.close(fig)


def train_final(output, epochs, samples):
    device = resolve_device(CONFIG["device"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    samples.sort(key=lambda sample: sample.video_id)
    inputs, calibration = cache_dataset(samples)
    loader = DataLoader(inputs, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=CONFIG["num_workers"])
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    config = dict(CONFIG, epochs=epochs, development_clips=len(samples), torch_version=str(torch.__version__),
                  development_ids_sha256=hashlib.sha256("\n".join(s.video_id for s in samples).encode()).hexdigest())
    normalization = dict(mean=calibration[0].tolist(), std=calibration[1].tolist())
    write_json(output / "config.json", config)
    write_json(output / "normalization.json", normalization)
    history = []
    for epoch in range(1, epochs + 1):
        result = run_phase(model, loader, nn.CrossEntropyLoss(), device, f"Final epoch {epoch}/{epochs}",
                           optimizer=optimizer)
        history.append(dict(epoch=epoch, loss=result.loss, accuracy=result.accuracy, seconds=result.seconds))
        write_csv(output / "final_epochs.csv", history)
    plot_final_history(output, history)
    torch.save(dict(config=config, normalization=normalization, model_state_dict=model.state_dict()), output / "final.pt")
    rows, metrics = scores(model, inputs, samples, device)
    write_csv(output / "final_development_predictions.csv", rows)
    write_json(output / "final_development_metrics.json", metrics)
    print(f"Final checkpoint saved to {output / 'final.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=archived_reference())
    parser.add_argument("--output-root", type=Path, default=Path("outputs/featuregru-comparisons"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_split_metadata(ROOT / "data/metadata/data_splits.csv")
    _, expected = development_metadata(ROOT)
    if len(expected) != 1639:
        raise ValueError(f"Expected 1639 development clips, found {len(expected)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="final-mediapipe-gru-", dir=args.output_root))
    print(output.resolve(), flush=True)
    epochs, samples = evaluate_cv(output, args.reference, expected)
    if {sample.video_id: sample.fold for sample in samples} != expected or len(samples) != len(expected):
        raise ValueError("Final development samples do not match CV metadata")
    train_final(output, epochs, samples)


if __name__ == "__main__":
    main()
