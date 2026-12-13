"""Re-evaluate four CNNGRU Attention checkpoints and report validation OOF metrics."""

import argparse
import csv
import json
import statistics
import tempfile
from pathlib import Path

import torch
from tqdm import tqdm

from src.experiment_outputs import CNN_ANALYSES, resolve_experiment_path
from src.analysis.cnn_gru_features import CLASSES, classification_metrics, load_checkpoint
from src.data import create_video_dataloader
from src.training.reporting import plt, write_csv, write_json
from src.training.train import check_split_metadata, resolve_device

METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "roc_auc")
TIMES = ("training_seconds", "validation_seconds", "fold_seconds")


def metrics_from_predictions(rows: list[dict]) -> dict:
    metrics = classification_metrics(rows)
    tn, fp, fn, tp = (metrics[key] for key in ("tn", "fp", "fn", "tp"))
    return {
        **metrics, "clips": len(rows), "accuracy": (tn + tp) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": metrics["sensitivity"],
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def verify_coverage(rows: list[dict], expected: dict[str, int]) -> None:
    observed = {row["video"]: row["fold"] for row in rows}
    if len(observed) != len(rows) or observed != expected:
        raise ValueError("OOF coverage mismatch: expected exactly one prediction per usable development clip")


def development_metadata(root: Path) -> tuple[dict, dict[str, int]]:
    splits = root / "data/metadata/data_splits.csv"
    check_split_metadata(splits)
    with splits.open(encoding="utf-8-sig", newline="") as stream:
        development = {row["göreli dosya yolu"]: row for row in csv.DictReader(stream, delimiter=";")
                       if row["split"] == "train_val"}
    with splits.with_name("preprocessing_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        by_path = {}
        expected = {}
        for row in csv.DictReader(stream, delimiter=";"):
            if row["quality_status"] != "passed" or row["error"]:
                continue
            video = row["video_path"]
            record = development[video]
            path = (root / row["saved_path"]).resolve()
            if path in by_path:
                raise ValueError(f"Duplicate processed video path: {path}")
            by_path[path] = (video, record)
            expected[video] = int(record["fold"])
    return by_path, expected


def evaluate_fold(fold: int, checkpoint: Path, args: argparse.Namespace, device: torch.device,
                  metadata: dict) -> tuple[list[dict], dict, list[dict]]:
    model, epoch = load_checkpoint(fold, checkpoint, "attention")
    model.to(device)
    summary = json.loads(checkpoint.with_name("summary.json").read_text())
    with checkpoint.with_name("epochs.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    if (summary["fold"] != fold or summary["best_epoch"] != epoch
            or epochs != list(range(1, summary["epochs_completed"] + 1))
            or int(min(history, key=lambda row: float(row["validation_loss"]))["epoch"]) != epoch):
        raise ValueError(f"Training history does not match checkpoint: {checkpoint}")

    loader = create_video_dataloader(
        "validation", fold=fold, batch_size=args.batch_size,
        num_workers=args.num_workers, project_root=args.project_root,
    )
    rows = []
    with torch.inference_mode():
        for clips, labels in tqdm(loader, desc=f"Fold {fold} validation", unit="batch"):
            logits = model(clips.to(device)).cpu()
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits for fold {fold}")
            predictions = logits.argmax(dim=1).tolist()
            probabilities = logits.softmax(dim=1)[:, 1].tolist()
            for label, prediction, probability in zip(labels.tolist(), predictions, probabilities):
                sample = loader.dataset.samples[len(rows)]
                video, record = metadata[sample.path]
                if int(record["fold"]) != fold or record["sınıf"] != CLASSES[label]:
                    raise ValueError(f"Incorrect validation assignment for {video}")
                rows.append({
                    "fold": fold, "video": video, "driver_id": record["driver_id"],
                    "truth": CLASSES[label], "prediction": CLASSES[prediction],
                    "drowsiness_probability": probability,
                })
    metrics = {
        "fold": fold, "best_epoch": epoch, "epochs_completed": len(history),
        **{key: summary[key] for key in TIMES}, **metrics_from_predictions(rows),
        "checkpoint": str(checkpoint.resolve()),
    }
    return rows, metrics, history


def save_learning_curves(directory: Path, fold_report: list[dict], histories: list[list[dict]]) -> None:
    for metric in ("loss", "accuracy"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for ax, fold, history in zip(axes.flat, fold_report, histories):
            epochs = [int(row["epoch"]) for row in history]
            for split in ("train", "validation"):
                ax.plot(epochs, [float(row[f"{split}_{metric}"]) for row in history],
                        marker=".", label=split.title())
            ax.axvline(fold["best_epoch"], color="gray", linestyle="--", label="Best checkpoint")
            ax.set(title=f"Fold {fold['fold']}", xlabel="Epoch", ylabel=metric.title())
            ax.legend()
        fig.savefig(directory / f"fold_learning_curves_{metric}.svg")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs=4, type=Path, required=True, metavar="BEST_PT",
                        help="Attention best.pt files in fold order 0, 1, 2, 3")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    metadata, expected = development_metadata(args.project_root)
    output = args.project_root / "outputs" / CNN_ANALYSES
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="cnngru-attention-oof-", dir=output))
    print(f"Results: {directory.resolve()} | device={device}", flush=True)

    predictions, folds, histories = [], [], []
    for fold, checkpoint in enumerate(args.checkpoints):
        checkpoint = resolve_experiment_path(checkpoint, args.project_root)
        rows, metrics, history = evaluate_fold(fold, checkpoint, args, device, metadata)
        predictions.extend(rows)
        folds.append(metrics)
        histories.append(history)
    verify_coverage(predictions, expected)

    pooled = metrics_from_predictions(predictions)
    aggregate = []
    for metric in (*METRICS, "best_epoch", *TIMES):
        values = [row[metric] for row in folds]
        aggregate.append({"metric": metric, "mean": statistics.mean(values),
                          "sample_std": statistics.stdev(values)})
    write_csv(directory / "oof_predictions.csv", predictions)
    write_csv(directory / "fold_metrics.csv", folds)
    write_csv(directory / "fold_mean_std.csv", aggregate)
    write_json(directory / "report.json", {
        "device": str(device), "class_order": CLASSES, "confusion_axes": ["truth", "prediction"],
        "folds": folds, "fold_mean_std": aggregate, "oof": pooled,
        "total_training_seconds": sum(row["training_seconds"] for row in folds),
        "total_fold_seconds": sum(row["fold_seconds"] for row in folds),
    })
    save_learning_curves(directory, folds, histories)


if __name__ == "__main__":
    main()
