"""Compare saved FeatureGRU checkpoints with validation inference and epoch logs."""

import argparse
import csv
import json
import re
import statistics
import tempfile
from pathlib import Path

import torch
from sklearn.metrics import roc_curve

from src.analysis.attention_cv_report import METRICS, development_metadata, metrics_from_predictions, verify_coverage
from src.analysis.cnn_gru_features import CLASSES
from src.data.feature_dataset import DEFAULT_MEDIAPIPE_FEATURES, create_feature_dataloader
from src.models.feature_gru import FeatureGRU
from src.training.reporting import plt, write_csv, write_json

CASES = Path(__file__).with_name("report_cases.json")
KEYS = (*METRICS, "validation_loss", "training_seconds", "fold_seconds", "best_accuracy_gap_pp",
        "last_accuracy_gap_pp", "best_loss_gap", "last_loss_gap", "validation_loss_change")


def read_json(path: Path):
    return json.loads(path.read_text())


def evaluate_fold(root: Path, directory: Path, case: str) -> tuple[list[dict], dict, list[dict]]:
    config = read_json(directory / "config.json")
    fold = config["fold"]
    if config["model"] != "featuregru" or config.get("max_batches") is not None:
        raise ValueError(f"Expected full FeatureGRU run: {directory}")
    summary = read_json(directory / "summary.json")
    with (directory / "epochs.csv").open(newline="") as file:
        history = list(csv.DictReader(file))
    best = min(history, key=lambda row: float(row["validation_loss"]))
    last = history[-1]
    loader = create_feature_dataloader(
        "validation", fold, mode=config["feature_mode"], batch_size=config["batch_size"],
        project_root=root, mediapipe_features=config.get("mediapipe_features") or DEFAULT_MEDIAPIPE_FEATURES,
        temporal_features=tuple(config.get("temporal_features", ())),
        relative_ear=config.get("relative_ear", False),
        append_relative_ear=config.get("append_relative_ear", False),
    )
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if int(best["epoch"]) != checkpoint["epoch"] or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError(f"Checkpoint epoch does not match logs: {directory}")
    model = FeatureGRU(loader.dataset.feature_dim, config["hidden_size"], pooling=config["pooling"],
                       dropout=config.get("dropout", 0.0)).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    predictions = []
    with torch.inference_mode():
        for inputs, labels in loader:
            logits = model(inputs)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite validation logits: {directory}")
            for label, pred, score in zip(labels.tolist(), logits.argmax(1).tolist(), logits.softmax(1)[:, 1].tolist()):
                sample = loader.dataset.samples[len(predictions)]
                predictions.append(dict(
                    fold=fold, video=sample.video_id, truth=CLASSES[label], prediction=CLASSES[pred],
                    drowsiness_probability=score,
                ))
    metrics = metrics_from_predictions(predictions)
    if metrics["confusion_matrix"] != read_json(directory / "confusion_matrix.json")["matrix"]:
        raise ValueError(f"CPU predictions differ from the saved confusion matrix: {directory}")
    result = dict(case=case, fold=fold, best_epoch=int(best["epoch"]), last_epoch=int(last["epoch"]),
                  parameters=sum(parameter.numel() for parameter in model.parameters()),
                  validation_loss=summary["validation_loss"], training_seconds=summary["training_seconds"],
                  fold_seconds=summary["fold_seconds"], **metrics)
    for stage, row in (("best", best), ("last", last)):
        for split in ("train", "validation"):
            for metric in ("accuracy", "loss"):
                result[f"{stage}_{split}_{metric}"] = float(row[f"{split}_{metric}"])
        result[f"{stage}_accuracy_gap_pp"] = 100 * (float(row["train_accuracy"]) - float(row["validation_accuracy"]))
        result[f"{stage}_loss_gap"] = float(row["validation_loss"]) - float(row["train_loss"])
    result["validation_loss_change"] = float(last["validation_loss"]) - float(best["validation_loss"])
    return predictions, result, history


def figures(output: Path, cases: dict, folds: list[int]) -> None:
    for metric in ("loss", "accuracy"):
        fig, axes = plt.subplots(len(cases), len(folds), figsize=(4 * len(folds), 2.8 * len(cases)),
                                 squeeze=False, sharey=True, layout="constrained")
        for index, (case, (_, rows, histories)) in enumerate(cases.items()):
            for col, (result, history) in enumerate(zip(rows, histories)):
                ax = axes[index, col]
                for phase in ("train", "validation"):
                    ax.plot([int(row["epoch"]) for row in history],
                            [float(row[f"{phase}_{metric}"]) for row in history], label=phase)
                ax.axvline(result["best_epoch"], ls="--", color="gray")
                ax.set(title=f"{case} | Fold {result['fold']}", xlabel="Epoch", ylabel=metric)
                if index == col == 0:
                    ax.legend()
        fig.savefig(output / f"overfitting_{metric}.svg")
        plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    for case, (predictions, _, _) in cases.items():
        fpr, tpr, _ = roc_curve([row["truth"] == CLASSES[1] for row in predictions],
                                [row["drowsiness_probability"] for row in predictions])
        ax.plot(fpr, tpr, label=case)
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.savefig(output / "pooled_roc.svg")
    plt.close(fig)


def pooled_figures(output: Path, pooled: list[dict]) -> None:
    labels = [row["case"] for row in pooled]
    fig, axes = plt.subplots((len(labels) + 1) // 2, 2, squeeze=False,
                             figsize=(10, 3 * ((len(labels) + 1) // 2)), layout="constrained")
    maximum = max(value for row in pooled for counts in row["confusion_matrix"] for value in counts)
    for ax, row in zip(axes.flat, pooled):
        matrix = row["confusion_matrix"]
        ax.imshow(matrix, vmin=0, vmax=maximum, cmap="Blues")
        for y, counts in enumerate(matrix):
            for x, count in enumerate(counts):
                ax.text(x, y, str(count), ha="center", va="center",
                        color="white" if count > maximum / 2 else "black")
        ax.set(title=row["case"], xlabel="Predicted", ylabel="True")
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES)
    for ax in list(axes.flat)[len(labels):]:
        ax.set_axis_off()
    fig.savefig(output / "pooled_confusion.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, metric in zip(axes.flat, ("accuracy", "recall", "balanced_accuracy", "roc_auc")):
        ax.barh(labels, [row[metric] for row in pooled])
        ax.set(xlim=(0, 1), title=metric)
    fig.savefig(output / "pooled_comparison.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    families = read_json(CASES)
    parser.add_argument("family", choices=families)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, help="Parent directory for the new report")
    parser.add_argument("--case", action="append", default=[], metavar="NAME=RUN[,RUN]",
                        help="Replace a case's archived runs with new run directories")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.project_root.resolve()
    _, expected = development_metadata(root)
    folds = [0] if args.family == "fold0-feature-modes" else list(range(4))
    paths = {name: [root / "outputs" / run for run in runs] for name, runs in families[args.family].items()}
    for override in args.case:
        name, _, supplied = override.partition("=")
        if name not in paths or not all(supplied.split(",")):
            parser.error(f"Invalid case override: {override}")
        paths[name] = [Path(path).resolve() for path in supplied.split(",")]
    cases = {}
    for case, runs in paths.items():
        directories = sorted(folder for run in runs for folder in run.glob("fold_*")
                             if (folder / "config.json").is_file())
        directories.sort(key=lambda folder: int(folder.name.removeprefix("fold_")))
        if [int(path.name.removeprefix("fold_")) for path in directories] != folds:
            raise ValueError(f"{case} does not contain exactly folds {folds}: {directories}")
        predictions, rows, histories = [], [], []
        for folder in directories:
            samples, row, history = evaluate_fold(root, folder, case)
            predictions.extend(samples)
            rows.append(row)
            histories.append(history)
        verify_coverage(predictions, {video: fold for video, fold in expected.items() if fold in folds})
        cases[case] = predictions, rows, histories

    category = {
        "fold0-feature-modes": "featuregru-comparisons", "feature-modes": "featuregru-comparisons",
        "feature-ablation": "feature-ablation", "temporal-features": "feature-ablation",
        "relative-ear": "feature-ablation",
    }.get(args.family, "hyperparameter-optimization")
    parent = args.output_root or root / "outputs" / category
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{args.family}-report-", dir=parent))
    pooled, fold_rows, fold_stats = [], [], []
    for case, (predictions, rows, _) in cases.items():
        pooled.append(dict(case=case, **metrics_from_predictions(predictions)))
        fold_rows.extend(rows)
        for key in KEYS:
            values = [row[key] for row in rows]
            fold_stats.append(dict(case=case, metric=key, mean=statistics.mean(values),
                                   sample_std=statistics.stdev(values) if len(values) > 1 else None))
        write_csv(output / f"{re.sub(r'[^a-z0-9.-]', '-', case)}_predictions.csv", predictions)
    write_csv(output / "pooled_metrics.csv", pooled)
    write_csv(output / "fold_metrics.csv", fold_rows)
    write_csv(output / "fold_mean_std.csv", fold_stats)
    write_json(output / "report.json", dict(class_order=CLASSES, pooled=pooled, folds=fold_rows,
                                            fold_mean_std=fold_stats))
    figures(output, cases, folds)
    pooled_figures(output, pooled)
    print(output)


if __name__ == "__main__":
    main()
