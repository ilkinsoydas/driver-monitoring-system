"""Persist fold metrics and render experiment plots without a GUI."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    # Replace only after writing the full file so earlier results survive interruption.
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_fold_plots(directory: Path, history: list[dict], confusion: tuple[int, int, int, int]) -> None:
    epochs = [row["epoch"] for row in history]
    plots = {
        "loss": ("train_loss", "validation_loss"),
        "accuracy": ("train_accuracy", "validation_accuracy"),
        "drowsiness_metrics": ("precision", "recall", "f1"),
    }
    for name, metrics in plots.items():
        fig, ax = plt.subplots(layout="constrained")
        for metric in metrics:
            ax.plot(epochs, [row[metric] for row in history], marker=".", label=metric)
        ax.set(xlabel="Epoch", ylabel=name.replace("_", " "))
        if name != "loss":
            ax.set_ylim(0, 1)
        ax.legend()
        fig.savefig(directory / f"{name}.png", dpi=150)
        plt.close(fig)

    tn, fp, fn, tp = confusion
    matrix = ((tn, fp), (fn, tp))
    fig, ax = plt.subplots(layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    classes = ("Not drowsiness", "Drowsiness")
    ax.set(xticks=(0, 1), yticks=(0, 1), xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="True class")
    for row, counts in enumerate(matrix):
        for col, count in enumerate(counts):
            color = "white" if count > max(confusion) / 2 else "black"
            ax.text(col, row, str(count), ha="center", va="center", color=color)
    fig.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    write_json(directory / "confusion_matrix.json", {"labels": classes, "matrix": matrix})


def save_comparison(directory: Path, summaries: list[dict]) -> None:
    write_csv(directory / "fold_comparison.csv", summaries)
    groups = {
        "loss": ("train_loss", "validation_loss"),
        "scores": ("train_accuracy", "validation_accuracy", "precision", "recall", "f1"),
        "errors": ("false_negatives",),
        "times": ("training_seconds", "validation_seconds", "epoch_seconds", "fold_seconds"),
    }
    statistics = []
    for group, metrics in groups.items():
        fig, axes = plt.subplots(1, len(metrics), figsize=(3 * len(metrics), 3.6),
                                 squeeze=False, layout="constrained")
        for ax, metric in zip(axes[0], metrics):
            values = [row[metric] for row in summaries]
            statistics.append({
                "metric": metric,
                "mean": mean(values),
                "sample_std": stdev(values) if len(values) > 1 else None,
            })
            ax.bar([str(row["fold"]) for row in summaries], values)
            ax.set(title=metric.replace("_", " "), xlabel="Fold")
            if group == "scores":
                ax.set_ylim(0, 1)
        fig.savefig(directory / f"fold_{group}.png", dpi=150)
        plt.close(fig)
    write_csv(directory / "fold_statistics.csv", statistics)
