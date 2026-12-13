"""Analyze saved Fold 0–1 validation probabilities without fitting models."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.experiment_outputs import FEATURE_ABLATION
from src.training.reporting import plt, write_csv

FOLDS = (0, 1)
LABELS = {"not drowsiness": 0, "drowsiness": 1}
THRESHOLDS = tuple(step / 100 for step in range(20, 81, 5))
RECALL_TARGETS = (0.60, 0.70, 0.80)
OUTPUTS = Path("outputs")
ABI = OUTPUTS / FEATURE_ABLATION
DEFAULT_REFERENCE = (OUTPUTS / "hyperparameter-optimization"
                     / "featuregru-mediapipe-hidden-xLOp0GkT" / "hidden_32_oof.csv")


def read_predictions(paths: list[Path]) -> dict[tuple[int, str], tuple[int, float]]:
    records = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                fold = int(row["fold"])
                if fold not in FOLDS:
                    continue
                key = fold, row["video"]
                score = float(row["drowsiness_probability"])
                if key in records or not 0 <= score <= 1:
                    raise ValueError(f"Duplicate clip or invalid probability in {path}: {key}")
                records[key] = LABELS[row["truth"]], score
    return records


def operating_point(truth: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tp = int(np.sum(predicted & truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(truth.sum()) - tp
    tn = len(truth) - tp - fn - fp
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return dict(
        threshold=threshold, accuracy=(tn + tp) / len(truth),
        precision=tp / (tp + fp) if tp + fp else 0.0, recall=recall, specificity=specificity,
        f1=2 * tp / (2 * tp + fp + fn), balanced_accuracy=(recall + specificity) / 2,
        tn=tn, fp=fp, fn=fn, tp=tp, confusion_matrix=[[tn, fp], [fn, tp]],
    )


def thresholds_by_tp(truth: np.ndarray, scores: np.ndarray) -> dict[int, float]:
    """At each attainable TP count keep the highest threshold, hence fewest FP."""
    _, recalls, thresholds = roc_curve(truth, scores, drop_intermediate=False)
    return {tp: threshold for tp, threshold in reversed(list(
        zip(np.rint(recalls * truth.sum()).astype(int), thresholds)
    ))}


def compare_recall(truth: np.ndarray, models: dict[str, np.ndarray], scope: str) -> list[dict]:
    attainable = {name: thresholds_by_tp(truth, scores) for name, scores in models.items()}
    common = set.intersection(*(set(points) for points in attainable.values()))
    rows = []
    for target in RECALL_TARGETS:
        tp = min(count for count in common if count / truth.sum() >= target)
        for name, scores in models.items():
            point = operating_point(truth, scores, attainable[name][tp])
            if point["tp"] != tp:
                raise ValueError("Threshold did not reproduce the selected ROC point")
            rows.append(dict(scope=scope, target_recall=target, model=name, **point))
    return rows


def plot_curves(groups: list[tuple[str, np.ndarray, dict]], output: Path) -> list[dict]:
    summaries = []
    for kind in ("roc", "precision_recall"):
        fig, axes = plt.subplots(1, len(groups), figsize=(15, 4.5), layout="constrained")
        for ax, (scope, truth, models) in zip(axes, groups):
            for name, scores in models.items():
                if kind == "roc":
                    x, y, _ = roc_curve(truth, scores)
                    value = roc_auc_score(truth, scores)
                    summaries.append(dict(scope=scope, model=name, roc_auc=value,
                                          average_precision=average_precision_score(truth, scores)))
                else:
                    y, x, _ = precision_recall_curve(truth, scores)
                    value = average_precision_score(truth, scores)
                ax.plot(x, y, label=f"{name} ({value:.3f})")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ":", color="gray")
                ax.set(xlabel="False positive rate", ylabel="Recall")
            else:
                ax.axhline(truth.mean(), ls=":", color="gray")
                ax.set(xlabel="Recall", ylabel="Precision")
            ax.set(title=scope, xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=8)
        fig.savefig(output / f"{kind}.svg")
        plt.close(fig)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--replacement", type=Path, default=ABI / "featuregru-relative-ear-ecyxb4s1")
    parser.add_argument("--appended", type=Path, default=ABI / "featuregru-relative-ear-dp_s5lu9")
    parser.add_argument("--output-root", type=Path, default=ABI)
    args = parser.parse_args()
    sources = {
        "Raw EAR": [args.reference],
        "Relative EAR": [args.replacement / f"fold_{fold}_validation_predictions.csv" for fold in FOLDS],
        "Raw + Relative EAR": [args.appended / f"fold_{fold}_validation_predictions.csv" for fold in FOLDS],
    }
    records = {name: read_predictions(paths) for name, paths in sources.items()}
    reference = records["Raw EAR"]
    labels = {key: value[0] for key, value in reference.items()}
    if any({key: value[0] for key, value in rows.items()} != labels for rows in records.values()):
        raise ValueError("Models must cover the same Fold 0–1 clips and labels")

    groups, sweep, matched = [], [], []
    for scope, folds in (("Fold 0", (0,)), ("Fold 1", (1,)), ("Pooled", FOLDS)):
        keys = sorted(key for key in labels if key[0] in folds)
        truth = np.array([labels[key] for key in keys], dtype=bool)
        if len(np.unique(truth)) != 2:
            raise ValueError(f"Expected both classes in {scope}")
        models = {name: np.array([rows[key][1] for key in keys]) for name, rows in records.items()}
        groups.append((scope, truth, models))
        for name, scores in models.items():
            sweep.extend(dict(scope=scope, model=name, **operating_point(truth, scores, threshold))
                         for threshold in THRESHOLDS)
        matched.extend(compare_recall(truth, models, scope))

    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="relative-ear-thresholds-", dir=args.output_root))
    write_csv(output / "threshold_sweep.csv", sweep)
    write_csv(output / "matched_recall.csv", matched)
    write_csv(output / "ranking_metrics.csv", plot_curves(groups, output))
    print(output)


if __name__ == "__main__":
    main()
