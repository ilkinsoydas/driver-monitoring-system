"""Explore temporal EAR/MAR features in the driver-isolated development folds."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.feature_dataset import FeatureDataset, read_index, read_landmarks
from src.experiment_outputs import FEATURE_VALIDATION
from src.training.reporting import plt, write_json

FPS = 10
WINDOW = 5
OPEN_REFERENCE_RATIO = 0.8
METRICS = (
    "abs_delta_ear", "abs_delta_mar", "rolling_ear_mean", "rolling_ear_std",
    "perclos_proxy", "longest_closure_s", "closure_onsets_per_min",
)


def temporal_measurements(values: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return signed adjacent differences and trailing EAR statistics without bridging gaps."""
    delta = np.full_like(values, np.nan, dtype=float)
    adjacent = valid[1:] & valid[:-1]
    delta[1:][adjacent] = values[1:][adjacent] - values[:-1][adjacent]
    means = np.full(len(valid), np.nan)
    stds = means.copy()
    windows = np.lib.stride_tricks.sliding_window_view(values[:, 0], WINDOW)
    complete = np.lib.stride_tricks.sliding_window_view(valid, WINDOW).all(axis=1)
    means[WINDOW - 1:][complete] = windows[complete].mean(axis=1)
    stds[WINDOW - 1:][complete] = windows[complete].std(axis=1)
    return delta[:, 0], delta[:, 1], means, stds


def closure_threshold(training: list[tuple[str, int, np.ndarray]]) -> float:
    """Use 80% of the median driver-level normal-training EAR median."""
    by_driver: dict[str, list[np.ndarray]] = {}
    for driver, label, valid_ear in training:
        if label == 0 and valid_ear.size:
            by_driver.setdefault(driver, []).append(valid_ear)
    if not by_driver:
        raise ValueError("No valid normal training EAR observations")
    return float(OPEN_REFERENCE_RATIO * np.median([
        np.median(np.concatenate(clips)) for clips in by_driver.values()
    ]))


def closure_measurements(ear: np.ndarray, valid: np.ndarray, threshold: float) -> dict:
    """Measure observed below-threshold EAR and bracket runs at invalid frames."""
    closed = valid & (ear < threshold)
    edges = np.diff(np.r_[False, closed, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = ends - starts
    adjacent = valid[:-1] & valid[1:]
    onsets = int(np.count_nonzero(adjacent & ~closed[:-1] & closed[1:]))
    exposure = int(adjacent.sum())
    return {
        "perclos_proxy": float(closed.sum() / valid.sum()) if valid.any() else np.nan,
        "longest_closure_s": int(lengths.max(initial=0)) / FPS if valid.any() else np.nan,
        "mean_closure_s": float(lengths.mean() / FPS) if lengths.size else np.nan,
        "censored_runs": sum(start == 0 or end == len(valid) or not valid[start - 1] or not valid[end]
                             for start, end in zip(starts, ends)),
        "closed_runs": len(lengths),
        "observed_onsets": onsets,
        "observable_transitions": exposure,
        "closure_onsets_per_min": onsets * 60 * FPS / exposure if exposure else np.nan,
    }


def finite_mean(values: np.ndarray) -> float:
    observed = values[np.isfinite(values)]
    return float(observed.mean()) if observed.size else np.nan


def evaluation(clips: pd.DataFrame, training: pd.DataFrame, fold: int) -> list[dict]:
    """Score observed validation clips with direction selected on the training split."""
    rows = []
    for feature in METRICS:
        train = training.dropna(subset=[feature])
        valid = clips.dropna(subset=[feature])
        train_auc = roc_auc_score(train.label, train[feature]) if train.label.nunique() == 2 else np.nan
        direction = int(train_auc >= 0.5) * 2 - 1 if np.isfinite(train_auc) else 0
        auc = (roc_auc_score(valid.label, direction * valid[feature])
               if direction and valid.label.nunique() == 2 else np.nan)
        rows.append(dict(fold=fold, feature=feature, direction=direction, training_raw_auc=train_auc,
                         validation_auc=auc, validation_total=len(clips), validation_scored=len(valid),
                         normal_scored=int((valid.label == 0).sum()),
                         drowsy_scored=int((valid.label == 1).sum())))
    return rows


def plots(table: pd.DataFrame, series: list, output: Path) -> None:
    labels = ["Normal", "Drowsy"]
    colors = ["tab:blue", "tab:orange"]
    for kind in ("histogram", "boxplot", "drivers"):
        fig, axes = plt.subplots(4, 2, figsize=(14, 13), layout="constrained")
        for feature, ax in zip(METRICS, axes.flat):
            groups = [table.loc[table.label == label, feature].dropna() for label in (0, 1)]
            if kind == "histogram":
                bins = np.histogram_bin_edges(pd.concat(groups), bins=30)
                for values, label, color in zip(groups, labels, colors):
                    ax.hist(values, bins=bins, density=True, histtype="step", color=color, label=label)
                ax.legend()
            elif kind == "boxplot":
                ax.boxplot(groups)
                ax.set_xticks([1, 2], labels)
            else:
                medians = table.groupby(["driver", "label"])[feature].median().unstack()
                for label, color in enumerate(colors):
                    ax.scatter(range(len(medians)), medians[label], color=color, s=12, label=labels[label])
                ax.set_xticks(range(len(medians)), medians.index, rotation=90, fontsize=6)
                ax.legend()
            ax.set_title(feature)
        axes.flat[-1].axis("off")
        fig.savefig(output / f"{kind}.svg")
        plt.close(fig)

    fig, axes = plt.subplots(7, 2, figsize=(13, 15), sharex=True, layout="constrained")
    time = np.arange(100) / FPS
    names = ("EAR", "MAR", "Delta EAR", "Delta MAR", "Rolling EAR mean", "Rolling EAR std", "Closed proxy")
    for group, name in enumerate(labels):
        subset = [record for record in series if record[0] == group]
        arrays = np.stack([record[2] for record in subset])
        for idx, (metric, ax) in enumerate(zip(names, axes[:, group])):
            values = arrays[:, idx]
            support = np.isfinite(values).sum(axis=0)
            average = np.divide(np.nansum(values, axis=0), support, out=np.full(100, np.nan), where=support > 0)
            for sample in values[:3]:
                ax.plot(time, sample, color=colors[group], alpha=0.2, linewidth=0.8)
            ax.plot(time, average, color=colors[group], label="Class mean")
            ax.set(ylabel=metric, title=name if idx == 0 else "", xlabel="Seconds" if idx == 6 else "")
    fig.savefig(output / "temporal_profiles.svg")
    plt.close(fig)

    corr = table[list(METRICS)].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=45, ha="right")
    ax.set_yticks(range(len(METRICS)), METRICS)
    for i, row in enumerate(corr.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.savefig(output / "spearman.svg")
    plt.close(fig)


def analyze(root: Path, output: Path) -> None:
    records = {}
    metadata = read_index(root / "data/metadata/data_splits.csv", "göreli dosya yolu", ";")
    for fold in range(4):
        dataset = FeatureDataset("validation", fold, "mediapipe", project_root=root)
        for sample in dataset.samples:
            if sample.video_id in records:
                raise ValueError(f"Duplicate validation clip: {sample.video_id}")
            values, valid = read_landmarks(sample)
            records[sample.video_id] = (fold, metadata[sample.video_id]["driver_id"], sample.label, values, valid)
    if len(records) != 1639:
        raise ValueError(f"Expected 1639 development clips, found {len(records)}")

    threshold_records, oof, scores, series = [], [], [], []
    for fold in range(4):
        threshold = closure_threshold([
            (driver, label, values[valid, 0])
            for source_fold, driver, label, values, valid in records.values() if source_fold != fold
        ])
        threshold_records.append(dict(
            fold=fold, threshold=threshold,
            normal_training_drivers=len({driver for f, driver, label, _, valid in records.values()
                                         if f != fold and label == 0 and valid.any()}),
        ))
        rows = []
        for video, (source_fold, driver, label, values, valid) in records.items():
            delta_ear, delta_mar, roll_mean, roll_std = temporal_measurements(values, valid)
            ear = values[:, 0]
            row = dict(
                video=video, fold=source_fold, driver=driver, label=label,
                valid_frames=int(valid.sum()), threshold=threshold,
                abs_delta_ear=finite_mean(np.abs(delta_ear)), abs_delta_mar=finite_mean(np.abs(delta_mar)),
                rolling_ear_mean=finite_mean(roll_mean), rolling_ear_std=finite_mean(roll_std),
                **closure_measurements(ear, valid, threshold),
            )
            rows.append(row)
            if source_fold == fold:
                closed = np.where(valid, (ear < threshold).astype(float), np.nan)
                series.append((label, video, np.stack((ear, values[:, 1], delta_ear, delta_mar,
                                                       roll_mean, roll_std, closed))))
        table = pd.DataFrame(rows)
        training = table[table.fold != fold]
        validation = table[table.fold == fold]
        scores.extend(evaluation(validation, training, fold))
        oof.append(validation)

    table = pd.concat(oof, ignore_index=True)
    table.to_csv(output / "validation_clips.csv", index=False)
    auc = pd.DataFrame(scores)
    auc.to_csv(output / "fold_discrimination.csv", index=False)
    auc.groupby("feature").validation_auc.agg(["mean", "std", "count"]).to_csv(output / "auc_mean_std.csv")
    for keys, name in [(["label"], "class"), (["driver", "label"], "driver_class")]:
        table.groupby(keys)[list(METRICS)].agg(["count", "mean", "std", "median", "min", "max"]).to_csv(
            output / f"{name}_statistics.csv")
    driver = table.groupby(["driver", "label"])[list(METRICS)].median().unstack()
    (driver.xs(1, axis=1, level=1) - driver.xs(0, axis=1, level=1)).to_csv(output / "within_driver_differences.csv")
    for label, group in [("all", table), ("normal", table[table.label == 0]), ("drowsy", table[table.label == 1])]:
        group[list(METRICS)].corr(method="spearman").to_csv(output / f"spearman_{label}.csv")
    write_json(output / "protocol.json", dict(fps=FPS, trailing_window_frames=WINDOW,
                                            open_reference_ratio=OPEN_REFERENCE_RATIO, thresholds=threshold_records))
    plots(table, series, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    parent = args.project_root / "outputs" / FEATURE_VALIDATION
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="mediapipe-temporal-", dir=parent))
    print(f"Results directory {output}", flush=True)
    analyze(args.project_root, output)


if __name__ == "__main__":
    main()
