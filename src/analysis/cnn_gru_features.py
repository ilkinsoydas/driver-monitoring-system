"""Analyze CNNGRU baseline checkpoints with validation feature maps and Grad-CAM."""

import argparse
import csv
import json
import statistics
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm import tqdm

from src.experiment_outputs import CNN_ANALYSES, resolve_experiment_path
from src.data import create_video_dataloader
from src.models import CNNGRU
from src.training.reporting import plt, write_csv, write_json

CLASSES = ("not drowsiness", "drowsiness")
CAM_FRAMES = (0, 24, 49, 74, 89, 94, 99)
FEATURE_FRAMES = (0, 49, 99)
TAIL_WINDOWS = (1, 5, 10, 20)
Pooling = Literal["last", "mean", "attention"]


def select_examples(predictions: list[dict]) -> list[dict]:
    """Choose one median-confidence example per confusion cell, preferring distinct drivers."""
    chosen = []
    drivers = set()
    for truth in range(2):
        for prediction in (truth, 1 - truth):
            candidates = [
                row for row in predictions
                if row["truth"] == truth and row["prediction"] == prediction
            ]
            if not candidates:
                raise ValueError(f"No validation clips with truth={truth}, prediction={prediction}")
            midpoint = statistics.median(row["probability"] for row in candidates)
            row = min(candidates, key=lambda item: (
                item["driver_id"] in drivers, abs(item["probability"] - midpoint), item["index"]
            ))
            drivers.add(row["driver_id"])
            chosen.append(row)
    return chosen


def scan_validation(model: CNNGRU, loader, metadata: dict, fold: int) -> list[dict]:
    predictions = []
    with torch.inference_mode():
        for clips, labels in tqdm(loader, desc=f"Fold {fold} validation", unit="batch"):
            probabilities, classes = model(clips).softmax(dim=1).max(dim=1)
            for label, probability, prediction in zip(labels.tolist(), probabilities.tolist(), classes.tolist()):
                index = len(predictions)
                path = loader.dataset.samples[index].path
                row = metadata[path]
                if int(row["fold"]) != fold or row["quality_status"] != "passed":
                    raise ValueError(f"Invalid validation metadata for {path}")
                predictions.append({
                    "index": index, "video": row["video_path"], "driver_id": row["driver_id"],
                    "truth": label, "prediction": prediction, "probability": probability,
                    "correct": label == prediction,
                })
    return predictions


def plot_features(
    activation: Tensor, variances: Tensor, title: str, path: Path
) -> None:
    channels = variances.topk(min(4, len(variances))).indices.tolist()
    fig, axes = plt.subplots(len(channels), len(FEATURE_FRAMES), figsize=(7, 8), layout="constrained")
    for row, channel in enumerate(channels):
        channel_maps = activation[:, channel]
        maximum = channel_maps.max().item()
        for col, frame in enumerate(FEATURE_FRAMES):
            ax = axes[row, col]
            ax.imshow(channel_maps[frame].numpy(), cmap="magma", vmin=0, vmax=maximum or 1,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"Frame {frame}")
            if col == 0:
                ax.set_ylabel(f"Ch {channel}")
    fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cam(clip: Tensor, cam: Tensor, title: str, path: Path) -> None:
    fig, axes = plt.subplots(len(CAM_FRAMES), 3, figsize=(8, 16), layout="constrained")
    scale = cam.max().item() or 1.0
    chosen = cam[list(CAM_FRAMES), None] / scale
    chosen = F.interpolate(chosen, size=clip.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    for row, (frame, heat) in enumerate(zip(CAM_FRAMES, chosen)):
        image = clip[frame].permute(1, 2, 0).numpy()
        axes[row, 0].imshow(image)
        axes[row, 1].imshow(heat.numpy(), cmap="inferno", vmin=0, vmax=1)
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(heat.numpy(), cmap="inferno", vmin=0, vmax=1, alpha=0.65 * heat.numpy())
        axes[row, 0].set_ylabel(f"Frame {frame}")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, name in zip(axes[0], ("Original", "Grad-CAM", "Overlay")):
        ax.set_title(name)
    fig.suptitle(title + "\nPredicted-class logit | shared clip scale | zero-based frame indices")
    fig.savefig(path, dpi=135)
    plt.close(fig)


def analyze_clip(model: CNNGRU, clip: Tensor, row: dict, fold: int, directory: Path) -> tuple:
    activations: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        activations.append(output)

    blocks = [layer for layer in model.cnn.encoder if isinstance(layer, nn.ReLU)]
    if len(blocks) != 4:
        raise ValueError("Expected four post-ReLU convolution blocks")
    hooks = [block.register_forward_hook(capture) for block in blocks]
    try:
        with torch.enable_grad():
            logits = model(clip.unsqueeze(0))
            if not torch.isfinite(logits).all() or logits.argmax(dim=1).item() != row["prediction"]:
                raise ValueError(f"Inconsistent prediction for {row['video']}")
            gradient, = torch.autograd.grad(logits[0, row["prediction"]], activations[-1])
    finally:
        for hook in hooks:
            hook.remove()

    if not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient):
        raise ValueError(f"Invalid Grad-CAM gradient for {row['video']}")
    title = (f"Fold {fold} | Driver {row['driver_id']} | True: {CLASSES[row['truth']]}\n"
             f"Predicted: {CLASSES[row['prediction']]} (p={row['probability']:.3f})")
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (activations[-1].detach() * weights).sum(dim=1).relu()
    plot_cam(clip, cam, title, directory / "grad_cam.png")

    temporal_stats = [{
        "frame": frame,
        "mean_absolute_gradient": gradient[frame].abs().mean().item(),
        "cam_max": cam[frame].max().item(),
        "cam_mean": cam[frame].mean().item(),
    } for frame in range(len(clip))]
    write_csv(directory / "grad_cam_frames.csv", temporal_stats)

    stats, channel_stats = [], []
    for index, activation in enumerate(activations, start=1):
        activation = activation.detach()
        frames, channels, height, width = activation.shape
        variances = activation.var(dim=(0, 2, 3), unbiased=False)
        zero_fractions = (activation == 0).float().mean(dim=(0, 2, 3))
        stats.append({
            "fold": fold, "example": directory.name, "block": index,
            "frames": frames, "channels": channels, "height": height, "width": width,
            "zero_fraction": zero_fractions.mean().item(),
            "mean_activation": activation.mean().item(),
            "max_activation": activation.max().item(),
            "mean_channel_variance": variances.mean().item(),
            "median_channel_variance": variances.quantile(0.5).item(),
            "max_channel_variance": variances.max().item(),
            "all_zero_channels": (zero_fractions == 1).sum().item(),
        })
        for channel, (variance, zeros) in enumerate(zip(variances.tolist(), zero_fractions.tolist())):
            channel_stats.append({
                "fold": fold, "example": directory.name, "block": index, "channel": channel,
                "variance": variance, "zero_fraction": zeros,
            })
        plot_features(activation, variances, title + f"\nBlock {index} | {channels} × {height} × {width}",
                      directory / f"block_{index}.png")
    return stats, channel_stats


def load_checkpoint(
    fold: int, checkpoint: Path, pooling: Pooling = "last"
) -> tuple[CNNGRU, int]:
    config = json.loads(checkpoint.with_name("config.json").read_text())
    if config["fold"] != fold or config["model"] != "cnngru" or config.get("augment") or config.get("max_batches"):
        raise ValueError(f"Expected a full, unaugmented CNNGRU checkpoint for fold {fold}: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if config.get("pooling", "last") != pooling or saved.get("pooling", "last") != pooling:
        raise ValueError(f"Expected matching {pooling!r} pooling metadata: {checkpoint}")
    model = CNNGRU(hidden_size=config["hidden_size"], pooling=pooling).eval()
    model.load_state_dict(saved["model_state_dict"])
    return model, saved["epoch"]


def run_fold(fold: int, checkpoint: Path, args: argparse.Namespace, directory: Path) -> None:
    model, best_epoch = load_checkpoint(fold, checkpoint)
    loader = create_video_dataloader("validation", fold=fold, batch_size=args.batch_size,
                                     num_workers=0, project_root=args.project_root)
    with (args.project_root / "data/metadata/preprocessing_results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        metadata = {
            (args.project_root / row["saved_path"]).resolve(): row
            for row in csv.DictReader(stream, delimiter=";") if row["saved_path"]
        }

    predictions = scan_validation(model, loader, metadata, fold)
    write_csv(directory / "validation_predictions.csv", predictions)
    selected = select_examples(predictions)
    stats, channel_stats = [], []
    for row in selected:
        name = f"true_{row['truth']}_pred_{row['prediction']}_{row['driver_id']}"
        row["example"] = name
        example_directory = directory / name
        example_directory.mkdir()
        clip, label = loader.dataset[row["index"]]
        if label != row["truth"]:
            raise ValueError(f"Inconsistent label for {row['video']}")
        print(f"Fold {fold} | {name} | p={row['probability']:.4f}", flush=True)
        block_stats, per_channel = analyze_clip(model, clip, row, fold, example_directory)
        stats.extend(block_stats)
        channel_stats.extend(per_channel)
    write_csv(directory / "examples.csv", selected)
    write_csv(directory / "block_statistics.csv", stats)
    write_csv(directory / "channel_statistics.csv", channel_stats)

    counts = Counter((row["truth"], row["prediction"]) for row in predictions)
    aggregate = [{
        "block": block,
        **{key: statistics.mean(row[key] for row in stats if row["block"] == block)
           for key in ("zero_fraction", "mean_channel_variance", "all_zero_channels")},
    } for block in range(1, 5)]
    write_json(directory / "summary.json", {
        "fold": fold, "checkpoint": str(checkpoint.resolve()), "best_epoch": best_epoch,
        "validation_clips": len(predictions),
        "accuracy": sum(row["correct"] for row in predictions) / len(predictions),
        "confusion_matrix": [[counts[truth, pred] for pred in range(2)] for truth in range(2)],
        "class_order": CLASSES, "cam_frame_indices": CAM_FRAMES, "feature_frame_indices": FEATURE_FRAMES,
        "cam_target": "predicted clip logit", "block_averages_over_selected_clips": aggregate,
    })


def temporal_sensitivity(model: CNNGRU, clips: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
    """Measure derivatives of each predicted clip logit at the final CNN block."""
    activations: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        # The derivative target starts here. Earlier CNN layers only need a forward pass.
        activations.append(output.requires_grad_())

    block = [layer for layer in model.cnn.encoder if isinstance(layer, nn.ReLU)][-1]
    hook = block.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            if model.pooling == "attention":
                logits, weights = model.forward_with_attention(clips)
            else:
                logits, weights = model(clips), None
            predictions = logits.argmax(dim=1)
            targets = logits.gather(1, predictions[:, None])
            gradient, = torch.autograd.grad(targets.sum(), activations[0])
    finally:
        hook.remove()

    scores = gradient.unflatten(0, clips.shape[:2]).abs().mean(dim=(2, 3, 4)).double()
    totals = scores.sum(dim=1, keepdim=True)
    if not torch.isfinite(scores).all() or (totals <= 0).any():
        raise ValueError("Cannot normalize a non-finite or all-zero temporal gradient")
    return scores / totals, logits.detach(), weights.detach() if weights is not None else None


def attention_entropy(weights: Tensor) -> Tensor:
    """Return per-clip Shannon entropy in nats, including exact zero weights."""
    return -torch.special.xlogy(weights, weights).sum(dim=1)


def classification_metrics(rows: list[dict]) -> dict:
    counts = Counter((row["truth"], row["prediction"]) for row in rows)
    tn, fp, fn, tp = (counts[truth, pred] for truth in CLASSES for pred in CLASSES)
    positive = [row["drowsiness_probability"] for row in rows if row["truth"] == CLASSES[1]]
    negative = sorted(row["drowsiness_probability"] for row in rows if row["truth"] == CLASSES[0])
    specificity = tn / (tn + fp) if negative else None
    sensitivity = tp / (tp + fn) if positive else None
    auc = None
    balanced_accuracy = None
    if positive and negative:
        # AUC is the probability a positive outranks a negative, with ties worth one half.
        wins = sum(
            (bisect_left(negative, score) + bisect_right(negative, score)) / 2
            for score in positive
        )
        auc = wins / (len(positive) * len(negative))
        balanced_accuracy = (specificity + sensitivity) / 2
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "specificity": specificity,
        "sensitivity": sensitivity, "balanced_accuracy": balanced_accuracy, "roc_auc": auc,
    }


def save_profiles(
    directory: Path, stem: str, curves: dict[str, list[float]], ylabel: str, title: str
) -> None:
    write_csv(directory / f"{stem}.csv", [
        {"frame_index": frame, **{name: values[frame] for name, values in curves.items()}}
        for frame in range(len(next(iter(curves.values()))))
    ])
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for name, values in curves.items():
        ax.plot(range(len(values)), [100 * value for value in values],
                label=name.replace("_", " ").title())
    ax.set(xlabel="Frame index (zero-based)", ylabel=ylabel, title=title)
    ax.legend()
    fig.savefig(directory / f"{stem}.svg")
    plt.close(fig)


def mean_by_correctness(profiles: Tensor, rows: list[dict]) -> dict[str, list[float]]:
    correct = torch.tensor([row["correct"] for row in rows])
    curves = {"all": profiles.mean(dim=0).tolist()}
    for name, mask in (("correct", correct), ("incorrect", ~correct)):
        if mask.any():
            curves[name] = profiles[mask].mean(dim=0).tolist()
    return curves


def run_temporal(
    checkpoints: list[tuple[str, int, Path, Pooling]],
    args: argparse.Namespace,
    directory: Path,
) -> None:
    clip_rows = {}
    run_profiles = {}
    attention_profiles = None
    runs = []
    for name, fold, checkpoint, pooling in checkpoints:
        model, epoch = load_checkpoint(fold, checkpoint, pooling)
        model.requires_grad_(False)
        loader = create_video_dataloader(
            "validation", fold=fold, batch_size=args.batch_size, num_workers=0,
            project_root=args.project_root,
        )
        profiles = []
        attention_batches = []
        rows = []
        for clips, labels in tqdm(loader, desc=f"{name} temporal sensitivity", unit="batch"):
            profile, logits, weights = temporal_sensitivity(model, clips)
            profiles.append(profile)
            probabilities = logits.softmax(dim=1)[:, 1].tolist()
            predictions = logits.argmax(dim=1).tolist()
            attention_fields = [{} for _ in labels]
            if weights is not None:
                weights = weights.double()
                if not torch.isfinite(weights).all() or not torch.allclose(
                    weights.sum(dim=1), torch.ones(len(weights), dtype=weights.dtype)
                ):
                    raise ValueError("Invalid attention weight distribution")
                attention_batches.append(weights)
                tails = [weights[:, -window:].sum(dim=1).tolist() for window in TAIL_WINDOWS]
                attention_fields = [
                    {"attention_entropy_nats": entropy,
                     **{f"attention_last_{window}": share for window, share in zip(TAIL_WINDOWS, tail)}}
                    for entropy, *tail in zip(attention_entropy(weights).tolist(), *tails)
                ]
            shares = [profile[:, -window:].sum(dim=1).tolist() for window in TAIL_WINDOWS]
            for label, prediction, probability, fields, *tail in zip(
                labels.tolist(), predictions, probabilities, attention_fields, *shares
            ):
                sample = loader.dataset.samples[len(rows)]
                rows.append({
                    "fold": fold, "video": str(sample.path.relative_to(args.project_root.resolve())),
                    "truth": CLASSES[label], "prediction": CLASSES[prediction],
                    "correct": label == prediction,
                    "drowsiness_probability": probability,
                    **{f"last_{window}": share for window, share in zip(TAIL_WINDOWS, tail)},
                    **fields,
                })
        if attention_batches:
            attention_profiles = torch.cat(attention_batches)
        run_profiles[name] = torch.cat(profiles)
        clip_rows[name] = rows
        write_csv(directory / f"{name}_clips.csv", rows)
        runs.append({
            "name": name, "fold": fold, "pooling": pooling,
            "checkpoint": str(checkpoint.resolve()), "best_epoch": epoch,
            "clips": len(rows), "correct": sum(row["correct"] for row in rows),
        })

    groups = []
    for name, fold, _, _ in checkpoints:
        for truth in ("all", *CLASSES):
            for correct in ("all", True, False):
                rows = [row for row in clip_rows[name]
                        if (truth == "all" or row["truth"] == truth)
                        and (correct == "all" or row["correct"] == correct)]
                for window in TAIL_WINDOWS:
                    values = [row[f"last_{window}"] for row in rows]
                    groups.append({
                        "run": name, "fold": fold, "truth": truth, "correct": correct,
                        "last_frames": window,
                        "clips": len(values), "mean": statistics.mean(values) if values else None,
                        "median": statistics.median(values) if values else None,
                        "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                    })
    write_csv(directory / "group_statistics.csv", groups)

    curves = {name: profiles.mean(dim=0).tolist() for name, profiles in run_profiles.items()}
    if args.compare_mean is None:
        curves["pooled"] = torch.cat(list(run_profiles.values())).mean(dim=0).tolist()
    else:
        baseline, mean = clip_rows["baseline_last"], clip_rows["mean_pooling"]
        reference = [(row["video"], row["truth"]) for row in baseline]
        for rows in clip_rows.values():
            if [(row["video"], row["truth"]) for row in rows] != reference:
                raise ValueError("Pooling comparison requires the same validation clips in the same order")
        comparison = []
        for window in TAIL_WINDOWS:
            key = f"last_{window}"
            last_mean = statistics.mean(row[key] for row in baseline)
            mean_mean = statistics.mean(row[key] for row in mean)
            comparison.append({
                "last_frames": window, "clips": len(baseline),
                "baseline_last_percent": 100 * last_mean,
                "mean_pooling_percent": 100 * mean_mean,
                "difference_percentage_points": 100 * (mean_mean - last_mean),
            })
            if attention_profiles is not None:
                comparison[-1]["attention_gradient_percent"] = 100 * statistics.mean(
                    row[key] for row in clip_rows["attention_pooling"]
                )
                comparison[-1]["attention_weight_percent"] = 100 * statistics.mean(
                    row[f"attention_{key}"] for row in clip_rows["attention_pooling"]
                )
        write_csv(directory / "pooling_comparison.csv", comparison)

    save_profiles(directory, "mean_temporal_profile", curves, "Mean sensitivity share (%)",
                  "CNNGRU temporal gradient sensitivity on validation clips")
    if attention_profiles is not None:
        rows = clip_rows["attention_pooling"]
        save_profiles(directory, "mean_attention_weights", mean_by_correctness(attention_profiles, rows),
                      "Mean attention weight (%)", "CNNGRU temporal attention weights")
        attention_summary = []
        for group in ("all", True, False):
            subset = [row for row in rows if group == "all" or row["correct"] == group]
            for metric in ("attention_entropy_nats", *(f"attention_last_{i}" for i in TAIL_WINDOWS)):
                values = [row[metric] for row in subset]
                attention_summary.append({
                    "correct": group, "metric": metric, "clips": len(values),
                    "mean": statistics.mean(values) if values else None,
                    "median": statistics.median(values) if values else None,
                    "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                })
        write_csv(directory / "attention_statistics.csv", attention_summary)
        write_csv(directory / "classification_metrics.csv", [
            {"run": name, **classification_metrics(rows)} for name, rows in clip_rows.items()
        ])
        grouped = {name: mean_by_correctness(profile, clip_rows[name])
                   for name, profile in run_profiles.items()}
        for group in ("correct", "incorrect"):
            group_curves = {name: profiles[group] for name, profiles in grouped.items() if group in profiles}
            if group_curves:
                save_profiles(directory, f"mean_temporal_profile_{group}", group_curves,
                              "Mean sensitivity share (%)", f"CNNGRU gradients | {group} predictions")
    write_json(directory / "temporal_summary.json", {
        "runs": runs, "target": "predicted clip logit",
        "gradient": "mean absolute derivative over channels and positions of the final CNN block",
        "normalization": "sum to one within each clip, then average clips equally",
        "tail_windows": TAIL_WINDOWS,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-0", type=Path, required=True, help="Fold 0 best.pt")
    parser.add_argument("--fold-1", type=Path, help="Fold 1 best.pt")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temporal-only", action="store_true", help="Analyze all validation clips without PNGs")
    parser.add_argument("--compare-mean", type=Path, help="Compare Fold 0 baseline with this mean pooling best.pt")
    parser.add_argument("--compare-attention", type=Path, help="Include this Fold 0 attention best.pt")
    args = parser.parse_args()
    if args.compare_mean is not None and (not args.temporal_only or args.fold_1 is not None):
        parser.error("--compare-mean requires --temporal-only and uses only Fold 0")
    if args.compare_mean is None and args.fold_1 is None:
        parser.error("--fold-1 is required unless comparing Fold 0 pooling methods")
    if args.compare_attention is not None and args.compare_mean is None:
        parser.error("--compare-attention requires --compare-mean")
    torch.set_num_threads(4)
    for option in ("fold_0", "fold_1", "compare_mean", "compare_attention"):
        checkpoint = getattr(args, option)
        if checkpoint is not None:
            setattr(args, option, resolve_experiment_path(checkpoint, args.project_root))
    output = args.project_root / "outputs" / CNN_ANALYSES
    output.mkdir(parents=True, exist_ok=True)
    mode = "baseline-temporal" if args.temporal_only else "baseline-features"
    if args.compare_mean is not None:
        mode = "pooling-temporal"
    directory = Path(tempfile.mkdtemp(prefix=f"cnngru-{mode}-", dir=output))
    print(f"Results: {directory.resolve()}", flush=True)
    checkpoints: list[tuple[str, int, Path, Pooling]] = [
        (f"fold_{fold}", fold, path, "last")
        for fold, path in enumerate((args.fold_0, args.fold_1)) if path is not None
    ]
    if args.compare_mean is not None:
        checkpoints = [("baseline_last", 0, args.fold_0, "last"),
                       ("mean_pooling", 0, args.compare_mean, "mean")]
    if args.compare_attention is not None:
        checkpoints.append(("attention_pooling", 0, args.compare_attention, "attention"))
    if args.temporal_only:
        run_temporal(checkpoints, args, directory)
        return
    for _, fold, checkpoint, _ in checkpoints:
        fold_directory = directory / f"fold_{fold}"
        fold_directory.mkdir()
        run_fold(fold, checkpoint, args, fold_directory)


if __name__ == "__main__":
    main()
