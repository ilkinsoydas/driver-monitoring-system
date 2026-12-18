"""Command-line runner for cross-validation on the existing driver folds."""

import argparse
import csv
import random
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.data import create_video_dataloader
from src.data.feature_dataset import (
    DEFAULT_MEDIAPIPE_FEATURES, FEATURE_DIMS, MEDIAPIPE_FEATURE_COLUMNS, create_feature_dataloader,
)
from src.data.mediapipe_temporal import TEMPORAL_FEATURES
from src.experiment_outputs import OUTPUT_CATEGORIES, training_output_root
from src.models import CNNGRU
from src.models.feature_gru import FeatureGRU

from .augmentation import VideoAugmentation
from .engine import run_phase, synchronize
from .reporting import save_comparison, save_fold_plots, write_csv, write_json

DEFAULT_WEIGHT_DECAY = 0.01

def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnngru", "featuregru"), default="cnngru")
    parser.add_argument("--feature-mode", choices=FEATURE_DIMS)
    parser.add_argument("--mediapipe-features", choices=MEDIAPIPE_FEATURE_COLUMNS)
    ear_options = parser.add_mutually_exclusive_group()
    ear_options.add_argument("--relative-ear", action="store_true", help="Replace EAR by valid clip EAR / P90")
    ear_options.add_argument("--append-relative-ear", action="store_true",
                             help="Insert Relative EAR after raw EAR")
    parser.add_argument("--temporal-features", choices=TEMPORAL_FEATURES, nargs="+", default=[])
    parser.add_argument("--fold", type=int, choices=range(4), nargs="+", default=list(range(4)))
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--batch-size", type=positive_int, default=2)
    parser.add_argument("--hidden-size", type=positive_int, default=128)
    parser.add_argument("--pooling", choices=("last", "mean", "attention"), default="last")
    parser.add_argument("--dropout", type=float, default=0.0, help="FeatureGRU dropout before the classifier")
    parser.add_argument("--cnn", choices=("original", "v2"), default="original")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--augment", action="store_true", help="Augment training clips online")
    parser.add_argument("--patience", type=positive_int, default=7)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", type=Path, help="Write runs under this directory")
    parser.add_argument("--output-category", choices=OUTPUT_CATEGORIES,
                        help="Select the category directory for this experiment")
    parser.add_argument("--max-batches", type=positive_int, help="Limit each phase for smoke tests")
    args = parser.parse_args()
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    if args.model == "featuregru":
        if args.augment or args.cnn != "original":
            parser.error("featuregru consumes cached features and does not use --augment or --cnn v2")
        args.feature_mode = args.feature_mode or "mediapipe"
    elif args.feature_mode is not None:
        parser.error("--feature-mode requires --model featuregru")
    elif args.dropout != 0.0:
        parser.error("--dropout requires --model featuregru")
    if args.mediapipe_features is not None and args.feature_mode != "mediapipe":
        parser.error("--mediapipe-features requires FeatureGRU with mediapipe mode")
    if args.feature_mode in ("mediapipe", "fusion"):
        args.mediapipe_features = args.mediapipe_features or DEFAULT_MEDIAPIPE_FEATURES
    if args.temporal_features:
        if args.feature_mode != "mediapipe" or args.mediapipe_features != DEFAULT_MEDIAPIPE_FEATURES:
            parser.error("--temporal-features requires the three-channel MediaPipe reference")
        if len(set(args.temporal_features)) != len(args.temporal_features):
            parser.error("--temporal-features must be unique")
    if (args.relative_ear or args.append_relative_ear) and (args.feature_mode != "mediapipe"
                              or args.mediapipe_features != DEFAULT_MEDIAPIPE_FEATURES
                              or args.temporal_features):
        parser.error("Relative EAR requires the three-channel MediaPipe reference")
    if len(set(args.fold)) != len(args.fold):
        parser.error("folds must be unique")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    return args


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this session. Check Metal access or select --device cpu.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this session.")
    return torch.device(requested)


def check_split_metadata(path: Path) -> None:
    """Verify each driver's videos and each capture group stay in one partition."""
    columns = ("driver_id", "önerilen çekim grubu", "göreli dosya yolu")
    allowed = {("train_val", fold) for fold in range(4)}
    allowed.add(("test", -1))
    partitions: dict[tuple[str, str], tuple[str, int]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            partition = row["split"], int(row["fold"])
            if partition not in allowed:
                raise ValueError(f"Invalid split/fold in {path}: {partition}")
            for column in columns:
                value = row[column].strip()
                if not value:
                    raise ValueError(f"Missing {column} in {path}")
                key = column, value
                if partitions.setdefault(key, partition) != partition:
                    raise ValueError(f"Data leakage in {path}: {column} {value!r} crosses partitions")


def run_fold(args: argparse.Namespace, fold: int, device: torch.device, directory: Path) -> dict:
    fold_started = perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    loader_options = {
        "fold": fold,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "project_root": args.project_root,
    }
    if args.model == "featuregru":
        if args.mediapipe_features is not None:
            loader_options["mediapipe_features"] = args.mediapipe_features
        loader_options["relative_ear"] = args.relative_ear
        loader_options["append_relative_ear"] = args.append_relative_ear
        loader_options["temporal_features"] = tuple(args.temporal_features)
        train = create_feature_dataloader("train", mode=args.feature_mode, **loader_options)
        validation = create_feature_dataloader("validation", mode=args.feature_mode, **loader_options)
        model = FeatureGRU(
            train.dataset.feature_dim, args.hidden_size, pooling=args.pooling, dropout=args.dropout,
        )
    else:
        train = create_video_dataloader("train", **loader_options)
        validation = create_video_dataloader("validation", **loader_options)
        model = CNNGRU(hidden_size=args.hidden_size, pooling=args.pooling, cnn=args.cnn)
    train_paths = {sample.path for sample in train.dataset.samples}
    validation_paths = {sample.path for sample in validation.dataset.samples}
    if train_paths & validation_paths:
        raise ValueError(f"Data leakage: a processed video path appears in both sets for fold {fold}")

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    augmentation = VideoAugmentation(seed=args.seed) if args.augment else None
    checkpoint = directory / "best.pt"
    config = {
        **vars(args),
        "fold": fold,
        "device": str(device),
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss",
        "checkpoint_metric": "minimum_validation_loss",
        "train_samples": len(train.dataset),
        "validation_samples": len(validation.dataset),
        "torch_version": str(torch.__version__),
    }
    if args.temporal_features:
        mean, std = train.dataset.temporal_scaler
        config["temporal_calibration"] = {
            "ear_threshold": train.dataset.ear_threshold,
            "mean": mean.tolist(),
            "std": std.tolist(),
        }
    write_json(directory / "config.json", config)

    history = []
    best = None
    stale_epochs = 0
    stopped_early = False
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        epoch_started = perf_counter()
        name = f"Fold {fold} | epoch {epoch}/{args.epochs}"
        training = run_phase(model, train, criterion, device, f"{name} | train",
                             optimizer=optimizer, max_batches=args.max_batches,
                             augmentation=augmentation)
        valid = run_phase(model, validation, criterion, device, f"{name} | validation",
                          max_batches=args.max_batches)
        row = {
            "epoch": epoch,
            "train_loss": training.loss,
            "train_accuracy": training.accuracy,
            "validation_loss": valid.loss,
            "validation_accuracy": valid.accuracy,
            **valid.drowsiness_metrics(),
            "training_seconds": training.seconds,
            "validation_seconds": valid.seconds,
            "epoch_seconds": perf_counter() - epoch_started,
        }
        history.append(row)
        tqdm.write(
            f"{name} | train loss={training.loss:.4f} acc={training.accuracy:.4f} | "
            f"val loss={valid.loss:.4f} acc={valid.accuracy:.4f} "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} | "
            f"{row['epoch_seconds']:.2f}s"
        )
        if best is None or valid.loss < best["validation_loss"]:
            best = row
            stale_epochs = 0
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"epoch": epoch, "validation_loss": valid.loss,
                        "pooling": args.pooling,
                        "cnn": args.cnn,
                        "feature_mode": args.feature_mode,
                        "mediapipe_features": args.mediapipe_features,
                        "temporal_features": args.temporal_features,
                        "relative_ear": args.relative_ear,
                        "append_relative_ear": args.append_relative_ear,
                        "dropout": args.dropout,
                        "weight_decay": args.weight_decay,
                        "model_state_dict": model.state_dict()}, temporary)
            temporary.replace(checkpoint)
            tqdm.write(f"Fold {fold} | best checkpoint saved at epoch {epoch}: {checkpoint}")
        else:
            stale_epochs += 1
        write_csv(directory / "epochs.csv", history)
        if stale_epochs >= args.patience:
            stopped_early = epoch < args.epochs
            tqdm.write(f"Fold {fold} | early stopping at epoch {epoch}")
            break

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    final = run_phase(model, validation, criterion, device, f"Fold {fold} | best checkpoint",
                      max_batches=args.max_batches)
    save_fold_plots(directory, history, final.confusion)
    summary = {
        "fold": fold,
        "epochs_completed": len(history),
        "best_epoch": best["epoch"],
        "stopped_early": stopped_early,
        "train_loss": best["train_loss"],
        "train_accuracy": best["train_accuracy"],
        "validation_loss": final.loss,
        "validation_accuracy": final.accuracy,
        **final.drowsiness_metrics(),
        "training_seconds": sum(row["training_seconds"] for row in history),
        "validation_seconds": sum(row["validation_seconds"] for row in history),
        "epoch_seconds": sum(row["epoch_seconds"] for row in history),
        "fold_seconds": perf_counter() - fold_started,
    }
    write_json(directory / "summary.json", summary)
    tqdm.write(
        f"Fold {fold} complete | best epoch={summary['best_epoch']} "
        f"val loss={final.loss:.4f} acc={final.accuracy:.4f} "
        f"P={summary['precision']:.4f} R={summary['recall']:.4f} "
        f"F1={summary['f1']:.4f} FN={summary['false_negatives']} | "
        f"{summary['fold_seconds']:.2f}s"
    )
    return summary


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    check_split_metadata(Path(args.project_root) / "data/metadata/data_splits.csv")
    output = training_output_root(
        Path(args.project_root), args.model,
        ablation=(args.relative_ear or args.append_relative_ear
                  or args.mediapipe_features not in (None, DEFAULT_MEDIAPIPE_FEATURES)),
        output_root=args.output_root, category=args.output_category,
    )
    args.output_root = str(output)
    output.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if args.max_batches is not None else "cv"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_name = args.model if args.pooling == "last" else f"{args.model}-{args.pooling}"
    if args.feature_mode is not None:
        model_name += f"-{args.feature_mode}"
    if args.mediapipe_features not in (None, DEFAULT_MEDIAPIPE_FEATURES):
        model_name += f"-{args.mediapipe_features}"
    if args.relative_ear:
        model_name += "-relative-ear"
    if args.append_relative_ear:
        model_name += "-append-relative-ear"
    if args.temporal_features:
        model_name += "-" + "-".join(args.temporal_features)
    if args.dropout:
        model_name += f"-dropout-{args.dropout}"
    if args.weight_decay != DEFAULT_WEIGHT_DECAY:
        model_name += f"-wd-{args.weight_decay:g}"
    if args.cnn != "original":
        model_name += f"-{args.cnn}"
    if args.augment:
        model_name += "-aug"
    directory = Path(tempfile.mkdtemp(prefix=f"{model_name}-{mode}-{timestamp}-", dir=output))
    print(f"Device: {device} | split metadata isolation verified | results: {directory}", flush=True)

    summaries = []
    started = perf_counter()
    status = "failed"
    try:
        for fold in args.fold:
            fold_directory = directory / f"fold_{fold}"
            fold_directory.mkdir()
            summaries.append(run_fold(args, fold, device, fold_directory))
            write_csv(directory / "fold_comparison.csv", summaries)
        save_comparison(directory, summaries)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise SystemExit("Training interrupted. Saved results remain in the displayed directory.") from None
    except RuntimeError as error:
        if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
            raise SystemExit(f"Out of memory. Retry with --batch-size 1. Details: {error}") from error
        raise
    finally:
        wall_seconds = perf_counter() - started
        write_json(directory / "run_summary.json", {
            "status": status,
            "requested_folds": args.fold,
            "completed_folds": [row["fold"] for row in summaries],
            "training_seconds": sum(row["training_seconds"] for row in summaries),
            "epoch_seconds": sum(row["epoch_seconds"] for row in summaries),
            "wall_seconds": wall_seconds,
        })
        print(f"Run {status} | elapsed={wall_seconds:.2f}s | {directory}", flush=True)


if __name__ == "__main__":
    main()
