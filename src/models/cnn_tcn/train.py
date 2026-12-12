from dataclasses import asdict,dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from src.data import create_video_dataloader
from src.models.cnn_tcn.model import CNNTCN

import csv
import json
from datetime import datetime

from src.data.feature_dataset import create_feature_dataloader
from src.data.mediapipe_dataset import create_mediapipe_dataloader

@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 16 
    learning_rate: float = 0.001
    max_epochs: int = 50
    patience: int = 15
    gradient_clip: float = 1.0
    seed: int = 42
    num_folds: int = 4
    num_workers: int = 8
    project_root: Path = Path(".")
    output_dir: Path = Path("outputs/cnn_tcn")
    feature_extractor: str = "shared_cnn"
    tcn_channels: tuple[int, ...] = (64, 64, 64, 64, 64)
    temporal_centering: bool = False
    driver_balanced_sampling: bool = False
    frame_stride: int = 1
    weight_decay: float = 0.0
    dropout: float = 0.2
    
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
def calculate_metrics(targets, predictions) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=[0, 1],
        zero_division=0,
        average=None,
    )

    tn, fp, fn, tp = confusion_matrix(
        targets, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(
            targets, predictions,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )),
        "not_drowsiness_precision": float(precision[0]),
        "not_drowsiness_recall": float(recall[0]),
        "not_drowsiness_f1": float(f1[0]),
        "drowsiness_precision": float(precision[1]),
        "drowsiness_recall": float(recall[1]),
        "drowsiness_f1": float(f1[1]),
        "actual_not_drowsiness": int(support[0]),
        "actual_drowsiness": int(support[1]),
        "predicted_not_drowsiness": int(tn + fn),
        "predicted_drowsiness": int(tp + fp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    
def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    gradient_clip: float = 1.0,
    *, fold: int | None = None, epoch: int | None = None,
) -> dict:
    model.train()
    total_loss = 0.0
    total_samples = 0
    targets, predictions = [], []

    for batch, (clips, labels) in enumerate(loader, start=1):
        clips = clips.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        context = f"fold={fold}, epoch={epoch}, batch={batch}, phase={'train' if model.training else 'validation'}"
        logits = model(clips)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"NaN/Inf logits: {context}")
        loss = criterion(logits, labels)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"NaN/Inf loss: {context}")

        loss.backward()
        try:
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=gradient_clip, error_if_nonfinite=True
            )
        except RuntimeError as error:
            raise FloatingPointError(f"Gradient clipping failed: {context}: {error}") from error
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        targets.extend(labels.cpu().tolist())
        predictions.extend(
            logits.detach().argmax(dim=1).cpu().tolist()
        )

    metrics = {
        "loss": total_loss / total_samples,
        **calculate_metrics(targets, predictions),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"NaN/Inf epoch metrics: {context}")
    return metrics

@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *, fold: int | None = None, epoch: int | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    targets, predictions = [], []

    for batch, (clips, labels) in enumerate(loader, start=1):
        clips = clips.to(device)
        labels = labels.to(device)

        context = f"fold={fold}, epoch={epoch}, batch={batch}, phase={'train' if model.training else 'validation'}"
        logits = model(clips)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"NaN/Inf logits: {context}")
        loss = criterion(logits, labels)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"NaN/Inf loss: {context}")

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

    metrics = {
        "loss": total_loss / total_samples,
        **calculate_metrics(targets, predictions),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"NaN/Inf epoch metrics: {context}")
    return metrics

def train_fold(
    fold: int,
    config: TrainingConfig,
    device: torch.device,
    experiment_name: str,
) -> dict:
    set_seed(config.seed)

    if config.feature_extractor == "shared_cnn":
        create_loader = create_video_dataloader

    elif config.feature_extractor == "efficientnet_b0":
        create_loader = create_feature_dataloader
    elif config.feature_extractor == "mediapipe":
        create_loader = create_mediapipe_dataloader
    else:
        raise ValueError(
            f"Geçersiz feature extractor: {config.feature_extractor}"
        )

    loader_kwargs = {
        "fold": fold,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "project_root": config.project_root,
    }

    if config.feature_extractor in {"efficientnet_b0", "mediapipe"}:
        loader_kwargs["frame_stride"] = config.frame_stride
        loader_kwargs["driver_balanced_sampling"] = config.driver_balanced_sampling

    if config.feature_extractor == "efficientnet_b0":
        loader_kwargs["temporal_centering"] = config.temporal_centering

    train_loader = create_loader(
        "train",
        **loader_kwargs,
    )

    validation_loader = create_loader(
        "validation",
        **loader_kwargs,
    )

    model = CNNTCN(
        feature_extractor=config.feature_extractor,
        tcn_channels=config.tcn_channels,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (
        config.project_root / config.output_dir
        / experiment_name / f"fold_{fold}_{timestamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_path = run_dir / "best_model.pt"
    
    run_config = {
        **asdict(config),
        "experiment_name": experiment_name,
        "fold": fold,
        "device": str(device),
        "timestamp": timestamp,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "selection_metric": "validation_macro_f1",
    }
    
    blocks = model.tcn.network

    run_config["model"] = {
        "name": type(model).__name__,
        "feature_extractor": model.feature_extractor,
        "tcn_input_dim": model.input_dim,
        "tcn_channels": [block.conv1.out_channels for block in blocks],
        "kernel_size": blocks[0].conv1.kernel_size[0],
        "dilations": list(model.tcn.dilations),
        "dropout": blocks[0].dropout1.p,
        "causal": model.tcn.causal,
        "activation": model.tcn.activation,
        "normalization": blocks[0].use_norm,
        "input_shape": model.tcn.input_shape,
        "receptive_field": 1 + sum(
            (conv.kernel_size[0] - 1) * conv.dilation[0]
            for block in blocks
            for conv in (block.conv1, block.conv2)
        ),
        "temporal_selection": "last",
        "classifier_in_features": model.classifier.in_features,
        "num_classes": model.classifier.out_features,
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(
            run_config, file,
            indent=2, ensure_ascii=False, default=str,
        )

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    
    metric_names = [
    "loss",
    "accuracy",
    "macro_f1",
    "not_drowsiness_precision",
    "not_drowsiness_recall",
    "not_drowsiness_f1",
    "drowsiness_precision",
    "drowsiness_recall",
    "drowsiness_f1",
    "actual_not_drowsiness",
    "actual_drowsiness",
    "predicted_not_drowsiness",
    "predicted_drowsiness",
    "tn", "fp", "fn", "tp",
    ]

    metric_columns = [
        "epoch",
        *[f"train_{name}" for name in metric_names],
        *[f"validation_{name}" for name in metric_names],
        "is_best",
    ]
    metrics_path = run_dir / "metrics.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=metric_columns).writeheader()

    for epoch in range(1, config.max_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            device, config.gradient_clip, fold=fold, epoch=epoch,
        )

        validation_metrics = validate_one_epoch(
            model, validation_loader, criterion, device, fold=fold, epoch=epoch,
        )

        train_loss = train_metrics["loss"]
        validation_loss = validation_metrics["loss"]
        macro_f1 = validation_metrics["macro_f1"]

        is_best = macro_f1 > best_f1

        epoch_metrics = {
            "epoch": epoch,
            **{
                f"train_{key}": value
                for key, value in train_metrics.items()
            },
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
            "is_best": is_best,
        }

        history.append(epoch_metrics)

        if is_best:
            best_f1 = macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "fold": fold,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "validation_loss": validation_loss,
                "validation_macro_f1": macro_f1,
            }, checkpoint_path)
        else:
            epochs_without_improvement += 1
        
        with metrics_path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(
                file, fieldnames=metric_columns
            ).writerow(epoch_metrics)

        print(
            f"Fold {fold} | Epoch {epoch} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train F1: {train_metrics['macro_f1']:.4f} | "
            f"Val loss: {validation_loss:.4f} | "
            f"Val F1: {macro_f1:.4f} | "
            f"Val normal recall: "
            f"{validation_metrics['not_drowsiness_recall']:.4f} | "
            f"Val drowsy recall: "
            f"{validation_metrics['drowsiness_recall']:.4f}"
        )

        if epochs_without_improvement >= config.patience:
            break

    return {
        "fold": fold,
        "experiment_name": experiment_name,
        "run_dir": str(run_dir),
        "best_epoch": best_epoch,
        "best_macro_f1": best_f1,
        "checkpoint_path": str(checkpoint_path),
        "metrics_path": str(metrics_path),
        "config_path": str(run_dir / "config.json"),
        "history": history,
    }
    
def run_cross_validation(
    config: TrainingConfig,
    device: torch.device,
    experiment_name: str,
) -> dict:
    results = []

    for fold in range(config.num_folds):
        results.append(
            train_fold(
                fold=fold,
                config=config,
                device=device,
                experiment_name=experiment_name,
            )
        )

    scores = [result["best_macro_f1"] for result in results]
    mean_f1 = float(np.mean(scores))
    std_f1 = float(np.std(scores))
    
    summary_dir = config.project_root / config.output_dir / experiment_name
    summary_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    summary_path = summary_dir / f"summary_{timestamp}.csv"

    columns = [
        "fold", "best_epoch", "best_macro_f1", "run_dir",
        "mean_macro_f1", "std_macro_f1",
    ]

    with summary_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for result in results:
            writer.writerow({
                **{key: result[key] for key in columns[:4]},
                "mean_macro_f1": mean_f1,
                "std_macro_f1": std_f1,
            })

    print(f"Validation Macro-F1: {mean_f1:.4f} ± {std_f1:.4f}")

    return {
        "experiment_name": experiment_name,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "fold_results": results,
        "summary_path": str(summary_path),
    }

