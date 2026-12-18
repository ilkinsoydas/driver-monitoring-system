"""Model-independent training and validation for binary video classifiers."""

from dataclasses import dataclass
from itertools import islice
from math import isfinite
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentation import VideoAugmentation


@dataclass
class PhaseResult:
    loss: float
    accuracy: float
    seconds: float
    confusion: tuple[int, int, int, int]

    def drowsiness_metrics(self) -> dict[str, float | int]:
        _, fp, fn, tp = self.confusion
        return {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "false_negatives": fn,
        }


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def run_phase(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    description: str,
    *,
    optimizer: Optimizer | None = None,
    max_batches: int | None = None,
    augmentation: VideoAugmentation | None = None,
) -> PhaseResult:
    """Train when given an optimizer, or evaluate under inference mode."""
    model.train(optimizer is not None)
    total_loss = 0.0
    sample_count = 0
    confusion = torch.zeros(4, dtype=torch.long)
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    synchronize(device)
    started = perf_counter()

    mode = torch.inference_mode() if optimizer is None else torch.enable_grad()
    with mode, tqdm(total=total_batches, desc=description, unit="batch", dynamic_ncols=True) as progress:
        for clips, labels in islice(loader, total_batches):
            clips, labels = clips.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if augmentation is not None:
                    clips = augmentation(clips)

            logits: Tensor = model(clips)
            loss = criterion(logits, labels)
            batch_loss = loss.item()
            if not isfinite(batch_loss):
                raise FloatingPointError(f"{description}, batch {progress.n + 1}: loss={batch_loss}")

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            # Encode (true, predicted) as 0=TN, 1=FP, 2=FN, 3=TP.
            pairs = (2 * labels + logits.detach().argmax(dim=1)).cpu()
            confusion += torch.bincount(pairs, minlength=4)
            sample_count += labels.numel()
            total_loss += batch_loss * labels.numel()
            progress.set_postfix(loss=f"{batch_loss:.4f}", refresh=False)
            progress.update()

    synchronize(device)
    if sample_count == 0:
        raise ValueError(f"{description}: no samples")
    tn, fp, fn, tp = confusion.tolist()
    return PhaseResult(
        loss=total_loss / sample_count,
        accuracy=(tn + tp) / sample_count,
        seconds=perf_counter() - started,
        confusion=(tn, fp, fn, tp),
    )
