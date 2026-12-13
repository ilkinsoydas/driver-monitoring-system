"""Fold eğitimi, yeniden başlatma ve sabit checkpoint değerlendirmesi."""
import hashlib
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from tqdm.auto import tqdm

from baseline_data import checked_batch
from baseline_model import Config, cnn_digest, initialize, sampler_seed
from baseline_reports import (
    NAMES, finalize_reports, history_plots, save_figure, scores, write_json,
)


def synchronized(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def protocol_for(config, device, *, num_workers=0):
    folder = Path(__file__).resolve().parent
    root = folder.parents[1]
    files = [*sorted(folder.glob("baseline_*.py")), root / "src/models/shared_cnn.py",
             root / "src/data/driver_dataset.py"]
    return {"config": asdict(config), "workers": num_workers, "loss": "BCEWithLogitsLoss",
            "optimizer": "AdamW", "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "numpy": np.__version__, "cv2": cv2.__version__, "sklearn": sklearn.__version__,
            "implementation": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def validate_run_id(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("RUN_ID için harf, rakam, tire veya alt çizgi kullan.")


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, identity):
    # Yalnızca bu çalışma tarafından üretilen güvenilir yerel checkpoint.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError(f"Checkpoint deney kimliği ile uyuşmuyor: {path}")
    return state


def epoch_pass(model, loader, config, device, criterion, optimizer=None, scaler=None,
               ordered=None):
    training = optimizer is not None
    model.train(training)
    assert all(m.training == training for m in model.cnn.modules() if isinstance(m, nn.BatchNorm2d))
    cnn_before = None if training else cnn_digest(model.cnn)
    total_loss = correct = count = 0
    rows = []
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for clips, labels in tqdm(loader, desc="Eğitim" if training else "Değerlendirme", leave=False):
            checked_batch(clips, labels)
            labels_cpu = labels.tolist()
            clips, labels = clips.to(device), labels.to(device, dtype=torch.float32)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.amp):
                logits = model(clips)
                if logits.shape != labels.shape:
                    raise ValueError(f"Logit/etiket boyutu farklı: {logits.shape}, {labels.shape}")
                loss = criterion(logits, labels)
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise FloatingPointError("Kayıp veya logit sonlu değil.")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip,
                                         error_if_nonfinite=not config.amp)
                scaler.step(optimizer)
                scaler.update()
            probabilities = logits.detach().float().sigmoid()
            predictions = (probabilities >= config.threshold).long()
            size = labels.numel()
            total_loss += loss.item() * size
            correct += (predictions == labels).sum().item()
            if ordered is not None:
                for expected, actual, prediction, probability in zip(
                    ordered[count:count + size], labels_cpu, predictions.tolist(), probabilities.tolist(), strict=True
                ):
                    if expected["true_label"] != actual:
                        raise ValueError(f"Sıralı değerlendirmede etiket uyuşmadı: {expected}")
                    rows.append(expected | {"predicted_label": prediction, "drowsiness_probability": probability})
            count += size
    if not training and cnn_digest(model.cnn) != cnn_before:
        raise RuntimeError("Değerlendirme sırasında CNN durumu değişti.")
    if ordered is not None and count != len(ordered):
        raise ValueError("Değerlendirilen klip sayısı dataset.samples ile uyuşmuyor.")
    return total_loss / count, correct / count, pd.DataFrame(rows)


@torch.inference_mode()
def benchmark(model, dataset, device, config, warmup=3, repeats=10):
    model.eval()
    read = []
    for index in range(warmup + repeats):
        start = time.perf_counter()
        clip, _ = dataset[index % len(dataset)]
        if index >= warmup:
            read.append((time.perf_counter() - start) * 1000)
    clip = clip.unsqueeze(0).to(device)

    def measure(call):
        values = []
        for index in range(warmup + repeats):
            synchronized(device)
            start = time.perf_counter()
            call()
            synchronized(device)
            if index >= warmup:
                values.append((time.perf_counter() - start) * 1000)
        return sum(values) / len(values)

    with torch.autocast(device_type=device.type, enabled=config.amp):
        features = model.cnn(clip)
        return {"cnn_ms": measure(lambda: model.cnn(clip)),
                "lstm_ms": measure(lambda: model.lstm(features)),
                "temporal_ms": measure(lambda: model.temporal(features)),
                "full_ms": measure(lambda: model(clip)), "read_ms": sum(read) / len(read)}


@torch.inference_mode()
def inspect_examples(model, dataset, frame, figures, config, device):
    model.eval()
    wrong = frame.index[frame.true_label != frame.predicted_label].tolist()[:6]
    if wrong:
        fig, axes = plt.subplots(len(wrong), 3, figsize=(9, 2.5 * len(wrong)), squeeze=False)
        for row_axes, index in zip(axes, wrong):
            clip, _ = dataset[index]
            item = frame.loc[index]
            for ax, t in zip(row_axes, (0, 49, 99)):
                ax.imshow(clip[t].permute(1, 2, 0))
                ax.set_title(f"Kare {t}")
                ax.axis("off")
            row_axes[0].set_title(f"{item.driver_id} · {NAMES[item.true_label]} → {NAMES[item.predicted_label]}\n"
                                  f"Uykululuk olasılığı: {item.drowsiness_probability:.3f}")
        fig.suptitle("Hatalı sınıflandırılan klipler")
        save_figure(fig, figures / "errors.png")
    else:
        print("Hatalı sınıflandırılan klip yok.")
    if model.variant != "lstm_attention":
        return
    examples = list(dict.fromkeys([*wrong[:1], *frame.groupby("true_label").head(1).index]))
    for index in examples:
        item = frame.loc[index]
        clip, _ = dataset[index]
        with torch.autocast(device_type=device.type, enabled=config.amp):
            logit, weights = model(clip.unsqueeze(0).to(device), return_attention=True)
        torch.testing.assert_close(weights.sum(dim=1).cpu(), torch.ones(1))
        weights = weights[0].cpu()
        probability = logit.float().sigmoid().item()
        predicted = int(probability >= config.threshold)
        top = weights.topk(3).indices.tolist()
        fig = plt.figure(figsize=(10, 6))
        grid = fig.add_gridspec(2, 3)
        ax = fig.add_subplot(grid[0, :])
        ax.plot(weights.numpy())
        ax.scatter(top, weights[top].numpy(), color="tab:red")
        ax.set(xlabel="İşlenmiş kare indeksi (0–99)", ylabel="Dikkat ağırlığı")
        fig.suptitle(f"Gerçek: {NAMES[item.true_label]} · Tahmin: {NAMES[predicted]} · Uykululuk: %{probability * 100:.1f}")
        for column, t in enumerate(top):
            ax = fig.add_subplot(grid[1, column])
            ax.imshow(clip[t].permute(1, 2, 0))
            ax.set_title(f"Kare {t} · Ağırlık {weights[t]:.3f}")
            ax.axis("off")
        save_figure(fig, figures / f"attention_{index}.png")


def create_train_loader(audit, fold, batch_size, *, num_workers=0):
    train_loader, _ = audit.loader("train", fold, batch_size, num_workers=num_workers)
    if train_loader.num_workers != num_workers:
        raise RuntimeError(f"Beklenen worker sayısı {num_workers}, bulunan {train_loader.num_workers}.")
    if num_workers:
        print(f"train_loader.num_workers = {train_loader.num_workers}")
    return train_loader


def train_fold(variant, fold, audit, config, device, output, run_id, protocol, resume=False, *, num_workers=0):
    validate_run_id(run_id)
    if config.amp and device.type != "cuda":
        raise ValueError("AMP ayarı CUDA GPU gerektirir.")
    directory = output / variant / run_id / f"fold_{fold}"
    if protocol["workers"] != num_workers:
        raise ValueError("Eğitim loader'ı ile deney protokolünün worker sayıları farklı.")
    train_loader = create_train_loader(audit, fold, config.batch_size, num_workers=num_workers)
    val_loader, ordered = audit.loader("validation", fold, config.batch_size)
    model, fingerprint = initialize(variant, config, fold)
    model.to(device)
    identity = {"variant": variant, "fold": fold, "run_id": run_id, "initial_cnn": fingerprint,
                "data": audit.signature, "protocol": protocol}
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    # torch.cuda.amp.GradScaler, requirements.txt içindeki PyTorch 2.2 ile de uyumludur.
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp)
    last = directory / "last_checkpoint.pt"
    best = directory / "best_model.pt"
    history, best_metric, counter, start_epoch, peak = [], -1., 0, 1, 0
    best_epoch, best_weights = 0, None
    if resume:
        saved_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if saved_config != identity:
            raise ValueError(f"Kayıtlı konfigürasyon farklı: {directory}")
        state = load_checkpoint(last, identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        history, best_metric, counter, start_epoch, peak = (
            state["history"], state["best_metric"], state["counter"], state["epoch"] + 1, state["peak"])
        best_epoch, best_weights = state["best_epoch"], state["best_weights"]
        restore_rng(state["rng"])
    else:
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "config.json", identity)
    train_loader.generator = torch.Generator().manual_seed(config.seed + fold)
    train_loader.sampler.generator = torch.Generator()
    for epoch in range(start_epoch, config.epochs + 1):
        if counter >= config.patience:
            break
        train_loader.generator.manual_seed(sampler_seed(config, fold, epoch))
        train_loader.sampler.generator.manual_seed(sampler_seed(config, fold, epoch))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronized(device)
        started = time.perf_counter()
        train_loss, train_accuracy, _ = epoch_pass(model, train_loader, config, device, criterion,
                                                    optimizer=optimizer, scaler=scaler)
        val_loss, val_accuracy, validation = epoch_pass(model, val_loader, config, device, criterion,
                                                         ordered=ordered)
        result = scores(validation)
        synchronized(device)
        elapsed = time.perf_counter() - started
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        improved = result["macro_f1"] > best_metric
        if improved:
            best_metric, counter, best_epoch = result["macro_f1"], 0, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            counter += 1
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
                  **{f"val_{k}": result[k] for k in ("precision", "recall", "f1", "macro_f1")},
                  "learning_rate": optimizer.param_groups[0]["lr"], "seconds": elapsed,
                  "early_stopping_counter": counter}
        history.append(record)
        state = {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
                 "best_metric": best_metric, "best_epoch": best_epoch, "best_weights": best_weights,
                 "counter": counter, "peak": peak, "rng": rng_state()}
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(last, state)
        pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False)
        print(pd.DataFrame([record]).round(4).to_string(index=False))
    state = load_checkpoint(last, identity)
    # Son checkpoint, kesinti halinde en iyi ağırlıkları da geri yükleyebilir.
    if not best.exists() or load_checkpoint(best, identity)["epoch"] != best_epoch:
        save_checkpoint(best, {"identity": identity, "epoch": best_epoch, "model": best_weights})
    best_state = load_checkpoint(best, identity)
    model.load_state_dict(best_state["model"])
    pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False)
    _, _, frame = epoch_pass(model, val_loader, config, device, criterion, ordered=ordered)
    measurement = {"best_epoch": best_epoch, "training_seconds": sum(r["seconds"] for r in history),
                   "total_parameters": sum(p.numel() for p in model.parameters()),
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "peak_gpu_mib": peak / 2**20 if device.type == "cuda" else None,
                   **benchmark(model, val_loader.dataset, device, config)}
    plots = finalize_reports(frame, "validation", directory, pd.DataFrame(audit.summary(fold)), measurement)
    history_plots(history, plots)
    inspect_examples(model, val_loader.dataset, frame, plots, config, device)
    write_json(directory / "complete.json", {"best_epoch": state["best_epoch"]})
    return scores(frame) | measurement


def evaluate_test(variant, audit, config, device, output, run_id, protocol, choice):
    validate_run_id(run_id)
    if not choice or choice.get("fold") not in range(4) or not str(choice.get("rationale", "")).strip():
        raise ValueError("Test öncesi sabit checkpoint fold ve seçim gerekçesi belirtilmeli.")
    fold = choice["fold"]
    folder = output / variant / run_id / f"fold_{fold}"
    if not (folder / "complete.json").is_file():
        raise ValueError("Seçilen fold için eğitim tamamlanmamış.")
    model, fingerprint = initialize(variant, config, fold)
    identity = {"variant": variant, "fold": fold, "run_id": run_id, "initial_cnn": fingerprint,
                "data": audit.signature, "protocol": protocol}
    checkpoint = load_checkpoint(folder / "best_model.pt", identity)
    model.load_state_dict(checkpoint["model"])
    loader, ordered = audit.loader("test", fold, config.batch_size)
    model.to(device)
    _, _, frame = epoch_pass(model, loader, config, device, nn.BCEWithLogitsLoss(), ordered=ordered)
    directory = output / variant / run_id / "test"
    directory.mkdir(exist_ok=False)
    write_json(directory / "config.json", identity | {"test_selection": choice, "best_epoch": checkpoint["epoch"]})
    plots = finalize_reports(frame, "test", directory, pd.DataFrame(audit.summary(fold)), {})
    inspect_examples(model, loader.dataset, frame, plots, config, device)
    return scores(frame)

