"""Frozen EfficientNet-B0 and MediaPipe sequences, without video input."""
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import re
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from baseline_data import (CLASS, FOLD_IDS, GROUP, LABELS, VIDEO, DataAudit,
                           digest, driver_id, records)
from baseline_model import Config, seed_everything
from baseline_reports import scores, write_json
from baseline_train import protocol_for, restore_rng, rng_state, synchronized, validate_run_id
import mediapipe_hybrid as mp
from mediapipe_hybrid import (FeatureCache, atomic_checkpoint, file_sha, load_resume,
                              new_epoch, prepare_features, publish_epoch, resume_identity)

REQUIRED = {"video_path", "feature_path", "class", "fold", "split"}


class SplitAudit(DataAudit):
    """Use the project partition and report checks without opening any videos."""
    def __init__(self, metadata):
        self.metadata = Path(metadata)
        self.rows = records(self.metadata / "data_splits.csv", VIDEO,
                            [CLASS, "driver_id", "fold", "split"])
        mapping = records(self.metadata / "driver_mapping.csv", VIDEO, [CLASS, "driver_id"])
        if mapping.keys() != self.rows.keys():
            raise ValueError(f"Sürücü eşleştirmesi farklı: {mapping.keys() ^ self.rows.keys()}")
        self.groups = any(GROUP in r for r in (*self.rows.values(), *mapping.values()))
        for video, row in self.rows.items():
            source = mapping[video]
            row["driver_id"] = driver_id(row["driver_id"])
            if (row["driver_id"] != driver_id(source["driver_id"]) or row[CLASS] != source[CLASS]
                    or row[CLASS] not in LABELS or not video.startswith(row[CLASS] + "/")
                    or (row["split"], row["fold"]) not in
                    {("test", "-1"), *(("train_val", str(i)) for i in FOLD_IDS)}):
                raise ValueError(f"Sürücü, sınıf veya fold uyuşmuyor: {video}")
            if self.groups:
                group = row.get(GROUP, source.get(GROUP))
                if not group or source.get(GROUP, group) != group:
                    raise ValueError(f"Çekim grubu uyuşmuyor: {video}")
                row[GROUP] = group
        self.report, _ = self.read_report("train_val", check_files=False)
        self.eligible = {v for v, r in self.report.items() if r["quality_status"] == "passed"}
        self.signature = digest([self.rows, self.report])
        self.plans = {}
        for fold in FOLD_IDS:
            parts = self.partition(fold)
            self.plans[fold] = []
            for split in ("train", "validation"):
                ids = sorted(self.eligible.intersection(parts[split]))
                rows = [{"video_id": v, "driver_id": self.rows[v]["driver_id"],
                         "true_label": LABELS[self.rows[v][CLASS]]} for v in ids]
                if {r["true_label"] for r in rows} != {0, 1}:
                    raise ValueError(f"Fold {fold} {split}: iki sınıf da gerekli.")
                self.plans[fold].append(rows)


def archive_index(archive):
    manifests, files = [], {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename.replace("\\", "/"))
        if item.is_dir() or "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if path.suffix.lower() == ".csv":
            with archive.open(item) as stream:
                header = stream.readline().decode("utf-8-sig", errors="replace")
            for sep in (";", ",", "\t"):
                if REQUIRED.issubset(next(csv.reader([header], delimiter=sep))):
                    manifests.append((item, sep))
        if path.suffix == ".npy" and "efficientnet_b0" in path.parts:
            offset = path.parts.index("efficientnet_b0") + 1
            key = PurePosixPath(*path.parts[offset:]).as_posix()
            files.setdefault(key, []).append(item)
    if len(manifests) != 1:
        raise ValueError(f"Tek bir özellik manifesti gerekli: {[m.filename for m, _ in manifests]}")
    item, sep = manifests[0]
    print("EfficientNet manifesti:", item.filename)
    with archive.open(item) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=sep))
    return rows, files


def prepare(metadata, efficient_zip, cache_root, version):
    started = time.perf_counter()
    audit = SplitAudit(metadata)
    cache = FeatureCache.open(cache_root, version)
    arrays, features, errors = {}, {}, []
    with ZipFile(efficient_zip) as archive:
        rows, files = archive_index(archive)
        index = {}
        for row in rows:
            video = (row["video_path"] or "").replace("\\", "/")
            if video not in audit.eligible:
                errors.append(f"Beklenmeyen klip: {video!r}")
            elif video in index:
                errors.append(f"Çift manifest kaydı: {video}")
            else:
                index[video] = row
        expected = {PurePosixPath(v).with_suffix(".npy").as_posix() for v in audit.eligible}
        for extra in sorted(files.keys() - expected):
            errors.append(f"Beklenmeyen NPY: {extra}")
        for video in tqdm(sorted(audit.eligible), desc="İki cache kontrol ediliyor"):
            try:
                row = index.get(video)
                if row is None:
                    raise ValueError("manifest kaydı eksik")
                meta = audit.rows[video]
                key = PurePosixPath(video).with_suffix(".npy").as_posix()
                path = (row["feature_path"] or "").replace("\\", "/")
                if (row["class"] != meta[CLASS] or row["fold"] != meta["fold"]
                        or row["split"] != "train_val" or ".." in PurePosixPath(path).parts
                        or not (path == key or path.endswith("/" + key))
                        or ("driver_id" in row and driver_id(row["driver_id"]) != meta["driver_id"])):
                    raise ValueError("manifest sınıfı, sürücü, fold, split veya yol uyuşmuyor")
                if len(files.get(key, [])) != 1:
                    raise ValueError(f"NPY eksik veya çift: {key}")
                with archive.open(files[key][0]) as stream:
                    matrix = np.load(io.BytesIO(stream.read()), allow_pickle=False)
                if (matrix.shape != (100, 1280) or matrix.dtype != np.float32
                        or not np.isfinite(matrix).all()):
                    raise ValueError("sonlu float32 [100,1280] gerekli")
                arrays[video] = torch.from_numpy(matrix)
            except Exception as exc:
                errors.append(f"{video} | EfficientNet: {exc}")
            try:
                path = cache.path(video)
                with np.load(path, allow_pickle=False) as data:
                    source = str(data["source_sha"].item())
                if not re.fullmatch("[a-f0-9]{64}", source):
                    raise ValueError("geçersiz kaynak SHA-256")
                # The original manifest has no hash. Check it if supplied by a newer export.
                for record in (index.get(video, {}), audit.report[video]):
                    for field in ("source_sha", "source_sha256"):
                        if field in record and record[field] != source:
                            raise ValueError("işlenmiş klip SHA-256 uyuşmuyor")
                values, valid, seconds = cache.read(video, source)
                features[video] = ((values, valid), file_sha(path), seconds)
            except Exception as exc:
                errors.append(f"{video} | MediaPipe: {exc}")
    if errors:
        raise ValueError("Cache kontrolü başarısız:\n" + "\n".join(errors))
    audit.signature = digest([audit.signature, version, [
        (v, hashlib.sha256(arrays[v].numpy().tobytes()).hexdigest(), features[v][1])
        for v in sorted(arrays)]])
    elapsed = time.perf_counter() - started
    print(f"{len(arrays)} klip RAM'de. Cache hazırlığı {elapsed:.1f} sn.")
    return audit, arrays, features, elapsed


class Sequences(Dataset):
    def __init__(self, arrays, rows):
        self.arrays, self.rows = arrays, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.arrays[row["video_id"]], row["true_label"]


@dataclass(frozen=True, kw_only=True)
class TemporalConfig(Config):
    variant: str
    num_layers: int
    attention_dim: int | None = None

    def __post_init__(self):
        if self.variant not in ("stacked_lstm", "bilstm", "lstm_attention"):
            raise ValueError(f"Bilinmeyen mimari: {self.variant}")
        if self.num_layers < (2 if self.variant == "stacked_lstm" else 1):
            raise ValueError("LSTM katman sayısı mimariyle uyumsuz.")
        if self.variant == "lstm_attention":
            if not self.attention_dim or self.attention_dim < 1:
                raise ValueError("Attention boyutu pozitif olmalı.")
        elif self.attention_dim is not None:
            raise ValueError("Attention boyutu yalnızca lstm_attention için geçerli.")


@dataclass(frozen=True, kw_only=True)
class LandmarkConfig(TemporalConfig):
    input_size: int = 3
    expected_width = 3

    def __post_init__(self):
        super().__post_init__()
        if (self.variant, self.num_layers, self.hidden_size, self.input_size) != ("stacked_lstm", 2, 64, self.expected_width):
            raise ValueError(f"{self.expected_width} giriş ve iki adet 64 birimli katman gerekli.")


class LandmarkSequences(Dataset):
    """Keep the exact training-only normalization from prepare_features."""
    def __init__(self, aligned):
        self.ordered = aligned.ordered
        self.landmarks = aligned.landmarks

    def __len__(self):
        return len(self.ordered)

    def __getitem__(self, index):
        row = self.ordered[index]
        video = row["video_id"]
        return self.landmarks[video], row["true_label"], video


class TemporalHead(nn.Module):
    """Time-aligned visual features, EAR, MAR and landmark validity."""
    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        width = config.input_size if isinstance(config, LandmarkConfig) else 1283
        self.lstm = nn.LSTM(width, h, num_layers=config.num_layers, batch_first=True,
                            bidirectional=config.variant == "bilstm")
        self.attention = None
        if config.variant == "lstm_attention":
            self.attention = nn.Sequential(nn.Linear(h, config.attention_dim), nn.Tanh(),
                                           nn.Linear(config.attention_dim, 1, bias=False))
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(2 * h if self.lstm.bidirectional else h, 1)

    def forward(self, features, return_attention=False):
        if features.ndim != 3 or features.shape[1:] != (100, self.lstm.input_size):
            raise ValueError(f"[B,100,{self.lstm.input_size}] bekleniyor: {features.shape}")
        sequence, (hidden, _) = self.lstm(features)
        weights = None
        if self.attention is not None:
            # Invalid landmarks do not invalidate the frame's visual embedding.
            weights = self.attention(sequence).squeeze(-1).float().softmax(dim=1)
            pooled = (sequence * weights.unsqueeze(-1)).sum(dim=1)
        elif self.lstm.bidirectional:
            pooled = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        else:
            pooled = hidden[-1]
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return (logits, weights) if return_attention else logits


class Vanilla(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(1280 + 3, config.hidden_size, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, clips, landmarks):
        _, (hidden, _) = self.lstm(torch.cat((clips, landmarks), dim=-1))
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)



def pass_batches(model, dataset, progress, config, device, criterion, save,
                 optimizer=None, scaler=None):
    training = optimizer is not None
    phase = "train" if training else "validation"
    count_key, loss_key = f"{phase}_count", f"{phase}_loss"
    order = progress["order"] if training else range(len(dataset))
    # Slice indices before constructing the loader. Its private RNG isolates iterator
    # initialization from the model and dataset RNG restored from the checkpoint.
    loader = DataLoader(dataset, batch_size=config.batch_size, sampler=order[progress[count_key]:],
                        num_workers=0, prefetch_factor=None, persistent_workers=False,
                        generator=torch.Generator().manual_seed(0))
    model.train(training)
    context = torch.enable_grad if training else torch.inference_mode
    batches = loader if isinstance(config, TemporalConfig) else tqdm(loader, desc=phase, leave=False)
    with context():
        for batch in batches:
            if isinstance(config, LandmarkConfig):
                landmarks, labels, videos = batch
                inputs = (landmarks.to(device),)
            else:
                clips, landmarks, labels, videos = batch
                if clips.shape != (len(labels), 100, 1280) or landmarks.shape != (len(labels), 100, 3):
                    raise ValueError(f"Uyumsuz özellik batch: {videos}")
                clips, landmarks = clips.to(device), landmarks.to(device)
                inputs = ((torch.cat((clips, landmarks), dim=-1),)
                          if isinstance(config, TemporalConfig) else (clips, landmarks))
            targets = labels.to(device, dtype=torch.float32)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.amp):
                logits = model(*inputs)
                loss = criterion(logits, targets)
            if logits.shape != targets.shape or not torch.isfinite(loss):
                raise ValueError("Logit boyutu veya kayıp geçersiz.")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=not config.amp)
                scaler.step(optimizer)
                scaler.update()
            else:
                count = progress[count_key]
                for row, video, label, probability in zip(
                    dataset.ordered[count:count + len(videos)], videos,
                    labels.tolist(), logits.float().sigmoid().tolist(), strict=True
                ):
                    if (row["video_id"], row["true_label"]) != (video, label):
                        raise ValueError(f"Doğrulama sırası uyuşmadı: {video}")
                    progress["predictions"].append(row | {"drowsiness_probability": probability,
                                                          "predicted_label": int(probability >= config.threshold)})
            progress[count_key] += labels.numel()
            progress[loss_key] += loss.item() * labels.numel()
            save()
    if progress[count_key] != len(dataset):
        raise ValueError("Epok klip kapsamı eksik.")


def train_fold(audit, arrays, features, config, device, root, fold, log):
    only_landmarks = isinstance(config, LandmarkConfig)
    if only_landmarks != (arrays is None):
        raise ValueError("Özellik kaynağı model girişiyle uyuşmuyor.")
    bundles = []
    for rows in audit.plans[fold]:
        base = rows if only_landmarks else Sequences(arrays, rows)
        bundles.append((DataLoader(base, batch_size=config.batch_size, num_workers=0), rows))
    (train, validation), scaler, _, _ = prepare_features(features, bundles)
    if only_landmarks:
        train, validation = LandmarkSequences(train), LandmarkSequences(validation)
    extra_identity = {}
    if only_landmarks and config.input_size != 3:
        extra_identity = config.extend_sequences(train, validation, features)
    seed_everything(config.seed + fold)
    model = TemporalHead(config) if isinstance(config, TemporalConfig) else Vanilla(config)
    identity = {"fold": fold, "run_id": root.name, "data": audit.signature,
                "split": digest(audit.plans[fold]), "feature_scaler": scaler,
                "protocol": protocol_for(config, device, num_workers=0),
                "code": [file_sha(__file__), file_sha(mp.__file__)]}
    identity.update(extra_identity)
    directory = root / f"fold_{fold}"
    marker = root / f"started_{fold}.json"
    if marker.exists() and not directory.exists():
        raise RuntimeError(f"Başlanan fold klasörü ve checkpoint eksik: {directory}")
    checkpoint = directory / "resume_checkpoint.pt"
    existing = directory.exists()
    if existing:
        if not checkpoint.is_file():
            raise RuntimeError(f"Mevcut çalışmanın devam checkpoint’i eksik: {checkpoint}")
        try:
            stored = json.loads((directory / "config.json").read_text(encoding="utf8"))
            if resume_identity(stored) != resume_identity(identity):
                raise ValueError("Fold, veri ayrımı, önbellek veya eğitim ayarları uyuşmuyor.")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Mevcut çalışma açılamadı: {directory}: {exc}") from exc
        saved = load_resume(checkpoint, identity, config, (len(train), len(validation)))
        identity = stored
        progress = saved["progress"]
        # An interrupted publish can still recreate the new best from resume.
        if progress["history"] and not (progress["phase"] == "publish" and progress["improved"]):
            best_path = directory / "best_model.pt"
            try:
                best = torch.load(best_path, map_location="cpu", weights_only=False)
                expected = max(progress["history"], key=lambda row: row["val_macro_f1"])
                if (best["identity"] != identity or best["epoch"] != expected["epoch"]
                        or best["validation"]["macro_f1"] != expected["val_macro_f1"]):
                    raise ValueError("En iyi epok veya deney kimliği uyuşmuyor.")
                model.load_state_dict(best["model"])
                del best
            except Exception as exc:
                raise RuntimeError(f"En iyi checkpoint eksik veya uyumsuz: {best_path}: {exc}") from exc
        if progress["phase"] == "complete":
            for name in ("complete.json", "validation_metrics.json", "training_history.csv",
                         "validation_predictions.csv"):
                if not (directory / name).is_file():
                    raise RuntimeError(f"Tamamlanan fold çıktısı eksik: {directory / name}")
            log(f"Tamamlanan fold atlandı. Kayıtlı epok sayısı: {len(progress['history'])}")
            return directory

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    amp_scaler = (torch.amp.GradScaler("cuda", enabled=config.amp)
                  if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=config.amp))
    if existing:
        try:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            amp_scaler.load_state_dict(saved["amp_scaler"])
            restore_rng(saved["rng"])
        except Exception as exc:
            raise RuntimeError(f"Devam checkpoint’i yüklenemedi: {checkpoint}: {exc}") from exc
        del saved
        log(f"Devam: epok {progress['epoch']}, aşama {progress['phase']}, "
              f"eğitim {progress['train_count']}/{len(train)}, "
              f"doğrulama {progress['validation_count']}/{len(validation)} örnek.")
    else:
        write_json(marker, {"fold": fold})
        directory.mkdir(parents=True)
        write_json(directory / "config.json", identity)
        progress = {"history": [], "best": -1., "counter": 0}
        new_epoch(progress, 1, len(train), config, fold)

    synchronized(device)
    last_save = time.perf_counter()
    checkpoint_seconds = 0.
    checkpoint_count = 0

    def save():
        nonlocal last_save, checkpoint_seconds, checkpoint_count
        synchronized(device)
        started = time.perf_counter()
        progress["seconds"] += started - last_save
        atomic_checkpoint(checkpoint, {"schema": mp.RESUME_SCHEMA, "identity": identity,
                                       "progress": progress, "model": model.state_dict(),
                                       "optimizer": optimizer.state_dict(),
                                       "amp_scaler": amp_scaler.state_dict(), "rng": rng_state()})
        last_save = time.perf_counter()
        progress["seconds"] += last_save - started
        checkpoint_seconds += last_save - started
        checkpoint_count += 1

    try:
        if not existing:
            save()
        while progress["phase"] != "complete":
            epoch = progress["epoch"]
            if progress["phase"] == "train":
                pass_batches(model, train, progress, config, device, criterion, save, optimizer, amp_scaler)
                progress["phase"] = "validation"
                save()
            if progress["phase"] == "validation":
                pass_batches(model, validation, progress, config, device, criterion, save)
                result = scores(pd.DataFrame(progress["predictions"]))
                improved = result["macro_f1"] > progress["best"]
                if improved:
                    progress.update(best=result["macro_f1"], counter=0)
                else:
                    progress["counter"] += 1
                progress["history"].append({
                    "epoch": epoch, "train_loss": progress["train_loss"] / len(train),
                    "val_loss": progress["validation_loss"] / len(validation),
                    "val_macro_f1": result["macro_f1"], "val_recall": result["recall"],
                    "val_false_negative_count": result["false_negative_count"],
                    "seconds": progress["seconds"],
                })
                progress.update(phase="publish", result=result, improved=improved)
                save()

            # The progress is committed first so a retry can republish reports from
            # the same model and predictions without running any batch twice.
            publish_epoch(directory, identity, model, progress)
            log(progress["history"][-1])
            if fold == FOLD_IDS[0] and epoch == 1:
                seconds = progress["history"][0]["seconds"]
                log(f"İlk epoch {seconds:.1f} sn. Erken durdurma olmazsa "
                      f"{len(FOLD_IDS)} fold × {config.epochs} epoch yaklaşık "
                      f"{seconds * len(FOLD_IDS) * config.epochs / 3600:.2f} saat.")
            if epoch == config.epochs or progress["counter"] >= config.patience:
                write_json(directory / "complete.json", {"epochs": len(progress["history"])})
                progress["phase"] = "complete"
            else:
                new_epoch(progress, epoch + 1, len(train), config, fold)
                last_save = time.perf_counter()
            save()
    finally:
        if checkpoint_count:
            log(f"Bu çağrıda devam checkpoint’i: {checkpoint_count} kayıt, "
                  f"{checkpoint_seconds:.2f} sn toplam, "
                  f"{checkpoint_seconds / checkpoint_count:.3f} sn/kayıt.")
    return directory



def check_settings(stored, config, path):
    current = asdict(config)
    differences = [
        f"{key} (kayıtlı={stored.get(key)!r}, seçilen={current.get(key)!r})"
        for key in sorted(stored.keys() | current.keys())
        if stored.get(key) != current.get(key)
    ]
    if differences:
        raise RuntimeError(f"Deney ayarları uyuşmuyor ({path}): " + ", ".join(differences))


def read_plan(root, config):
    path = root / "plan.json"
    if not path.is_file():
        raise RuntimeError(f"Deney planı eksik: {path}")
    plan = json.loads(path.read_text(encoding="utf8"))
    if plan.get("run_id") != root.name or plan.get("folds") != list(FOLD_IDS):
        raise RuntimeError(f"RUN_ID veya fold listesi uyuşmuyor: {path}")
    if "config" in plan:
        check_settings(plan["config"], config, path)
    # Earlier runs stored their settings only in each fold's config.json.
    for fold in FOLD_IDS:
        folder = root / f"fold_{fold}"
        if not folder.exists():
            continue
        settings = folder / "config.json"
        if not settings.is_file():
            raise RuntimeError(f"Fold ayarları eksik: {settings}")
        identity = json.loads(settings.read_text(encoding="utf8"))
        if identity["run_id"] != root.name or identity["fold"] != fold:
            raise RuntimeError(f"RUN_ID veya fold uyuşmuyor: {settings}")
        check_settings(identity["protocol"]["config"], config, settings)
    return plan


def train_all(prepared, config, device, output, *, run_id, log=None):
    if log is None:
        log = print
    audit, arrays, features, elapsed = prepared
    validate_run_id(run_id)
    root = Path(output) / run_id
    plan = {"folds": list(FOLD_IDS), "data": audit.signature, "run_id": run_id,
            "config": asdict(config)}
    if root.exists():
        if read_plan(root, config) != plan:
            raise RuntimeError(f"Veri veya plan sürümü uyuşmuyor: {root / 'plan.json'}")
    else:
        root.mkdir(parents=True)
        write_json(root / "plan.json", plan)
        write_json(root / "preparation.json", {"cache_seconds": elapsed})
    for fold in FOLD_IDS:
        log(f"{run_id} / fold_{fold}")
        train_fold(audit, arrays, features, config, device, root, fold, log)
    if isinstance(config, TemporalConfig):
        summary(output, config, run_id=run_id)
    return root


def summary(output, config, *, run_id):
    validate_run_id(run_id)
    root = Path(output) / run_id
    read_plan(root, config)
    rows = []
    for fold in FOLD_IDS:
        folder = root / f"fold_{fold}"
        if not (folder / "complete.json").exists():
            continue
        metrics = json.loads((folder / "validation_metrics.json").read_text(encoding="utf8"))
        history = pd.read_csv(folder / "training_history.csv")
        rows.append({"fold": fold, "best_epoch": metrics["best_epoch"],
                     "macro_f1": metrics["macro_f1"], "drowsiness_recall": metrics["recall"],
                     "false_negative_count": metrics["false_negative_count"],
                     "mean_epoch_seconds": history.seconds.mean()})
        if isinstance(config, LandmarkConfig):
            rows[-1]["false_positive_count"] = metrics["confusion_matrix"][0][1]
    table = pd.DataFrame(rows)
    if len(rows) == len(FOLD_IDS) and not (root / "fold_results.csv").exists():
        mp.write_csv(root / "fold_results.csv", rows)
    return table
