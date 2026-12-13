"""Tüm fold’lar için MediaPipe önbelleği, CNN–LSTM eğitimi ve Vanilla karşılaştırması."""
import hashlib
import json
import math
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from baseline_data import FOLD_IDS, checked_batch, digest
from baseline_model import CNNLSTM, cnn_digest, initialize, sampler_seed, seed_everything
from baseline_reports import scores, write_json
from baseline_train import protocol_for, restore_rng, rng_state, synchronized, validate_run_id

RESUME_SCHEMA = 1
FRAMES = np.arange(100)
TIMES = FRAMES / 10
EYE_A = (33, 133, 160, 144, 158, 153)
EYE_B = (362, 263, 385, 380, 387, 373)
MOUTH = (78, 308, 13, 14)
RECIPE = {
    "schema": 1, "decoder": "DriverVideoDataset RGB float32 -> round(rgb*255) uint8",
    "mode": "VIDEO/one face/new tracker per clip", "fps": 10,
    "formula": "pixel XY; mean vertical Euclidean / horizontal Euclidean; mean eye ratios; width > 1e-8",
    "eye_a": list(EYE_A), "eye_b": list(EYE_B), "mouth": list(MOUTH),
}


def file_sha(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def cache_spec(model_path):
    import mediapipe as mp

    return {"recipe": RECIPE, "model_sha256": file_sha(model_path), "mediapipe": mp.__version__}


def ratio(points, horizontal, vertical):
    width = np.linalg.norm(points[horizontal[0]] - points[horizontal[1]])
    if width <= 1e-8:
        return math.nan
    heights = [np.linalg.norm(points[top] - points[bottom]) for top, bottom in vertical]
    return float(np.mean(heights) / width)


def analyze_clip(clip, model_path):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if tuple(clip.shape) != (100, 3, 224, 224):
        raise ValueError(f"Beklenmeyen klip boyutu: {clip.shape}")
    rgb = clip.permute(0, 2, 3, 1).mul(255).round().to(torch.uint8).contiguous().numpy()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
    )
    values = np.full((100, 2), np.nan, dtype=np.float64)
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for frame, seconds in enumerate(TIMES):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb[frame])
            result = landmarker.detect_for_video(image, round(seconds * 1000))
            if result.face_landmarks:
                points = np.array([(p.x * rgb.shape[2], p.y * rgb.shape[1])
                                   for p in result.face_landmarks[0]])
                right = ratio(points, EYE_A[:2], [EYE_A[2:4], EYE_A[4:6]])
                left = ratio(points, EYE_B[:2], [EYE_B[2:4], EYE_B[4:6]])
                mar = ratio(points, MOUTH[:2], [MOUTH[2:]])
                ear = (left + right) / 2
                if np.isfinite([ear, mar]).all():
                    values[frame] = ear, mar
    return values


class FeatureCache:
    def __init__(self, root, spec):
        self.spec = spec
        self.version = digest(spec)
        self.directory = Path(root) / self.version

    @classmethod
    def open(cls, root, version):
        validate_run_id(version or "")
        manifest = Path(root) / version / "manifest.json"
        try:
            spec = json.loads(manifest.read_text(encoding="utf8"))
            cache = cls(root, spec)
            if cache.version != version or spec["recipe"] != RECIPE:
                raise ValueError("Sürüm veya ölçüm tarifi uyuşmuyor.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"MediaPipe önbellek manifesti eksik veya uyumsuz: {manifest}: {exc}") from exc
        return cache

    def path(self, video):
        return self.directory / (hashlib.sha256(video.encode()).hexdigest() + ".npz")

    def read(self, video, source_sha):
        path = self.path(video)
        if not path.is_file():
            raise FileNotFoundError(f"MediaPipe özellik dosyası eksik: {video} ({path})")
        try:
            with np.load(path, allow_pickle=False) as item:
                valid = item["landmark_ok"]
                values = np.column_stack((item["ear_mean"], item["mar"]))
                seconds = float(item["extraction_seconds"])
                if (not np.all(item["video_id"] == video) or item["video_id"].shape != (100,)
                    or item["source_sha"].item() != source_sha or item["version"].item() != self.version
                    or not np.array_equal(item["frame"], FRAMES)
                    or not np.array_equal(item["time_s"], TIMES)
                    or valid.dtype != np.bool_ or valid.shape != (100,) or values.shape != (100, 2)
                    or not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all()
                    or not math.isfinite(seconds) or seconds < 0):
                    raise ValueError("kimlik, kaynak, kare sırası, süre veya ölçüm geçersiz")
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            raise ValueError(f"Geçersiz MediaPipe önbelleği: {video} ({path}): {exc}") from exc
        return values, valid, seconds

    def write(self, video, source_sha, values, seconds):
        path = self.path(video)
        with NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as stream:
            temp = Path(stream.name)
        try:
            np.savez_compressed(temp, video_id=np.repeat(video, 100), frame=FRAMES, time_s=TIMES,
                                ear_mean=values[:, 0], mar=values[:, 1],
                                landmark_ok=np.isfinite(values).all(axis=1), source_sha=source_sha,
                                version=self.version, extraction_seconds=seconds)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.read(video, source_sha)


def extract_features(cache, model_path, bundles, paths):
    cache.directory.mkdir(parents=True, exist_ok=True)
    write_json(cache.directory / "manifest.json", cache.spec)
    started = time.perf_counter()
    processed = reused = 0
    corpus_seconds = 0.
    for base, ordered in bundles:
        for index, row in enumerate(tqdm(ordered, desc="MediaPipe önbelleği")):
            video = row["video_id"]
            path = base.dataset.samples[index].path
            if path != paths[video]:
                raise ValueError(f"Klip yolu eşleşmedi: {video}")
            source = file_sha(path)
            try:
                _, _, seconds = cache.read(video, source)
                reused += 1
            except (FileNotFoundError, ValueError):
                start = time.perf_counter()
                clip, label = base.dataset[index]
                if label != row["true_label"]:
                    raise ValueError(f"Etiket eşleşmedi: {video}")
                values = analyze_clip(clip, model_path)
                seconds = time.perf_counter() - start
                cache.write(video, source, values, seconds)
                processed += 1
            corpus_seconds += seconds
    report = {"version": cache.version, "processed": processed, "reused": reused,
              "feature_extraction_seconds": corpus_seconds,
              "current_wall_seconds": time.perf_counter() - started}
    write_json(cache.directory / "extraction_summary.json", report)
    return report


class AlignedClips(Dataset):
    def __init__(self, base, ordered, raw, scaler):
        self.base = base
        self.ordered = ordered
        self.landmarks = {}
        for row in ordered:
            video = row["video_id"]
            values, valid = raw[video]
            scaled = np.zeros((100, 3), dtype=np.float32)
            scaled[valid, :2] = (values[valid] - scaler["mean"]) / scaler["std"]
            scaled[:, 2] = valid
            if not np.isfinite(scaled).all():
                raise ValueError(f"Ölçeklenmiş ölçümler sonlu değil: {video}")
            self.landmarks[video] = torch.from_numpy(scaled)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        row = self.ordered[index]
        clip, label = self.base[index]
        if label != row["true_label"]:
            raise ValueError(f"Etiket uyuşmazlığı: {row['video_id']}")
        return clip, self.landmarks[row["video_id"]], label, row["video_id"]


def checked_features(cache, plans, paths):
    videos = sorted({row["video_id"] for bundles in plans.values()
                     for _, rows in bundles for row in rows})
    missing = [v for v in videos if not cache.path(v).is_file()]
    if missing:
        raise FileNotFoundError(f"Eksik MediaPipe klipleri ({len(missing)}): " + ", ".join(missing))
    features = {}
    for video in tqdm(videos, desc="MediaPipe kontrolü"):
        values, valid, seconds = cache.read(video, file_sha(paths[video]))
        features[video] = ((values, valid), file_sha(cache.path(video)), seconds)
    return features


def train_all_folds(audit, cache, config, device, output, run_id):
    plans = {
        fold: tuple(audit.loader(split, fold, config.batch_size, num_workers=0)
                    for split in ("train", "validation"))
        for fold in FOLD_IDS
    }
    features = checked_features(cache, plans, audit.paths)
    results = {}
    for fold, bundles in plans.items():
        print(f"{run_id} / fold_{fold}")
        results[fold] = train_hybrid(audit, cache, bundles, config, device, output, run_id,
                                     fold=fold, features=features)
    return results


def prepare_features(features, bundles):
    raw, members = {}, []
    extraction = 0.
    for _, ordered in bundles:
        for row in ordered:
            video = row["video_id"]
            raw[video], checksum, seconds = features[video]
            members.append((video, checksum))
            extraction += seconds
    training = np.concatenate([raw[r["video_id"]][0][raw[r["video_id"]][1]]
                               for r in bundles[0][1]])
    if not len(training):
        raise ValueError("Eğitim kümesinde geçerli MediaPipe ölçümü yok.")
    std = training.std(axis=0)
    scaler = {"mean": training.mean(axis=0).tolist(),
              "std": np.where(std > 0, std, 1).tolist(),
              "training_valid_frames": len(training)}
    datasets = [AlignedClips(base.dataset, ordered, raw, scaler) for base, ordered in bundles]
    return datasets, scaler, digest(members), extraction


class HybridVanilla(CNNLSTM):
    def __init__(self, config):
        super().__init__("vanilla_lstm", config)
        self.lstm = nn.LSTM(self.cnn.output_dim + 3, config.hidden_size,
                            num_layers=1, batch_first=True, dropout=0.0)

    def forward(self, clips, landmarks):
        features = self.cnn(clips)
        expected = (*features.shape[:2], 3)
        if landmarks.shape != expected:
            raise ValueError(f"Landmark tensörü {expected} olmalı: {landmarks.shape}")
        return self.temporal(torch.cat((features, landmarks.to(features.dtype)), dim=-1))


def initialize_hybrid(config, fold):
    _, vanilla_sha = initialize("vanilla_lstm", config, fold)
    seed_everything(config.seed + fold)
    model = HybridVanilla(config)
    fingerprint = cnn_digest(model.cnn)
    if fingerprint != vanilla_sha:
        raise RuntimeError("Başlangıç CNN ağırlıkları Vanilla ile uyuşmuyor.")
    return model, fingerprint


def atomic_checkpoint(path, state):
    # Write and flush on the destination filesystem before replacing the last save.
    stream = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".partial",
                                delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_resume(path, identity, config, sizes):
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Dosya bütünlük denetiminden geçmedi.")
        # Only open checkpoints produced by this run in the trusted output directory.
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["schema"] != RESUME_SCHEMA or resume_identity(saved["identity"]) != resume_identity(identity):
            raise ValueError("Checkpoint şeması veya deney kimliği uyuşmuyor.")
        progress = saved["progress"]
        phase, epoch = progress["phase"], progress["epoch"]
        if phase == "complete" and epoch != config.epochs and progress["counter"] < config.patience:
            raise ValueError("Tamamlanma koşulu sağlanmamış.")
        train_size, val_size = sizes
        positions = ((progress["train_count"], train_size), (progress["validation_count"], val_size))
        if (phase not in ("train", "validation", "publish", "complete")
                or not 1 <= epoch <= config.epochs
                or sorted(progress["order"]) != list(range(train_size))
                or any(not 0 <= count <= size or (count != size and count % config.batch_size)
                       for count, size in positions)
                or len(progress["predictions"]) != progress["validation_count"]
                or (phase == "train" and progress["validation_count"] != 0)
                or (phase != "train" and progress["train_count"] != train_size)
                or (phase in ("publish", "complete") and progress["validation_count"] != val_size)
                or [row["epoch"] for row in progress["history"]]
                != list(range(1, epoch + (phase in ("publish", "complete"))))):
            raise ValueError("Checkpoint epok, örnek sırası veya batch konumu geçersiz.")
        return saved
    except Exception as exc:
        raise RuntimeError(f"Devam checkpoint’i eksik, bozuk veya uyumsuz: {path}: {exc}") from exc


def resume_identity(identity):
    # Colab may assign a different GPU model after a runtime reset.
    return identity | {"protocol": {k: v for k, v in identity["protocol"].items() if k != "hardware"}}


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
    with context():
        for clips, landmarks, labels, videos in tqdm(loader, desc=phase, leave=False):
            checked_batch(clips, labels)
            clips, landmarks = clips.to(device), landmarks.to(device)
            targets = labels.to(device, dtype=torch.float32)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.amp):
                logits = model(clips, landmarks)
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


def new_epoch(progress, epoch, train_size, config, fold):
    generator = torch.Generator().manual_seed(sampler_seed(config, fold, epoch))
    progress.update(epoch=epoch, phase="train", order=torch.randperm(train_size, generator=generator).tolist(),
                    train_count=0, validation_count=0, train_loss=0., validation_loss=0.,
                    predictions=[], seconds=0., result=None, improved=False)


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.partial")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def publish_epoch(directory, identity, model, progress):
    epoch, result = progress["epoch"], progress["result"]
    if progress["improved"]:
        atomic_checkpoint(directory / "best_model.pt",
                          {"identity": identity, "model": model.state_dict(), "epoch": epoch,
                           "validation": result})
        write_csv(directory / "validation_predictions.csv", progress["predictions"])
        write_json(directory / "validation_metrics.json", result | {"best_epoch": epoch})
    write_csv(directory / "training_history.csv", progress["history"])


def train_hybrid(audit, cache, bundles, config, device, output, run_id, *,
                 fold, features=None):
    validate_run_id(run_id)
    if config.amp and device.type != "cuda":
        raise ValueError("AMP ayarı CUDA GPU gerektirir.")
    if any(base.batch_size != config.batch_size or base.drop_last for base, _ in bundles):
        raise ValueError("Fold DataLoader batch ayarları deneyle uyuşmuyor.")
    if features is None:
        features = checked_features(cache, {fold: bundles}, audit.paths)
    datasets, feature_scaler, feature_digest, extraction = prepare_features(features, bundles)
    train, validation = datasets
    if not len(train) or not len(validation):
        raise ValueError("Eğitim ve doğrulama kümeleri boş olamaz.")
    model, fingerprint = initialize_hybrid(config, fold)
    identity = {"fold": fold, "run_id": run_id, "data": audit.signature,
                "split": digest([rows for _, rows in bundles]),
                "initial_cnn": fingerprint, "protocol": protocol_for(config, device, num_workers=0),
                "hybrid_sha256": file_sha(__file__), "feature_version": cache.version,
                "features": feature_digest, "feature_scaler": feature_scaler,
                "feature_extraction_seconds": extraction}
    directory = Path(output) / run_id / f"fold_{fold}"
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
            print(f"Tamamlanan fold atlandı. Kayıtlı epok sayısı: {len(progress['history'])}")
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
        print(f"Devam: epok {progress['epoch']}, aşama {progress['phase']}, "
              f"eğitim {progress['train_count']}/{len(train)}, "
              f"doğrulama {progress['validation_count']}/{len(validation)} örnek.")
    else:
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
        atomic_checkpoint(checkpoint, {"schema": RESUME_SCHEMA, "identity": identity,
                                       "progress": progress, "model": model.state_dict(),
                                       "optimizer": optimizer.state_dict(),
                                       "amp_scaler": amp_scaler.state_dict(), "rng": rng_state()})
        last_save = time.perf_counter()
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
            print(progress["history"][-1])
            if epoch == config.epochs or progress["counter"] >= config.patience:
                write_json(directory / "complete.json", {"epochs": len(progress["history"])})
                progress["phase"] = "complete"
            else:
                new_epoch(progress, epoch + 1, len(train), config, fold)
                last_save = time.perf_counter()
            save()
    finally:
        if checkpoint_count:
            print(f"Bu çağrıda devam checkpoint’i: {checkpoint_count} kayıt, "
                  f"{checkpoint_seconds:.2f} sn toplam, "
                  f"{checkpoint_seconds / checkpoint_count:.3f} sn/kayıt.")
    return directory


def compare_vanilla(reference, hybrid):
    if not all((p / "complete.json").is_file() for p in (reference, hybrid)):
        print("Karşılaştırma için iki deneyin de ilgili fold eğitimi tamamlanmalı.")
        return None
    configs = [json.loads((p / "config.json").read_text(encoding="utf8")) for p in (reference, hybrid)]
    for field in ("fold", "data", "initial_cnn"):
        if configs[0][field] != configs[1][field]:
            raise ValueError(f"Vanilla ve hibrit deney ayarı farklı: {field}")
    if configs[0]["variant"] != "vanilla_lstm":
        raise ValueError("Referans Vanilla LSTM olmalı.")
    protocols = []
    for cfg in configs:
        protocol = resume_identity(cfg)["protocol"]
        settings = {k: v for k, v in protocol["config"].items() if k not in ("epochs", "patience")}
        protocols.append({k: v for k, v in protocol.items() if k != "workers"} | {"config": settings})
    if protocols[0] != protocols[1]:
        raise ValueError("Vanilla ve hibrit deney protokolü farklı.")
    summary, epochs = [], []
    for name, directory, config in zip(("Vanilla", "MediaPipe + Vanilla"), (reference, hybrid), configs):
        metrics = json.loads((directory / "validation_metrics.json").read_text(encoding="utf8"))
        history = pd.read_csv(directory / "training_history.csv")
        summary.append({"model": name, "fold": config["fold"],
                        "max_epochs": config["protocol"]["config"]["epochs"],
                        "patience": config["protocol"]["config"]["patience"], **{k: metrics[k] for k in ("macro_f1", "recall", "false_negative_count", "best_epoch")},
                        "mean_epoch_seconds": history.seconds.mean(),
                        "feature_extraction_seconds": config.get("feature_extraction_seconds", 0.)})
        epochs.append(history[["epoch", "seconds"]].assign(model=name))
    result = pd.DataFrame(summary)
    result.to_csv(hybrid / "vanilla_comparison.csv", index=False)
    pd.concat(epochs, ignore_index=True).to_csv(hybrid / "epoch_seconds_comparison.csv", index=False)
    return result

