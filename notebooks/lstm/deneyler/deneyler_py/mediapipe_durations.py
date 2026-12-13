"""Causal eye-closure and mouth-opening durations for the 07 ablation."""
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import efficientnet_mediapipe as engine
import mediapipe_only as previous
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

RUN_ID = "mediapipe_durations_stacked_lstm_h64_allfolds_v1"
TIMING = Path(__file__).with_name("processed_timing.json")


def durations(raw, valid, ear, mar, dt):
    """Inclusive run lengths, measured in seconds. Never carry over between clips."""
    flags = np.column_stack((raw[:, 0] < ear, raw[:, 1] > mar)) & valid[:, None]
    index = np.arange(1, len(raw) + 1)[:, None]
    last_reset = np.maximum.accumulate(np.where(flags, 0, index), axis=0)
    return ((index - last_reset) * dt).astype(np.float32)


def check_timing(video, meta, timestamps, frames, source, fps):
    dt = meta["ticks"] / meta["timescale"]
    if (meta["source_sha"] != source or meta["frames"] != 100
            or not np.array_equal(frames, np.arange(meta["frames"]))
            or timestamps.shape != (meta["frames"],) or dt <= 0
            or not np.isclose(dt * fps, 1, rtol=0, atol=1e-8)
            or not np.allclose(timestamps, frames * dt, rtol=0, atol=1e-8)):
        raise ValueError(f"Video SHA, zaman aralığı veya kare sırası farklı: {video}")
    return dt


@dataclass(frozen=True, kw_only=True)
class DurationConfig(engine.LandmarkConfig):
    expected_width = 5
    input_size: int = 5
    ear_threshold: float | None = None
    mar_threshold: float | None = None
    interval_seconds: float

    def __post_init__(self):
        super().__post_init__()
        for value in (self.ear_threshold, self.mar_threshold):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("Eşik sonlu, negatif olmayan bir sayı veya None olmalı.")

    def extend_sequences(self, train, validation, features):
        samples = []
        for row in train.ordered:
            raw, valid = features[row["video_id"]][0]
            samples.append(raw[valid])
        x = np.concatenate(samples)
        ear, mar = self.ear_threshold, self.mar_threshold
        if ear is None:
            ear = float(np.quantile(x[:, 0], 0.20, method="linear"))
        if mar is None:
            mar = float(np.quantile(x[:, 1], 0.80, method="linear"))
        for dataset in (train, validation):
            for video, scaled in dataset.landmarks.items():
                raw, valid = features[video][0]
                extra = durations(raw, valid, ear, mar, self.interval_seconds)
                dataset.landmarks[video] = torch.cat((scaled, torch.from_numpy(extra)), dim=1)
        info = {"ear_below": ear, "mar_above": mar, "seconds_per_frame": self.interval_seconds,
                "ear_method": "train_q20_linear" if self.ear_threshold is None else "fixed",
                "mar_method": "train_q80_linear" if self.mar_threshold is None else "fixed",
                "valid_training_frames": len(x)}
        print("Ham eşikler", info)
        return {"duration_thresholds": info, "duration_code": file_sha(__file__)}


def settings(reference, ear_threshold=None, mar_threshold=None, timing_path=TIMING):
    if reference.name != previous.RUN_ID:
        raise ValueError(f"07 referansı gerekli: {previous.RUN_ID}")
    common = None
    for fold in FOLD_IDS:
        path = reference / f"fold_{fold}" / "config.json"
        saved = previous.read_json(path)
        protocol = saved["protocol"]
        params = protocol["config"]
        if (saved["run_id"] != previous.RUN_ID or saved["fold"] != fold
                or protocol["optimizer"] != "AdamW" or protocol["loss"] != "BCEWithLogitsLoss"):
            raise ValueError(f"07 ayarları uyuşmuyor: {path}")
        if common is None:
            common = engine.LandmarkConfig(**params)
        engine.check_settings(params, common, path)
    timing = previous.read_json(timing_path)
    intervals = {v["ticks"] / v["timescale"] for v in timing.values()}
    if len(intervals) != 1:
        raise ValueError("İşlenmiş video örnekleme aralıkları farklı.")
    return DurationConfig(**(asdict(common) | {"input_size": 5}), ear_threshold=ear_threshold,
                          mar_threshold=mar_threshold, interval_seconds=intervals.pop())


def prepare(metadata, cache_root, version, reference, config, timing_path=TIMING):
    start = time.perf_counter()
    expected = settings(reference, config.ear_threshold, config.mar_threshold, timing_path)
    engine.check_settings(asdict(expected), config, reference)
    audit = engine.SplitAudit(metadata)
    for fold in FOLD_IDS:
        previous.fold_result(reference, fold, audit)
    timing = previous.read_json(timing_path)
    if timing.keys() != audit.eligible:
        raise ValueError(f"Zaman metadata kapsamı farklı: {timing.keys() ^ audit.eligible}")
    cache = FeatureCache.open(cache_root, version)
    features, errors = {}, []
    for video in tqdm(sorted(audit.eligible), desc="MediaPipe ve video zaman bilgisi"):
        try:
            path = cache.path(video)
            meta = timing[video]
            with np.load(path, allow_pickle=False) as z:
                check_timing(video, meta, z["time_s"], z["frame"], z["source_sha"].item(),
                             cache.spec["recipe"]["fps"])
            raw, valid, seconds = cache.read(video, meta["source_sha"])
            features[video] = ((raw, valid), file_sha(path), seconds)
        except Exception as exc:
            errors.append(f"{video}: {exc}")
    if errors:
        raise ValueError("Zaman veya cache hatası\n" + "\n".join(errors))
    # Rebuild 07's exact data fingerprint, including its upstream reference name.
    fingerprint = digest([audit.signature, version, previous.REFERENCE_ID,
                          [(v, data[1]) for v, data in features.items()]])
    for fold in FOLD_IDS:
        saved = previous.read_json(reference / f"fold_{fold}" / "config.json")
        if saved["data"] != fingerprint:
            raise ValueError(f"Fold {fold}: 07 ile metadata veya cache içeriği farklı.")
        print(f"Fold {fold} eğitim ve doğrulama klipleri eşleşti:", *map(len, audit.plans[fold]))
    audit.signature = digest([fingerprint, timing, previous.RUN_ID])
    print(f"{len(features)} klip · {config.interval_seconds:g} sn/kare · [B, 100, 5]")
    return audit, None, features, time.perf_counter() - start


def compare(prepared, config, output, reference):
    audit = prepared[0]
    root = output / RUN_ID
    if engine.read_plan(root, config)["data"] != audit.signature:
        raise ValueError("Hazırlanan veri bu çalışmayla uyuşmuyor.")
    tables, matrices, thresholds = {}, {}, []
    for name, folder in (("07", reference), ("08", root)):
        results, counts = zip(*(previous.fold_result(folder, f, audit) for f in FOLD_IDS))
        tables[name] = pd.DataFrame(results).set_index("fold")
        matrices[name] = np.sum(counts, axis=0)
        if matrices[name].sum() != len(audit.eligible):
            raise ValueError("Doğrulama kapsamı hatalı.")
    for fold in FOLD_IDS:
        saved = previous.read_json(root / f"fold_{fold}" / "config.json")
        thresholds.append({"fold": fold, **saved["duration_thresholds"]})
    paired = tables["07"].add_prefix("ref_").join(tables["08"].add_prefix("new_"), validate="one_to_one")
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        paired["delta_" + field] = paired["new_" + field] - paired["ref_" + field]
    write_csv(root / "paired_comparison.csv", paired.reset_index().to_dict("records"))
    write_csv(root / "duration_thresholds.csv", thresholds)
    return paired, matrices


def report(prepared, config, output, reference):
    from IPython.display import display
    import matplotlib.pyplot as plt

    paired, matrices = compare(prepared, config, output, reference)
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        display(paired[[f"{prefix}_{field}" for prefix in ("ref", "new", "delta")]].round(4))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, name, prefix in zip(axes, ("07", "08"), ("ref", "new")):
        values = paired[prefix + "_macro_f1"]
        print(f"{name} · Macro F1 {values.mean():.4f} ± {values.std(ddof=1):.4f}")
        labels = ["Uyanık", "Uykulu"]
        display(pd.DataFrame(matrices[name], index=pd.Index(labels, name="Gerçek"),
                             columns=pd.Index(labels, name="Tahmin")))
        ax.imshow(matrices[name], cmap="Blues", vmin=0, vmax=max(m.max() for m in matrices.values()))
        for (i, j), value in np.ndenumerate(matrices[name]):
            color = "white" if value > max(m.max() for m in matrices.values()) * .55 else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=color)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set(title=f"{name} · Birleşik doğrulama", xlabel="Tahmin", ylabel="Gerçek")
    plt.show()
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for fold, ax in zip(FOLD_IDS, axes.flat):
        for label, directory, color in (("07", reference, "#2867a3"), ("08", output / RUN_ID, "#bc5620")):
            history = pd.read_csv(directory / f"fold_{fold}" / "training_history.csv")
            ax.plot(history.epoch, history.train_loss, color=color, ls="--", label=label + " eğitim")
            ax.plot(history.epoch, history.val_loss, color=color, label=label + " doğrulama")
        ax.set(title=f"Fold {fold}", xlabel="Epoch", ylabel="BCE kaybı")
        ax.legend(ncol=2)
    plt.show()
    plt.close(fig)
