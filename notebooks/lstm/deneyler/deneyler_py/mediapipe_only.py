"""Paired MediaPipe ablation against the completed 02 Stacked LSTM run."""
from dataclasses import asdict
import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from tqdm.auto import tqdm

import efficientnet_mediapipe as engine
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

REFERENCE_ID = "efficientnet_b0_mediapipe_stacked_lstm_h64_v1"
RUN_ID = "mediapipe_only_stacked_lstm_h64_allfolds_v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold_result(root, fold, audit):
    folder = root / f"fold_{fold}"
    if not (folder / "complete.json").is_file():
        raise RuntimeError(f"Tamamlanmamış fold: {folder}")
    saved = read_json(folder / "config.json")
    if (saved["run_id"] != root.name or saved["fold"] != fold
            or saved["split"] != digest(audit.plans[fold])):
        raise ValueError(f"Eğitim/doğrulama klipleri, sürücü veya etiket farklı: {folder}")
    frame = pd.read_csv(folder / "validation_predictions.csv")
    expected = {r["video_id"]: r["true_label"] for r in audit.plans[fold][1]}
    if (frame.video_id.duplicated().any() or dict(zip(frame.video_id, frame.true_label)) != expected
            or not frame.predicted_label.isin([0, 1]).all()):
        raise ValueError(f"Doğrulama klipleri veya etiketleri uyuşmuyor: {folder}")
    y, pred = frame.true_label, frame.predicted_label
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    score = f1_score(y, pred, average="macro")
    metrics = read_json(folder / "validation_metrics.json")
    if (not np.isclose(score, metrics["macro_f1"]) or matrix.tolist() != metrics["confusion_matrix"]):
        raise ValueError(f"En iyi checkpoint metrikleri tahminlerle uyuşmuyor: {folder}")
    return {"fold": fold, "best_epoch": metrics["best_epoch"], "macro_f1": score,
            "drowsiness_recall": tp / (tp + fn), "false_negative_count": int(fn),
            "false_positive_count": int(fp)}, matrix


def settings(reference):
    if reference.name != REFERENCE_ID:
        raise ValueError(f"Beklenen referans: {REFERENCE_ID}")
    common = None
    for fold in FOLD_IDS:
        path = reference / f"fold_{fold}" / "config.json"
        saved = read_json(path)
        protocol = saved["protocol"]
        if (saved["run_id"] != REFERENCE_ID or saved["fold"] != fold
                or protocol["optimizer"] != "AdamW" or protocol["loss"] != "BCEWithLogitsLoss"):
            raise ValueError(f"Referans kimliği, optimizer veya kayıp uyuşmuyor: {path}")
        params = protocol["config"]
        required = {"variant", "num_layers", "hidden_size", "dropout", "batch_size",
                    "learning_rate", "weight_decay", "threshold", "seed"}
        if required - params.keys():
            raise ValueError(f"Eksik ayar {required - params.keys()}: {path}")
        if common is None:
            common = params
        engine.check_settings(params, engine.TemporalConfig(**common), path)
    return engine.LandmarkConfig(**(common | {"epochs": 50, "patience": 25}))


def prepare(metadata, cache_root, version, reference, config):
    start = time.perf_counter()
    engine.check_settings(asdict(settings(reference)), config, reference)
    audit = engine.SplitAudit(metadata)
    for fold in FOLD_IDS:
        fold_result(reference, fold, audit)
        train, val = audit.plans[fold]
        print(f"Fold {fold} eşleşti · eğitim {len(train)} · doğrulama {len(val)}")
    cache = FeatureCache.open(cache_root, version)
    features, errors = {}, []
    for video in tqdm(sorted(audit.eligible), desc="MediaPipe"):
        try:
            path = cache.path(video)
            with np.load(path, allow_pickle=False) as raw:
                sha = str(raw["source_sha"].item())
            if not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Geçersiz kaynak SHA")
            for field in ("source_sha", "source_sha256"):
                if audit.report[video].get(field, sha) != sha:
                    raise ValueError("Kaynak SHA uyuşmuyor")
            values, valid, seconds = cache.read(video, sha)
            features[video] = ((values, valid), file_sha(path), seconds)
        except Exception as exc:
            errors.append(f"{video}: {exc}")
    if errors:
        raise ValueError("MediaPipe kontrolü başarısız\n" + "\n".join(errors))
    # Same ordered training frames and population standard deviation as 02.
    for fold, (train, _) in audit.plans.items():
        saved = read_json(reference / f"fold_{fold}" / "config.json")["feature_scaler"]
        frames = []
        for row in train:
            values, valid = features[row["video_id"]][0]
            frames.append(values[valid])
        x = np.concatenate(frames)
        std = x.std(axis=0)
        if (len(x) != saved["training_valid_frames"] or not np.allclose(x.mean(0), saved["mean"])
                or not np.allclose(np.where(std > 0, std, 1), saved["std"])):
            raise ValueError(f"Fold {fold} eğitim ölçümleri referans scaler ile uyuşmuyor.")
    audit.signature = digest([audit.signature, version, REFERENCE_ID,
                              [(v, data[1]) for v, data in features.items()]])
    print(f"{len(features)} klip hazır. Giriş [B, 100, 3].")
    return audit, None, features, time.perf_counter() - start


def compare(prepared, config, output, reference):
    audit = prepared[0]
    root = output / RUN_ID
    if engine.read_plan(root, config)["data"] != audit.signature:
        raise ValueError("Çalışmanın verisi değişti.")
    engine.check_settings(asdict(settings(reference)), config, reference)
    tables, matrices = {}, {}
    for label, directory in (("mp", root), ("ref", reference)):
        rows, counts = zip(*(fold_result(directory, fold, audit) for fold in FOLD_IDS))
        tables[label] = pd.DataFrame(rows).set_index("fold").add_prefix(label + "_")
        matrices[label] = np.sum(counts, axis=0)
        if matrices[label].sum() != len(audit.eligible):
            raise ValueError("Birleşik doğrulama klip sayısı farklı.")
    paired = tables["mp"].join(tables["ref"], validate="one_to_one")
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        paired["delta_" + field] = paired["mp_" + field] - paired["ref_" + field]
    write_csv(root / "paired_comparison.csv", paired.reset_index().to_dict("records"))
    return paired, matrices


def report(prepared, config, output, reference):
    from IPython.display import display
    import matplotlib.pyplot as plt

    table, matrices = compare(prepared, config, output, reference)
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        display(table[[f"{key}_{field}" for key in ("mp", "ref", "delta")]].round(4))
    for key, name in (("mp", "MediaPipe Only"), ("ref", "02 referans")):
        f1 = table[key + "_macro_f1"]
        print(f"{name} · Macro F1 {f1.mean():.4f} ± {f1.std(ddof=1):.4f}")
        classes = ["Uyanık", "Uykulu"]
        display(pd.DataFrame(matrices[key], index=pd.Index(classes, name="Gerçek"),
                             columns=pd.Index(classes, name="Tahmin")))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for fold, ax in zip(FOLD_IDS, axes.flat):
        history = pd.read_csv(output / RUN_ID / f"fold_{fold}" / "training_history.csv")
        ax.plot(history.epoch, history.train_loss, label="Eğitim")
        ax.plot(history.epoch, history.val_loss, label="Doğrulama")
        ax.axvline(table.loc[fold, "mp_best_epoch"], ls="--", color="grey", label="En iyi Macro F1")
        ax.set(title=f"MediaPipe Only · Fold {fold}", xlabel="Epoch", ylabel="BCE kaybı")
        ax.legend()
    plt.show()
    plt.close(fig)

