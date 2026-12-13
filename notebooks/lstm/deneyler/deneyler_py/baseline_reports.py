"""Klip ve sürücü düzeyinde ölçümler, grafikler ve dört fold karşılaştırması."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

from baseline_data import CLASS, FOLD_IDS, LABELS
from baseline_model import MODELS, Config, initialize

NAMES = ["Uyanık", "Uykulu"]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def scores(frame):
    y, p, h = (frame[c] for c in ("true_label", "drowsiness_probability", "predicted_label"))
    tn, fp, fn, tp = metrics.confusion_matrix(y, h, labels=[0, 1]).ravel().tolist()
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both = y.nunique() == 2
    return {
        "accuracy": metrics.accuracy_score(y, h),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, h) if both else None,
        "precision": metrics.precision_score(y, h, zero_division=0),
        "recall": sensitivity, "specificity": specificity,
        "f1": metrics.f1_score(y, h, zero_division=0),
        "macro_f1": metrics.f1_score(y, h, labels=[0, 1], average="macro", zero_division=0),
        "roc_auc": metrics.roc_auc_score(y, p) if both else None,
        "average_precision": metrics.average_precision_score(y, p) if both else None,
        "false_negative_count": fn, "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def history_plots(history, directory):
    frame = pd.DataFrame(history)
    for name, title, columns in [
        ("loss", "Eğitim ve doğrulama kaybı", {"train_loss": "Eğitim", "val_loss": "Doğrulama"}),
        ("accuracy", "Eğitim ve doğrulama doğruluğu", {"train_accuracy": "Eğitim", "val_accuracy": "Doğrulama"}),
        ("f1", "Doğrulama F1 değerleri", {"val_f1": "Uykulu sınıfı F1", "val_macro_f1": "Makro F1"}),
    ]:
        ax = frame.set_index("epoch")[list(columns)].rename(columns=columns).plot(marker="o", title=title)
        ax.set_xlabel("Epok")
        save_figure(ax.figure, directory / f"{name}.png")


def evaluation_plots(frame, distribution, directory):
    y, h, p = (frame[c] for c in ("true_label", "predicted_label", "drowsiness_probability"))
    for normalization, name, title in [
        (None, "confusion", "Karışıklık matrisi"), ("true", "confusion_normalized", "Satıra göre normalize karışıklık matrisi")
    ]:
        view = metrics.ConfusionMatrixDisplay.from_predictions(y, h, labels=[0, 1], display_labels=NAMES,
                                                               normalize=normalization, cmap="Blues")
        view.ax_.set(title=title, xlabel="Tahmin", ylabel="Gerçek")
        save_figure(view.figure_, directory / f"{name}.png")
    for cls, name, title, x, y_axis in [
        (metrics.RocCurveDisplay, "roc", "ROC eğrisi", "Yanlış pozitif oranı", "Duyarlılık"),
        (metrics.PrecisionRecallDisplay, "pr", "Kesinlik–duyarlılık eğrisi", "Duyarlılık", "Kesinlik"),
    ]:
        view = cls.from_predictions(y, p)
        view.ax_.set(title=title, xlabel=x, ylabel=y_axis)
        save_figure(view.figure_, directory / f"{name}.png")
    ax = distribution.set_index("küme")[["not drowsiness", "drowsiness"]].rename(
        columns=dict(zip(["not drowsiness", "drowsiness"], NAMES))
    ).plot.bar(title="Kalite filtresi sonrası sınıf dağılımı", rot=0)
    ax.set(xlabel="Küme", ylabel="Video sayısı")
    save_figure(ax.figure, directory / "class_distribution.png")
    fig, ax = plt.subplots()
    for label, name in enumerate(NAMES):
        ax.hist(p[y == label], bins=np.linspace(0, 1, 21), label=name, alpha=.65)
    ax.legend()
    ax.set(title="Uykululuk olasılığının dağılımı", xlabel="Tahmin olasılığı", ylabel="Video sayısı")
    save_figure(fig, directory / "probabilities.png")


def finalize_reports(frame, split, directory, distribution, extra):
    figures = directory / "figures" / split
    figures.mkdir(parents=True, exist_ok=True)
    result = scores(frame) | extra
    frame.to_csv(directory / f"{split}_predictions.csv", index=False)
    write_json(directory / f"{split}_metrics.json", result)
    report = metrics.classification_report(frame.true_label, frame.predicted_label,
                                          labels=[0, 1], target_names=NAMES,
                                          zero_division=0, output_dict=True)
    name = "classification_report.csv" if split == "validation" else "test_classification_report.csv"
    pd.DataFrame(report).T.to_csv(directory / name)
    pd.DataFrame([{"driver_id": driver, "videos": len(group), **scores(group)}
                  for driver, group in frame.groupby("driver_id")]).to_csv(
        directory / f"{split}_per_driver.csv", index=False
    )
    evaluation_plots(frame, distribution, figures)
    return figures


def compare(output, group, audit, protocol):
    output = Path(output)
    location = output / "comparisons" / group
    rows, folds = [], []
    fingerprints = {}
    for model in MODELS:
        runs, predictions = [], []
        for fold in FOLD_IDS:
            folder = output / model / group / f"fold_{fold}"
            if not (folder / "complete.json").is_file():
                continue
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if (config["protocol"], config["data"], config["fold"], config["variant"], config["run_id"]) != (
                protocol, audit.signature, fold, model, group
            ):
                print(f"Uyumsuz deney, tablo dışında: {model} / {fold}")
                continue
            if fold not in fingerprints:
                _, fingerprints[fold] = initialize(model, Config(**protocol["config"]), fold)
            if fingerprints[fold] != config["initial_cnn"]:
                raise ValueError(f"Fold {fold}: CNN başlangıç özetleri farklı.")
            result = json.loads((folder / "validation_metrics.json").read_text(encoding="utf-8"))
            frame = pd.read_csv(folder / "validation_predictions.csv")
            expected = {v for v in audit.eligible if int(audit.rows[v]["fold"]) == fold}
            if frame.video_id.duplicated().any() or set(frame.video_id) != expected:
                raise ValueError(f"Fold {fold} tahmin kapsamı geçersiz: {model}")
            if (not frame.driver_id.eq(frame.video_id.map(lambda v: audit.rows[v]["driver_id"])).all()
                or not frame.true_label.eq(frame.video_id.map(lambda v: LABELS[audit.rows[v][CLASS]])).all()
                or not frame.drowsiness_probability.between(0, 1).all()
                or not frame.predicted_label.eq(
                    frame.drowsiness_probability.ge(protocol["config"]["threshold"]).astype(int)
                ).all()):
                raise ValueError(f"Fold {fold} tahmin kimliği, etiketi veya olasılığı geçersiz: {model}")
            predictions.append(frame.assign(fold=fold))
            runs.append(result)
            folds.append({"model": model, "fold": fold, **result})
        print(f"{model}: {len(runs)}/4 tamamlanmış uyumlu fold")
        if len(runs) != 4:
            continue
        merged = pd.concat(predictions, ignore_index=True)
        if merged.video_id.duplicated().any() or set(merged.video_id) != audit.eligible:
            raise ValueError(f"OOF tahmin seti eksik veya tekrarlı: {model}")
        location.mkdir(parents=True, exist_ok=True)
        merged.to_csv(location / f"{model}_oof_predictions.csv", index=False)
        oof = scores(merged)
        write_json(location / f"{model}_oof_metrics.json", oof)
        measurements = pd.DataFrame(runs)
        row = {"model": model, **oof, "validation_macro_f1_mean": measurements.macro_f1.mean(),
               "validation_macro_f1_std": measurements.macro_f1.std(ddof=1),
               "best_epoch": "/".join(str(r["best_epoch"]) for r in runs),
               "total_training_seconds": measurements.training_seconds.sum(),
               "total_parameters": runs[0]["total_parameters"], "trainable_parameters": runs[0]["trainable_parameters"]}
        for col in ("peak_gpu_mib", "cnn_ms", "lstm_ms", "temporal_ms", "full_ms", "read_ms"):
            values = pd.to_numeric(measurements[col]).dropna()
            row[col] = (values.max() if col == "peak_gpu_mib" else values.mean()) if len(values) else None
        rows.append(row)
    if folds:
        location.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(folds).to_csv(location / "fold_results.csv", index=False)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).sort_values("validation_macro_f1_mean", ascending=False)
    table.to_csv(location / "baseline_comparison.csv", index=False)
    ax = table.set_index("model")["validation_macro_f1_mean"].plot.bar(
        yerr=table.validation_macro_f1_std.to_numpy(), rot=15,
        title="Dört fold doğrulama Makro F1 ortalaması", ylim=(0, 1.15), capsize=4
    )
    ax.set(xlabel="Model", ylabel="Makro F1")
    save_figure(ax.figure, location / "baseline_comparison.png")
    ax = table.set_index("model")[["cnn_ms", "lstm_ms", "temporal_ms", "full_ms", "read_ms"]].rename(
        columns={"cnn_ms": "CNN", "lstm_ms": "LSTM", "temporal_ms": "Temporal başlık",
                 "full_ms": "Tam model", "read_ms": "Video okuma"}
    ).plot.bar(rot=15, title="Klip başına ortalama çıkarım süreleri")
    ax.set(xlabel="Model", ylabel="Süre (ms)")
    save_figure(ax.figure, location / "inference_comparison.png")
    best = table.loc[table.validation_macro_f1_mean == table.validation_macro_f1_mean.max(), "model"]
    print("En yüksek ortalama doğrulama Makro F1:", ", ".join(best))
    return table

