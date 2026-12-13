"""Causal blink completions from cached, unscaled EAR. No video input to training."""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import efficientnet_mediapipe as engine
import mediapipe_only as previous
import mediapipe_durations as timing
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

RUN_ID = "mediapipe_blink_stacked_lstm_h64_allfolds_v1"


def blink_counts(ear, valid, times, dt, window, close, reopen, max_closed):
    """Return counts in (t-window,t] and flags on the reopening samples."""
    ear, valid, times = np.asarray(ear), np.asarray(valid, bool), np.asarray(times, float)
    if (ear.ndim != 1 or ear.shape != valid.shape or times.shape != ear.shape
            or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)
            or not np.isfinite([dt, window, close, reopen, max_closed]).all()
            or not 0 <= close < reopen or min(dt, window, max_closed) <= 0):
        raise ValueError("Geçersiz EAR dizisi, zaman veya kırpma ayarı.")
    counts = np.zeros(len(ear), dtype=np.float32)
    events = np.zeros(len(ear), dtype=bool)
    completed = deque()
    armed = False
    start = None
    for i, t in enumerate(times):
        while completed and t - completed[0] >= window - 1e-9:
            completed.popleft()
        if i and abs(t - times[i-1] - dt) > 1e-7:
            armed, start = False, None
        if not valid[i] or not np.isfinite(ear[i]):
            armed, start = False, None
        elif ear[i] >= reopen:
            if start is not None and t - start <= max_closed + 1e-9:
                events[i] = True
                completed.append(t)
            armed, start = True, None
        elif armed and ear[i] <= close:
            armed, start = False, t
        # In the hysteresis band keep the last state. Completed events age in real time.
        counts[i] = len(completed)
    return counts, events


@dataclass(frozen=True, kw_only=True)
class BlinkConfig(engine.LandmarkConfig):
    expected_width = 4
    input_size: int = 4
    interval_seconds: float
    window_seconds: float
    close_ear: float
    reopen_ear: float
    max_closed_seconds: float

    def __post_init__(self):
        super().__post_init__()
        self.detect([], [])

    def detect(self, ear, valid, times=None):
        if times is None:
            times = np.arange(len(ear)) * self.interval_seconds
        return blink_counts(ear, valid, times, self.interval_seconds, self.window_seconds,
                            self.close_ear, self.reopen_ear, self.max_closed_seconds)

    def extend_sequences(self, train, validation, features):
        for dataset in (train, validation):
            for video, scaled in dataset.landmarks.items():
                raw, valid = features[video][0]
                counts, _ = self.detect(raw[:, 0], valid)
                dataset.landmarks[video] = torch.cat((scaled, torch.from_numpy(counts[:, None])), 1)
        return {"blink_code": file_sha(__file__), "blink_policy": "fixed; (t-window,t]; reopen"}


def settings(reference, *, window_seconds, close_ear, reopen_ear, max_closed_seconds,
             timing_path=timing.TIMING):
    # 08's checks read the four original 07 configs and the processed MP4 timing table.
    base = timing.settings(reference, timing_path=timing_path)
    params = {k: v for k, v in asdict(base).items() if k not in
              ("ear_threshold", "mar_threshold", "input_size")}
    return BlinkConfig(**params, window_seconds=window_seconds, close_ear=close_ear,
                       reopen_ear=reopen_ear, max_closed_seconds=max_closed_seconds)


def verify_config(reference, config, timing_path):
    expected = settings(reference, window_seconds=config.window_seconds, close_ear=config.close_ear,
                        reopen_ear=config.reopen_ear, max_closed_seconds=config.max_closed_seconds,
                        timing_path=timing_path)
    engine.check_settings(asdict(expected), config, reference)


def prepare(metadata, cache_root, version, reference, config, timing_path=timing.TIMING):
    start = time.perf_counter()
    verify_config(reference, config, timing_path)
    audit = engine.SplitAudit(metadata)
    for fold in FOLD_IDS:
        previous.fold_result(reference, fold, audit)
    records = previous.read_json(timing_path)
    if records.keys() != audit.eligible:
        raise ValueError(f"Video kapsamı farklı: {records.keys() ^ audit.eligible}")
    cache = FeatureCache.open(cache_root, version)
    features, errors = {}, []
    for video in tqdm(sorted(audit.eligible), desc="MediaPipe ve zaman kontrolü"):
        try:
            path, meta = cache.path(video), records[video]
            with np.load(path, allow_pickle=False) as z:
                dt = timing.check_timing(video, meta, z["time_s"], z["frame"],
                                         z["source_sha"].item(), cache.spec["recipe"]["fps"])
            if dt != config.interval_seconds:
                raise ValueError("Örnekleme aralığı farklı.")
            raw, valid, seconds = cache.read(video, meta["source_sha"])
            features[video] = ((raw, valid), file_sha(path), seconds)
        except Exception as exc:
            errors.append(f"{video}: {exc}")
    if errors:
        raise ValueError("Klip kontrolü başarısız\n" + "\n".join(errors))
    original = digest([audit.signature, version, previous.REFERENCE_ID,
                       [(v, data[1]) for v, data in features.items()]])
    for fold in FOLD_IDS:
        saved = previous.read_json(reference / f"fold_{fold}" / "config.json")
        if saved["data"] != original:
            raise ValueError(f"Fold {fold}: 07 cache veya metadata özeti uyuşmuyor.")
        print(f"Fold {fold} eğitim ve doğrulama eşleşti:", *map(len, audit.plans[fold]))
    audit.signature = digest([original, records, previous.RUN_ID, RUN_ID])
    print(f"{len(features)} klip · {config.interval_seconds:g} sn/kare · [B,100,4]")
    return audit, None, features, time.perf_counter() - start


def synthetic_checks():
    def check(values, indices, times=None):
        t = np.arange(len(values)) / 10 if times is None else times
        counts, events = blink_counts(values, np.isfinite(values), t, .1, 2., .2, .24, .4)
        np.testing.assert_array_equal(np.flatnonzero(events), indices)
        return counts

    o, c = .32, .12
    np.testing.assert_array_equal(check([o,c,o], [2]), [0,0,1])
    np.testing.assert_array_equal(check([o,c,o,c,o], [2,4]), [0,0,1,1,2])
    check([o]+[c]*5+[o], [])
    check([o]+[c]*4+[o], [5])
    check([c,o,o,c], [])
    check([o,c,np.nan,c,o], [])
    check([o,c,o], [], [0,.1,.4])
    check([o,.2,.22,.24], [3])
    np.testing.assert_array_equal(check([o,c,o]+[o]*20, [2])[-2:], [1,0])
    np.testing.assert_array_equal(check([o,c,o,np.nan,o], [2]), [0,0,1,1,1])
    print("Sentetik kırpma ve pencere kontrolleri geçti.")


def compare(prepared, config, output, reference, timing_path=timing.TIMING):
    verify_config(reference, config, timing_path)
    audit = prepared[0]
    root = output / RUN_ID
    if engine.read_plan(root, config)["data"] != audit.signature:
        raise ValueError("09 veri özeti farklı.")
    matrices, tables = {}, {}
    for label, folder in (("07", reference), ("09", root)):
        rows, cms = zip(*(previous.fold_result(folder, f, audit) for f in FOLD_IDS))
        matrices[label] = np.sum(cms, axis=0)
        if matrices[label].sum() != len(audit.eligible):
            raise ValueError("Birleşik doğrulama kapsamı eksik.")
        tables[label] = pd.DataFrame(rows).set_index("fold")
    result = tables["09"].join(tables["07"].add_prefix("ref_"), validate="one_to_one")
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        result["delta_" + field] = result[field] - result["ref_" + field]
    result["mean_epoch_seconds"] = [
        pd.read_csv(root / f"fold_{f}" / "training_history.csv").seconds.mean() for f in result.index]
    write_csv(root / "fold_results.csv", result.reset_index().to_dict("records"))
    return result, matrices


def report(prepared, config, output, reference):
    from IPython.display import display
    table, matrices = compare(prepared, config, output, reference)
    for field in ("macro_f1", "drowsiness_recall", "false_negative_count", "false_positive_count"):
        display(table[["ref_" + field, field, "delta_" + field]].round(4))
    for name, matrix in matrices.items():
        scores = table["ref_macro_f1" if name == "07" else "macro_f1"]
        print(f"{name} · Macro F1 {scores.mean():.4f} ± {scores.std(ddof=1):.4f}")
        labels = ["Uyanık", "Uykulu"]
        display(pd.DataFrame(matrix, index=pd.Index(labels, name="Gerçek"),
                             columns=pd.Index(labels, name="Tahmin")))
    print(output / RUN_ID / "fold_results.csv")



def plot_examples(series, config):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(series), 1, squeeze=False, figsize=(12, 2.7*len(series)),
                             layout="constrained")
    for ax, (video, (ear, valid, times)) in zip(axes[:, 0], series.items()):
        counts, events = config.detect(ear, valid, times)
        ax.plot(times, np.where(valid, ear, np.nan), color="#18466a", lw=1.5, label="Ham EAR")
        ax.axhline(config.close_ear, ls="--", color="#b04335", label="Kapanma")
        ax.axhline(config.reopen_ear, ls=":", color="#008465", label="Açılma")
        ax.scatter(times[events], ear[events], s=64, color="#e98219", edgecolor="white",
                   zorder=4, label="Tamamlanan kırpma")
        ax.scatter(times[~valid], np.zeros((~valid).sum()), color="gray", marker="x", label="Geçersiz")
        ax.set(title=f"{video}  ·  {events.sum()} tamamlanan olay", ylabel="EAR", xlim=(0, times[-1]))
        ax.grid(axis="x", alpha=.2)
        right = ax.twinx()
        right.step(times, counts, where="post", alpha=.45, color="#8047ac", lw=1.2)
        right.set(ylabel=f"Son {config.window_seconds:g} sn · adet", ylim=(-.1, max(2, counts.max()+.5)))
        right.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0, 0].legend(ncol=5, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.36))
    axes[-1, 0].set_xlabel("Klip zamanı (sn)")
    return fig


def examples(prepared, config, videos):
    import matplotlib.pyplot as plt
    series = {}
    for video in videos:
        raw, valid = prepared[2][video][0]
        series[video] = raw[:, 0], valid, np.arange(len(raw))*config.interval_seconds
    fig = plot_examples(series, config)
    plt.show()
    plt.close(fig)


def review_video(prepared, config, video, raw_root):
    """Optional visual audit of the original first ten seconds. No feature extraction."""
    import cv2
    import ipywidgets as widgets
    from IPython.display import display

    raw, valid = prepared[2][video][0]
    counts, events = config.detect(raw[:, 0], valid)
    path = Path(raw_root) / video
    if not path.is_file():
        print(f"İsteğe bağlı kontrol için orijinal videoyu buraya koy: {path}")
        return
    capture = cv2.VideoCapture(str(path))
    images = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 1/config.interval_seconds + 1e-6:
            raise ValueError("Daha yüksek FPS’li orijinal video gerekli.")
        # Same nearest-frame rule as src/preprocessing/frame_sampling.py.
        indices = np.floor(np.arange(len(raw))*config.interval_seconds*fps + .5).astype(int)
        for _ in range(round(len(raw)*config.interval_seconds*fps)):
            ok, frame = capture.read()
            if not ok:
                break
            scale = min(1., 800/frame.shape[1])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Önizleme karesi oluşturulamadı.")
            images.append(jpeg.tobytes())
    finally:
        capture.release()
    if len(images) <= indices[-1]:
        raise ValueError(f"Orijinal klip beklenenden kısa: {video}")
    print(f"{video} · kaynak {fps:g} FPS · cache {1/config.interval_seconds:g} Hz")
    print("Tespit edilen açılma anları (sn)", np.round(np.flatnonzero(events)*config.interval_seconds, 3))
    image, status = widgets.Image(format="jpeg"), widgets.HTML()
    slider = widgets.IntSlider(min=0, max=len(images)-1, description="Kare")
    play = widgets.Play(min=0, max=slider.max, interval=round(4000/fps))
    widgets.jslink((play, "value"), (slider, "value"))

    def render(change):
        k = change["new"]
        i = int(np.searchsorted(indices, k, side="right") - 1)
        sampled = indices[i] == k
        tag = "Örneklenen kare" if sampled else "Ara kare · modele girmedi"
        ear = f"{raw[i,0]:.3f}" if valid[i] else "geçersiz"
        event = " · KIRPMA TAMAMLANDI" if sampled and events[i] else ""
        status.value = (f"<b>{k/fps:.3f} sn · {tag}{event}</b><br>"
                        f"Son örnek {i} · EAR {ear} · pencere sayısı {int(counts[i])}")
        image.value = images[k]

    slider.observe(render, names="value")
    render({"new": 0})
    display(widgets.VBox([widgets.HBox([play, slider]), status, image]))
