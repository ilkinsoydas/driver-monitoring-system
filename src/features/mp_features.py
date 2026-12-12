"""NumPy reader for the extracted MediaPipe sharing ZIP."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

VERSION = "23bb065ee59edd7cd30312bb9c78a2085910d9d9c86383f72275907e5ed6f1a4"
FRAMES = np.arange(100)


def filename(video_id):
    return hashlib.sha256(video_id.encode("utf-8")).hexdigest() + ".npz"


def check_manifest(data):
    spec = json.loads(data)
    if hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() != VERSION:
        raise ValueError("MediaPipe manifest sürümü uyuşmuyor.")


def decode(file, video_id, source_sha=None):
    with np.load(file, allow_pickle=False) as z:
        fields = {"video_id", "frame", "time_s", "ear_mean", "mar", "landmark_ok",
                  "source_sha", "version", "extraction_seconds"}
        if set(z.files) != fields or len(z.files) != len(fields):
            raise ValueError(f"Beklenmeyen NPZ alanları: {video_id}")
        sha = z["source_sha"].item()
        valid = z["landmark_ok"]
        values = np.stack([z["ear_mean"], z["mar"]], axis=1)
        seconds = float(z["extraction_seconds"].item())
        if (z["version"].item() != VERSION or not re.fullmatch("[a-f0-9]{64}", sha)
                or (source_sha is not None and sha != source_sha)
                or not np.array_equal(z["video_id"], np.repeat(video_id, 100))
                or not np.array_equal(z["frame"], FRAMES)
                or not np.array_equal(z["time_s"], FRAMES / 10)
                or valid.dtype != np.bool_ or valid.shape != (100,) or values.shape != (100, 2)
                or not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all()
                or not np.isfinite(seconds) or seconds < 0):
            raise ValueError(f"Kimlik, sürüm, sıra veya ölçüm uyuşmuyor: {video_id}")
        return values, valid, sha


class MediaPipe:
    def __init__(self, root=Path(__file__).parent):
        root = Path(root)
        self.cache = root / "feature_cache" / VERSION
        check_manifest((self.cache / "manifest.json").read_bytes())
        with (root / "index.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.index = {r["video_id"]: r for r in rows}
        if not rows or len(rows) != len(self.index):
            raise ValueError("Boş veya tekrarlı indeks.")

    def raw(self, video_id):
        row = self.index[video_id]
        return decode(self.cache / filename(video_id), video_id, row["source_sha"])[:2]

    def fit(self, train_ids):
        ids = list(train_ids)
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Eğitim kimlikleri boş veya tekrarlı.")
        frames = np.concatenate([x[valid] for x, valid in map(self.raw, ids)])
        if not len(frames):
            raise ValueError("Geçerli eğitim karesi yok.")
        std = frames.std(axis=0)
        return frames.mean(axis=0), np.where(std > 0, std, 1)

    def features(self, video_id, scaler):
        x, valid = self.raw(video_id)
        mean, std = scaler
        out = np.zeros((100, 3), dtype=np.float32)
        out[valid, :2] = (x[valid] - mean) / std
        out[:, 2] = valid
        if not np.isfinite(out).all():
            raise ValueError(f"Sonlu olmayan özellik: {video_id}")
        return out

    def combine(self, video_id, by_id, scaler):
        # by_id[v] = (işlenmiş klibin kare indeksleri, [100,D] model özellikleri)
        frame_ids, other = by_id[video_id]
        if not np.array_equal(frame_ids, FRAMES) or other.ndim != 2 or len(other) != 100:
            raise ValueError(f"Kare sırası veya özellik boyutu uyuşmuyor: {video_id}")
        return np.concatenate([other, self.features(video_id, scaler)], axis=1)

