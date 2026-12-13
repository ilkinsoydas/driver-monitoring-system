"""Ortak yükleyiciyi kullanarak veri bütünlüğünü ve örnek sırasını doğrula."""
import csv
import hashlib
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.driver_dataset import DriverVideoDataset, create_video_dataloader

FOLD_IDS = (0, 1, 2, 3)
VIDEO = "göreli dosya yolu"
CLASS = "sınıf"
GROUP = "önerilen çekim grubu"
LABELS = {"not drowsiness": 0, "drowsiness": 1}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def records(path, key, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if not {key, *columns}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Eksik CSV sütunları: {path}")
        result = {}
        for row in reader:
            if None in row or None in row.values() or not row[key] or row[key] in result:
                raise ValueError(f"Geçersiz veya tekrarlı kayıt: {path}, {row}")
            result[row[key]] = row
    return result


def driver_id(value):
    if not re.fullmatch(r"S[0-9]+", value):
        raise ValueError(f"Geçersiz sürücü kodu: {value!r}")
    code = int(value[1:])
    # 02_driver_mapping.ipynb içinde S11 ve S05 aynı kişi olarak doğrulanır.
    return f"S{5 if code == 11 else code:02d}"


class DataAudit:
    def __init__(self, project_root):
        self.root = Path(project_root).resolve()
        self.metadata = self.root / "data/metadata"
        self.processed = (self.root / "data/processed/sust-ddd").resolve()
        self.rows = records(self.metadata / "data_splits.csv", VIDEO,
                            [CLASS, "driver_id", "fold", "split"])
        mapping = records(self.metadata / "driver_mapping.csv", VIDEO,
                          [CLASS, "driver_id"])
        if not self.rows or self.rows.keys() != mapping.keys():
            raise ValueError("Split ve sürücü eşleştirme dosyalarının video kümeleri farklı.")
        self.groups = any(GROUP in row for row in (*self.rows.values(), *mapping.values()))
        for video, row in self.rows.items():
            source = mapping[video]
            row["driver_id"] = driver_id(row["driver_id"])
            if row["driver_id"] != driver_id(source["driver_id"]) or (
                row[CLASS] != source[CLASS] or row[CLASS] not in LABELS
            ):
                raise ValueError(f"Sürücü veya etiket uyuşmazlığı: {video}")
            if self.groups:
                group = row.get(GROUP, source.get(GROUP))
                if not group or group != source.get(GROUP, group):
                    raise ValueError(f"Çekim grubu eksik veya farklı: {video}")
                row[GROUP] = group
            fold = int(row["fold"])
            if (row["split"], fold) not in {
                ("test", -1), *(("train_val", n) for n in FOLD_IDS)
            }:
                raise ValueError(f"Geçersiz split/fold: {video}")
        if {int(r["fold"]) for r in self.rows.values()} != {-1, *FOLD_IDS}:
            raise ValueError("Beklenen 0–3 ve -1 fold değerleri bulunamadı.")
        for fold in FOLD_IDS:
            self.partition(fold)
        self.report, self.paths = self.read_report("train_val", check_files=True)
        self.test_report, _ = self.read_report("test", check_files=False)
        self.eligible = {v for v in self.report if v in self.paths}
        video_hashes = []
        for video in self.rows:
            if video in self.paths:
                checksum = hashlib.sha256()
                with self.paths[video].open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                video_hashes.append((video, checksum.hexdigest()))
        self.signature = digest([video_hashes,
                                 self.rows, {
                                     k: {f: x for f, x in r.items() if f != "saved_path"}
                                     for k, r in self.report.items()
                                 }])

    def partition(self, fold):
        parts = {"train": [], "validation": [], "test": []}
        for video, row in self.rows.items():
            split = "test" if row["split"] == "test" else (
                "validation" if int(row["fold"]) == fold else "train"
            )
            parts[split].append(video)
        for left, right in combinations(parts, 2):
            for column in ("driver_id", GROUP) if self.groups else ("driver_id",):
                overlap = {self.rows[v][column] for v in parts[left]} & {
                    self.rows[v][column] for v in parts[right]
                }
                if overlap:
                    raise ValueError(f"Fold {fold}, {left}/{right} {column} kesişimi: {sorted(overlap)}")
        return parts

    def read_report(self, split, check_files):
        name = "preprocessing_test_results.csv" if split == "test" else "preprocessing_results.csv"
        report = records(self.metadata / name, "video_path",
                         ["driver_id", "fold", "class", "saved_path", "quality_status", "error"])
        expected = {v for v, row in self.rows.items() if row["split"] == split}
        if report.keys() != expected:
            raise ValueError(f"{name}: eksik {sorted(expected - report.keys())}, fazla {sorted(report.keys() - expected)}")
        paths = {}
        seen = set()
        for video, item in report.items():
            row = self.rows[video]
            if item["error"]:
                raise ValueError(f"Ön işleme hatası: {video}: {item['error']}")
            if (driver_id(item["driver_id"]), int(item["fold"]), item["class"]) != (
                row["driver_id"], int(row["fold"]), row[CLASS]
            ):
                raise ValueError(f"Ön işleme raporu ile metadata uyuşmuyor: {video}")
            if item["quality_status"] == "problematic":
                continue
            saved = item["saved_path"].replace("\\", "/")
            relative = Path(video)
            suffix = f"data/processed/sust-ddd/{video}"
            if (item["quality_status"] != "passed" or relative.is_absolute()
                or ".." in relative.parts or not (saved == suffix or saved.endswith("/" + suffix))):
                raise ValueError(f"Doğrulanamayan durum veya saved_path: {video}: {item}")
            if check_files:
                path = (self.processed / relative).resolve()
                if not path.is_relative_to(self.processed) or not path.is_file() or path in seen:
                    raise ValueError(f"Eksik, tekrarlı veya kök dışında işlenmiş video: {video}: {path}")
                paths[video] = path
                seen.add(path)
        return report, paths

    def summary(self, fold):
        report = self.report | self.test_report
        for name, videos in self.partition(fold).items():
            eligible = [v for v in videos if report[v]["quality_status"] == "passed"]
            yield {"küme": name, "video": len(eligible), "problematic": len(videos) - len(eligible),
                   "sürücü": len({self.rows[v]["driver_id"] for v in eligible}),
                   **Counter(self.rows[v][CLASS] for v in eligible)}

    def loader(self, split, fold, batch_size, *, num_workers=0):
        if split == "test":
            report, paths = self.read_report("test", check_files=True)
            overlap = set(paths.values()) & set(self.paths.values())
            if overlap:
                raise ValueError(f"Test ve geliştirme kümelerinde ortak işlenmiş dosya: {overlap}")
        else:
            report, paths = self.report, self.paths
        with TemporaryDirectory(prefix="cnn_lstm_") as temp:
            adapted = Path(temp) / "report.csv"
            rewrite = any(
                (self.root / report[v]["saved_path"]).resolve() != p
                for v, p in paths.items()
            )
            if rewrite:
                with adapted.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(next(iter(report.values()))), delimiter=";")
                    writer.writeheader()
                    for v, row in report.items():
                        writer.writerow(row | ({"saved_path": str(paths[v])} if v in paths else {}))
            loader = create_video_dataloader(
                split, **({} if split == "test" else {"fold": fold}),
                batch_size=batch_size, num_workers=num_workers, project_root=self.root,
                **({"report_csv": adapted} if rewrite else {}),
            )
        assert isinstance(loader.dataset, DriverVideoDataset)
        assert isinstance(loader.sampler, RandomSampler if split == "train" else SequentialSampler)
        by_path = {path: v for v, path in paths.items()}
        ordered = []
        for sample in loader.dataset.samples:
            video = by_path[sample.path]
            row = self.rows[video]
            if sample.label != LABELS[row[CLASS]]:
                raise ValueError(f"Dataset etiketi farklı: {video}")
            ordered.append({"video_id": video, "driver_id": row["driver_id"], "true_label": sample.label})
        expected = set(self.partition(fold)[split]) & paths.keys()
        if len(ordered) != len(expected) or {r["video_id"] for r in ordered} != expected:
            raise ValueError(f"Dataset samples ile denetlenen ayrım farklı: {split}")
        if {r["true_label"] for r in ordered} != {0, 1}:
            raise ValueError(f"{split} kümesinde iki sınıf da bulunmalı.")
        return loader, ordered


def checked_batch(clips, labels):
    if (clips.ndim != 5 or clips.shape[1:] != (100, 3, 224, 224)
        or clips.dtype != torch.float32 or labels.shape != (clips.shape[0],)):
        raise ValueError(f"Beklenmeyen batch: {clips.shape}, {clips.dtype}, {labels.shape}")
    low, high = torch.aminmax(clips)
    if not (0 <= low <= high <= 1) or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Klip değeri veya etiket geçersiz.")

