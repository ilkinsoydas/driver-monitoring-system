from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from torch.utils.data import DataLoader
from collections import Counter
from torch.utils.data import WeightedRandomSampler


class FeatureDataset(Dataset):
    LABELS = {"not drowsiness": 0, "drowsiness": 1}

    def __init__(
        self,
        split: str,
        fold: int,
        project_root: str | Path = ".",
        manifest_path: str | Path = "data/metadata/efficientnet_b0_features.csv",
        temporal_centering: bool = False,
        frame_stride: int = 1,
    ) -> None:
        if (
            isinstance(frame_stride, bool)
            or not isinstance(frame_stride, int)
            or frame_stride < 1
        ):
            raise ValueError("frame_stride pozitif bir tam sayı olmalı.")

        self.frame_stride = frame_stride
        if split not in {"train", "validation"}:
            raise ValueError("split, 'train' veya 'validation' olmalı.")
        if fold not in range(4):
            raise ValueError("fold, 0–3 arasında olmalı.")
        
        self.temporal_centering = temporal_centering

        self.root = Path(project_root).resolve()
        manifest = pd.read_csv(
            self.root / manifest_path, sep=";", encoding="utf-8-sig"
        )

        required = {"video_path", "feature_path", "class", "fold", "split", "driver_id"}
        if not required.issubset(manifest.columns):
            raise ValueError("Manifestte gerekli sütunlar eksik.")

        development = manifest.loc[manifest["split"] == "train_val"].copy()

        if development["video_path"].isna().any() or development["video_path"].duplicated().any():
            raise ValueError("Eksik veya tekrarlanan video yolu.")
        if not development["fold"].isin(range(4)).all():
            raise ValueError("Manifestte geçersiz fold değeri.")

        mask = development["fold"].eq(fold)
        selected = development.loc[mask if split == "validation" else ~mask]

        if selected.empty:
            raise ValueError("Seçilen ayrımda örnek bulunamadı.")

        self.samples = []
        self.driver_ids = []
        for row in selected.itertuples(index=False, name=None):
            record = dict(zip(selected.columns, row))
            feature_path = record["feature_path"]
            label = record["class"]

            if not isinstance(feature_path, str) or not feature_path.strip():
                raise ValueError("Geçersiz özellik dosyası yolu.")
            if label not in self.LABELS:
                raise ValueError(f"Bilinmeyen sınıf: {label}")

            path = (self.root / feature_path).resolve()
            if path.suffix != ".npy":
                raise ValueError(f"NPY dosyası bekleniyor: {path}")
            if not path.is_file():
                raise FileNotFoundError(path)

            driver_id = record["driver_id"]

            if pd.isna(driver_id) or not str(driver_id).strip():
                raise ValueError("Geçersiz sürücü kimliği.")

            self.samples.append((path, self.LABELS[label]))
            self.driver_ids.append(str(driver_id))
    
    def get_sampling_weights(self) -> torch.Tensor:
        groups = [
            (driver_id, label)
            for driver_id, (_, label)
            in zip(self.driver_ids, self.samples)
        ]

        group_counts = Counter(groups)

        weights = [
            1.0 / group_counts[group]
            for group in groups
        ]

        return torch.tensor(weights, dtype=torch.double)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        return self.load_features(path), label

    def load_features(self, path: Path) -> torch.Tensor:
        features = np.load(path, allow_pickle=False)

        if features.shape != (100, 1280):
            raise ValueError(f"Geçersiz özellik boyutu {features.shape}: {path}")

        if features.dtype != np.float32:
            raise ValueError(f"float32 bekleniyor, gelen {features.dtype}: {path}")

        if not np.isfinite(features).all():
            raise ValueError(f"NaN veya Inf içeren özellikler: {path}")

        features = features[::self.frame_stride]
        
        if self.temporal_centering:
            features = features - features.mean(axis=0, keepdims=True)

        return torch.from_numpy(features)
    
def create_feature_dataloader(
    split: str,
    fold: int,
    batch_size: int = 16,
    num_workers: int = 0,
    project_root: str | Path = ".",
    manifest_path: str | Path = "data/metadata/efficientnet_b0_features.csv",
    temporal_centering: bool = False,
    driver_balanced_sampling: bool = False,
    frame_stride: int = 1,
) -> DataLoader:
    dataset = FeatureDataset(
        split=split,
        fold=fold,
        project_root=project_root,
        manifest_path=manifest_path,
        temporal_centering=temporal_centering,
        frame_stride=frame_stride,
    )

    sampler = None

    if split == "train" and driver_balanced_sampling:
        sampler = WeightedRandomSampler(
            weights=dataset.get_sampling_weights(),
            num_samples=len(dataset),
            replacement=True,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
    )

