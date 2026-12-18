from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.features.mp_features import MediaPipe
from src.features.mediapipe_temporal import TemporalFeatureScaler


class MediaPipeFeatureDataset(Dataset):
    LABELS = {"not drowsiness": 0, "drowsiness": 1}

    def __init__(
        self,
        split: str,
        fold: int,
        project_root: str | Path = ".",
        mediapipe_dir: str | Path = "data/features/mediapipe",
        splits_csv: str | Path = "data/metadata/data_splits.csv",
        frame_stride: int = 1,
        use_temporal_features: bool = False,
    ) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split: train veya validation olmalı.")
        if isinstance(fold, bool) or fold not in range(4):
            raise ValueError("fold: 0–3 arasında olmalı.")
        if (
            isinstance(frame_stride, bool)
            or not isinstance(frame_stride, int)
            or frame_stride < 1
        ):
            raise ValueError("frame_stride pozitif bir tam sayı olmalı.")

        root = Path(project_root).resolve()
        self.reader = MediaPipe(root / mediapipe_dir)
        self.frame_stride = frame_stride
        self.use_temporal_features = use_temporal_features

        metadata = pd.read_csv(
            root / splits_csv, sep=";", encoding="utf-8-sig"
        ).rename(columns={
            "göreli dosya yolu": "video_id",
            "sınıf": "class",
        })
        index = pd.DataFrame(self.reader.index.values())[
            ["video_id", "fold"]
        ].rename(columns={"fold": "mp_fold"})

        records = index.merge(
            metadata[["video_id", "class", "driver_id", "split", "fold"]],
            on="video_id", how="left", validate="one_to_one",
        )
        if records.isna().any().any():
            raise ValueError("Eksik MediaPipe–metadata eşleşmesi.")
        if not pd.to_numeric(records["mp_fold"]).eq(records["fold"]).all():
            raise ValueError("MediaPipe ve metadata fold bilgileri uyuşmuyor.")

        development = records.loc[records["split"].eq("train_val")].copy()
        if not development["fold"].isin(range(4)).all():
            raise ValueError("Geçersiz geliştirme fold bilgisi.")
        if not development["class"].isin(self.LABELS).all():
            raise ValueError("Bilinmeyen sınıf etiketi.")
        if (development.groupby("driver_id")["fold"].nunique() > 1).any():
            raise ValueError("Aynı sürücü birden fazla fold'da.")

        train = development.loc[development["fold"].ne(fold)]
        validation = development.loc[development["fold"].eq(fold)]
        if train.empty or validation.empty:
            raise ValueError("Train veya validation kümesi boş.")

        if self.use_temporal_features:

            train_samples = [
                (video_id, self.LABELS[class_name])
                for video_id, class_name in zip(
                    train["video_id"],
                    train["class"],
                )
            ]

            self.scaler = TemporalFeatureScaler().fit(
                self.reader,
                train_samples,
            )

        else:
            self.scaler = self.reader.fit(
                sorted(train["video_id"])
            )

            if not all(
                np.isfinite(value).all()
                for value in self.scaler
            ):
                raise ValueError(
                    "Standardizasyon parametreleri sonlu değil."
                )

        selected = train if split == "train" else validation
        self.samples = [
            (video_id, self.LABELS[class_name])
            for video_id, class_name in zip(
                selected["video_id"],
                selected["class"],
            )
        ]
        self.driver_ids = selected["driver_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:

        video_id, label = self.samples[index]

        if self.use_temporal_features:
            values, valid = self.reader.raw(video_id)
            features = self.scaler.transform(values, valid)

        else:
            features = self.reader.features(
                video_id,
                self.scaler,
            )

        features = features[::self.frame_stride]

        return torch.from_numpy(features), label

    def get_sampling_weights(self) -> torch.Tensor:
        groups = [
            (driver, label)
            for driver, (_, label) in zip(self.driver_ids, self.samples)
        ]
        counts = Counter(groups)
        return torch.tensor(
            [1.0 / counts[group] for group in groups],
            dtype=torch.double,
        )


def create_mediapipe_dataloader(
    split: str,
    fold: int,
    batch_size: int = 16,
    num_workers: int = 0,
    project_root: str | Path = ".",
    mediapipe_dir: str | Path = "data/features/mediapipe",
    splits_csv: str | Path = "data/metadata/data_splits.csv",
    driver_balanced_sampling: bool = False,
    frame_stride: int = 1,
    use_temporal_features: bool = False,
) -> DataLoader:
    dataset = MediaPipeFeatureDataset(
        split=split,
        fold=fold,
        project_root=project_root,
        mediapipe_dir=mediapipe_dir,
        splits_csv=splits_csv,
        frame_stride=frame_stride,
        use_temporal_features=use_temporal_features,
    )

    sampler = None
    if split == "train" and driver_balanced_sampling:
        sampler = WeightedRandomSampler(
            dataset.get_sampling_weights(),
            num_samples=len(dataset),
            replacement=True,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=(split == "train" and sampler is None),
        sampler=sampler,
    )