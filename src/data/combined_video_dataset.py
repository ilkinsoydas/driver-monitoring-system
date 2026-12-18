from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)

from src.data.driver_dataset import DriverVideoDataset
from src.data.mediapipe_dataset import MediaPipeFeatureDataset


class CombinedVideoDataset(Dataset):

    def __init__(
        self,
        split: str,
        fold: int,
        project_root: str | Path = ".",
        frame_stride: int = 2,
    ) -> None:

        root = Path(project_root).resolve()

        self.frame_stride = frame_stride

        self.video_dataset = DriverVideoDataset(
            split=split,
            fold=fold,
            project_root=root,
        )

        self.mp_dataset = MediaPipeFeatureDataset(
            split=split,
            fold=fold,
            project_root=root,
            frame_stride=frame_stride,
        )

        report = pd.read_csv(
            root / "data/metadata/preprocessing_results.csv",
            sep=";",
            encoding="utf-8-sig",
        )

        report = report.loc[
            report["quality_status"].eq("passed")
        ]

        path_to_video = {
            (root / saved_path).resolve(): video_path
            for saved_path, video_path in zip(
                report["saved_path"],
                report["video_path"],
            )
        }

        video_indices = {
            path_to_video[sample.path.resolve()]: index
            for index, sample in enumerate(
                self.video_dataset.samples
            )
        }

        self.pairs = []
        self.driver_ids = self.mp_dataset.driver_ids

        mp_video_ids = set()

        for mp_index, (video_id, mp_label) in enumerate(
            self.mp_dataset.samples
        ):

            if video_id in mp_video_ids:
                raise ValueError(f"Tekrarlanan video: {video_id}")

            mp_video_ids.add(video_id)

            if video_id not in video_indices:
                raise ValueError(f"Video bulunamadı: {video_id}")

            video_index = video_indices[video_id]

            video_label = self.video_dataset.samples[
                video_index
            ].label

            if video_label != mp_label:
                raise ValueError(f"Etiket uyuşmazlığı: {video_id}")

            self.pairs.append((video_index, mp_index))

        if (
            mp_video_ids != set(video_indices)
            or len(video_indices) != len(self.video_dataset)
        ):
            raise ValueError("Video kayıtları birebir eşleşmiyor.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):

        video_index, mp_index = self.pairs[index]

        clip, label = self.video_dataset[video_index]

        clip = clip[::self.frame_stride].contiguous()

        mp_features, mp_label = self.mp_dataset[mp_index]

        if label != mp_label:
            raise ValueError("Etiket uyuşmazlığı.")

        if clip.shape[0] != mp_features.shape[0]:
            raise ValueError("Kare sayıları uyuşmuyor.")

        return (clip, mp_features), label

    def get_sampling_weights(self) -> torch.Tensor:
        return self.mp_dataset.get_sampling_weights()


def create_combined_video_dataloader(
    split: str,
    fold: int,
    batch_size: int = 2,
    num_workers: int = 2,
    project_root: str | Path = ".",
    driver_balanced_sampling: bool = False,
    frame_stride: int = 2,
) -> DataLoader:

    dataset = CombinedVideoDataset(
        split=split,
        fold=fold,
        project_root=project_root,
        frame_stride=frame_stride,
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