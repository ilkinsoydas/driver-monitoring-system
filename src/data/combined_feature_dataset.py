from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.data.feature_dataset import FeatureDataset
from src.data.mediapipe_dataset import MediaPipeFeatureDataset


def resolve_variant(root, directory, stored, video):
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"{video}: invalid feature_path={stored!r}")
    path = (root / stored).resolve()
    if not path.is_relative_to(directory) or path.suffix != ".npy":
        raise ValueError(f"{video}: invalid variant {stored!r} -> {path}; expected NPY under {directory}")
    if not path.is_file():
        raise FileNotFoundError(f"{video}: missing variant {stored!r} -> {path}; project_root={root}")
    return path


class CombinedFeatureDataset(Dataset):

    def __init__(
        self,
        split: str,
        fold: int,
        project_root: str | Path = ".",
        frame_stride: int = 1,
        use_temporal_features: bool = False,
        augmented_features: bool = False,
    ) -> None:

        root = Path(project_root).resolve()

        self.cnn_dataset = FeatureDataset(
            split=split,
            fold=fold,
            project_root=root,
            frame_stride=frame_stride,
        )

        self.mp_dataset = MediaPipeFeatureDataset(
            split=split,
            fold=fold,
            project_root=root,
            frame_stride=frame_stride,
            use_temporal_features=use_temporal_features,
        )

        manifest = pd.read_csv(
            root / "data/metadata/efficientnet_b0_features.csv",
            sep=";",
            encoding="utf-8-sig",
        )

        path_to_video = {
            (root / feature_path).resolve(): video_path
            for feature_path, video_path in zip(
                manifest["feature_path"],
                manifest["video_path"],
            )
        }

        mp_indices = {
            video_id: index
            for index, (video_id, _) in enumerate(
                self.mp_dataset.samples
            )
        }

        self.pairs = []
        self.driver_ids = self.cnn_dataset.driver_ids

        cnn_video_ids = set()

        for cnn_index, (path, cnn_label) in enumerate(
            self.cnn_dataset.samples
        ):
            video_id = path_to_video[Path(path).resolve()]

            if video_id in cnn_video_ids:
                raise ValueError(f"Tekrarlanan video: {video_id}")

            cnn_video_ids.add(video_id)

            if video_id not in mp_indices:
                raise ValueError(f"MediaPipe kaydı eksik: {video_id}")

            mp_index = mp_indices[video_id]
            _, mp_label = self.mp_dataset.samples[mp_index]

            if cnn_label != mp_label:
                raise ValueError(f"Sınıf uyuşmazlığı: {video_id}")

            if self.driver_ids[cnn_index] != self.mp_dataset.driver_ids[mp_index]:
                raise ValueError(f"Sürücü uyuşmazlığı: {video_id}")

            self.pairs.append((cnn_index, mp_index))

        if (
            cnn_video_ids != set(mp_indices)
            or len(mp_indices) != len(self.mp_dataset)
        ):
            raise ValueError("Video kayıtları birebir eşleşmiyor.")

        self.variants = {}
        if augmented_features and split == "train":
            directory = (root / "data/features/efficientnet_b0_augmented").resolve()
            variants = pd.read_csv(directory / "manifest.csv")
            variants = variants.loc[variants.video_path.isin(cnn_video_ids)]
            if variants.duplicated(["video_path", "augmentation_id"]).any() or variants.feature_path.duplicated().any():
                raise ValueError("Duplicate augmentation record")
            original = manifest.set_index("video_path")
            for video, group in variants.groupby("video_path"):
                row = original.loc[video]
                if any(not group[col].eq(row[col]).all() for col in ("fold", "class", "driver_id", "split")):
                    raise ValueError(f"Variant metadata mismatch: {video}")
                paths = [resolve_variant(root, directory, path, video)
                         for path in group.sort_values("augmentation_id").feature_path]
                self.variants[video] = [root / row.feature_path, *paths]
            if set(self.variants) != cnn_video_ids or variants.groupby("video_path").augmentation_id.nunique().nunique() != 1:
                raise ValueError("Incomplete training variants")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:

        cnn_index, mp_index = self.pairs[index]

        if self.variants:
            video, label = self.mp_dataset.samples[mp_index]
            paths = self.variants[video]
            path = paths[torch.randint(len(paths), ()).item()]
            cnn_features = self.cnn_dataset.load_features(path)
        else:
            cnn_features, label = self.cnn_dataset[cnn_index]
        mp_features, _ = self.mp_dataset[mp_index]

        if cnn_features.shape[0] != mp_features.shape[0]:
            raise ValueError("Kare sayıları eşleşmiyor.")

        features = torch.cat(
            [cnn_features, mp_features],
            dim=-1,
        )

        if not torch.isfinite(features).all():
            raise ValueError("Geçersiz özellik değerleri.")

        return features, label

    def get_sampling_weights(self) -> torch.Tensor:
        return self.cnn_dataset.get_sampling_weights()


def create_combined_feature_dataloader(
    split: str,
    fold: int,
    batch_size: int = 16,
    num_workers: int = 0,
    project_root: str | Path = ".",
    driver_balanced_sampling: bool = False,
    frame_stride: int = 1,
    use_temporal_features: bool = False,
    augmented_features: bool = False,
) -> DataLoader:

    dataset = CombinedFeatureDataset(
        split=split,
        fold=fold,
        project_root=project_root,
        frame_stride=frame_stride,
        use_temporal_features=use_temporal_features,
        augmented_features=augmented_features,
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