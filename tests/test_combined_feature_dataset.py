from pathlib import Path

import pytest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from src.data.combined_feature_dataset import (
    CombinedFeatureDataset,
    create_combined_feature_dataloader,
)

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_COUNTS = {
    0: (1248, 391),
    1: (1168, 471),
    2: (1281, 358),
    3: (1220, 419),
}


@pytest.mark.parametrize("fold", range(4))
def test_combined_dataset(fold):
    train = CombinedFeatureDataset(
        "train", fold, project_root=ROOT, frame_stride=2
    )

    validation = CombinedFeatureDataset(
        "validation", fold, project_root=ROOT, frame_stride=2
    )

    assert (len(train), len(validation)) == EXPECTED_COUNTS[fold]

    # Sürücü ayrımı
    assert set(train.driver_ids).isdisjoint(validation.driver_ids)

    # Standardizasyon parametreleri
    for a, b in zip(
        train.mp_dataset.scaler,
        validation.mp_dataset.scaler,
    ):
        torch.testing.assert_close(
            torch.as_tensor(a),
            torch.as_tensor(b),
        )

    # Özelliklerin doğru birleştirilmesi
    for dataset in [train, validation]:
        for index in [0, len(dataset) // 2, len(dataset) - 1]:

            features, label = dataset[index]
            cnn_index, mp_index = dataset.pairs[index]

            cnn, cnn_label = dataset.cnn_dataset[cnn_index]
            mp, mp_label = dataset.mp_dataset[mp_index]

            assert features.shape == (50, 1283)
            assert features.dtype == torch.float32
            assert torch.isfinite(features).all()
            assert label == cnn_label == mp_label

            torch.testing.assert_close(
                features[:, :1280], cnn, rtol=0, atol=0
            )

            torch.testing.assert_close(
                features[:, 1280:], mp, rtol=0, atol=0
            )


@pytest.mark.parametrize("split", ["train", "validation"])
def test_combined_loader(split):

    torch.manual_seed(42)

    loader = create_combined_feature_dataloader(
        split=split,
        fold=0,
        batch_size=4,
        project_root=ROOT,
        frame_stride=2,
        driver_balanced_sampling=True,
    )

    expected_sampler = (
        WeightedRandomSampler
        if split == "train"
        else SequentialSampler
    )

    assert isinstance(loader.sampler, expected_sampler)

    if split == "train":
        assert loader.sampler.replacement

        torch.testing.assert_close(
            loader.sampler.weights,
            loader.dataset.cnn_dataset.get_sampling_weights(),
        )

    features, labels = next(iter(loader))

    assert features.shape == (4, 50, 1283)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert labels.dtype == torch.int64
    assert ((labels == 0) | (labels == 1)).all()