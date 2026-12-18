
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.feature_dataset import FeatureDataset, create_feature_dataloader

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fold", range(4))
@pytest.mark.parametrize("split", ["train", "validation"])
def test_frame_stride(fold, split):
    full = FeatureDataset(split, fold, project_root=ROOT, frame_stride=1)
    sampled = FeatureDataset(split, fold, project_root=ROOT, frame_stride=2)

    assert full.samples == sampled.samples

    for index in {0, len(full) // 2, len(full) - 1}:
        original, label1 = full[index]
        reduced, label2 = sampled[index]

        assert original.shape == (100, 1280)
        assert reduced.shape == (50, 1280)
        assert original.dtype == reduced.dtype == torch.float32
        assert label1 == label2
        torch.testing.assert_close(reduced, original[::2], rtol=0, atol=0)

        # NPY dosyası hâlâ 100 kare içeriyor.
        path, _ = full.samples[index]
        assert np.load(path, allow_pickle=False).shape == (100, 1280)

    for stride, length in [(1, 100), (2, 50)]:
        loader = create_feature_dataloader(
            split, fold, batch_size=4, num_workers=0,
            project_root=ROOT, frame_stride=stride,
        )
        features, labels = next(iter(loader))
        assert features.shape == (4, length, 1280)
        assert labels.shape == (4,)
        assert torch.isfinite(features).all()


@pytest.mark.parametrize("fold", range(4))
@pytest.mark.parametrize("stride", [1, 2])
def test_driver_balanced_stride(fold, stride):
    torch.manual_seed(42)
    loader = create_feature_dataloader(
        "train", fold, batch_size=4, num_workers=0,
        project_root=ROOT, frame_stride=stride,
        driver_balanced_sampling=True,
    )

    assert isinstance(loader.sampler, WeightedRandomSampler)
    assert loader.sampler.replacement

    features, labels = next(iter(loader))
    assert features.shape == (4, 100 // stride, 1280)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert labels.dtype == torch.int64
    assert ((labels == 0) | (labels == 1)).all()


@pytest.mark.parametrize("stride", [0, -1, 1.5, True, "2", None])
def test_invalid_stride(stride):
    with pytest.raises(ValueError):
        FeatureDataset("validation", 0, project_root=ROOT, frame_stride=stride)