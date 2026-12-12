# tests/test_mediapipe_dataset.py
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from src.data.mediapipe_dataset import (
    MediaPipeFeatureDataset,
    create_mediapipe_dataloader,
)
from src.features.mp_features import MediaPipe

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fold", range(4))
def test_dataset(fold):
    fit_calls = []
    original_fit = MediaPipe.fit

    def tracked_fit(reader, ids):
        ids = list(ids)
        fit_calls.append(set(ids))
        return original_fit(reader, ids)

    with patch.object(MediaPipe, "fit", tracked_fit):
        train = MediaPipeFeatureDataset("train", fold, project_root=ROOT)
        validation = MediaPipeFeatureDataset("validation", fold, project_root=ROOT)
        sampled = MediaPipeFeatureDataset(
            "validation", fold, project_root=ROOT, frame_stride=2
        )

    train_ids = {video for video, _ in train.samples}
    val_ids = {video for video, _ in validation.samples}
    assert train_ids.isdisjoint(val_ids)
    assert set(train.driver_ids).isdisjoint(validation.driver_ids)
    assert all(ids == train_ids for ids in fit_calls)
    assert len(train) + len(validation) == 1639

    for a, b in zip(train.scaler, validation.scaler):
        np.testing.assert_array_equal(a, b)

    features, label = validation[0]
    reduced, reduced_label = sampled[0]
    assert features.shape == (100, 3)
    assert reduced.shape == (50, 3)
    assert features.dtype == reduced.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert label == reduced_label
    torch.testing.assert_close(reduced, features[::2], rtol=0, atol=0)

    video_id, _ = validation.samples[0]
    raw, valid = validation.reader.raw(video_id)
    mean, std = validation.scaler
    np.testing.assert_allclose(
        features.numpy()[valid, :2],
        ((raw[valid] - mean) / std).astype(np.float32),
    )
    assert (features.numpy()[~valid, :2] == 0).all()
    np.testing.assert_array_equal(features.numpy()[:, 2], valid.astype(np.float32))


@pytest.mark.parametrize("split", ["train", "validation"])
def test_loader(split):
    torch.manual_seed(42)
    loader = create_mediapipe_dataloader(
        split, 0, batch_size=4, project_root=ROOT,
        frame_stride=2, driver_balanced_sampling=True,
    )
    expected_sampler = WeightedRandomSampler if split == "train" else SequentialSampler
    assert isinstance(loader.sampler, expected_sampler)

    if split == "train":
        assert loader.sampler.replacement
        groups = list(zip(
            loader.dataset.driver_ids,
            [label for _, label in loader.dataset.samples],
        ))
        weights = loader.dataset.get_sampling_weights().numpy()
        for group in set(groups):
            assert np.isclose(sum(w for g, w in zip(groups, weights) if g == group), 1)

    features, labels = next(iter(loader))
    assert features.shape == (4, 50, 3)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert labels.dtype == torch.int64
    assert ((labels == 0) | (labels == 1)).all()