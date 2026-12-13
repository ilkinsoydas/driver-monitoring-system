import numpy as np
import pandas as pd
import torch

from src.data.combined_feature_dataset import create_combined_feature_dataloader
from src.features.augmented_features import AugmentationConfig, MANIFEST, augment, parameters
from src.models.cnn_tcn.model import CNNTCN


def test_clip_transform():
    config = AugmentationConfig(blur_probability=1)
    params = parameters(config, "video", 1)
    assert params == parameters(config, "video", 1)
    assert params != parameters(config, "video", 2)
    frames = torch.rand(4, 3, 16, 16)
    transformed = augment(frames, **params)
    for i, frame in enumerate(frames):
        torch.testing.assert_close(transformed[i], augment(frame, **params))


def test_fold_sampling_and_fusion(tmp_path, monkeypatch):
    metadata = tmp_path / "data/metadata"
    metadata.mkdir(parents=True)
    (tmp_path / MANIFEST.parent).mkdir(parents=True)
    rows, variants, splits, index = [], [], [], {}
    for fold in range(4):
        video = f"drowsiness/{fold}.mp4"
        path = f"{fold}.npy"
        row = dict(video_path=video, feature_path=path, driver_id=f"S{fold}",
                   fold=fold, split="train_val", **{"class": "drowsiness"})
        rows.append(row)
        index[video] = dict(video_id=video, fold=fold)
        splits.append({"göreli dosya yolu": video, "sınıf": "drowsiness",
                       "driver_id": row["driver_id"], "fold": fold, "split": "train_val"})
        frames = np.arange(100, dtype=np.float32)[:, None] + np.zeros((1, 1280), np.float32)
        np.save(tmp_path / path, frames)
        for aug in (1, 2):
            path = MANIFEST.parent / f"{fold}_{aug}.npy"
            np.save(tmp_path / path, frames + 100 * aug)
            variants.append(dict(row, augmentation_id=aug, feature_path=str(path)))
    pd.DataFrame(rows).to_csv(metadata / "efficientnet_b0_features.csv", sep=";", index=False)
    pd.DataFrame(splits).to_csv(metadata / "data_splits.csv", sep=";", index=False)
    pd.DataFrame(variants).to_csv(tmp_path / MANIFEST, index=False)

    class Reader:
        def __init__(self, root):
            self.index = index

        def fit(self, ids):
            return np.zeros(2), np.ones(2)

        def features(self, video, scaler):
            fold = index[video]["fold"]
            return np.stack([np.arange(100), np.full(100, fold), np.ones(100)], axis=1).astype("float32")

    monkeypatch.setattr("src.data.mediapipe_dataset.MediaPipe", Reader)
    def loader(split):
        return create_combined_feature_dataloader(split, 0, project_root=tmp_path,
            driver_balanced_sampling=True, frame_stride=2, augmented_features=True)

    train, val = loader("train"), loader("validation")
    assert len(train.sampler) == len(train.dataset) == 3
    assert set(train.dataset.driver_ids).isdisjoint(val.dataset.driver_ids)
    assert not val.dataset.variants and len(val.dataset) == 1
    x, y = val.dataset[0]
    assert torch.equal(x[:, 0], torch.arange(0, 100, 2)) and y == 1
    torch.manual_seed(42)
    offsets = set()
    for _ in range(20):
        x, y = train.dataset[0]
        assert x.shape == (50, 1283) and y == 1
        offset = x[:, 0] - x[:, 1280]
        assert offset.unique().numel() == 1 and (x[:, 1281] == 1).all()
        offsets.add(offset[0].item())
    assert offsets == {0, 100, 200}
    model = CNNTCN("combined_projection", tcn_channels=(32,) * 5, cnn_projection_dim=8)
    logits = model(x.unsqueeze(0))
    assert model.input_dim == 40 and logits.shape == (1, 2)
    logits.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_extraction_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.features import augmented_features as af

    metadata = tmp_path / "data/metadata"
    metadata.mkdir(parents=True)
    rows = [dict(video_path=f"{i}.mp4", saved_path=f"{i}.mp4", driver_id=f"S{i}",
                 fold=i, split="train_val", **{"class": "drowsiness"}) for i in range(4)]
    df = pd.DataFrame(rows)
    df.drop(columns="saved_path").to_csv(metadata / "efficientnet_b0_features.csv", sep=";", index=False)
    df[["video_path", "saved_path"]].to_csv(metadata / "preprocessing_results.csv", sep=";", index=False)

    class Clips:
        def __init__(self, split, fold, project_root):
            assert split == "validation"
            self.samples = [SimpleNamespace(path=tmp_path / f"{fold}.mp4", label=1)]

        def __getitem__(self, i):
            return torch.zeros(100, 3, 8, 8), 1

    calls = []
    def extract(*args):
        calls.append(1)
        return np.zeros((100, 1280), dtype=np.float32)

    monkeypatch.setattr(af, "DriverVideoDataset", Clips)
    monkeypatch.setattr(af, "FrozenEfficientNetB0", torch.nn.Identity)
    monkeypatch.setattr(af, "extract_video_features", extract)
    path = af.extract_augmented(tmp_path, "cpu")
    manifest = pd.read_csv(path)
    assert len(calls) == len(manifest) == 8
    (tmp_path / manifest.feature_path.iloc[0]).unlink()
    af.extract_augmented(tmp_path, "cpu")
    assert len(calls) == 9
    pd.testing.assert_frame_equal(manifest, pd.read_csv(path))


def test_variant_under_symlinked_mount(tmp_path):
    import pytest
    from src.data.combined_feature_dataset import resolve_variant

    root = tmp_path / "project"
    root.mkdir()
    volume = tmp_path / "volume"
    volume.mkdir()
    (root / "data").symlink_to(volume, target_is_directory=True)
    directory = (root / MANIFEST.parent).resolve()
    directory.mkdir(parents=True)
    stored = MANIFEST.parent / "variant.npy"
    np.save(root / stored, np.zeros(1))
    assert resolve_variant(root, directory, str(stored), "v") == directory / stored.name
    with pytest.raises(FileNotFoundError):
        resolve_variant(root, directory, str(stored.with_name("missing.npy")), "v")
    (directory / "outside.npy").symlink_to(tmp_path / "outside.npy")
    with pytest.raises(ValueError):
        resolve_variant(root, directory, str(stored.with_name("outside.npy")), "v")
