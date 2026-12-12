from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.feature_dataset import create_feature_dataloader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = (
    PROJECT_ROOT / "data/metadata/efficientnet_b0_features.csv"
)

EXPECTED_VALIDATION = [391, 471, 358, 419]
EXPECTED_TOTAL = 1639


def test_manifest():
    manifest = pd.read_csv(
        MANIFEST_PATH, sep=";", encoding="utf-8-sig"
    )

    assert len(manifest) == EXPECTED_TOTAL
    assert manifest["split"].eq("train_val").all()
    assert manifest["video_path"].is_unique
    assert manifest["feature_path"].is_unique
    assert manifest["driver_id"].notna().all()
    assert manifest["fold"].isin(range(4)).all()

    for feature_path in manifest["feature_path"]:
        assert not Path(feature_path).is_absolute()

    print("Manifest kontrolleri geçti.")
    return manifest


def test_feature_files(manifest):
    for feature_path in manifest["feature_path"]:
        path = PROJECT_ROOT / feature_path

        assert path.is_file(), f"Dosya bulunamadı: {path}"

        features = np.load(path, allow_pickle=False)

        assert features.shape == (100, 1280), path
        assert features.dtype == np.float32, path
        assert np.isfinite(features).all(), path

    print("1639 NPY dosyasının tamamı doğrulandı.")


def test_batch(loader):
    features, labels = next(iter(loader))

    assert features.shape == (16, 100, 1280)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()

    assert labels.shape == (16,)
    assert labels.dtype == torch.int64
    assert ((labels == 0) | (labels == 1)).all()


def test_folds(manifest):
    for fold, expected_count in enumerate(EXPECTED_VALIDATION):
        train_loader = create_feature_dataloader(
            "train", fold, project_root=PROJECT_ROOT
        )

        val_loader = create_feature_dataloader(
            "validation", fold, project_root=PROJECT_ROOT
        )

        assert len(val_loader.dataset) == expected_count
        assert len(train_loader.dataset) == EXPECTED_TOTAL - expected_count

        train_paths = {
            path for path, _ in train_loader.dataset.samples
        }

        val_paths = {
            path for path, _ in val_loader.dataset.samples
        }

        assert train_paths.isdisjoint(val_paths)

        train_drivers = set(
            manifest.loc[manifest["fold"] != fold, "driver_id"]
        )

        val_drivers = set(
            manifest.loc[manifest["fold"] == fold, "driver_id"]
        )

        assert train_drivers.isdisjoint(val_drivers)

        assert isinstance(train_loader.sampler, RandomSampler)
        assert isinstance(val_loader.sampler, SequentialSampler)

        test_batch(train_loader)
        test_batch(val_loader)

        print(
            f"Fold {fold}: "
            f"train={len(train_loader.dataset)}, "
            f"validation={len(val_loader.dataset)} | "
            f"Tüm kontroller geçti."
        )


if __name__ == "__main__":
    manifest = test_manifest()
    test_feature_files(manifest)
    test_folds(manifest)

    print("\nTüm testler başarıyla tamamlandı.")