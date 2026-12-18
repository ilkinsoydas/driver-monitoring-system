from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import DriverVideoDataset
from src.models.efficientnet_b0 import FrozenEfficientNetB0


@dataclass(frozen=True)
class FeatureExtractionConfig:
    project_root: Path = Path(".")
    splits_csv: Path = Path("data/metadata/data_splits.csv")
    report_csv: Path = Path("data/metadata/preprocessing_results.csv")
    output_dir: Path = Path("data/features/efficientnet_b0")
    manifest_path: Path = Path("data/metadata/efficientnet_b0_features.csv")
    frame_batch_size: int = 16
    split: str = "train_val"
    
@torch.no_grad()
def extract_video_features(
    clip: torch.Tensor,
    model: FrozenEfficientNetB0,
    device: torch.device,
    frame_batch_size: int = 16,
) -> np.ndarray:
    if clip.shape != (100, 3, 224, 224):
        raise ValueError("Video tensörü (100, 3, 224, 224) olmalı.")
    if frame_batch_size < 1:
        raise ValueError("frame_batch_size pozitif olmalı.")

    features = []

    for frames in clip.split(frame_batch_size, dim=0):
        batch = frames.unsqueeze(0).to(device)
        features.append(model(batch).squeeze(0).cpu())

    result = torch.cat(features, dim=0).numpy().astype(np.float32, copy=False)

    if result.shape != (100, 1280) or not np.isfinite(result).all():
        raise ValueError("Özellik matrisi beklenen boyutta değil veya sonlu değil.")

    return result

def save_video_features(
    features: np.ndarray,
    output_path: str | Path,
) -> Path:
    if features.shape != (100, 1280) or features.dtype != np.float32:
        raise ValueError("Özellikler (100, 1280) boyutunda float32 olmalı.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("xb") as file:
        np.save(file, features, allow_pickle=False)

    return output_path

def extract_dataset_features(
    config: FeatureExtractionConfig,
    device: torch.device,
) -> Path:
    root = config.project_root.resolve()
    splits = pd.read_csv(root / config.splits_csv, sep=";", encoding="utf-8-sig")
    report = pd.read_csv(
        root / config.report_csv,
        sep=";", encoding="utf-8-sig", keep_default_na=False,
    )
    if config.split not in {"train_val", "test"}:
        raise ValueError("Geçersiz veri seti bölümü.")

    selected = splits.loc[splits["split"].eq(config.split)]

    metadata = selected.merge(
        report[["video_path", "saved_path"]],
        left_on="göreli dosya yolu",
        right_on="video_path",
        validate="one_to_one",
    )
    lookup = {
        (root / row["saved_path"]).resolve(): row
        for _, row in metadata.iterrows()
        if row["saved_path"]
    }

    jobs = []

    if config.split == "test":

        dataset = DriverVideoDataset(
            "test",
            project_root=root,
            splits_csv=config.splits_csv,
            report_csv=config.report_csv,
        )

        jobs.extend(
            (dataset, index, lookup[sample.path])
            for index, sample in enumerate(dataset.samples)
        )

        expected_count = 418

    else:

        for fold in sorted(selected["fold"].unique()):

            dataset = DriverVideoDataset(
                "validation",
                fold=int(fold),
                project_root=root,
                splits_csv=config.splits_csv,
                report_csv=config.report_csv,
            )

            jobs.extend(
                (dataset, index, lookup[sample.path])
                for index, sample in enumerate(dataset.samples)
            )

        expected_count = 1639

    video_paths = [row["video_path"] for _, _, row in jobs]

    if (
        len(jobs) != expected_count
        or len(set(video_paths)) != expected_count
    ):
        raise ValueError(
            f"{expected_count} benzersiz {config.split} videosu bekleniyor."
        )

    manifest_path = root / config.manifest_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".tmp")

    records = []
    model = None

    for number, (dataset, index, row) in enumerate(jobs, start=1):
        video_path = row["video_path"]
        feature_path = (
            root / config.output_dir / Path(video_path).with_suffix(".npy")
        )

        try:
            if feature_path.exists():
                features = np.load(feature_path, allow_pickle=False)
                status = "Mevcut dosya doğrulandı"
            else:
                if model is None:
                    model = FrozenEfficientNetB0().to(device)

                clip, _ = dataset[index]
                features = extract_video_features(
                    clip, model, device, config.frame_batch_size
                )
                del clip
                status = "Yeni özellik çıkarıldı"

            if (
                features.shape != (100, 1280)
                or features.dtype != np.float32
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Geçersiz özellik matrisi: {feature_path}")

            if not feature_path.exists():
                temporary_path = feature_path.with_name(
                    f"{feature_path.stem}.partial.npy"
                )
                if temporary_path.exists():
                    print(f"Yarım kayıt yeniden oluşturuluyor: {temporary_path}")
                    temporary_path.unlink()

                save_video_features(features, temporary_path)
                temporary_path.replace(feature_path)

            del features

            records.append({
                "video_path": video_path,
                "feature_path": feature_path.relative_to(root).as_posix(),
                "class": row["sınıf"],
                "driver_id": row["driver_id"],
                "fold": -1 if config.split == "test" else int(row["fold"]),
                "split": config.split,
            })
            pd.DataFrame(records).to_csv(
                temporary_manifest,
                sep=";", encoding="utf-8-sig", index=False,
            )
            temporary_manifest.replace(manifest_path)

        except Exception as error:
            raise RuntimeError(
                f"{number}/{len(jobs)} | {video_path}: {error}"
            ) from error

        print(f"{number}/{len(jobs)} | {status} | {video_path}", flush=True)

    return manifest_path

if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    config = FeatureExtractionConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = DriverVideoDataset(
        "validation",
        fold=0,
        project_root=config.project_root,
        splits_csv=config.splits_csv,
        report_csv=config.report_csv,
    )
    clip, label = dataset[0]

    model = FrozenEfficientNetB0().to(device)
    features = extract_video_features(
        clip, model, device, config.frame_batch_size
    )

    assert features.shape == (100, 1280)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()

    with TemporaryDirectory() as directory:
        path = Path(directory) / "features.npy"
        save_video_features(features, path)

        restored = np.load(path, allow_pickle=False)
        assert np.array_equal(features, restored)

        try:
            save_video_features(features, path)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Mevcut dosyanın üzerine yazma engellenmedi.")

        assert np.array_equal(features, np.load(path, allow_pickle=False))

    print("Video:", dataset.samples[0].path)
    print("Device:", device)
    print("Özellik:", features.shape, features.dtype)
    print("Çıkarım, kayıt ve üzerine yazmama kontrolleri geçti.")
    
if __name__ == "__main__":
    config = FeatureExtractionConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    manifest_path = extract_dataset_features(config, device)

    print("Özellik çıkarımı tamamlandı. Manifest:", manifest_path)