"""Read frozen development features while preserving the shared driver folds.

The supplied EfficientNet cache aligned by frame on eight checked clips, but
re-extraction differed by 4.17–5.22% relative L2. Fusion relies on that observed
alignment and on full video IDs because the NPY files lack frame provenance.
"""

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .mediapipe_temporal import TEMPORAL_FEATURES, closure_threshold, temporal_channels

DEFAULT_MANIFEST = "data/metadata/efficientnet_b0_features.csv"
FEATURE_DIMS = {"mediapipe": 3, "efficientnet": 1280, "fusion": 1283}
DEFAULT_MEDIAPIPE_FEATURES = "ear-mar-landmark-ok"
MEDIAPIPE_FEATURE_COLUMNS = {
    DEFAULT_MEDIAPIPE_FEATURES: (0, 1, 2),
    "ear-mar": (0, 1),
    "ear-landmark-ok": (0, 2),
    "ear": (0,),
}
LABELS = {"not drowsiness": 0, "drowsiness": 1}
FRAMES = np.arange(100)


def read_index(path: Path, key: str, delimiter: str) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=delimiter))
    indexed = {row[key]: row for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError(f"Empty index or duplicate {key} in {path}")
    return indexed


@dataclass(frozen=True)
class FeatureSample:
    video_id: str
    label: int
    fold: int
    path: Path
    efficientnet: Path | None = None
    mediapipe: Path | None = None
    source_sha: str | None = None


def read_landmarks(sample: FeatureSample) -> tuple[np.ndarray, np.ndarray]:
    path = sample.mediapipe
    with np.load(path, allow_pickle=False) as data:
        values = np.column_stack((data["ear_mean"], data["mar"]))
        valid = data["landmark_ok"]
        if (
            values.shape != (100, 2) or valid.shape != (100,) or valid.dtype != np.bool_
            or not np.array_equal(data["video_id"], np.repeat(sample.video_id, 100))
            or not np.array_equal(data["frame"], FRAMES)
            or not np.array_equal(data["time_s"], FRAMES / 10)
            or data["source_sha"].item() != sample.source_sha
            or data["version"].item() != path.parent.name
            or not np.isfinite(values[valid]).all()
            or not np.isnan(values[~valid]).all()
        ):
            raise ValueError(f"Invalid MediaPipe clip: {sample.video_id}")
    return values, valid


def relative_ear_measurements(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Replace valid EAR with EAR / P90, preserving MAR and missing observations."""
    relative = values.copy()
    if valid.any():
        ear = values[valid, 0]
        reference = np.percentile(ear, 90)
        relative[valid, 0] = ear / (reference if reference > 1e-8 else 1.0)
    return relative


class FeatureDataset(Dataset[tuple[Tensor, int]]):
    """Use the EfficientNet manifest when mode is omitted, or indexed GRU caches otherwise."""

    LABELS = LABELS

    def __init__(
        self, split: str, fold: int, *args: str | Path,
        mode: str | None = None, project_root: str | Path = ".", manifest_path: str | Path = DEFAULT_MANIFEST,
        mediapipe_features: str = DEFAULT_MEDIAPIPE_FEATURES, temporal_features: tuple[str, ...] = (),
        relative_ear: bool = False, append_relative_ear: bool = False,
        temporal_centering: bool = False, frame_stride: int = 1,
    ) -> None:
        if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
            raise ValueError("frame_stride pozitif bir tam sayı olmalı.")
        # The third positional argument was mode for GRU and project_root for the manifest.
        if args:
            if len(args) == 1 and args[0] in FEATURE_DIMS and mode is None:
                mode = args[0]
            elif len(args) <= 2 and mode is None and project_root == ".":
                project_root = args[0]
                if len(args) == 2:
                    manifest_path = args[1]
            else:
                raise TypeError("Conflicting dataset arguments")
        if mode is not None and (temporal_centering or frame_stride != 1):
            raise ValueError("temporal_centering and frame_stride require the manifest dataset (mode=None)")
        self.temporal_centering = temporal_centering
        self.frame_stride = frame_stride
        if mode is None:
            self.mode = None
            self.feature_dim = FEATURE_DIMS["efficientnet"]
            self._init_manifest(split, fold, project_root, manifest_path)
            return
        if split not in ("train", "validation") or fold not in range(4) or mode not in FEATURE_DIMS:
            raise ValueError("Expected train/validation, fold 0–3, and a supported feature mode")
        if mediapipe_features not in MEDIAPIPE_FEATURE_COLUMNS:
            raise ValueError(f"Unsupported MediaPipe feature selection: {mediapipe_features}")
        if mode != "mediapipe" and mediapipe_features != DEFAULT_MEDIAPIPE_FEATURES:
            raise ValueError("MediaPipe feature selection requires mediapipe mode")
        if temporal_features and (mode != "mediapipe" or mediapipe_features != DEFAULT_MEDIAPIPE_FEATURES):
            raise ValueError("Temporal features require the three-channel MediaPipe reference")
        if len(set(temporal_features)) != len(temporal_features) or any(
            name not in TEMPORAL_FEATURES for name in temporal_features
        ):
            raise ValueError("Expected unique supported temporal features")
        if relative_ear and append_relative_ear:
            raise ValueError("Choose whether to replace or append Relative EAR")
        if (relative_ear or append_relative_ear) and (mode != "mediapipe" or mediapipe_features != DEFAULT_MEDIAPIPE_FEATURES
                             or temporal_features):
            raise ValueError("Relative EAR requires the three-channel MediaPipe reference")
        self.relative_ear = relative_ear
        self.append_relative_ear = append_relative_ear
        self.temporal_columns = tuple(TEMPORAL_FEATURES.index(name) for name in temporal_features)
        self.ear_threshold = None
        self.temporal_scaler = None
        self.mode = mode
        self.mediapipe_columns = MEDIAPIPE_FEATURE_COLUMNS[mediapipe_features]
        self.feature_dim = len(self.mediapipe_columns) if mode == "mediapipe" else FEATURE_DIMS[mode]
        self.feature_dim += len(self.temporal_columns) + int(append_relative_ear)
        root = Path(project_root).resolve()
        metadata = root / "data/metadata"
        splits = read_index(metadata / "data_splits.csv", "göreli dosya yolu", ";")
        report = read_index(metadata / "preprocessing_results.csv", "video_path", ";")
        development = {key: row for key, row in splits.items() if row["split"] == "train_val"}
        if development.keys() != report.keys():
            raise ValueError("Preprocessing report must cover exactly the development split")
        if any(row["error"] or row["quality_status"] not in ("passed", "problematic")
               for row in report.values()):
            raise ValueError("Development preprocessing report contains unresolved failures")
        eligible = {
            key: row for key, row in development.items() if report[key]["quality_status"] == "passed"
        }
        # Check driver and capture group assignments before selecting a fold.
        partitions = {}
        for key, row in splits.items():
            partition = row["split"], row["fold"]
            for column in ("driver_id", "önerilen çekim grubu"):
                value = column, row[column]
                if not value[1] or partitions.setdefault(value, partition) != partition:
                    raise ValueError(f"Invalid {column} assignment for {key}")

        mp_root = root / "data/mediapipe_features"
        eff_root = root / "data/efficientnet_b0_features"
        mp = read_index(mp_root / "index.csv", "video_id", ",") if mode != "efficientnet" else None
        eff = None
        if mode != "mediapipe":
            manifests = sorted(eff_root.glob("*.csv"))
            if len(manifests) != 1:
                raise ValueError(f"Expected one EfficientNet CSV in {eff_root}")
            eff = read_index(manifests[0], "video_path", ";")
        for index in (mp, eff):
            if index is not None and index.keys() != eligible.keys():
                raise ValueError("Feature cache IDs must match the usable development clips")

        samples = []
        for video_id, row in eligible.items():
            video = Path(video_id)
            if video.is_absolute() or ".." in video.parts:
                raise ValueError(f"Invalid video ID: {video_id}")
            label = LABELS[row["sınıf"]]
            validation_fold = int(row["fold"])
            efficientnet = mediapipe = source_sha = None
            if eff is not None:
                record = eff[video_id]
                if any(record[key] != row[key] for key in ("split", "fold", "driver_id")) or record["class"] != row["sınıf"]:
                    raise ValueError(f"EfficientNet metadata mismatch: {video_id}")
                # Resolve the relocated cache from the complete, validated video identity.
                relative = video.with_suffix(".npy")
                if not record["feature_path"].endswith("/" + relative.as_posix()):
                    raise ValueError(f"EfficientNet path mismatch: {video_id}")
                efficientnet = eff_root / "efficientnet_b0" / relative
            if mp is not None:
                record = mp[video_id]
                relative = Path(record["path"])
                expected_name = hashlib.sha256(video_id.encode("utf-8")).hexdigest() + ".npz"
                if (int(record["fold"]) != validation_fold or len(relative.parts) != 3
                        or relative.parts[0] != "feature_cache" or ".." in relative.parts
                        or relative.name != expected_name):
                    raise ValueError(f"MediaPipe metadata mismatch: {video_id}")
                mediapipe = mp_root / relative
                source_sha = record["source_sha"]
            feature_paths = [path for path in (efficientnet, mediapipe) if path is not None]
            for path in feature_paths:
                if not path.is_file():
                    raise FileNotFoundError(path)
            samples.append(FeatureSample(video_id, label, validation_fold, feature_paths[0],
                                         efficientnet, mediapipe, source_sha))

        self.samples = [sample for sample in samples if (sample.fold == fold) == (split == "validation")]
        if not self.samples:
            raise ValueError(f"No {split} features for fold {fold}")
        self.scaler = None
        if mp is not None:
            valid_training = []
            temporal_training = []
            for sample in samples:
                if sample.fold != fold:
                    values, valid = read_landmarks(sample)
                    measurements = self._landmark_measurements(values, valid)
                    valid_training.append(measurements[valid])
                    if self.temporal_columns:
                        temporal_training.append((sample, values, valid))
            if not valid_training or not sum(len(values) for values in valid_training):
                raise ValueError(f"No valid MediaPipe training frames for fold {fold}")
            training = np.concatenate(valid_training)
            std = training.std(axis=0)
            self.scaler = training.mean(axis=0), np.where(std > 0, std, 1)
            if self.temporal_columns:
                self.ear_threshold = closure_threshold([
                    (eligible[sample.video_id]["driver_id"], sample.label, values[valid, 0])
                    for sample, values, valid in temporal_training
                ])
                features = np.concatenate([
                    temporal_channels(values[:, 0], valid, self.ear_threshold)[:, self.temporal_columns]
                    for _, values, valid in temporal_training
                ])
                if not np.isfinite(features).any(axis=0).all():
                    raise ValueError(f"No observable temporal training measurements for fold {fold}")
                temporal_std = np.nanstd(features, axis=0)
                self.temporal_scaler = np.nanmean(features, axis=0), np.where(temporal_std > 0, temporal_std, 1)


    def _landmark_measurements(self, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        if self.append_relative_ear:
            relative = relative_ear_measurements(values, valid)
            return np.column_stack((values[:, 0], relative[:, 0], values[:, 1]))
        if self.relative_ear:
            return relative_ear_measurements(values, valid)
        return values

    def _init_manifest(
        self,
        split: str,
        fold: int,
        project_root: str | Path,
        manifest_path: str | Path,
    ) -> None:
        import pandas as pd

        if split not in {"train", "validation"}:
            raise ValueError("split, 'train' veya 'validation' olmalı.")
        if fold not in range(4):
            raise ValueError("fold, 0–3 arasında olmalı.")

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

    def get_sampling_weights(self) -> Tensor:
        """Weight manifest samples inversely to their (driver, label) group size."""
        if self.mode is not None:
            raise ValueError("Driver-balanced sampling requires the manifest dataset (mode=None)")
        groups = [(driver_id, label) for driver_id, (_, label) in zip(self.driver_ids, self.samples)]
        counts = Counter(groups)
        return torch.tensor([1.0 / counts[group] for group in groups], dtype=torch.double)

    def __len__(self) -> int:
        return len(self.samples)

    def load_features(self, path: Path) -> Tensor:
        """Load one manifest clip, applying the configured stride and centering."""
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

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        if self.mode is None:
            path, label = self.samples[index]
            return self.load_features(path), label
        sample = self.samples[index]
        chunks = []
        if sample.efficientnet is not None:
            features = np.load(sample.efficientnet, allow_pickle=False)
            if features.shape != (100, 1280) or features.dtype != np.float32 or not np.isfinite(features).all():
                raise ValueError(f"Invalid EfficientNet features: {sample.video_id}")
            chunks.append(features)
        if sample.mediapipe is not None:
            values, valid = read_landmarks(sample)
            measurements = self._landmark_measurements(values, valid)
            mean, std = self.scaler
            # Invalid measurements stay at zero in standardized space, even without the mask.
            features = np.zeros((100, measurements.shape[1] + 1), dtype=np.float32)
            features[valid, :-1] = (measurements[valid] - mean) / std
            features[:, -1] = valid
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite MediaPipe features: {sample.video_id}")
            if not self.append_relative_ear and len(self.mediapipe_columns) != features.shape[1]:
                features = features[:, self.mediapipe_columns]
            chunks.append(features)
            if self.temporal_columns:
                values = temporal_channels(values[:, 0], valid, self.ear_threshold)[:, self.temporal_columns]
                mean, std = self.temporal_scaler
                standardized = (values - mean) / std
                chunks.append(np.where(np.isnan(standardized), 0, standardized).astype(np.float32))
        features = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=1)
        return torch.from_numpy(features), sample.label


def create_feature_dataloader(
    split: str, fold: int, batch_size: int | None = None, num_workers: int = 0,
    project_root: str | Path = ".", manifest_path: str | Path = DEFAULT_MANIFEST, *,
    mode: str | None = None, mediapipe_features: str = DEFAULT_MEDIAPIPE_FEATURES,
    temporal_features: tuple[str, ...] = (), relative_ear: bool = False, append_relative_ear: bool = False,
    temporal_centering: bool = False, driver_balanced_sampling: bool = False, frame_stride: int = 1,
) -> DataLoader:
    if batch_size is None:
        batch_size = 16 if mode is None else 2
    dataset = FeatureDataset(
        split, fold, mode=mode, project_root=project_root, manifest_path=manifest_path,
        mediapipe_features=mediapipe_features,
        temporal_features=temporal_features, relative_ear=relative_ear, append_relative_ear=append_relative_ear,
        temporal_centering=temporal_centering, frame_stride=frame_stride,
    )
    sampler = None
    if split == "train" and driver_balanced_sampling:
        sampler = WeightedRandomSampler(dataset.get_sampling_weights(), num_samples=len(dataset), replacement=True)
    return DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers,
        shuffle=split == "train" and sampler is None, sampler=sampler,
    )
