import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


DatasetSplit = Literal["train", "validation", "test"]

_LABELS = {
    "not drowsiness": 0,
    "drowsiness": 1,
}
_VIDEO_SHAPE = (100, 224, 224, 3)


@dataclass(frozen=True)
class _VideoSample:
    path: Path
    label: int


class DriverVideoDataset(Dataset[tuple[Tensor, int]]):
    """Load processed RGB clips and their labels from the project CSV files."""

    def __init__(
        self,
        split: DatasetSplit,
        fold: int | None = None,
        *,
        project_root: str | Path = ".",
        splits_csv: str | Path = "data/metadata/data_splits.csv",
        report_csv: str | Path | None = None,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be 'train', 'validation', or 'test'.")
        if split == "test" and fold is not None:
            raise ValueError("fold must not be provided for the test split.")
        if split != "test" and (fold is None or fold < 0):
            raise ValueError("A non-negative fold is required for train/validation.")

        self.project_root = Path(project_root).expanduser().resolve()
        splits_path = self._resolve_path(splits_csv)
        if report_csv is None:
            report_name = (
                "preprocessing_test_results.csv"
                if split == "test"
                else "preprocessing_results.csv"
            )
            report_path = splits_path.parent / report_name
        else:
            report_path = self._resolve_path(report_csv)

        split_rows = self._read_csv(
            splits_path,
            {"göreli dosya yolu", "split", "fold", "sınıf"},
        )
        report_rows = self._read_csv(
            report_path,
            {"video_path", "quality_status", "saved_path", "error"},
        )

        split_by_path: dict[str, dict[str, str]] = {}
        for row in split_rows:
            video_path = row["göreli dosya yolu"]
            if video_path in split_by_path:
                raise ValueError(f"Duplicate video in split CSV: {video_path}")
            split_by_path[video_path] = row

        report_by_path: dict[str, dict[str, str]] = {}
        for row in report_rows:
            video_path = row["video_path"]
            if video_path in report_by_path:
                raise ValueError(
                    f"Duplicate video in preprocessing report: {video_path}"
                )
            report_by_path[video_path] = row

        self.samples: list[_VideoSample] = []
        expected_dataset_split = "test" if split == "test" else "train_val"

        for video_path, row in split_by_path.items():
            if row["split"] != expected_dataset_split:
                continue

            if split == "train":
                include = int(row["fold"]) != fold
            elif split == "validation":
                include = int(row["fold"]) == fold
            else:
                include = True
            if not include:
                continue

            if video_path not in report_by_path:
                raise RuntimeError(
                    f"No preprocessing report entry for selected video: {video_path}"
                )

            report = report_by_path[video_path]
            if report["error"]:
                raise RuntimeError(
                    f"Preprocessing failed for {video_path}: {report['error']}"
                )
            if report["quality_status"] == "problematic":
                continue
            if report["quality_status"] != "passed":
                raise RuntimeError(
                    f"Preprocessing is incomplete for {video_path}: "
                    f"{report['quality_status']}"
                )

            saved_path = report["saved_path"]
            if not saved_path:
                raise RuntimeError(
                    f"Preprocessing report has no saved path for {video_path}"
                )

            label_name = row["sınıf"]
            if label_name not in _LABELS:
                raise ValueError(
                    f"Unknown class '{label_name}' for video {video_path}"
                )

            path = Path(saved_path).expanduser()
            if not path.is_absolute():
                path = self.project_root / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"Processed video does not exist for {video_path}: {path}"
                )

            self.samples.append(_VideoSample(path=path, label=_LABELS[label_name]))

        if not self.samples:
            raise ValueError(
                f"No usable videos found for split={split!r}, fold={fold!r}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.samples[index]
        capture = cv2.VideoCapture(str(sample.path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open processed video: {sample.path}")

        frames: list[np.ndarray] = []
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if len(frames) >= _VIDEO_SHAPE[0]:
                    raise ValueError(
                        f"Expected exactly {_VIDEO_SHAPE[0]} frames, "
                        f"got more in {sample.path}"
                    )
                if frame is None or frame.shape != _VIDEO_SHAPE[1:]:
                    raise ValueError(
                        f"Expected frame shape {_VIDEO_SHAPE[1:]}, "
                        f"got {None if frame is None else frame.shape} "
                        f"in {sample.path}"
                    )
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()

        if len(frames) != _VIDEO_SHAPE[0]:
            raise ValueError(
                f"Expected {_VIDEO_SHAPE[0]} frames, got {len(frames)} "
                f"in {sample.path}"
            )

        clip = torch.from_numpy(np.stack(frames))
        clip = clip.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)
        return clip, sample.label

    def _resolve_path(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        if not path.is_absolute():
            path = self.project_root / path
        return path.resolve()

    @staticmethod
    def _read_csv(
        path: Path,
        required_columns: set[str],
    ) -> list[dict[str, str]]:
        if not path.is_file():
            raise FileNotFoundError(f"Required CSV file does not exist: {path}")

        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file, delimiter=";")
            columns = set(reader.fieldnames or ())
            missing_columns = required_columns - columns
            if missing_columns:
                raise ValueError(
                    f"CSV {path} is missing columns: "
                    f"{', '.join(sorted(missing_columns))}"
                )
            return [
                {key: value or "" for key, value in row.items() if key is not None}
                for row in reader
            ]


def create_video_dataloader(
    split: DatasetSplit,
    fold: int | None = None,
    *,
    batch_size: int = 1,
    num_workers: int = 0,
    project_root: str | Path = ".",
    splits_csv: str | Path = "data/metadata/data_splits.csv",
    report_csv: str | Path | None = None,
) -> DataLoader[tuple[Tensor, int]]:
    """Create the shared PyTorch loader; only training data is shuffled."""
    dataset = DriverVideoDataset(
        split=split,
        fold=fold,
        project_root=project_root,
        splits_csv=splits_csv,
        report_csv=report_csv,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
    )
