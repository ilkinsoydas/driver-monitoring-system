import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data import DriverVideoDataset, create_video_dataloader


class _FakeCapture:
    def __init__(self, _path: str, frame_count: int = 100) -> None:
        self.frame_count = frame_count
        self.frames_read = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames_read >= self.frame_count:
            return False, None
        self.frames_read += 1
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        frame[0, 0] = (10, 20, 30)
        return True, frame

    def release(self) -> None:
        self.released = True


class DriverVideoDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        metadata_dir = self.root / "data" / "metadata"
        metadata_dir.mkdir(parents=True)

        self._write_csv(
            metadata_dir / "data_splits.csv",
            [
                {
                    "göreli dosya yolu": "drowsiness/train0.mp4",
                    "split": "train_val",
                    "fold": "0",
                    "sınıf": "drowsiness",
                },
                {
                    "göreli dosya yolu": "not drowsiness/train1.mp4",
                    "split": "train_val",
                    "fold": "1",
                    "sınıf": "not drowsiness",
                },
                {
                    "göreli dosya yolu": "drowsiness/problematic.mp4",
                    "split": "train_val",
                    "fold": "0",
                    "sınıf": "drowsiness",
                },
                {
                    "göreli dosya yolu": "drowsiness/test.mp4",
                    "split": "test",
                    "fold": "-1",
                    "sınıf": "drowsiness",
                },
            ],
        )

        self._write_csv(
            metadata_dir / "preprocessing_results.csv",
            [
                {
                    "video_path": "drowsiness/train0.mp4",
                    "quality_status": "passed",
                    "saved_path": "data/processed/train0.mp4",
                    "error": "",
                },
                {
                    "video_path": "not drowsiness/train1.mp4",
                    "quality_status": "passed",
                    "saved_path": "data/processed/train1.mp4",
                    "error": "",
                },
                {
                    "video_path": "drowsiness/problematic.mp4",
                    "quality_status": "problematic",
                    "saved_path": "",
                    "error": "",
                },
            ],
        )
        self._write_csv(
            metadata_dir / "preprocessing_test_results.csv",
            [
                {
                    "video_path": "drowsiness/test.mp4",
                    "quality_status": "passed",
                    "saved_path": "data/processed/test.mp4",
                    "error": "",
                },
            ],
        )

        processed_dir = self.root / "data" / "processed"
        processed_dir.mkdir()
        for name in ("train0.mp4", "train1.mp4", "test.mp4"):
            (processed_dir / name).touch()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_fold_selection_label_and_rgb_tensor(self) -> None:
        dataset = DriverVideoDataset("validation", fold=0, project_root=self.root)
        capture = _FakeCapture("unused")

        with patch("src.data.driver_dataset.cv2.VideoCapture", return_value=capture):
            clip, label = dataset[0]

        self.assertEqual(len(dataset), 1)
        self.assertEqual(label, 1)
        self.assertEqual(tuple(clip.shape), (100, 3, 224, 224))
        torch.testing.assert_close(
            clip[0, :, 0, 0],
            torch.tensor([30, 20, 10], dtype=torch.float32) / 255,
        )
        self.assertTrue(capture.released)

    def test_train_uses_other_folds_and_test_uses_separate_report(self) -> None:
        train = DriverVideoDataset("train", fold=0, project_root=self.root)
        test = DriverVideoDataset("test", project_root=self.root)

        self.assertEqual(len(train), 1)
        self.assertEqual(len(test), 1)

    def test_dataloader_batches_clips_and_only_shuffles_training(self) -> None:
        train = create_video_dataloader(
            "train",
            fold=0,
            batch_size=1,
            project_root=self.root,
        )
        validation = create_video_dataloader(
            "validation",
            fold=0,
            batch_size=1,
            project_root=self.root,
        )

        self.assertIsInstance(train.sampler, RandomSampler)
        self.assertIsInstance(validation.sampler, SequentialSampler)
        with patch(
            "src.data.driver_dataset.cv2.VideoCapture",
            return_value=_FakeCapture("unused"),
        ):
            clips, labels = next(iter(train))
        self.assertEqual(tuple(clips.shape), (1, 100, 3, 224, 224))
        self.assertEqual(labels.tolist(), [0])

    def test_rejects_clip_with_wrong_frame_count(self) -> None:
        dataset = DriverVideoDataset("validation", fold=0, project_root=self.root)
        with patch(
            "src.data.driver_dataset.cv2.VideoCapture",
            return_value=_FakeCapture("unused", frame_count=99),
        ):
            with self.assertRaisesRegex(ValueError, "Expected 100 frames"):
                dataset[0]

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
