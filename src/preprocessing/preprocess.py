from pathlib import Path
import subprocess
import imageio_ffmpeg
import numpy as np
import csv
import pandas as pd


import cv2
from mediapipe.tasks.python.vision.face_detector import FaceDetector

from frame_sampling import sample_frames
from face_detection import detect_faces, select_face, create_face_detector
from face_cropping import crop_face, resize_face


def preprocess_video(
    video_path: str | Path,
    detector: FaceDetector,
) -> dict:
    frames = sample_frames(
        video_path,
        target_fps=10.0,
        window_seconds=10.0,
    )

    faces = []
    missing_indices = []

    for index, frame in enumerate(frames):
        box = select_face(detect_faces(frame, detector))

        if box is None:
            faces.append(None)
            missing_indices.append(index)
            continue

        face = crop_face(frame, box, margin=0.2)
        face = resize_face(face, size=(224, 224))
        faces.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    return {
        "faces": faces,
        "missing_indices": missing_indices,
        "missing_count": len(missing_indices),
    }
    
def fill_missing_faces(faces: list) -> dict:
    valid_indices = [
        index for index, face in enumerate(faces) if face is not None
    ]
    missing_indices = [
        index for index, face in enumerate(faces) if face is None
    ]

    current_run = 0
    max_missing_run = 0

    for face in faces:
        current_run = current_run + 1 if face is None else 0
        max_missing_run = max(max_missing_run, current_run)

    reasons = []
    if len(missing_indices) > 10:
        reasons.append("Toplam eksik kare sayısı 10'u aşıyor.")
    if max_missing_run > 6:
        reasons.append("Ardışık eksik kare sayısı 6'yı aşıyor.")
    if not valid_indices:
        reasons.append("Geçerli yüz görüntüsü bulunamadı.")

    filled_faces = faces.copy()

    if valid_indices:
        for index in missing_indices:
            nearest = min(
                valid_indices,
                key=lambda valid: (abs(valid - index), valid),
            )
            filled_faces[index] = faces[nearest].copy()

    return {
        "faces": filled_faces,
        "missing_indices": missing_indices,
        "missing_count": len(missing_indices),
        "max_consecutive_missing": max_missing_run,
        "is_problematic": bool(reasons),
        "reasons": reasons,
    }
    
def preprocess_video(
    video_path: str | Path,
    detector: FaceDetector,
) -> dict:
    frames = sample_frames(
        video_path,
        target_fps=10.0,
        window_seconds=10.0,
    )

    faces = []

    for frame in frames:
        box = select_face(detect_faces(frame, detector))

        if box is None:
            faces.append(None)
            continue

        face = crop_face(frame, box, margin=0.2)
        face = resize_face(face, size=(224, 224))
        faces.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    return fill_missing_faces(faces)

def save_processed_video(
    faces: list[np.ndarray],
    output_path: str | Path,
) -> None:
    frames = np.stack(faces)

    if frames.dtype != np.uint8 or frames.shape != (100, 224, 224, 3):
        raise ValueError(
            "Girdi, 224 × 224 × 3 boyutunda 100 RGB uint8 kare içermeli."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner", "-loglevel", "error",
        "-n",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", "224x224",
        "-r", "10",
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "15",
        "-pix_fmt", "yuv420p",
        "-threads", "1",
        "-f", "mp4",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        input=frames.tobytes(),
        capture_output=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Video kaydedilemedi:\n"
            + result.stderr.decode(errors="replace")
        )

def process_dataset(
    model_path: str | Path,
    splits_path: str | Path = "data/metadata/data_splits.csv",
    raw_dir: str | Path = "data/raw/sust-ddd",
    processed_dir: str | Path = "data/processed/sust-ddd",
    report_path: str | Path | None = None,
    split: str = "train_val",
) -> Path:
    """Seçilen kümeyi işler; tamamlanan kayıtları atlayarak devam eder."""
    if split not in {"train_val", "test"}:
        raise ValueError("split, 'train_val' veya 'test' olmalı.")

    splits = pd.read_csv(splits_path, sep=";", encoding="utf-8-sig")
    videos = splits.loc[splits["split"] == split]

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    if report_path is None:
        report_name = (
            "preprocessing_results.csv"
            if split == "train_val"
            else "preprocessing_test_results.csv"
        )
        report_path = Path(splits_path).parent / report_name

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "video_path", "driver_id", "fold", "class",
        "missing_count", "max_consecutive_missing",
        "quality_status", "quality_reasons", "saved_path", "error",
    ]

    records = {}
    if report_path.exists():
        previous = pd.read_csv(
            report_path,
            sep=";",
            encoding="utf-8-sig",
            keep_default_na=False,
        )

        if not set(previous["video_path"]).issubset(
            set(videos["göreli dosya yolu"])
        ):
            raise ValueError(
                "Mevcut rapor, seçilen küme dışındaki videoları içeriyor."
            )

        records = {
            record["video_path"]: record
            for record in previous.to_dict("records")
        }

    with create_face_detector(model_path) as detector:
        for number, (_, row) in enumerate(videos.iterrows(), start=1):
            relative_path = row["göreli dosya yolu"]
            previous = records.get(relative_path, {})

            complete = (
                not previous.get("error")
                and previous.get("max_consecutive_missing", "") != ""
                and (
                    previous.get("quality_status") == "problematic"
                    or (
                        previous.get("quality_status") == "passed"
                        and previous.get("saved_path")
                        and Path(previous["saved_path"]).is_file()
                    )
                )
            )

            if complete:
                print(f"{number}/{len(videos)} | Atlandı: {relative_path}")
                continue

            output_path = processed_dir / relative_path
            temporary_path = output_path.with_name(
                f"{output_path.stem}.partial.mp4"
            )

            record = {
                "video_path": relative_path,
                "driver_id": row["driver_id"],
                "fold": row["fold"],
                "class": row["sınıf"],
                "missing_count": None,
                "max_consecutive_missing": None,
                "quality_status": "not_evaluated",
                "quality_reasons": "",
                "saved_path": "",
                "error": "",
            }
            result = None

            try:
                result = preprocess_video(raw_dir / relative_path, detector)

                record["missing_count"] = result["missing_count"]
                record["max_consecutive_missing"] = (
                    result["max_consecutive_missing"]
                )
                record["quality_status"] = (
                    "problematic" if result["is_problematic"] else "passed"
                )
                record["quality_reasons"] = " | ".join(result["reasons"])

                if not result["is_problematic"]:
                    temporary_path.unlink(missing_ok=True)
                    save_processed_video(result["faces"], temporary_path)
                    temporary_path.replace(output_path)
                    record["saved_path"] = str(output_path)

            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"

            finally:
                del result

            records[relative_path] = record

            temporary_report = report_path.with_suffix(".tmp")
            pd.DataFrame(records.values()).reindex(columns=columns).to_csv(
                temporary_report,
                sep=";",
                encoding="utf-8-sig",
                index=False,
            )
            temporary_report.replace(report_path)

            print(
                f"{number}/{len(videos)} | {relative_path} | "
                f"{record['quality_status']} | hata: {record['error'] or '-'}"
            )

    return report_path

if __name__ == "__main__":
    report_path = process_dataset(
        model_path="outputs/eda/face_comparison/blaze_face_short_range.tflite",
        split="test",
    )

    print("Test kümesi işlemi tamamlandı. Rapor:", report_path)