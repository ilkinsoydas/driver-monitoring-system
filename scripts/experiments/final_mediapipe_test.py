"""Evaluate the fixed final checkpoint with manifest-verified MediaPipe test features."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.experiments.final_mediapipe_gru import (
    CONFIG, cache_dataset, make_model, plot_comparison, scores,
)
from scripts.experiments.report_featuregru import pooled_figures
from src.analysis.attention_cv_report import metrics_from_predictions
from src.data.driver_dataset import DriverVideoDataset
from src.data.feature_dataset import LABELS, FeatureDataset, FeatureSample, read_index, read_landmarks
from src.training.reporting import write_csv, write_json
from src.training.train import check_split_metadata

META = Path("data/metadata")
SPLITS = META / "data_splits.csv"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(dataset, index, mp, options, recipe):
    values = np.full((100, 2), np.nan)
    clips, _ = dataset[index]
    frames = clips.permute(0, 2, 3, 1).mul(255).round().to(torch.uint8).numpy()
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as tracker:
        for step, frame in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            result = tracker.detect_for_video(image, step * 100)
            if not result.face_landmarks:
                continue
            h, w = frame.shape[:2]
            xy = np.array([(point.x * w, point.y * h) for point in result.face_landmarks[0]])
            eye_a, eye_b, mouth = (xy[recipe[key]] for key in ("eye_a", "eye_b", "mouth"))
            def ratio(points):
                width = np.linalg.norm(points[0] - points[1])
                return np.linalg.norm(points[2::2] - points[3::2], axis=1).mean() / width if width > 1e-8 else np.nan
            pair = ((ratio(eye_a) + ratio(eye_b)) / 2, ratio(mouth))
            if np.isfinite(pair).all():
                values[step] = pair
    return values, np.isfinite(values).all(axis=1)


def validate_extractor(processed_root, mp, options, recipe):
    audits = []
    for fold in range(4):
        cache = FeatureDataset("validation", fold, "mediapipe")
        videos = DriverVideoDataset("validation", fold, project_root=processed_root, splits_csv=SPLITS.resolve())
        positions = {sample.path: idx for idx, sample in enumerate(videos.samples)}
        reports = read_index(META / "preprocessing_results.csv", "video_path", ";")
        for label in (0, 1):
            sample = next(s for s in cache.samples if s.label == label)
            path = (processed_root / reports[sample.video_id]["saved_path"]).resolve()
            if sha256(path) != sample.source_sha:
                raise ValueError(f"Development source hash mismatch: {sample.video_id}")
            stored, valid = read_landmarks(sample)
            values, observed = extract(videos, positions[path], mp, options, recipe)
            if not np.array_equal(valid, observed):
                raise ValueError(f"Development landmark mask mismatch: {sample.video_id}")
            if not valid.any():
                raise ValueError(f"No valid frames for development extraction audit: {sample.video_id}")
            errors = np.abs(values[valid] - stored[valid])
            mean = errors.mean(axis=0)
            maximum = errors.max(axis=0)
            standardized_mae = mean / cache.scaler[1]
            # Check the reconstructed recipe on development before extracting any test features.
            if np.any(standardized_mae > 0.10):
                raise ValueError(f"Development extraction drift exceeds protocol: {sample.video_id}")
            audits.append(dict(video=sample.video_id, fold=fold, valid_frames=int(valid.sum()),
                               mask_mismatches=0, ear_mae=mean[0], mar_mae=mean[1],
                               ear_max_error=maximum[0], mar_max_error=maximum[1],
                               ear_standardized_mae=standardized_mae[0], mar_standardized_mae=standardized_mae[1],
                               source_sha=sample.source_sha))
    return audits


def test_inventory(processed_root):
    check_split_metadata(SPLITS)
    splits = read_index(SPLITS, "göreli dosya yolu", ";")
    report = read_index(META / "preprocessing_test_results.csv", "video_path", ";")
    held_out = {video for video, row in splits.items() if row["split"] == "test"}
    if report.keys() != held_out or len(held_out) != 419:
        raise ValueError("Test preprocessing inventory does not match split metadata")
    eligible = {}
    for video, row in report.items():
        meta = splits[video]
        if (row["error"] or row["quality_status"] not in ("passed", "problematic")
                or row["driver_id"] != meta["driver_id"] or row["class"] != meta["sınıf"]
                or row["fold"] != meta["fold"]):
            raise ValueError(f"Inconsistent test metadata: {video}")
        if row["quality_status"] == "passed":
            path = (processed_root / row["saved_path"]).resolve()
            if path in eligible:
                raise ValueError(f"Repeated processed video path: {path}")
            eligible[path] = video, LABELS[meta["sınıf"]]
    if len(eligible) != 418:
        raise ValueError("Expected exactly 418 eligible independent test clips")
    dev_index = read_index(Path("data/mediapipe_features/index.csv"), "video_id", ",")
    dev_hashes = {row["source_sha"] for row in dev_index.values()}
    return splits, eligible, dev_hashes


def test_features(output, processed_root, landmarker):
    splits, inventory, dev_hashes = test_inventory(processed_root)
    manifest_path, = Path("data/mediapipe_features/feature_cache").glob("*/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    version = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if version != manifest_path.parent.name:
        raise ValueError("Development manifest hash mismatch")
    cache = output / "test_feature_cache" / version

    sources = {}
    for path, (video, label) in inventory.items():
        digest = sha256(path)
        if digest in dev_hashes:
            raise ValueError(f"Test video duplicates a development cache source: {video}")
        symbol = hashlib.sha256(video.encode()).hexdigest() + ".npz"
        sources[path] = FeatureSample(video, label, -1, cache / symbol, mediapipe=cache / symbol, source_sha=digest)
    if len({sample.source_sha for sample in sources.values()}) != len(sources):
        raise ValueError("Duplicate processed test video content")

    if not all(sample.path.is_file() for sample in sources.values()):
        if landmarker is None:
            raise ValueError("Missing test cache; supply the manifest-matching --landmarker asset")
        import cv2
        import mediapipe as mp

        if mp.__version__ != manifest["mediapipe"] or sha256(landmarker) != manifest["model_sha256"]:
            raise ValueError("MediaPipe version or model hash differs from development manifest")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
        )
        audits = validate_extractor(processed_root, mp, options, manifest["recipe"])
        write_csv(output / "extraction_parity.csv", audits)
        write_json(output / "extraction_environment.json", dict(mediapipe=mp.__version__,
                   opencv=cv2.__version__, numpy=np.__version__, landmark_model_sha256=sha256(landmarker),
                   max_standardized_mae_per_clip_channel=0.10))
        dataset = DriverVideoDataset("test", project_root=processed_root, splits_csv=SPLITS.resolve())
        if {sample.path for sample in dataset.samples} != set(sources):
            raise ValueError("Shared video dataset does not cover the verified test inventory")
        cache.mkdir(parents=True, exist_ok=True)
        write_json(cache / "manifest.json", manifest)
        for index, item in enumerate(dataset.samples):
            sample = sources[item.path]
            if not sample.path.is_file():
                started = perf_counter()
                values, valid = extract(dataset, index, mp, options, manifest["recipe"])
                temporary = sample.path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, video_id=np.repeat(sample.video_id, 100),
                                    frame=np.arange(100), time_s=np.arange(100) / 10,
                                    ear_mean=values[:, 0], mar=values[:, 1], landmark_ok=valid,
                                    source_sha=sample.source_sha, version=version,
                                    extraction_seconds=perf_counter() - started)
                temporary.rename(sample.path)
            if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                print(f"Test feature cache {index + 1}/{len(dataset)}", flush=True)

    samples = sorted(sources.values(), key=lambda s: s.video_id)
    write_csv(output / "test_feature_index.csv", [
        dict(video_id=s.video_id, driver_id=splits[s.video_id]["driver_id"], sha256=s.source_sha,
             path=s.path.relative_to(output).as_posix()) for s in samples
    ])
    drivers = {split: sorted({r["driver_id"] for r in splits.values() if r["split"] == split})
               for split in ("train_val", "test")}
    write_json(output / "split_audit.json", dict(drivers=drivers, eligible_test=len(samples),
                excluded_test=[video for video, row in splits.items()
                               if row["split"] == "test" and video not in {s.video_id for s in samples}],
                shared_source_hashes=0))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--processed-root", type=Path, default=Path("."))
    parser.add_argument("--landmarker", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = args.run
    if (run / "test_metrics.json").exists():
        parser.error("This run already has a locked test evaluation")
    checkpoint = torch.load(run / "final.pt", map_location="cpu", weights_only=True)
    if any(checkpoint["config"][key] != value for key, value in CONFIG.items()):
        raise ValueError("Checkpoint does not match the locked final configuration")
    samples = test_features(run, args.processed_root, args.landmarker)
    norm = checkpoint["normalization"]
    inputs, _ = cache_dataset(samples, (np.array(norm["mean"]), np.array(norm["std"])))
    model = make_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    predictions, metrics = scores(model, inputs, samples, torch.device("cpu"))
    with (run / "oof_predictions.csv").open(newline="") as stream:
        validation = list(csv.DictReader(stream))
    for row in validation:
        row["drowsiness_probability"] = float(row["drowsiness_probability"])
    for row, sample in zip(predictions, samples):
        row["source_sha"] = sample.source_sha
    plot_comparison(run, {"Development OOF": validation, "Independent test": predictions}, "validation_test")
    comparison = run / "validation_test"
    comparison.mkdir(exist_ok=True)
    pooled_figures(comparison, [dict(case="Development OOF", **metrics_from_predictions(validation)),
                               dict(case="Independent test", **metrics)])
    write_csv(run / "test_predictions.csv", predictions)
    write_json(run / "test_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
