import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torchvision.transforms import functional as F

from src.data.driver_dataset import DriverVideoDataset
from src.features.extract_features import extract_video_features, save_video_features
from src.models.efficientnet_b0 import FrozenEfficientNetB0

OUTPUT = Path("data/features/efficientnet_b0_augmented")
MANIFEST = OUTPUT / "manifest.csv"


@dataclass(frozen=True)
class AugmentationConfig:
    seed: int = 42
    variants: int = 2
    brightness: float = 0.12
    contrast: float = 0.12
    blur_probability: float = 0.5
    blur_sigma: tuple[float, float] = (0.3, 0.8)

    def __post_init__(self):
        if (self.variants < 1 or not 0 <= self.brightness < 1
                or not 0 <= self.contrast < 1 or not 0 <= self.blur_probability <= 1
                or not 0 < self.blur_sigma[0] <= self.blur_sigma[1]):
            raise ValueError("Invalid augmentation configuration")


def parameters(config, video_id, variant):
    rng = random.Random(f"{config.seed}:{video_id}:{variant}")
    return dict(brightness=rng.uniform(1-config.brightness, 1+config.brightness),
                contrast=rng.uniform(1-config.contrast, 1+config.contrast),
                sigma=rng.uniform(*config.blur_sigma) if rng.random() < config.blur_probability else 0.0)


def augment(clip, brightness, contrast, sigma):
    clip = F.adjust_contrast(F.adjust_brightness(clip, brightness), contrast)
    return F.gaussian_blur(clip, 3, [sigma, sigma]) if sigma else clip


def extract_augmented(root, device, config=AugmentationConfig(), frame_batch_size=16, *, commit=None):
    root = Path(root).resolve()
    original = pd.read_csv(root / "data/metadata/efficientnet_b0_features.csv", sep=";")
    report = pd.read_csv(root / "data/metadata/preprocessing_results.csv", sep=";")
    dev = original.loc[original.split.eq("train_val")].merge(
        report[["video_path", "saved_path"]], on="video_path", validate="one_to_one", how="left")
    by_path = {(root / r["saved_path"]).resolve(): r for r in dev.to_dict("records")}
    rows, seen, model = [], set(), None
    created = 0
    total = len(dev) * config.variants
    for fold in range(4):
        clips = DriverVideoDataset("validation", fold, project_root=root)
        for index, sample in enumerate(clips.samples):
            row = by_path[sample.path]
            video = row["video_path"]
            if video in seen or row["fold"] != fold or sample.label != {"drowsiness": 1, "not drowsiness": 0}[row["class"]]:
                raise ValueError(f"Development metadata mismatch: {video}")
            seen.add(video)
            clip = None
            for variant in range(1, config.variants + 1):
                params = parameters(config, video, variant)
                key = hashlib.sha256(json.dumps([video, variant, params]).encode()).hexdigest()
                relative = OUTPUT / f"{key}.npy"
                path = root / relative
                if path.exists():
                    a = np.load(path, mmap_mode="r", allow_pickle=False)
                    if a.shape != (100, 1280) or a.dtype != np.float32 or not np.isfinite(a).all():
                        raise ValueError(f"Invalid cached features: {path}")
                    del a
                else:
                    if clip is None:
                        clip, _ = clips[index]
                    if model is None:
                        model = FrozenEfficientNetB0().to(device)
                    features = extract_video_features(augment(clip, **params), model, device, frame_batch_size)
                    tmp = path.with_suffix(".partial.npy")
                    tmp.unlink(missing_ok=True)
                    save_video_features(features, tmp)
                    tmp.replace(path)
                    created += 1
                    if commit is not None and created % 100 == 0:
                        commit()
                rows.append({**{k: row[k] for k in ("video_path", "class", "driver_id", "fold", "split")},
                             "augmentation_id": variant, "seed": config.seed, **params,
                             "feature_path": relative.as_posix()})
                count = len(rows)
                if count % 100 == 0 or count == total:
                    print(f"NPY {count}/{total}: reused={count-created}, created={created}", flush=True)
    if seen != set(dev.video_path) or not rows:
        raise ValueError("Incomplete development set")
    manifest = root / MANIFEST
    tmp = manifest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(manifest)
    return manifest
