from pathlib import Path

import modal

from src.features.modal_extract import image, volume

app = modal.App("driver-monitoring-augmented-features")


@app.function(image=image, gpu="L4", cpu=4, memory=8192, timeout=86400,
              max_containers=1, volumes={"/project/data": volume})
def extract_augmented_features():
    from src.features.augmented_features import extract_augmented

    volume.reload()
    try:
        return str(extract_augmented(Path("/project"), "cuda", commit=volume.commit))
    finally:
        volume.commit()


@app.local_entrypoint()
def augmented():
    print(extract_augmented_features.remote())


@app.function(image=image, cpu=2, memory=4096, timeout=3600, volumes={"/project/data": volume})
def verify():
    print("CPU verification starting", flush=True)
    import numpy as np
    import pandas as pd
    from src.data.combined_feature_dataset import CombinedFeatureDataset, resolve_variant
    from src.features.augmented_features import MANIFEST

    volume.reload()
    root = Path("/project")
    directory = (root / MANIFEST.parent).resolve()
    records = pd.read_csv(directory / "manifest.csv")
    if (len(records) != 3278 or not records.split.eq("train_val").all()
            or set(records.augmentation_id) != {1, 2}
            or records.video_path.nunique() != 1639
            or records.duplicated(["video_path", "augmentation_id"]).any()):
        raise ValueError("Expected 2 variants for each of 1639 train_val videos")
    print(f"Checking {len(records)} NPY files under {directory}", flush=True)
    seen = set()
    for count, row in enumerate(records.itertuples(), 1):
        path = resolve_variant(root, directory, row.feature_path, row.video_path)
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if path in seen or a.shape != (100, 1280) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Duplicate or invalid NPY: {path}")
        del a
        seen.add(path)
        if count % 100 == 0 or count == len(records):
            print(f"NPY {count}/{len(records)}", flush=True)
    for fold in range(4):
        datasets = []
        for split in ("train", "validation"):
            print(f"Fold {fold}: constructing {split} dataset (MediaPipe scaler fit)", flush=True)
            datasets.append(CombinedFeatureDataset(split, fold, root, frame_stride=2,
                                                   augmented_features=True))
        train, val = datasets
        if (len(train) + len(val) != 1639 or val.variants
                or set(train.driver_ids) & set(val.driver_ids)):
            raise ValueError(f"Fold {fold}: invalid split")
        print(f"Fold {fold}: train={len(train)}, validation={len(val)}", flush=True)
    print(f"Verified {len(seen)} NPY files under {directory}", flush=True)
