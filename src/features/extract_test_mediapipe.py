from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from src.features.video_to_npz import video_to_npz

ROOT = Path(__file__).resolve().parents[2]

MODEL = ROOT / "data/models/face_landmarker.task"
OUTPUT = ROOT / "data/features/mediapipe_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

report = pd.read_csv(
    ROOT / "data/metadata/preprocessing_test_results.csv",
    sep=";",
    encoding="utf-8-sig",
    keep_default_na=False,
)

report = report[
    report["quality_status"].eq("passed")
].reset_index(drop=True)

assert len(report) == 418
assert report["video_path"].is_unique
assert report["error"].eq("").all()

records = []

for i, row in report.iterrows():

    video_id = row["video_path"]
    video_path = ROOT / row["saved_path"]

    name = hashlib.sha256(
        video_id.encode("utf-8")
    ).hexdigest()

    output_path = OUTPUT / f"{name}.npz"

    if not output_path.exists():
        video_to_npz(
            video_path,
            output_path,
            video_id=video_id,
            model=MODEL,
        )

    with np.load(output_path, allow_pickle=False) as z:

        assert z["ear_mean"].shape == (100,)
        assert z["mar"].shape == (100,)
        assert z["landmark_ok"].shape == (100,)

        np.testing.assert_array_equal(
            z["frame"], np.arange(100)
        )

        np.testing.assert_allclose(
            z["time_s"], np.arange(100) / 10
        )

        assert z["source_sha"].item() == hashlib.sha256(
            video_path.read_bytes()
        ).hexdigest()

        valid = z["landmark_ok"].astype(bool)

        assert np.isfinite(z["ear_mean"][valid]).all()
        assert np.isfinite(z["mar"][valid]).all()

    records.append({
        "video_id": video_id,
        "feature_path": output_path.relative_to(ROOT).as_posix(),
        "valid_frames": int(valid.sum()),
    })

    print(f"{i + 1}/418 | {video_id}", flush=True)

manifest = pd.DataFrame(records)

manifest.to_csv(
    OUTPUT / "index.csv",
    index=False,
)

print("\nMediaPipe test özellik çıkarımı tamamlandı.")
print("Video sayısı:", len(manifest))
print("Geçerli frame oranı:", manifest["valid_frames"].sum() / 41800)