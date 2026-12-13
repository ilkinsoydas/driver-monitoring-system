from pathlib import Path

import modal


app = modal.App("driver-monitoring-feature-extraction")

volume = modal.Volume.from_name(
    "driver-monitoring-data",
    create_if_missing=False,
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "opencv-python-headless>=4.10,<5",
    )
    .env({"TORCH_HOME": "/project/data/.cache/torch"})
    .add_local_python_source("src")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=8192,
    timeout=21600,
    max_containers=1,
    volumes={"/project/data": volume},
)
def extract(frame_batch_size: int = 16) -> str:
    import torch

    from src.features.extract_features import (
        FeatureExtractionConfig,
        extract_dataset_features,
    )

    if frame_batch_size < 1:
        raise ValueError("frame_batch_size pozitif olmalı.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA kullanılamıyor.")

    config = FeatureExtractionConfig(
        project_root=Path("/project"),
        split="test",
        report_csv=Path("data/metadata/preprocessing_test_results.csv"),
        output_dir=Path("data/features/efficientnet_b0_test"),
        manifest_path=Path("data/metadata/efficientnet_b0_test_features.csv"),
        frame_batch_size=frame_batch_size,
    )

    try:
        manifest_path = extract_dataset_features(
            config=config,
            device=torch.device("cuda"),
        )
        return str(manifest_path.relative_to(config.project_root))
    finally:
        volume.commit()


@app.local_entrypoint()
def main(frame_batch_size: int = 16):
    manifest_path = extract.remote(frame_batch_size=frame_batch_size)
    print("Özellik çıkarımı tamamlandı. Manifest:", manifest_path)