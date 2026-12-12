from pathlib import Path
from time import perf_counter

import modal

app = modal.App("driver-monitoring-cnn-tcn")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REMOTE_ROOT = Path("/project")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "pytorch-tcn",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
    )
    .workdir("/project")
    .env({"PYTHONPATH": "/project"})
    .add_local_dir(
        PROJECT_ROOT / "src",
        remote_path="/project/src",
    )
)

data_volume = modal.Volume.from_name("driver-monitoring-data")
output_volume = modal.Volume.from_name("driver-monitoring-outputs")


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    volumes={
        "/project/data": data_volume,
        "/project/outputs": output_volume,
    },
    timeout=600,
)
def check_environment(
    batch_size: int = 16,
    num_workers: int = 8,
):
    import torch
    from src.data import create_video_dataloader
    from src.models.cnn_tcn.model import CNNTCN

    device = torch.device("cuda")

    loader = create_video_dataloader(
        "train",
        fold=0,
        batch_size=batch_size,
        num_workers=num_workers,
        project_root=REMOTE_ROOT,
    )

    model = CNNTCN().to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()

    iterator = iter(loader)

    loading_times = []
    training_times = []
    total_samples = 0

    torch.cuda.reset_peak_memory_stats()

    for step in range(12):
        start = perf_counter()
        clips, labels = next(iterator)
        loading_time = perf_counter() - start

        start = perf_counter()

        clips = clips.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(clips), labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        torch.cuda.synchronize()
        training_time = perf_counter() - start

        if step >= 2:
            loading_times.append(loading_time)
            training_times.append(training_time)
            total_samples += labels.size(0)

    total_time = sum(loading_times) + sum(training_times)

    print("Batch size:", batch_size)
    print("Num workers:", num_workers)
    print(f"Avg loading: {sum(loading_times) / 10:.2f} s")
    print(f"Avg training: {sum(training_times) / 10:.2f} s")
    print(f"Videos/second: {total_samples / total_time:.2f}")
    print(f"Total measured time: {total_time:.2f} s")
    print(
        f"Peak GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
    )


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=32768,
    volumes={
        "/project/data": data_volume,
        "/project/outputs": output_volume,
    },
    timeout=86400,
)
def train_on_modal(
    fold: int = 0,
    max_epochs: int = 50,
    experiment_name: str = "baseline",
    batch_size: int = 16,
    num_workers: int = 8,
    feature_extractor: str = "shared_cnn",
    tcn_channels: int = 64,
    temporal_centering: bool = False,
    driver_balanced_sampling: bool = False,
):
    import torch
    from src.models.cnn_tcn.train import TrainingConfig, train_fold

    config = TrainingConfig(
        project_root=REMOTE_ROOT,
        max_epochs=max_epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        feature_extractor=feature_extractor,
        tcn_channels=(tcn_channels,) * 5,
        temporal_centering=temporal_centering,
        driver_balanced_sampling=driver_balanced_sampling,
    )

    result = train_fold(
        fold=fold,
        config=config,
        device=torch.device("cuda"),
        experiment_name=experiment_name,
    )

    output_volume.commit()

    return result


@app.local_entrypoint()
def train_all_folds(
    max_epochs: int = 50,
    experiment_name: str = "baseline",
    batch_size: int = 16,
    num_workers: int = 8,
    feature_extractor: str = "shared_cnn",
    tcn_channels: int = 64,
    temporal_centering: bool = False,
    driver_balanced_sampling: bool = False,
):
    results = list(
        train_on_modal.starmap([
            (
                fold,
                max_epochs,
                experiment_name,
                batch_size,
                num_workers,
                feature_extractor,
                tcn_channels,
                temporal_centering,
                driver_balanced_sampling,
            )
            for fold in range(4)
        ])
    )

    scores = [result["best_macro_f1"] for result in results]
    mean_f1 = sum(scores) / len(scores)

    std_f1 = (
        sum((score - mean_f1) ** 2 for score in scores) / len(scores)
    ) ** 0.5

    for result in results:
        print(
            f"Fold {result['fold']} | "
            f"Best epoch: {result['best_epoch']} | "
            f"Macro-F1: {result['best_macro_f1']:.4f}"
        )

    print(f"Mean Macro-F1: {mean_f1:.4f} ± {std_f1:.4f}")