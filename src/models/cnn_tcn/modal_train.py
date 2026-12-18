from pathlib import Path
from time import perf_counter

import modal

app = modal.App("driver-monitoring-cnn-tcn")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REMOTE_ROOT = Path("/project")

EXPERIMENT_CONFIG = {
    "experiment_name": "exp23_optimized_tcn_weighted_ce",
    "feature_extractor": "combined_projection",
    "augmented_features": False,
    "cnn_projection_dim": 8,
    "cnn_projection_dropout": 0.0,
    "temporal_pooling": "last",
    "tcn_channels": 64,
    "tcn_blocks": 4,
    "kernel_size": 3,
    "frame_stride": 2,
    "driver_balanced_sampling": True,
    "temporal_centering": False,
    "weight_decay": 0.00013359790328445562,
    "exclude_weight_norm_v_from_decay": True,
    "dropout": 0.2,
    "learning_rate": 0.0007592802893061443,
    "cnn_learning_rate": 0.0001,
    "batch_size": 16,
    "max_epochs": 50,
    "num_workers": 2,
    "patience": 15,
    "drowsy_class_weight": 1.5,
}

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "pytorch-tcn",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
    )
    .workdir("/project")
    .env({"PYTHONPATH": "/project"})
)
image = base_image.add_local_dir(PROJECT_ROOT / "src", remote_path="/project/src")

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
def train_on_modal(fold: int, experiment_config: dict):
    import torch
    from importlib.metadata import version

    print(
        f"Fold {fold} | torch={torch.__version__} | pytorch-tcn={version('pytorch-tcn')} | "
        f"CUDA={torch.version.cuda} | cuDNN={torch.backends.cudnn.version()}",
        flush=True,
    )
    from src.models.cnn_tcn.train import TrainingConfig, train_fold

    if experiment_config.get("augmented_features"):
        data_volume.reload()
    parameters = experiment_config.copy()
    experiment_name = parameters.pop("experiment_name")
    channels = parameters.pop("tcn_channels", 64)
    blocks = parameters.pop("tcn_blocks", 5)

    config = TrainingConfig(
        project_root=REMOTE_ROOT,
        tcn_channels=(channels,) * blocks,
        **parameters,
    )

    try:
        return train_fold(
            fold=fold,
            config=config,
            device=torch.device("cuda"),
            experiment_name=experiment_name,
        )
    finally:
        output_volume.commit()


@app.local_entrypoint()
def train_all_folds():
    results = list(
        train_on_modal.starmap([
            (fold, EXPERIMENT_CONFIG.copy())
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


@app.local_entrypoint()
def train_single_fold(fold: int):
    if fold not in range(4):
        raise ValueError("fold must be between 0 and 3.")
    result = train_on_modal.remote(fold, EXPERIMENT_CONFIG.copy())
    print(
        f"Fold {result['fold']} | "
        f"Best epoch: {result['best_epoch']} | "
        f"Macro-F1: {result['best_macro_f1']:.4f}"
    )

@app.function(
    image=image,
    gpu="L4",
    volumes={"/project/data": data_volume},
    cpu=8,
    memory=32768,
    timeout=600,
)
def check_finetune():

    import torch
    from torch import nn

    from src.data.combined_video_dataset import (
        create_combined_video_dataloader,
    )
    from src.models.cnn_tcn.model import CNNTCN
    from src.models.cnn_tcn.train import (
        TrainingConfig,
        create_optimizer,
        set_seed,
    )

    set_seed(42)

    device = torch.device("cuda")

    loader = create_combined_video_dataloader(
        split="train",
        fold=0,
        project_root="/project",
        batch_size=16,
        frame_stride=2,
        driver_balanced_sampling=True,
        num_workers=0,
    )

    model = CNNTCN(
        feature_extractor="combined_finetune",
        tcn_channels=(32,) * 5,
        cnn_projection_dim=8,
        temporal_pooling="last",
    ).to(device)

    config = TrainingConfig(
        feature_extractor="combined_finetune",
        learning_rate=0.001,
        cnn_learning_rate=0.0001,
        weight_decay=0.001,
        exclude_weight_norm_v_from_decay=True,
    )

    optimizer = create_optimizer(model, config)
    criterion = nn.CrossEntropyLoss()

    model.train()

    (clips, mp_features), labels = next(iter(loader))

    clips = clips.to(device)
    mp_features = mp_features.to(device)
    labels = labels.to(device)

    print("Video shape:", clips.shape)
    print("MediaPipe shape:", mp_features.shape)
    print("Labels shape:", labels.shape)

    torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    logits = model((clips, mp_features))
    loss = criterion(logits, labels)

    assert torch.isfinite(loss)

    loss.backward()

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            assert parameter.grad is None, name

        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name

    nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True,
    )

    optimizer.step()

    torch.cuda.synchronize()

    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total)
    print("Trainable parameters:", trainable)
    print("Trainable ratio:", trainable / total)

    print(
        "Peak allocated GPU memory (GiB):",
        torch.cuda.max_memory_allocated() / 1024**3,
    )

    print(
        "Peak reserved GPU memory (GiB):",
        torch.cuda.max_memory_reserved() / 1024**3,
    )

    print("Fine-tuning test passed.")
    
@app.local_entrypoint()
def benchmark_finetune():

    config = EXPERIMENT_CONFIG.copy()

    config["max_epochs"] = 1
    config["experiment_name"] = "benchmark_finetune"

    start = perf_counter()

    result = train_on_modal.remote(0, config)

    elapsed = perf_counter() - start

    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Total time: {elapsed / 60:.2f} minutes")
    print(f"Validation Macro-F1: {result['best_macro_f1']:.4f}")
