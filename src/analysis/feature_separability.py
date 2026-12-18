"""Compare frozen CNNGRU representations on driver-disjoint development splits."""

import argparse
import csv
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from tqdm import tqdm

from src.experiment_outputs import CNN_ANALYSES, resolve_experiment_path
from src.analysis.cnn_gru_features import CLASSES, load_checkpoint
from src.data import create_video_dataloader
from src.models import CNNGRU
from src.training.reporting import plt, write_csv, write_json
from src.training.train import check_split_metadata

MODES = ("last", "mean", "attention")
SOURCES = ("cnn", "gru")


def frozen_vectors(model: CNNGRU, clips: Tensor) -> tuple[Tensor, Tensor]:
    """Return the clip mean of CNN frame vectors and the actual classifier input."""
    cnn_vectors: list[Tensor] = []
    classifier_inputs: list[Tensor] = []
    with model.cnn.register_forward_hook(
        lambda module, inputs, output: cnn_vectors.append(output.mean(dim=1))
    ), model.classifier.register_forward_pre_hook(
        lambda module, inputs: classifier_inputs.append(inputs[0])
    ), torch.inference_mode():
        model(clips)
    cnn, gru = cnn_vectors[0], classifier_inputs[0]
    return cnn.cpu(), gru.cpu()


def metadata_by_split(project_root: Path, loaders: dict, fold: int) -> dict[str, list[dict]]:
    split_path = project_root / "data/metadata/data_splits.csv"
    check_split_metadata(split_path)
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        partition = {
            row["göreli dosya yolu"]: row
            for row in csv.DictReader(stream, delimiter=";") if row["split"] == "train_val"
        }
    report_path = split_path.with_name("preprocessing_results.csv")
    with report_path.open(encoding="utf-8-sig", newline="") as stream:
        processed = {
            (project_root / row["saved_path"]).resolve(): row["video_path"]
            for row in csv.DictReader(stream, delimiter=";") if row["quality_status"] == "passed"
        }

    result = {}
    for split, loader in loaders.items():
        rows = []
        for sample in loader.dataset.samples:
            video = processed[sample.path]
            record = partition[video]
            is_validation = int(record["fold"]) == fold
            if (split == "validation") != is_validation or record["sınıf"] != CLASSES[sample.label]:
                raise ValueError(f"Unexpected fold or label for {video}")
            rows.append({"video": video, "driver_id": record["driver_id"], "label": sample.label})
        result[split] = rows
    for key in ("driver_id", "video"):
        train_ids = {row[key] for row in result["train"]}
        validation_ids = {row[key] for row in result["validation"]}
        if train_ids & validation_ids:
            raise ValueError(f"Train and validation overlap on {key}")
    train_paths = {s.path for s in loaders["train"].dataset.samples}
    validation_paths = {s.path for s in loaders["validation"].dataset.samples}
    if train_paths & validation_paths:
        raise ValueError("Train and validation overlap on processed paths")
    return result


def extract_features(
    models: dict[str, CNNGRU], loader, metadata: list[dict], device: torch.device, split: str
) -> dict[str, np.ndarray]:
    features = {f"{mode}_{source}": [] for mode in models for source in SOURCES}
    seen_labels = []
    # Validation is already sequential. For training, let the caller supply a sequential sampler.
    for clips, labels in tqdm(loader, desc=f"Extract {split}", unit="batch"):
        clips = clips.to(device)
        seen_labels.extend(labels.tolist())
        for mode, model in models.items():
            for source, values in zip(SOURCES, frozen_vectors(model, clips)):
                features[f"{mode}_{source}"].append(values.numpy())
    if seen_labels != [row["label"] for row in metadata]:
        raise ValueError(f"Feature ordering does not match metadata for {split}")
    arrays = {name: np.concatenate(values) for name, values in features.items()}
    for name, values in arrays.items():
        if values.shape != (len(metadata), 128) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {split} embeddings for {name}: {values.shape}")
    return arrays


def fit_linear_probe(features: np.ndarray, labels: np.ndarray, seed: int):
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000, random_state=seed))
    return probe.fit(features, labels)


def probe_metrics(probe, validation: np.ndarray, labels: np.ndarray) -> dict:
    predicted = probe.predict(validation)
    scores = probe.predict_proba(validation)[:, 1]
    return {
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": balanced_accuracy_score(labels, predicted),
        "f1": f1_score(labels, predicted, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
        "validation_clips": len(labels),
    }


def plot_embedding(
    coordinates: np.ndarray, metadata: list[dict], train_count: int,
    name: str, method: str, destination: Path,
) -> None:
    labels = np.array([row["label"] for row in metadata])
    drivers = np.array([row["driver_id"] for row in metadata])
    colors = plt.get_cmap("tab20").colors
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    indices = np.arange(len(metadata))
    for column, (split, mask) in enumerate((("Training", indices < train_count),
                                           ("Validation", indices >= train_count))):
        driver_colors = {driver: colors[i] for i, driver in enumerate(sorted(set(drivers)))}
        for row, (values, palette) in enumerate((
            (labels, {0: "#1f77b4", 1: "#df622d"}),
            (drivers, driver_colors),
        )):
            ax = axes[row, column]
            for value in sorted(set(values[mask])):
                selected = mask & (values == value)
                label = CLASSES[value] if row == 0 else value
                ax.scatter(*coordinates[selected].T, s=9, alpha=.65, color=palette[value], label=label)
            ax.set(title=f"{split} | {'class' if row == 0 else 'driver'}",
                   xlabel=f"{method} 1", ylabel=f"{method} 2")
            ax.legend(loc="best", fontsize=7, ncols=2, markerscale=1.4)
    fig.suptitle(f"Fold 0 | {name.upper()} frozen features | {method}")
    fig.savefig(destination)
    plt.close(fig)


def analyze_embeddings(arrays: dict, metadata: dict, directory: Path, seed: int) -> None:
    train_rows, validation_rows = metadata["train"], metadata["validation"]
    combined_metadata = train_rows + validation_rows
    train_labels = np.array([row["label"] for row in train_rows])
    validation_labels = np.array([row["label"] for row in validation_rows])
    metrics = []
    explained = []
    for name, train in arrays["train"].items():
        validation = arrays["validation"][name]
        probe = fit_linear_probe(train, train_labels, seed)
        metrics.append({"representation": name, **probe_metrics(probe, validation, validation_labels)})
        scaler = probe.named_steps["standardscaler"]
        train_scaled = scaler.transform(train)
        validation_scaled = scaler.transform(validation)
        pca = PCA(svd_solver="full").fit(train_scaled)
        explained.extend(
            {"representation": name, "component": i, "explained_variance_ratio": ratio}
            for i, ratio in enumerate(pca.explained_variance_ratio_, start=1)
        )
        pca_space = pca.transform(np.vstack((train_scaled, validation_scaled)))
        projections = {
            "PCA": pca_space[:, :2],
            "t-SNE": TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                          random_state=seed).fit_transform(pca_space[:, :50]),
        }
        for method, coordinates in projections.items():
            stem = f"{name}_{method.lower().replace('-', '')}"
            plot_embedding(coordinates, combined_metadata, len(train), name, method, directory / f"{stem}.svg")
            write_csv(directory / f"{stem}.csv", [
                {**row, "split": "train" if i < len(train) else "validation", "x": point[0], "y": point[1]}
                for i, (row, point) in enumerate(zip(combined_metadata, coordinates))
            ])
        print(f"{name}: {metrics[-1]}", flush=True)
    write_csv(directory / "linear_probe_metrics.csv", metrics)
    write_csv(directory / "pca_explained_variance.csv", explained)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument(f"--{mode}", type=Path, required=True, help=f"Fold 0 {mode} best.pt")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)

    device_name = args.device
    if device_name == "auto":
        device_name = "mps" if torch.backends.mps.is_available() else "cpu"
    if device_name == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    device = torch.device(device_name)
    models = {}
    checkpoints = {}
    for mode in MODES:
        path = getattr(args, mode)
        path = resolve_experiment_path(path, args.project_root)
        model, epoch = load_checkpoint(0, path, mode)
        models[mode] = model.requires_grad_(False).to(device)
        checkpoints[mode] = {"path": str(path.resolve()), "epoch": epoch}

    loaders = {
        split: create_video_dataloader(split, fold=0, batch_size=args.batch_size,
                                       num_workers=args.num_workers, project_root=args.project_root)
        for split in ("train", "validation")
    }
    metadata = metadata_by_split(args.project_root, loaders, fold=0)
    # Sequential analysis order associates every embedding with its original driver and clip.
    train_loader = loaders["train"]
    loaders["train"] = torch.utils.data.DataLoader(
        train_loader.dataset, batch_size=args.batch_size, num_workers=args.num_workers,
    )
    output = args.project_root / "outputs" / CNN_ANALYSES
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="cnngru-feature-separability-", dir=output))
    print(f"Results: {directory.resolve()} | device={device}", flush=True)
    for split, rows in metadata.items():
        write_csv(directory / f"{split}_manifest.csv", rows)
    write_json(directory / "summary.json", {
        "fold": 0, "seed": args.seed, "device": str(device), "checkpoints": checkpoints,
        "splits": {
            split: {"clips": len(rows), "drivers": sorted({r["driver_id"] for r in rows}),
                    "class_counts": dict(Counter(CLASSES[r["label"]] for r in rows))}
            for split, rows in metadata.items()
        },
        "fit_scope": {
            "scaler_probe_pca": "training only", "tsne": "joint train and validation, visualization only",
        },
        "probe": {"C": 1.0, "max_iter": 2000, "positive_class": CLASSES[1]},
        "tsne": {"perplexity": 30, "input": "first 50 train-fitted PCA components"},
    })
    arrays = {}
    for split, loader in loaders.items():
        arrays[split] = extract_features(models, loader, metadata[split], device, split)
        np.savez_compressed(directory / f"{split}_features.npz", **arrays[split])
    analyze_embeddings(arrays, metadata, directory, args.seed)


if __name__ == "__main__":
    main()
