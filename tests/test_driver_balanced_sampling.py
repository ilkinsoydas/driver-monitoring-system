from collections import Counter

import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.feature_dataset import create_feature_dataloader

torch.manual_seed(42)

for fold in range(4):
    train_loader = create_feature_dataloader(
        split="train",
        fold=fold,
        driver_balanced_sampling=True,
    )

    validation_loader = create_feature_dataloader(
        split="validation",
        fold=fold,
        driver_balanced_sampling=True,
    )

    dataset = train_loader.dataset
    weights = dataset.get_sampling_weights()

    assert len(weights) == len(dataset)
    assert torch.isfinite(weights).all()
    assert (weights > 0).all()

    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    assert not isinstance(
        validation_loader.sampler, WeightedRandomSampler
    )

    groups = [
        (driver_id, label)
        for driver_id, (_, label)
        in zip(dataset.driver_ids, dataset.samples)
    ]

    original_counts = Counter(groups)

    group_weights = {}

    for group, weight in zip(groups, weights.tolist()):
        group_weights[group] = group_weights.get(group, 0) + weight

    assert all(
        abs(weight - 1.0) < 1e-8
        for weight in group_weights.values()
    )

    sampled_indices = list(train_loader.sampler)

    assert len(sampled_indices) == len(dataset)

    sampled_counts = Counter(
        groups[index] for index in sampled_indices
    )

    records = []

    for driver_id, label in sorted(original_counts):
        group = (driver_id, label)

        records.append({
            "driver": driver_id,
            "class": "Normal" if label == 0 else "Uykulu",
            "original_count": original_counts[group],
            "sampled_count": sampled_counts[group],
            "total_weight": group_weights[group],
        })

    print(f"\nFold {fold}")
    print(pd.DataFrame(records).round(4).to_string(index=False))

    print(f"Benzersiz seçilen video: {len(set(sampled_indices))}")
    print(f"Toplam seçilen video: {len(sampled_indices)}")
    print("Tüm kontroller başarılı.")