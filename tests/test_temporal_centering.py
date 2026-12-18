import torch

from src.data.feature_dataset import FeatureDataset

for split in ["train", "validation"]:
    original_dataset = FeatureDataset(
        split=split,
        fold=0,
        temporal_centering=False,
    )

    centered_dataset = FeatureDataset(
        split=split,
        fold=0,
        temporal_centering=True,
    )

    original, original_label = original_dataset[0]
    centered, centered_label = centered_dataset[0]

    expected = original - original.mean(dim=0, keepdim=True)

    assert original.shape == centered.shape == (100, 1280)
    assert centered.dtype == torch.float32
    assert torch.isfinite(centered).all()
    assert original_label == centered_label

    assert torch.allclose(centered, expected, atol=1e-6)

    assert torch.allclose(
        centered.mean(dim=0),
        torch.zeros(1280),
        atol=1e-6,
    )

    print(f"\nSplit: {split}")
    print(f"Shape: {centered.shape}")
    print(f"Merkezleme öncesi: {original.mean(dim=0).abs().mean():.8f}")
    print(f"Merkezleme sonrası: {centered.mean(dim=0).abs().mean():.8f}")
    print("Tüm kontroller başarılı.")