import torch
from torch import nn

from src.data.combined_feature_dataset import CombinedFeatureDataset
from src.models.cnn_tcn.model import CNNTCN


def test_combined_temporal_dataset():

    dataset = CombinedFeatureDataset(
        split="validation",
        fold=0,
        project_root=".",
        frame_stride=2,
        use_temporal_features=True,
    )

    assert len(dataset) == 391

    features, label = dataset[0]

    assert features.shape == (50, 1289)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert label in [0, 1]

    cnn_index, mp_index = dataset.pairs[0]

    cnn_features, _ = dataset.cnn_dataset[cnn_index]
    mp_features, _ = dataset.mp_dataset[mp_index]

    torch.testing.assert_close(
        features[..., :1280], cnn_features
    )

    torch.testing.assert_close(
        features[..., 1280:], mp_features
    )


def test_combined_temporal_projection():

    model = CNNTCN(
        feature_extractor="combined_temporal_projection",
        cnn_projection_dim=8,
        tcn_channels=(32,) * 5,
        dropout=0.2,
    )

    inputs = torch.randn(4, 50, 1289)
    labels = torch.tensor([0, 1, 0, 1])

    assert model.input_dim == 40

    cnn_features = model.cnn_projection(inputs[..., :1280])
    mp_features = model.mediapipe_projection(inputs[..., 1280:])

    assert cnn_features.shape == (4, 50, 8)
    assert mp_features.shape == (4, 50, 32)

    logits = model(inputs)

    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, labels)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()