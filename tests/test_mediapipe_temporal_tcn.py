import pytest
import torch
from torch import nn

from src.models.cnn_tcn.model import CNNTCN


@pytest.mark.parametrize("frames", [50, 100])
def test_mediapipe_temporal_tcn(frames):

    model = CNNTCN(
        feature_extractor="mediapipe_temporal",
        tcn_channels=(32,) * 5,
        dropout=0.2,
    )

    inputs = torch.randn(4, frames, 9)
    labels = torch.tensor([0, 1, 0, 1])

    logits = model(inputs)

    assert model.input_dim == 9
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()