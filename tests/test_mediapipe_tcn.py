import pytest
import torch

from src.models.cnn_tcn.model import CNNTCN


@pytest.mark.parametrize("frames", [100, 50])
def test_mediapipe_tcn(frames):
    torch.manual_seed(42)
    model = CNNTCN(
        feature_extractor="mediapipe",
        tcn_channels=(32, 32, 32, 32, 32),
    )
    inputs = torch.randn(2, frames, 3)
    inputs[:, :, 2] = torch.randint(0, 2, (2, frames)).float()
    labels = torch.tensor([0, 1])

    assert model.cnn is None
    assert model.input_dim == 3

    logits = model(inputs)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.requires_grad
    )