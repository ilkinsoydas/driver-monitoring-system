import torch

from src.models.cnn_tcn.model import CNNTCN


def test_combined_tcn():
    model = CNNTCN(
        feature_extractor="combined",
        tcn_channels=(32,) * 5,
        dropout=0.2,
    )

    x = torch.randn(4, 50, 1283)
    output = model(x)

    assert output.shape == (4, 2)
    assert torch.isfinite(output).all()

    output.mean().backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()