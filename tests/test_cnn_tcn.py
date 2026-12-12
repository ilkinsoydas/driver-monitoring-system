import torch
from torch import nn

from src.models.cnn_tcn.model import CNNTCN


def check_model(feature_extractor, input_shape):
    torch.manual_seed(42)

    model = CNNTCN(feature_extractor=feature_extractor)

    inputs = torch.rand(*input_shape)
    labels = torch.randint(0, 2, (input_shape[0],))

    logits = model(inputs)

    assert logits.shape == (input_shape[0], 2)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, labels)
    assert torch.isfinite(loss)

    loss.backward()

    modules = [
        ("TCN", model.tcn),
        ("Classifier", model.classifier),
    ]

    if model.cnn is not None:
        modules.append(("CNN", model.cnn))

    print(f"\nFeature extractor: {feature_extractor}")

    for name, module in modules:
        gradients = [
            p.grad for p in module.parameters()
            if p.requires_grad
        ]

        assert gradients
        assert all(
            g is not None and torch.isfinite(g).all()
            for g in gradients
        )
        assert sum(g.abs().sum().item() for g in gradients) > 0

        print(f"{name}: gradyan akışı doğrulandı.")

    print("Giriş:", tuple(inputs.shape))
    print("Çıkış:", tuple(logits.shape))
    print("Loss:", loss.item())


def test_shared_cnn():
    check_model("shared_cnn", (1, 100, 3, 224, 224))


def test_efficientnet_b0():
    check_model("efficientnet_b0", (16, 100, 1280))


    
def test_reduced_capacity():
    for channels in [(64,) * 5, (32,) * 5]:
        model = CNNTCN(
            feature_extractor="efficientnet_b0",
            tcn_channels=channels,
        )

        inputs = torch.rand(16, 100, 1280)
        logits = model(inputs)

        assert logits.shape == (16, 2)
        assert torch.isfinite(logits).all()

        logits.mean().backward()

        param_count = sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

        print(f"Kanallar: {channels}")
        print(f"Parametre sayısı: {param_count:,}")
        print(f"Çıkış: {tuple(logits.shape)}")
        

if __name__ == "__main__":
    test_shared_cnn()
    test_efficientnet_b0()
    test_reduced_capacity()

    print("\nTüm model testleri başarılı.")