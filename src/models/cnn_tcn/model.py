from torch import Tensor, nn
from pytorch_tcn import TCN

from src.models.shared_cnn import SharedCNN

class CNNTCN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        
        self.cnn = SharedCNN()
        self.tcn = TCN(
            num_inputs=self.cnn.output_dim,
            num_channels=[64, 64, 64, 64, 64],
            kernel_size=3,
            dilations=[1, 2, 4, 8, 16],
            dropout=0.2,
            causal=True,
            activation='relu',
            use_norm="weight_norm",
            input_shape="NLC",
        )
        self.classifier = nn.Linear(64, 2)
    
    def forward(self, clips: Tensor) -> Tensor:
        features = self.cnn(clips)           
        temporal = self.tcn(features)        
        return self.classifier(temporal[:, -1, :])  
    
if __name__ == "__main__":
    import torch

    torch.manual_seed(42)

    model = CNNTCN()
    clips = torch.rand(1, 100, 3, 224, 224)
    labels = torch.tensor([1], dtype=torch.long)

    logits = model(clips)
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()

    for name, module in [
        ("CNN", model.cnn),
        ("TCN", model.tcn),
        ("Classifier", model.classifier),
    ]:
        gradients = [
            parameter.grad
            for parameter in module.parameters()
            if parameter.requires_grad
        ]
        assert all(
            gradient is not None and torch.isfinite(gradient).all()
            for gradient in gradients
        )
        assert sum(gradient.abs().sum().item() for gradient in gradients) > 0
        print(f"{name}: gradyan akışı doğrulandı.")

    print("Giriş:", tuple(clips.shape))
    print("Çıkış:", tuple(logits.shape))
    print("Loss:", loss.item())