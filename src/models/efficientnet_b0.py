import torch
from torch import Tensor, nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class FrozenEfficientNetB0(nn.Module):
    output_dim = 1280

    def __init__(self) -> None:
        super().__init__()

        self.backbone = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        self.backbone.classifier = nn.Identity()
        self.backbone.requires_grad_(False)

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, clips: Tensor) -> Tensor:
        if clips.ndim != 5 or clips.shape[2:] != (3, 224, 224):
            raise ValueError("Girdi (B, T, 3, 224, 224) olmalı.")

        batch_size, frame_count = clips.shape[:2]
        frames = clips.reshape(-1, 3, 224, 224)
        frames = (frames - self.mean) / self.std

        features = self.backbone(frames)
        return features.reshape(batch_size, frame_count, self.output_dim)
    
class PartialEfficientNetB0(nn.Module):

    output_dim = 1280

    def __init__(self) -> None:
        super().__init__()

        self.backbone = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        self.backbone.classifier = nn.Identity()

        # Önce tüm katmanları dondur
        self.backbone.requires_grad_(False)

        # Son MBConv aşamasını ve son convolution katmanını aç
        self.backbone.features[-2:].requires_grad_(True)

        # Batch Normalization parametrelerini dondur
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.requires_grad_(False)

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

        self.train()

    def train(self, mode: bool = True):

        super().train(mode)

        # Dondurulmuş blokları evaluation modunda tut
        for block in self.backbone.features[:-2]:
            block.eval()

        # BatchNorm istatistiklerinin değişmesini engelle
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        return self

    def forward(self, clips: Tensor) -> Tensor:

        if clips.ndim != 5 or clips.shape[2:] != (3, 224, 224):
            raise ValueError("Girdi (B, T, 3, 224, 224) olmalı.")

        batch_size, frame_count = clips.shape[:2]

        frames = clips.reshape(-1, 3, 224, 224)
        frames = (frames - self.mean) / self.std

        # Dondurulmuş katmanlar
        with torch.no_grad():
            features = self.backbone.features[:-2](frames)

        # Eğitilebilir son katmanlar
        features = self.backbone.features[-2:](features)

        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)

        return features.reshape(
            batch_size,
            frame_count,
            self.output_dim,
        )