import torch
from torch import Tensor, nn


class SharedCNN(nn.Module):
    """Encode each RGB frame into a feature vector shared by temporal models."""

    output_dim = 128

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                64,
                self.output_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.output_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(start_dim=1),
        )

    def forward(self, clips: Tensor) -> Tensor:
        if clips.ndim != 5:
            raise ValueError(
                "Expected clips with shape [batch, time, channels, height, width]."
            )
        if clips.shape[2] != 3:
            raise ValueError(f"Expected 3 RGB channels, got {clips.shape[2]}.")

        batch_size, frame_count, channels, height, width = clips.shape
        if min(batch_size, frame_count, height, width) <= 0:
            raise ValueError(
                "Batch, frame, height, and width dimensions must be non-zero."
            )

        frame_features = self.encoder(
            clips.reshape(batch_size * frame_count, channels, height, width)
        )
        return frame_features.reshape(batch_size, frame_count, self.output_dim)
