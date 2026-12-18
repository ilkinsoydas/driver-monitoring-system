from torch import nn

from .shared_cnn import SharedCNN


class SharedCNNV2(SharedCNN):
    """Keep the shared encoder layout with a higher-resolution first convolution."""

    def __init__(self) -> None:
        super().__init__()
        first = self.encoder[0]
        self.encoder[0] = nn.Conv2d(
            first.in_channels, first.out_channels, kernel_size=3, stride=2, padding=1,
            bias=False,
        )
