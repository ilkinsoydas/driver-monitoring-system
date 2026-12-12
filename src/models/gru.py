from typing import Literal

from torch import Tensor, nn

from .shared_cnn import SharedCNN


class CNNGRU(nn.Module):
    """Classify RGB video clips using shared frame features and a GRU."""

    def __init__(
        self, hidden_size: int = 128, num_classes: int = 2, *,
        pooling: Literal["last", "mean"] = "last",
    ) -> None:
        super().__init__()
        if pooling not in ("last", "mean"):
            raise ValueError(f"Unsupported temporal pooling: {pooling!r}")
        self.pooling = pooling
        self.cnn = SharedCNN()
        self.gru = nn.GRU(
            input_size=self.cnn.output_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, clips: Tensor) -> Tensor:
        """Map [batch, time, 3, height, width] clips to [batch, num_classes] logits."""
        frame_features = self.cnn(clips)  # [batch, time, cnn.output_dim]
        # Both reductions produce [batch, hidden_size] from the GRU outputs.
        sequence, hidden = self.gru(frame_features)
        clip_features = sequence.mean(dim=1) if self.pooling == "mean" else hidden[-1]
        return self.classifier(clip_features)
