from typing import Literal

from torch import Tensor, nn

from .shared_cnn import SharedCNN
from .shared_cnn_v2 import SharedCNNV2


class CNNGRU(nn.Module):
    """Classify RGB video clips using shared frame features and a GRU."""

    def __init__(
        self, hidden_size: int = 128, num_classes: int = 2, *,
        pooling: Literal["last", "mean", "attention"] = "last",
        cnn: Literal["original", "v2"] = "original",
    ) -> None:
        super().__init__()
        if pooling not in ("last", "mean", "attention"):
            raise ValueError(f"Unsupported temporal pooling: {pooling!r}")
        if cnn not in ("original", "v2"):
            raise ValueError(f"Unsupported CNN variant: {cnn!r}")
        self.pooling = pooling
        self.cnn = SharedCNNV2() if cnn == "v2" else SharedCNN()
        self.gru = nn.GRU(
            input_size=self.cnn.output_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
            bidirectional=False,
        )
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.attention = (
            nn.Sequential(nn.Linear(hidden_size, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))
            if pooling == "attention" else None
        )

    def forward(self, clips: Tensor) -> Tensor:
        """Map [batch, time, 3, height, width] clips to [batch, num_classes] logits."""
        if self.attention is not None:
            logits, _ = self.forward_with_attention(clips)
            return logits
        frame_features = self.cnn(clips)  # [batch, time, cnn.output_dim]
        sequence, hidden = self.gru(frame_features)
        clip_features = sequence.mean(dim=1) if self.pooling == "mean" else hidden[-1]
        return self.classifier(clip_features)

    def forward_with_attention(self, clips: Tensor) -> tuple[Tensor, Tensor]:
        """Return clip logits and [batch, time] weights for attention analysis."""
        if self.attention is None:
            raise ValueError("Attention weights require pooling='attention'.")
        sequence, _ = self.gru(self.cnn(clips))
        scores = self.attention(sequence).squeeze(-1)
        weights = scores.softmax(dim=1)
        clip_features = (sequence * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(clip_features), weights
