"""Temporal classification from cached per-frame feature vectors."""

from typing import Literal

from torch import Tensor, nn


class FeatureGRU(nn.Module):
    """Map [batch, time, input_size] feature sequences to two class logits."""

    def __init__(
        self, input_size: int, hidden_size: int = 128, *,
        pooling: Literal["last", "mean", "attention"] = "last",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if pooling not in ("last", "mean", "attention"):
            raise ValueError(f"Unsupported temporal pooling: {pooling!r}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Classifier dropout must be in [0, 1).")
        self.pooling = pooling
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 2)
        self.classifier_dropout = nn.Dropout(p=dropout)
        self.attention = (
            nn.Sequential(nn.Linear(hidden_size, 64), nn.Tanh(), nn.Linear(64, 1, bias=False))
            if pooling == "attention" else None
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[-1] != self.gru.input_size:
            raise ValueError(f"Expected [batch, time, {self.gru.input_size}] features")
        sequence, hidden = self.gru(features)
        if self.attention is not None:
            weights = self.attention(sequence).softmax(dim=1)
            pooled = (weights * sequence).sum(dim=1)
        else:
            pooled = sequence.mean(dim=1) if self.pooling == "mean" else hidden[-1]
        return self.classifier(self.classifier_dropout(pooled))
