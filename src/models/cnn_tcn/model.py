from torch import Tensor, nn, cat
from pytorch_tcn import TCN

from src.models.shared_cnn import SharedCNN
from src.models.efficientnet_b0 import PartialEfficientNetB0


class CNNTCN(nn.Module):
    def __init__(
        self,
        feature_extractor: str = "shared_cnn",
        tcn_channels: tuple[int, ...] = (64, 64, 64, 64, 64),
        dropout: float = 0.2,
        cnn_projection_dim: int = 32,
        cnn_projection_dropout: float = 0.0,
        temporal_pooling: str = "last",
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if not tcn_channels or any(c <= 0 for c in tcn_channels):
            raise ValueError("Pozitif kanal değerleri girilmelidir.")
        if temporal_pooling not in {"last", "mean"}:
            raise ValueError("Geçersiz temporal pooling yöntemi.")

        self.temporal_pooling = temporal_pooling

        self.feature_extractor = feature_extractor

        if feature_extractor == "shared_cnn":
            self.cnn = SharedCNN()
            self.input_dim = self.cnn.output_dim
        elif feature_extractor == "efficientnet_b0":
            self.cnn = None
            self.input_dim = 1280
        elif feature_extractor == "mediapipe":
            self.cnn = None
            self.input_dim = 3
        elif feature_extractor == "mediapipe_temporal":
            self.cnn = None
            self.input_dim = 9
        elif feature_extractor == "combined":
            self.cnn = None
            self.input_dim = 1283
        
        elif feature_extractor in {
            "combined_projection",
            "combined_temporal_projection",
            "combined_finetune",
        }:
            self.cnn = (
                PartialEfficientNetB0()
                if feature_extractor == "combined_finetune"
                else None
            )
            self.input_dim = cnn_projection_dim + 32

            mp_input_dim = (
                9 if feature_extractor == "combined_temporal_projection"
                else 3
            )

            self.cnn_projection = nn.Sequential(
                nn.Linear(1280, cnn_projection_dim),
                nn.ReLU(),
                nn.Dropout(cnn_projection_dropout),
            )

            self.mediapipe_projection = nn.Sequential(
                nn.Linear(mp_input_dim, 32),
                nn.ReLU(),
            )
        else:
            raise ValueError(
                f"Geçersiz feature extractor: {feature_extractor}"
            )

        self.tcn = TCN(
            num_inputs=self.input_dim,
            num_channels=list(tcn_channels),
            kernel_size=kernel_size,
            dilations=[2**i for i in range(len(tcn_channels))],
            dropout=dropout,
            causal=True,
            activation="relu",
            use_norm="weight_norm",
            input_shape="NLC",
        )
        self.classifier = nn.Linear(tcn_channels[-1], 2)

    def forward(
        self,
        inputs: Tensor | tuple[Tensor, Tensor],
    ) -> Tensor:

        if self.feature_extractor == "combined_finetune":

            clips, mp_features = inputs

            cnn_features = self.cnn(clips)

            features = cat([
                self.cnn_projection(cnn_features),
                self.mediapipe_projection(mp_features),
            ], dim=-1)

        elif self.feature_extractor in {
            "combined_projection",
            "combined_temporal_projection",
        }:

            features = cat([
                self.cnn_projection(inputs[..., :1280]),
                self.mediapipe_projection(inputs[..., 1280:]),
            ], dim=-1)

        else:
            features = (
                self.cnn(inputs)
                if self.cnn is not None
                else inputs
            )

        temporal = self.tcn(features)

        if self.temporal_pooling == "mean":
            pooled = temporal.mean(dim=1)
        else:
            pooled = temporal[:, -1, :]

        return self.classifier(pooled)