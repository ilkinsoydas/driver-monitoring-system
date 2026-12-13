"""Dört temporal başlığın ortak CNN ve başlangıç politikası."""
import hashlib
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.models.shared_cnn import SharedCNN

MODELS = ("vanilla_lstm", "stacked_lstm", "bilstm", "lstm_attention")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    hidden_size: int = 128
    dropout: float = 0.3
    patience: int = 5
    threshold: float = 0.5
    grad_clip: float = 1.0
    amp: bool = False


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cnn_digest(cnn):
    result = hashlib.sha256()
    for name, tensor in sorted(cnn.state_dict().items()):
        result.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


class CNNLSTM(nn.Module):
    def __init__(self, variant, config):
        super().__init__()
        if variant not in MODELS:
            raise ValueError(f"Bilinmeyen mimari: {variant}")
        self.variant = variant
        self.cnn = SharedCNN()
        hidden = config.hidden_size
        self.lstm = nn.LSTM(input_size=self.cnn.output_dim, hidden_size=hidden,
                            num_layers=2 if variant == "stacked_lstm" else 1,
                            bidirectional=variant == "bilstm",
                            batch_first=True, dropout=0.0)
        if variant == "lstm_attention":
            self.attention = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(),
                                           nn.Linear(hidden, 1, bias=False))
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(2 * hidden if variant == "bilstm" else hidden, 1)

    def temporal(self, features, return_attention=False):
        sequence, (hidden, _) = self.lstm(features)
        weights = None
        if self.variant == "lstm_attention":
            weights = self.attention(sequence).squeeze(-1).float().softmax(dim=1)
            pooled = (sequence * weights.unsqueeze(-1)).sum(dim=1)
        elif self.variant == "bilstm":
            pooled = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        else:
            pooled = hidden[-1]
        logits = self.classifier(self.dropout(pooled)).squeeze(-1)
        return (logits, weights) if return_attention else logits

    def forward(self, clips, return_attention=False):
        features = self.cnn(clips)
        return self.temporal(features, return_attention)


def initialize(variant, config, fold):
    seed_everything(config.seed + fold)
    model = CNNLSTM(variant, config)
    return model, cnn_digest(model.cnn)


def sampler_seed(config, fold, epoch):
    return config.seed + 100_000 * (fold + 1) + epoch


def self_check(config, fold):
    """Geçici CPU modelleri üzerinde eğitim ve çıkarım sözleşmesini dene."""
    fingerprints = set()
    for variant in MODELS:
        model, fingerprint = initialize(variant, config, fold)
        assert isinstance(model.cnn, SharedCNN)
        fingerprints.add(fingerprint)
        calls = []
        hook = model.cnn.register_forward_hook(lambda module, args, output: calls.append(tuple(output.shape)))
        optim = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        weight = next(model.cnn.parameters())
        before = weight.detach().clone()
        norm = next(m for m in model.cnn.modules() if isinstance(m, nn.BatchNorm2d))
        batches = norm.num_batches_tracked.clone()
        model.train()
        clips = torch.rand(2, 3, 3, 64, 64)
        logits, weights = model(clips, return_attention=True)
        assert calls == [(2, 3, model.cnn.output_dim)] and logits.shape == (2,)
        assert norm.training and norm.num_batches_tracked == batches + 1
        if weights is not None:
            assert weights.shape == (2, 3)
            torch.testing.assert_close(weights.sum(1), torch.ones(2))
        loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([0., 1.]))
        assert torch.isfinite(loss)
        loss.backward()
        for module in (model.cnn, model.lstm):
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in gradients)
            assert any(torch.count_nonzero(g) for g in gradients)
        optim.step()
        assert not torch.equal(weight, before)
        model.eval()
        state = cnn_digest(model.cnn)
        with torch.inference_mode():
            assert model(clips[:1]).shape == (1,)
        assert not norm.training and cnn_digest(model.cnn) == state
        hook.remove()
    assert len(fingerprints) == 1, "CNN başlangıçları eşit değil."
    return fingerprints.pop()

