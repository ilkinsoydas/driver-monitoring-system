import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.models.cnn_tcn.train as training
from src.models.cnn_tcn.model import CNNTCN


@pytest.mark.parametrize('frames', [50, 100])
def test_projection_forward_backward(frames):
    torch.manual_seed(42)
    model = CNNTCN('combined_projection', tcn_channels=(32,) * 5)
    inputs = torch.randn(2, frames, 1283)
    inputs[..., -1] = 1
    captured = []
    handle = model.tcn.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    logits = model(inputs)
    handle.remove()
    assert model.cnn is None and model.input_dim == 64
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()
    expected = torch.cat([
        model.cnn_projection(inputs[..., :1280]),
        model.mediapipe_projection(inputs[..., 1280:]),
    ], dim=-1)
    assert captured[0].shape == (2, frames, 64)
    torch.testing.assert_close(captured[0], expected)
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    for module in [model.cnn_projection, model.mediapipe_projection,
                   model.tcn, model.classifier]:
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0


def test_projection_training(tmp_path):
    torch.manual_seed(42)
    features = torch.randn(4, 50, 1283)
    features[..., -1] = 1
    loader = DataLoader(TensorDataset(features, torch.tensor([0, 1, 0, 1])), batch_size=2)
    config = training.TrainingConfig(
        project_root=tmp_path, feature_extractor='combined_projection',
        tcn_channels=(32,) * 5, frame_stride=2, driver_balanced_sampling=True,
        weight_decay=.001, dropout=.2, batch_size=2, num_workers=0, max_epochs=1,
    )
    with (
        patch.object(training, 'create_combined_feature_dataloader', return_value=loader) as create_loader,
        patch.object(training, 'CNNTCN', wraps=CNNTCN) as create_model,
    ):
        result = training.train_fold(0, config, torch.device('cpu'), 'projection_sanity')
    assert create_model.call_count == 1
    assert [c.args[0] for c in create_loader.call_args_list] == ['train', 'validation']
    for call in create_loader.call_args_list:
        assert call.kwargs == dict(fold=0, batch_size=2, num_workers=0,
                                  project_root=tmp_path, frame_stride=2,
                                  driver_balanced_sampling=True)
    assert 0 <= result['best_macro_f1'] <= 1
    saved = json.loads(Path(result['config_path']).read_text())
    assert saved['model']['tcn_input_dim'] == 64
    assert saved['feature_extractor'] == 'combined_projection'
    checkpoint = torch.load(result['checkpoint_path'], weights_only=True)
    model = CNNTCN('combined_projection', tcn_channels=(32,) * 5)
    model.load_state_dict(checkpoint['model_state_dict'])
    assert all(torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values())



@pytest.mark.parametrize("projection_dim", [8, 32])
def test_combined_projection_tcn(projection_dim):

    model = CNNTCN(
        feature_extractor="combined_projection",
        tcn_channels=(32,) * 5,
        dropout=0.2,
        cnn_projection_dim=projection_dim,
    )

    inputs = torch.randn(4, 50, 1283)
    labels = torch.tensor([0, 1, 0, 1])

    assert model.input_dim == projection_dim + 32

    cnn_features = model.cnn_projection(inputs[..., :1280])
    mp_features = model.mediapipe_projection(inputs[..., 1280:])

    assert cnn_features.shape == (4, 50, projection_dim)
    assert mp_features.shape == (4, 50, 32)

    logits = model(inputs)

    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()