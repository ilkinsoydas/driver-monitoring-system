import pytest
import torch

from src.models.cnn_tcn.model import CNNTCN
from src.models.cnn_tcn.train import TrainingConfig, create_optimizer


@pytest.mark.parametrize('exclude', [False, True])
def test_optimizer_groups(exclude):
    model = CNNTCN('combined_projection', tcn_channels=(32,) * 5)
    config = TrainingConfig(weight_decay=.001, exclude_weight_norm_v_from_decay=exclude)
    optimizer = create_optimizer(model, config)
    assert isinstance(optimizer, torch.optim.Adam)
    all_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == {id(p) for p in model.parameters()}
    assert all(group['lr'] == config.learning_rate for group in optimizer.param_groups)
    if exclude:
        direction, other = optimizer.param_groups
        expected = {id(p) for name, p in model.named_parameters()
                    if name.endswith('parametrizations.weight.original1')}
        assert expected
        assert {id(p) for p in direction['params']} == expected
        assert direction['weight_decay'] == 0
        assert other['weight_decay'] == .001
    else:
        assert len(optimizer.param_groups) == 1
        assert optimizer.param_groups[0]['weight_decay'] == .001
