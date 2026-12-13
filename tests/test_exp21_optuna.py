from types import SimpleNamespace

import pytest
import torch

from src.models.cnn_tcn import optuna_search as search
from src.models.cnn_tcn.model import CNNTCN


class StubTrial:
    number = 0

    def __init__(self, prune=False):
        self.user_attrs = {}
        self.steps = []
        self.prune = prune

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value

    def suggest_categorical(self, name, choices):
        assert search.BASELINE[name] in choices
        return search.BASELINE[name]

    def suggest_float(self, name, low, high, log):
        assert log and low <= search.BASELINE[name] <= high
        return search.BASELINE[name]

    def report(self, value, step):
        self.steps.append((step, value))

    def should_prune(self):
        return self.prune


@pytest.mark.parametrize("blocks,kernel,width", [(3, 5, 16), (4, 3, 64), (5, 3, 32)])
def test_dynamic_tcn(blocks, kernel, width):
    model = CNNTCN("combined_projection", (width,) * blocks, kernel_size=kernel,
                   cnn_projection_dim=8)
    assert model.tcn.dilations == [2**i for i in range(blocks)]
    assert all(b.conv1.kernel_size == b.conv2.kernel_size == (kernel,) for b in model.tcn.network)
    assert model(torch.zeros(2, 50, 1283)).shape == (2, 2)


def test_reference_config(tmp_path):
    trial = StubTrial()
    config = search.configure(trial, tmp_path)
    assert trial.user_attrs["receptive_field"] == 125
    assert config.tcn_channels == (32,) * 5 and config.cnn_projection_dim == 8
    assert config.frame_stride == 2 and config.exclude_weight_norm_v_from_decay
    assert (config.max_epochs, config.patience, config.seed) == (20, 5, 42)


def test_fold_pruning_and_resume(monkeypatch):
    calls = []
    def fake_fold(fold, config, device, name):
        calls.append(fold)
        return dict(best_epoch=1, best_macro_f1=0.6+fold/10, checkpoint_path="fake",
                    history=[dict(validation_tn=4, validation_fp=1, validation_fn=2, validation_tp=3)])

    monkeypatch.setattr(search, "train_fold", fake_fold)
    trial = StubTrial(prune=True)
    config = SimpleNamespace(num_folds=4)
    assert search.evaluate(trial, config, lambda: None) is None
    assert calls == [0] and "oof_macro_f1" not in search.summary(trial.user_attrs["folds"])
    trial.prune = False
    assert search.evaluate(trial, config, lambda: None) == pytest.approx(0.75)
    assert calls == [0, 1, 2, 3]
    assert [step for step, _ in trial.steps] == [1, 2, 3, 4]
    assert [score for _, score in trial.steps] == pytest.approx([.6, .65, .7, .75])
    stats = search.summary(trial.user_attrs["folds"])
    assert stats["oof_macro_f1"] == pytest.approx(4/11 + 3/9)
    assert (stats["fp"], stats["fn"]) == (4, 8)
