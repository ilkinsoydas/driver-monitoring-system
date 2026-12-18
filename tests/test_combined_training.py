from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import src.models.cnn_tcn.train as training


def test_combined_training(tmp_path):
    torch.manual_seed(42)
    features = torch.randn(4, 50, 1283)
    features[:, :, -1] = 1
    labels = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(features, labels), batch_size=2)

    config = training.TrainingConfig(
        project_root=tmp_path,
        feature_extractor="combined",
        tcn_channels=(32,) * 5,
        frame_stride=2,
        driver_balanced_sampling=True,
        batch_size=2,
        num_workers=0,
        max_epochs=1,
    )

    with (
        patch.object(
            training, "create_combined_feature_dataloader", return_value=loader
        ) as create_loader,
        patch.object(training, "CNNTCN", wraps=training.CNNTCN) as create_model,
    ):
        result = training.train_fold(
            fold=0,
            config=config,
            device=torch.device("cpu"),
            experiment_name="combined_sanity",
        )

    assert create_model.call_count == 1
    assert create_model.call_args.kwargs["feature_extractor"] == "combined"
    assert [call.args[0] for call in create_loader.call_args_list] == [
        "train", "validation"
    ]
    for call in create_loader.call_args_list:
        assert call.kwargs == {
            "fold": 0,
            "batch_size": 2,
            "num_workers": 0,
            "project_root": tmp_path,
            "frame_stride": 2,
            "driver_balanced_sampling": True,
        }

    assert result["best_epoch"] == 1
    assert 0 <= result["best_macro_f1"] <= 1
    checkpoint = torch.load(
        result["checkpoint_path"], map_location="cpu", weights_only=True
    )
    assert checkpoint["fold"] == 0
    assert all(
        torch.isfinite(value).all()
        for value in checkpoint["model_state_dict"].values()
    )