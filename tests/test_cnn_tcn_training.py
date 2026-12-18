import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.models.cnn_tcn.train as training

torch.set_num_threads(2)
training.set_seed(42)
device = torch.device("cpu")

clips = torch.rand(4, 3, 3, 32, 32)
labels = torch.tensor([0, 1, 0, 1])
loader = DataLoader(TensorDataset(clips, labels), batch_size=2)

# Forward, loss, backward ve optimizer güncellemesi.
model = training.CNNTCN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
before = [parameter.detach().clone() for parameter in model.parameters()]

train_metrics = training.train_one_epoch(
    model, loader, optimizer, criterion, device, gradient_clip=1.0
)
assert torch.isfinite(torch.tensor(train_metrics["loss"]))
assert all(
    parameter.grad is not None and torch.isfinite(parameter.grad).all()
    for parameter in model.parameters()
)
assert any(
    not torch.equal(old, new)
    for old, new in zip(before, model.parameters())
)
assert optimizer.state

# Validation sonuçlarını tüm örnekler üzerinden bağımsız hesapla.
validation_metrics = training.validate_one_epoch(
    model, loader, criterion, device
)
with torch.no_grad():
    logits = torch.cat([model(batch) for batch, _ in loader])
assert logits.shape == (4, 2)

expected_loss = criterion(logits, labels).item()
predictions = logits.argmax(dim=1)
class_f1 = []

for label in (0, 1):
    tp = ((predictions == label) & (labels == label)).sum().item()
    fp = ((predictions == label) & (labels != label)).sum().item()
    fn = ((predictions != label) & (labels == label)).sum().item()
    class_f1.append(2 * tp / max(2 * tp + fp + fn, 1))

assert abs(validation_metrics["loss"] - expected_loss) < 1e-6
assert abs(validation_metrics["macro_f1"] - sum(class_f1) / 2) < 1e-6

# Gerçek Dataset yerine yapay loader; bütün çıktılar geçici dizinde.
with TemporaryDirectory() as directory:
    config = training.TrainingConfig(
        batch_size=2,
        max_epochs=2,
        patience=1,
        num_folds=4,
        output_dir=Path(directory),
    )

    with patch.object(
        training, "create_video_dataloader", return_value=loader
    ):
        result = training.run_cross_validation(
            config, device, experiment_name="sanity"
        )

    run_dirs = set()
    for fold in result["fold_results"]:
        run_dir = Path(fold["run_dir"])
        run_dirs.add(run_dir)

        saved_config = json.loads(
            (run_dir / "config.json").read_text(encoding="utf-8")
        )
        assert saved_config["fold"] == fold["fold"]
        assert saved_config["experiment_name"] == "sanity"
        assert saved_config["max_epochs"] == 2
        assert saved_config["model"]["receptive_field"] == 125

        with (run_dir / "metrics.csv").open(newline="") as file:
            metrics = list(csv.DictReader(file))
        assert 1 <= len(metrics) <= 2
        assert metrics[0]["is_best"] == "True"
        assert {"train_loss", "validation_loss", "validation_macro_f1",
                "is_best"} <= metrics[0].keys()

        checkpoint = torch.load(
            run_dir / "best_model.pt",
            map_location=device,
            weights_only=True,
        )
        assert checkpoint["epoch"] == fold["best_epoch"]
        assert checkpoint["validation_macro_f1"] == fold["best_macro_f1"]
        training.CNNTCN().load_state_dict(checkpoint["model_state_dict"])
        best_row = metrics[fold["best_epoch"] - 1]
        assert float(best_row["validation_macro_f1"]) == fold["best_macro_f1"]

    assert len(run_dirs) == 4
    with Path(result["summary_path"]).open(newline="") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 4
    for row, fold in zip(summary, result["fold_results"]):
        assert int(row["fold"]) == fold["fold"]
        assert int(row["best_epoch"]) == fold["best_epoch"]
        assert float(row["best_macro_f1"]) == fold["best_macro_f1"]
        assert row["run_dir"] == fold["run_dir"]
        assert float(row["mean_macro_f1"]) == result["mean_macro_f1"]
        assert float(row["std_macro_f1"]) == result["std_macro_f1"]

print("Sanity test geçti. Yalnızca yapay veri kullanıldı; geçici çıktılar silindi.")