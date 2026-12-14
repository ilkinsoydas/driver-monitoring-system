import unittest
from unittest.mock import Mock

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.engine import run_phase


class TrainingAugmentationTests(unittest.TestCase):
    def test_validation_receives_original_clips_and_training_receives_augmented_clips(self) -> None:
        clips = torch.rand(2, 2, 3, 4, 4)
        labels = torch.tensor([0, 1])
        loader = DataLoader(TensorDataset(clips, labels), batch_size=2)
        model = nn.Sequential(nn.Flatten(), nn.Linear(2 * 3 * 4 * 4, 2))
        observed = []

        def capture_input(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            observed.append(inputs[0].clone())

        model.register_forward_pre_hook(capture_input)
        augmentation = Mock(side_effect=lambda batch: 1 - batch)
        criterion = Mock(wraps=nn.CrossEntropyLoss())
        device = torch.device("cpu")
        run_phase(model, loader, criterion, device, "validation", augmentation=augmentation)
        augmentation.assert_not_called()
        torch.testing.assert_close(observed[0], clips, rtol=0, atol=0)
        torch.testing.assert_close(criterion.call_args.args[1], labels, rtol=0, atol=0)

        optimizer = torch.optim.AdamW(model.parameters())
        run_phase(model, loader, criterion, device, "training", optimizer=optimizer, augmentation=augmentation)
        augmentation.assert_called_once()
        torch.testing.assert_close(observed[1], 1 - clips)
        torch.testing.assert_close(criterion.call_args.args[1], labels, rtol=0, atol=0)



if __name__ == "__main__":
    unittest.main()
