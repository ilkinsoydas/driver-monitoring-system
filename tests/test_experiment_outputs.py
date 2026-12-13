import tempfile
import unittest
from pathlib import Path

from src.experiment_outputs import resolve_experiment_path, training_output_root


class ExperimentOutputTests(unittest.TestCase):
    def test_training_uses_categories_and_honors_custom_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.assertEqual(training_output_root(root, "cnngru"), root / "outputs/cnn-gru-experiments")
            self.assertEqual(training_output_root(root, "featuregru"), root / "outputs/featuregru-comparisons")
            self.assertEqual(
                training_output_root(root, "featuregru", ablation=True), root / "outputs/feature-ablation",
            )
            custom = root / "custom"
            self.assertEqual(training_output_root(root, "featuregru", output_root=custom), custom)
            self.assertEqual(
                training_output_root(root, "featuregru", output_root=custom, category="hyperparameter-optimization"),
                custom / "hyperparameter-optimization",
            )

    def test_legacy_path_resolves_to_moved_checkpoint_and_rejects_ambiguity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            legacy = Path("outputs/run/fold_0/best.pt")
            moved = root / "outputs/cnn-gru-experiments/run/fold_0/best.pt"
            moved.parent.mkdir(parents=True)
            moved.touch()
            self.assertEqual(resolve_experiment_path(root / legacy, root), moved)
            self.assertEqual(resolve_experiment_path(legacy, root), moved)
            self.assertEqual(resolve_experiment_path(moved, root), moved)
            other = root / "outputs/featuregru-comparisons/run/fold_0/best.pt"
            other.parent.mkdir(parents=True)
            other.touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous legacy output path"):
                resolve_experiment_path(root / legacy, root)
