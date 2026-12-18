import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.experiments.replay_training import BOOLEAN_OPTIONS, CATALOG, OPTIONS, command
from src.training.train import parse_args


class ExperimentReplayTests(unittest.TestCase):
    def test_archived_commands_match_training_cli(self) -> None:
        for run in json.loads(CATALOG.read_text()):
            with self.subTest(run=run["run"]):
                cli = command(run, Path("output path"))
                with patch("sys.argv", cli[3:]):
                    args = parse_args()
                self.assertEqual(args.fold, run["folds"])
                for option in BOOLEAN_OPTIONS:
                    self.assertEqual(getattr(args, option), run.get(option, False))
                self.assertEqual(args.output_root, Path("output path"))
                for option in OPTIONS:
                    if option in run:
                        self.assertEqual(getattr(args, option), run[option], option)

    def test_report_cases_cover_every_expected_fold_once(self) -> None:
        runs = {row["run"]: row for row in json.loads(CATALOG.read_text())}
        cases = json.loads(CATALOG.with_name("report_cases.json").read_text())
        for family, variants in cases.items():
            expected = [0] if family == "fold0-feature-modes" else list(range(4))
            for name, paths in variants.items():
                with self.subTest(family=family, case=name):
                    folds = sorted(fold for path in paths for fold in runs[path]["folds"])
                    self.assertEqual(folds, expected)
