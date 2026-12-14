"""Run a pair of folds for the Relative EAR experiment with the archived hidden-size-32 settings."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import torch

from scripts.experiments.replay_training import CATALOG, command
from scripts.experiments.report_featuregru import evaluate_fold
from src.experiment_outputs import FEATURE_ABLATION
from src.training.reporting import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Override the archived reference run directory")
    parser.add_argument("--output-root", type=Path, default=Path("outputs") / FEATURE_ABLATION)
    parser.add_argument("--remaining-folds", action="store_true", help="Run only folds 2 and 3")
    parser.add_argument("--append", action="store_true", help="Keep raw EAR and add Relative EAR")
    parser.add_argument("--replacement", type=Path, help="Completed Relative EAR replacement run")
    args = parser.parse_args()
    if args.append and args.replacement is None:
        parser.error("--append requires --replacement for comparison")
    if args.replacement is not None and not args.append:
        parser.error("--replacement requires --append")
    archived, = [row for row in json.loads(CATALOG.read_text()) if "/hidden_32/" in row["run"]]
    reference = args.reference or Path("outputs") / archived["run"]
    folds = (2, 3) if args.remaining_folds else (0, 1)
    for fold in folds:
        if not (reference / f"fold_{fold}" / "best.pt").is_file():
            parser.error(f"Missing reference checkpoint for fold {fold}: {reference}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="featuregru-relative-ear-", dir=args.output_root))
    print(output, flush=True)
    torch.set_num_threads(4)
    old = [evaluate_fold(Path("."), reference / f"fold_{fold}", "reference")[1] for fold in folds]
    replaced = (
        [evaluate_fold(Path("."), args.replacement / f"fold_{fold}", "relative-ear")[1] for fold in folds]
        if args.replacement is not None else None
    )
    flag = "--append-relative-ear" if args.append else "--relative-ear"
    subprocess.run([*command(dict(archived, folds=list(folds)), output.resolve()), flag], check=True)
    run, = output.glob("featuregru-*-relative-ear-cv-*")
    comparisons = []
    for before in old:
        fold = before["fold"]
        case = "raw-and-relative-ear" if args.append else "relative-ear"
        predictions, after, _ = evaluate_fold(Path("."), run / f"fold_{fold}", case)
        write_csv(output / f"fold_{fold}_validation_predictions.csv", predictions)
        comparisons.append(before)
        if replaced is not None:
            comparisons.append(replaced[folds.index(fold)])
        comparisons.append(after)
    write_csv(output / "comparison.csv", comparisons)


if __name__ == "__main__":
    main()
