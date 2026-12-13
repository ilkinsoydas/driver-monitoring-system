"""Print archived training commands. Run one only with explicit --execute."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

CATALOG = Path(__file__).with_name("training_runs.json")
ROOT = Path(__file__).resolve().parents[2]
OPTIONS = (
    "model", "feature_mode", "mediapipe_features", "temporal_features", "epochs", "batch_size",
    "hidden_size", "pooling", "dropout", "cnn", "learning_rate", "weight_decay", "device",
    "seed", "num_workers", "patience", "max_batches",
)

BOOLEAN_OPTIONS = ("augment", "relative_ear", "append_relative_ear")


def command(run: dict, output: Path) -> list[str]:
    args = [sys.executable, "-u", "-m", "src.training.train", "--fold", *map(str, run["folds"])]
    for key in OPTIONS:
        value = run.get(key)
        if value is not None and value != []:
            values = value if isinstance(value, list) else [value]
            args.extend(["--" + key.replace("_", "-"), *map(str, values)])
    for key in BOOLEAN_OPTIONS:
        if run.get(key, False):
            args.append("--" + key.replace("_", "-"))
    args.extend(["--output-root", str(output)])
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selector", nargs="?", help="Literal substring of the archived run path")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs",
                        help="Parent for categorized replay directories")
    parser.add_argument("--execute", action="store_true", help="Launch one uniquely selected run")
    args = parser.parse_args()
    runs = json.loads(CATALOG.read_text())
    matches = [run for run in runs if args.selector is None or args.selector in run["run"]]
    if not matches:
        parser.error("No matching archived runs")
    if args.execute and (args.selector is None or len(matches) != 1):
        parser.error("--execute requires a unique selector")
    if args.selector is None:
        print("\n".join(run["run"] for run in runs))
        return
    for run in matches:
        category = Path(run["run"]).parts[0]
        cmd = command(run, args.output_root.resolve() / category / "replays")
        print(f"# {run['run']}\n{shlex.join(cmd)}", flush=True)
        if args.execute:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
