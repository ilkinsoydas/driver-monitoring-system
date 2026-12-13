"""Experiment 21, one study writer. Save the SQLite snapshot after each fold."""
import json
import shutil
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.models.cnn_tcn.train import TrainingConfig, train_fold

NAME = "exp21_tcn_optuna"
BASELINE = dict(channels=32, blocks=5, kernel_size=3, dropout=0.2,
                learning_rate=0.001, weight_decay=0.001)


def configure(trial, root):
    channels = trial.suggest_categorical("channels", [16, 32, 64])
    blocks = trial.suggest_categorical("blocks", [3, 4, 5])
    kernel = trial.suggest_categorical("kernel_size", [3, 5])
    trial.set_user_attr("receptive_field", 1 + 2 * (kernel - 1) * (2**blocks - 1))
    return TrainingConfig(
        project_root=root, feature_extractor="combined_projection",
        tcn_channels=(channels,) * blocks, kernel_size=kernel,
        dropout=trial.suggest_categorical("dropout", [0.2, 0.3, 0.4]),
        learning_rate=trial.suggest_float("learning_rate", 0.0003, 0.001, log=True),
        weight_decay=trial.suggest_float("weight_decay", 0.0001, 0.005, log=True),
        cnn_projection_dim=8, frame_stride=2, driver_balanced_sampling=True,
        exclude_weight_norm_v_from_decay=True, num_workers=2, max_epochs=20, patience=5,
    )


def summary(folds):
    scores = [r["macro_f1"] for r in folds]
    stats = dict(completed_folds=len(scores))
    if scores:
        stats.update(mean_macro_f1=float(np.mean(scores)), std_macro_f1=float(np.std(scores)))
    if len(scores) == 4:
        tn, fp, fn, tp = np.sum([r["counts"] for r in folds], axis=0).tolist()
        stats.update(oof_macro_f1=(tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn)),
                     accuracy=(tn+tp)/(tn+fp+fn+tp), normal_recall=tn/(tn+fp),
                     drowsy_recall=tp/(tp+fn), fp=fp, fn=fn)
    return stats


def evaluate(trial, config, persist):
    folds = list(trial.user_attrs.get("folds", []))
    for fold in range(config.num_folds):
        if fold == len(folds):
            result = train_fold(fold, config, torch.device("cuda"), f"{NAME}/trial_{trial.number:02d}")
            epoch = result["best_epoch"]
            row = result["history"][epoch - 1]
            folds.append(dict(fold=fold, best_epoch=epoch, macro_f1=result["best_macro_f1"],
                              checkpoint=result["checkpoint_path"],
                              counts=[int(row[f"validation_{k}"]) for k in ("tn", "fp", "fn", "tp")]))
            trial.set_user_attr("folds", folds)
            trial.report(summary(folds)["mean_macro_f1"], step=fold+1)
            persist()
        # On resume repeat the pruning decision at the last persisted step.
        if fold + 1 == len(folds) and len(folds) < 4 and trial.should_prune():
            return None
    return summary(folds)["mean_macro_f1"]


def run(root, commit):
    import optuna
    from optuna.trial import TrialState

    directory = root / "outputs/cnn_tcn" / NAME
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "study.sqlite3"
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / snapshot.name
        if snapshot.exists():
            shutil.copyfile(snapshot, local)
        storage = optuna.storages.RDBStorage(f"sqlite:///{local}")
        study = optuna.create_study(
            study_name=NAME, storage=storage, load_if_exists=True, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42), pruner=optuna.pruners.MedianPruner(),
        )

        def persist():
            staging = snapshot.with_suffix(".tmp")
            with sqlite3.connect(local) as source, sqlite3.connect(staging) as dest:
                source.backup(dest)
            staging.replace(snapshot)
            records = [dict(trial=t.number, state=t.state.name, params=t.params,
                            receptive_field=t.user_attrs.get("receptive_field"),
                            folds=t.user_attrs.get("folds", []), error=t.user_attrs.get("error"),
                            **summary(t.user_attrs.get("folds", []))) for t in study.trials]
            best = study.best_trial.number if any(t.state == TrialState.COMPLETE for t in study.trials) else None
            report = directory / "results.json"
            staging = report.with_suffix(".tmp")
            staging.write_text(json.dumps(dict(best_trial=best, best_params=study.best_params if best is not None else None,
                                               trials=records), indent=2, allow_nan=False))
            staging.replace(report)
            commit()

        if not study.trials:
            study.enqueue_trial(BASELINE)
        while True:
            active = study.get_trials(states=(TrialState.RUNNING,))
            if active:
                trial_id = storage.get_trial_id_from_study_id_trial_number(
                    storage.get_study_id_from_name(NAME), active[0].number)
                trial = optuna.trial.Trial(study, trial_id)
            elif sum(t.state.is_finished() for t in study.trials) < 15:
                trial = study.ask()
            else:
                break
            config = configure(trial, root)
            persist()
            try:
                score = evaluate(trial, config, persist)
            except Exception as error:
                trial.set_user_attr("error", repr(error))
                study.tell(trial, state=TrialState.FAIL)
                persist()
                if isinstance(error, FloatingPointError):
                    continue
                raise
            if score is None:
                study.tell(trial, state=TrialState.PRUNED)
            else:
                study.tell(trial, score)
            persist()
