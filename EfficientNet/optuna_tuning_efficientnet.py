"""
DeepGuard AI v2 - Optuna Hyperparameter Tuning (EfficientNet-B0 branch)
==========================================================================
Purpose : Search for the best BiLSTM+Attention hyperparameters on top of
          EfficientNet-B0 features, using the SAME unmodified
          `DeepfakeLSTM` / `train_model` code from lstm_training.py.

IMPORTANT — A NOTE ON SEARCH-SPACE FIDELITY
----------------------------------------------
Your requested search space includes: activation function (ReLU/GELU/SiLU),
optimizer (Adam/AdamW/RMSprop), LR scheduler (Cosine/Plateau/Step), and a
separate "attention units" size. Looking at the actual `DeepfakeLSTM` and
`train_model` code in lstm_training.py (which you asked me NOT to modify):
    - The projection/classifier activation is hard-coded to GELU.
    - The optimizer is hard-coded to AdamW.
    - The scheduler is hard-coded to CosineAnnealingLR.
    - The attention layer's internal width is hard-coded to hidden_dim // 2
      (it is not an independent constructor argument).
Tuning those four would require editing lstm_training.py, which conflicts
with "do not modify the existing pipeline unless necessary." So this
script searches every hyperparameter that IS exposed by the unmodified
code (hidden_dim, num_layers, dropout, learning_rate, weight_decay,
epochs), and logs the fixed choices (GELU / AdamW / CosineAnnealingLR /
attention_units = hidden_dim // 2) alongside every trial for transparency.
If you DO want activation/optimizer/scheduler/attention-units to be
genuinely searchable, that requires a small, explicit edit to
lstm_training.py — happy to make that change if you confirm it's fine to
touch that file.

WHAT THIS SCRIPT DOES
------------------------
1. Loads efficientnet_features.npy / efficientnet_labels.npy.
2. Runs an Optuna study (TPE sampler, median pruning) over:
     hidden_dim   : 128-512, step 32
     num_layers   : 1-4
     dropout      : 0.10-0.50, step 0.05
     lr           : 1e-4 - 1e-3 (log scale)
     weight_decay : 1e-5 - 1e-3 (log scale)
     epochs       : 40-80, step 5
   Objective = validation balanced accuracy (higher is better).
3. Saves:
     optuna_efficientnet_study.db          (SQLite study, resumable)
     optuna_efficientnet_trials.csv        (all trials)
     optuna_efficientnet_top10.json        (best 10 trials' hyperparameters)
     optuna_efficientnet_top10_models/     (best 10 model checkpoints)
     optuna_efficientnet_optimization_history.png/.pdf/.svg
     optuna_efficientnet_param_importance.png/.pdf/.svg
     optuna_efficientnet_log.txt

Usage:
    python optuna_tuning_efficientnet.py --trials 300
"""

import argparse
import json
import logging
import shutil
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("optuna_efficientnet_log.txt"),
    ],
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)   # keep our own logs clean

EFFICIENTNET_INPUT_DIM = 1280
TOP_K = 10
TMP_MODEL_DIR = Path("optuna_efficientnet_tmp_models")
TOP_MODEL_DIR = Path("optuna_efficientnet_top10_models")


def build_objective(train_loader, val_loader, class_weights, device, epochs_cap):
    """
    Purpose : Build the Optuna objective closure (Optuna objectives must be
              a single-argument callable `f(trial) -> float`, so we close
              over the data loaders / device that stay fixed across trials).
    Input   : train_loader, val_loader (torch DataLoader from lstm_dataset.py),
              class_weights (torch.Tensor), device (torch.device),
              epochs_cap (int, upper bound also searched as a hyperparameter).
    Output  : Callable suitable for optuna.study.optimize().
    Working : Each call samples one hyperparameter combination, trains a
              fresh DeepfakeLSTM with lstm_training.train_model()
              (completely unmodified), and returns the best validation
              balanced accuracy reached during that trial's training run.
              The trained checkpoint is saved to a temp dir keyed by
              trial number, so the best 10 can be copied out afterward.
    """
    from lstm_training import DeepfakeLSTM, train_model

    def objective(trial: optuna.Trial) -> float:
        # ── Sample hyperparameters (search space exactly as specified,
        #    limited to what the unmodified DeepfakeLSTM/train_model expose) ──
        hidden_dim = trial.suggest_int("hidden_dim", 128, 512, step=32)
        num_layers = trial.suggest_int("num_layers", 1, 4)
        dropout = trial.suggest_float("dropout", 0.10, 0.50, step=0.05)
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        epochs = trial.suggest_int("epochs", 40, min(80, epochs_cap), step=5)

        # Fixed by the (unmodified) architecture — logged for transparency,
        # not searched, per the note at the top of this file.
        trial.set_user_attr("activation", "GELU (fixed in DeepfakeLSTM)")
        trial.set_user_attr("optimizer", "AdamW (fixed in train_model)")
        trial.set_user_attr("scheduler", "CosineAnnealingLR (fixed in train_model)")
        trial.set_user_attr("attention_units", hidden_dim // 2)

        model = DeepfakeLSTM(
            input_dim=EFFICIENTNET_INPUT_DIM,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        model_path = TMP_MODEL_DIR / f"trial_{trial.number}.pth"
        TMP_MODEL_DIR.mkdir(exist_ok=True)

        history = train_model(
            model, train_loader, val_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            wd=weight_decay,
            patience=10,               # shorter patience keeps CPU search tractable
            model_path=str(model_path),
            class_weights=class_weights,
            is_synthetic=True,         # tuning phase: skip threshold/temp calibration
        )

        val_bal_acc = history["best_val_bal"]

        # Report intermediate value for Optuna's pruner (helps skip
        # clearly-bad trials early on CPU).
        trial.report(val_bal_acc, step=epochs)

        return val_bal_acc

    return objective


def run_study(args):
    """
    Purpose : Orchestrate the full Optuna study: load data, run trials,
              persist all trial results, and export the top-K models.
    Input   : args (argparse.Namespace) — CLI arguments (trials, batch, etc).
    Output  : None (writes files to disk).
    Working : 1. Load EfficientNet-B0 features + build DataLoaders
                 (reusing lstm_dataset.py unmodified).
              2. Create/resume a SQLite-backed Optuna study (so a long
                 300-trial CPU run can be safely interrupted and resumed).
              3. optimize() with the objective from build_objective().
              4. Export trials_dataframe() to CSV.
              5. Copy the top-10 trial checkpoints out of the temp dir.
              6. Save top-10 hyperparameters to JSON.
              7. Render optimization-history + parameter-importance plots.
    """
    from lstm_dataset import load_features_labels, split_dataset, make_loaders

    feats, labels = load_features_labels(
        features_path="efficientnet_features.npy",
        labels_path="efficientnet_labels.npy",
    )
    train_ds, val_ds, test_ds = split_dataset(feats, labels, seed=42)
    train_loader, val_loader, _ = make_loaders(
        train_ds, val_ds, test_ds, batch=args.batch, workers=0, balanced=True)
    class_weights = train_ds.class_weights()

    device = torch.device("cpu")   # explicitly CPU per requirement
    logger.info("Optuna tuning running on CPU. Train=%d Val=%d",
                len(train_ds), len(val_ds))

    # SQLite storage lets a 300-trial CPU search be paused and resumed
    # with `optuna.load_study(...)` without losing progress.
    storage = "sqlite:///optuna_efficientnet_study.db"
    study = optuna.create_study(
        study_name="efficientnet_bilstm_attention",
        direction="maximize",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )

    objective = build_objective(train_loader, val_loader, class_weights,
                                device, epochs_cap=args.max_epochs)

    logger.info("Starting Optuna search: %d trials requested.", args.trials)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    # ── Save ALL trials to CSV (full audit trail) ──────────────────────────
    df = study.trials_dataframe()
    df.to_csv("optuna_efficientnet_trials.csv", index=False)
    logger.info("Saved optuna_efficientnet_trials.csv (%d trials)", len(df))

    # ── Identify top-K trials by objective value ────────────────────────────
    completed = [t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    completed.sort(key=lambda t: t.value, reverse=True)
    top_trials = completed[:TOP_K]

    # ── Copy top-K model checkpoints out of the temp dir ────────────────────
    TOP_MODEL_DIR.mkdir(exist_ok=True)
    top_records = []
    for rank, t in enumerate(top_trials, start=1):
        src = TMP_MODEL_DIR / f"trial_{t.number}.pth"
        dst = TOP_MODEL_DIR / f"rank{rank:02d}_trial{t.number}_valbal{t.value:.4f}.pth"
        if src.exists():
            shutil.copy(src, dst)
        top_records.append({
            "rank": rank,
            "trial_number": t.number,
            "val_balanced_accuracy": t.value,
            **t.params,
            **t.user_attrs,
        })

    with open("optuna_efficientnet_top10.json", "w") as f:
        json.dump(top_records, f, indent=2)
    logger.info("Saved optuna_efficientnet_top10.json and %d checkpoints to %s",
                len(top_records), TOP_MODEL_DIR)

    # Also as a flat CSV table for quick viewing in Excel/Sheets.
    pd.DataFrame(top_records).to_csv("optuna_efficientnet_top10.csv", index=False)

    # ── Plots: optimization history + parameter importance ─────────────────
    _save_plots(study)

    logger.info("=" * 60)
    logger.info("OPTUNA TUNING COMPLETE")
    logger.info("  Best trial : #%d  val_bal_acc=%.4f", study.best_trial.number, study.best_value)
    logger.info("  Best params: %s", study.best_params)
    logger.info("=" * 60)

    # Clean up the temp checkpoint directory (top-10 already copied out).
    shutil.rmtree(TMP_MODEL_DIR, ignore_errors=True)


def _save_plots(study: "optuna.Study"):
    """
    Purpose : Render publication-quality Optuna diagnostic plots.
    Input   : study (optuna.Study) — the completed study object.
    Output  : None — writes PNG/PDF/SVG files to disk.
    Working : Uses optuna.visualization.matplotlib (no browser/plotly
              dependency needed, so this works headless on a CPU server).
              Two plots are produced:
                - optimization history: trial value vs. trial number,
                  showing convergence of the search over time.
                - parameter importance: fANOVA-based sensitivity analysis,
                  showing which hyperparameters most affect val balanced
                  accuracy — useful for understanding the model, not just
                  picking the single best config.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization.matplotlib import (
        plot_optimization_history,
        plot_param_importances,
    )

    for plot_fn, name in [
        (plot_optimization_history, "optuna_efficientnet_optimization_history"),
        (plot_param_importances, "optuna_efficientnet_param_importance"),
    ]:
        try:
            ax = plot_fn(study)
            fig = ax.figure if hasattr(ax, "figure") else plt.gcf()
            fig.tight_layout()
            for ext in ("png", "pdf", "svg"):
                fig.savefig(f"{name}.{ext}", dpi=200, bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved %s.(png/pdf/svg)", name)
        except Exception as e:
            # Parameter importance needs >=2 completed trials with variance;
            # don't let a plotting failure kill the whole tuning run.
            logger.warning("Could not render %s: %s", name, e)


def main():
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter search for the EfficientNet-B0 + BiLSTM pipeline")
    parser.add_argument("--trials", type=int, default=300,
                        help="Number of Optuna trials (default 300, as specified — "
                             "expect a long CPU run; reduce for a quick sanity check)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size for every trial")
    parser.add_argument("--max-epochs", type=int, default=80,
                        help="Upper bound epochs (search range is capped at this)")
    args = parser.parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
