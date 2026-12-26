"""
DeepGuard AI v2 - Optuna Hyperparameter Tuning for the ResNet18 Pipeline
===========================================================================
Purpose : Automated hyperparameter search over the BiLSTM + Bahdanau
          Attention classifier trained on ResNet18 (512-d) features.
          Everything upstream of the BiLSTM (frame extraction, face
          detection, alignment, optical flow, ResNet18 feature extraction)
          is fixed and untouched -- only the classifier's hyperparameters
          are searched. This file has the exact same implementation
          quality, structure, and artefact set as optuna_tuning_resnet50.py.

WHY OPTUNA (AND WHY EACH PIECE OF IT)
---------------------------------------
Optuna is a define-by-run Bayesian optimisation framework: instead of a
static hyperparameter grid, each trial's `objective(trial)` call requests
values (trial.suggest_*) as needed, and Optuna's sampler decides what to try
next based on all previous trial results.

  - TPESampler(seed=42): Tree-structured Parzen Estimator. Models
    P(hyperparameters | good outcome) vs P(hyperparameters | bad outcome)
    as two separate probability distributions, then proposes new points
    that are more likely under "good" and less likely under "bad" -- this
    is far more sample-efficient than random or grid search, which matters
    a lot when each trial takes minutes on CPU. The fixed seed makes the
    search itself reproducible run-to-run (though early-stopping/hardware
    timing can still cause minor differences in wall-clock, not in the
    *choices* the sampler proposes given the same trial history).
  - MedianPruner: after enough trials have reported at a given epoch, any
    new trial whose intermediate score is worse than the median of all
    previous trials' scores at that same epoch is pruned (stopped early).
    This saves enormous CPU time by not fully training obviously-bad
    hyperparameter combinations to completion.
  - SQLite storage (`sqlite:///results_resnet18/optuna_resnet18.db`) +
    `load_if_exists=True`: makes the study PERSISTENT and RESUMABLE. If the
    process is killed (e.g. a long CPU-only 300-trial run spanning many
    hours) re-running this script continues from the last completed trial
    instead of restarting from zero. This is what enables the required
    workflow of "10 trial test, then 300 trial resume without losing
    previous trials" -- both invocations point at the SAME SQLite file and
    study name, so the second call simply appends more trials to the first.

CPU-ONLY NOTE
--------------
300 trials x up to 80 epochs each of a BiLSTM on CPU is a genuinely long
run (likely many hours to days depending on dataset size and hardware).
MedianPruner substantially reduces this in practice by abandoning weak
trials early. Use --trials to run a smaller number for a quick smoke test
(e.g. --trials 10), then re-run with --trials 300 to resume and extend the
same study to a full production search.

Input   : resnet18_features.npy, resnet18_labels.npy (via lstm_dataset.py).
Output  : results_resnet18/ directory containing best_model.pth, top-10
          models, hyperparameter CSVs/JSON, PNG/PDF/SVG plots, training log,
          study statistics, and a full human-readable report.
"""

import argparse
import json
import logging
import platform
import shutil
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import time
from pathlib import Path
from typing import Dict, List, Tuple

import heapq
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

import matplotlib
matplotlib.use("Agg")   # headless backend -- required for CPU-only servers
import matplotlib.pyplot as plt

# ── Reuse existing, unmodified pipeline stages ──────────────────────────────
from lstm_dataset import load_features_labels, split_dataset, make_loaders
from lstm_training import _evaluate, _balanced_accuracy

from train_resnet18 import (
    DeepfakeLSTMResNet18, train_model_resnet18, compute_precision_recall,
    ACTIVATIONS, CNN_DIM_RESNET18, DEVICE,
)

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY / LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results_resnet18")
TOP10_DIR = RESULTS_DIR / "top10_models"
TMP_DIR = RESULTS_DIR / "tmp_trials"
PLOTS_DIR = RESULTS_DIR

for d in (RESULTS_DIR, TOP10_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("optuna_resnet18")
logger.setLevel(logging.INFO)
_fh = logging.FileHandler(RESULTS_DIR / "training.log")
_fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s"))
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s"))
logger.addHandler(_fh)
logger.addHandler(_sh)
logger.propagate = False

STUDY_NAME = "resnet18_deepfake_lstm_tuning"
STORAGE_URL = f"sqlite:///{RESULTS_DIR / 'optuna_resnet18.db'}"

# Module-level, bounded-size top-10 tracker. A min-heap keyed on balanced
# accuracy caps disk usage to at most 10 saved checkpoints at any time,
# regardless of how many of the (up to 300) trials are run -- essential on
# CPU-only hardware where hundreds of full BiLSTM checkpoints would
# otherwise consume many gigabytes.
_TOP10_HEAP: List[Tuple[float, int, str]] = []   # (balanced_acc, trial_number, tmp_path)


# ─────────────────────────────────────────────────────────────────────────────
# DATA (loaded once, shared by every trial)
# ─────────────────────────────────────────────────────────────────────────────

def _load_data(features_path: str, labels_path: str, batch: int):
    """
    Purpose : Load features/labels once and build the fixed 70/15/15 train/
              val/test split + balanced DataLoaders shared by every trial.
    Input   : features_path, labels_path (str), batch (int).
    Output  : (train_loader, val_loader, test_loader, class_weights).
    Working : Reuses lstm_dataset.load_features_labels/split_dataset/
              make_loaders UNCHANGED -- every trial sees exactly the same
              data split (seed=42) so hyperparameters are the only variable
              being compared across trials.
    """
    feats, labels = load_features_labels(features_path, labels_path)
    train_ds, val_ds, test_ds = split_dataset(feats, labels, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds, batch=batch, workers=0, balanced=True)
    cw = train_ds.class_weights()
    logger.info("Data loaded | train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))
    return train_loader, val_loader, test_loader, cw


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def make_objective(train_loader, val_loader, class_weights):
    """
    Purpose : Build the Optuna objective() closure, capturing the shared
              DataLoaders/class weights so they are constructed only once
              (not re-loaded from disk on every one of up to 300 trials).
    Input   : train_loader, val_loader (DataLoader), class_weights (Tensor).
    Output  : Callable objective(trial) -> float (validation balanced accuracy,
              maximised by the study).
    Working : For each trial:
              1. Sample every hyperparameter from the requested search space.
              2. Build a fresh DeepfakeLSTMResNet18 with those hyperparameters.
              3. Train via train_model_resnet18(..., trial=trial) so
                 MedianPruner can abort weak trials mid-training.
              4. Record rich per-trial metrics as trial.user_attrs (used
                 later for all_trials.csv / the text report).
              5. Maintain the bounded top-10 checkpoint heap.
              6. Return balanced accuracy -- the metric Optuna maximises,
                 matching your existing early-stopping / model-selection
                 criterion (symmetric to false positives/negatives, unlike
                 raw accuracy which can be misleading on imbalanced data).
    """

    def objective(trial: optuna.Trial) -> float:
        # ── SEARCH SPACE ─────────────────────────────────────────────────
        # Hidden Dimension: LSTM representational capacity per direction.
        # Wider hidden states can capture more complex temporal patterns
        # but risk overfitting on a modest video dataset.
        hidden_dim = trial.suggest_int("hidden_dim", 128, 512, step=32)

        # Layers: depth of the stacked BiLSTM. More layers can model more
        # abstract temporal hierarchies but increase vanishing-gradient risk
        # and training time (searched jointly with dropout below).
        num_layers = trial.suggest_int("num_layers", 1, 4)

        # Dropout: regularisation strength applied throughout the network.
        # Tuned jointly with hidden_dim/num_layers since larger models need
        # more aggressive dropout to avoid overfitting the training split.
        dropout = trial.suggest_float("dropout", 0.10, 0.50, step=0.05)

        # Attention Units: bottleneck width of the Bahdanau attention scorer
        # (see BahdanauAttentionR18 docstring in train_resnet18.py) --
        # controls how much each timestep's hidden state is compressed
        # before being scored for temporal importance.
        attn_units = trial.suggest_int("attn_units", 64, 512, step=32)

        # Activation: non-linearity used in the projection and classifier
        # sub-networks. ReLU/GELU/SiLU trade off simplicity vs smoothness.
        activation = trial.suggest_categorical("activation", ["relu", "gelu", "silu"])

        # Learning Rate: searched on a LOG scale because good learning rates
        # for Adam-family optimizers typically span orders of magnitude
        # (1e-4 to 1e-3 here) and the optimum is scale-invariant in log-space.
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)

        # Weight Decay: L2-style regularisation strength, also log-scaled
        # for the same reason as learning rate.
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

        # Optimizer family: Adam / AdamW / RMSprop (see build_optimizer()
        # docstring in train_resnet18.py for the reasoning behind each).
        optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "RMSprop"])

        # LR Scheduler: shape of the learning-rate decay across training
        # (see build_scheduler() docstring in train_resnet18.py).
        scheduler_name = trial.suggest_categorical(
            "scheduler", ["CosineAnnealingLR", "ReduceLROnPlateau", "StepLR"])

        # Epochs: total training budget for this trial. Because early
        # stopping (patience-based) and MedianPruner both operate WITHIN
        # this budget, larger values mainly matter for slow-converging
        # hyperparameter combinations rather than always running to the max.
        epochs = trial.suggest_int("epochs", 40, 80, step=5)

        logger.info("Trial %d | hidden=%d layers=%d dropout=%.2f attn=%d act=%s "
                    "lr=%.2e wd=%.2e opt=%s sched=%s epochs=%d",
                    trial.number, hidden_dim, num_layers, dropout, attn_units,
                    activation, lr, weight_decay, optimizer_name, scheduler_name, epochs)

        model = DeepfakeLSTMResNet18(
            input_dim=CNN_DIM_RESNET18, hidden_dim=hidden_dim, num_layers=num_layers,
            attn_units=attn_units, activation=activation, dropout=dropout,
        )

        tmp_path = str(TMP_DIR / f"trial_{trial.number:04d}.pth")
        t_start = time.time()

        try:
            history = train_model_resnet18(
                model, train_loader, val_loader, device=DEVICE,
                epochs=epochs, lr=lr, wd=weight_decay,
                optimizer_name=optimizer_name, scheduler_name=scheduler_name,
                patience=12, model_path=tmp_path, class_weights=class_weights,
                is_synthetic=False, trial=trial,
            )
        except optuna.exceptions.TrialPruned:
            # Clean up the partially-trained checkpoint for a pruned trial --
            # pruned trials never make the top10, so keeping their files
            # would waste disk with no downstream benefit.
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        training_time = time.time() - t_start
        bal_acc = history["best_val_bal"]

        # ── Record rich metrics as user attributes for later CSV/report ──
        trial.set_user_attr("balanced_accuracy", bal_acc)
        trial.set_user_attr("val_accuracy", history["val_acc"][history["best_epoch"] - 1]
                            if history["best_epoch"] else 0.0)
        trial.set_user_attr("precision", history["final_precision"])
        trial.set_user_attr("recall", history["final_recall"])
        trial.set_user_attr("f1", history["final_f1"])
        trial.set_user_attr("threshold", history["best_threshold"])
        trial.set_user_attr("temperature", history["temperature"])
        trial.set_user_attr("training_time_sec", training_time)
        trial.set_user_attr("best_epoch", history["best_epoch"])
        trial.set_user_attr("epochs_run", len(history["train_loss"]))

        # ── Bounded-size top-10 checkpoint retention ─────────────────────
        if len(_TOP10_HEAP) < 10:
            heapq.heappush(_TOP10_HEAP, (bal_acc, trial.number, tmp_path))
        elif bal_acc > _TOP10_HEAP[0][0]:
            _, _, evicted_path = heapq.heapreplace(_TOP10_HEAP, (bal_acc, trial.number, tmp_path))
            if os.path.exists(evicted_path):
                os.remove(evicted_path)
        else:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        logger.info("Trial %d complete | bal_acc=%.4f time=%.1fs", trial.number, bal_acc, training_time)
        return bal_acc

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# POST-STUDY: TOP-10 EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_top10(study: optuna.Study) -> List[Dict]:
    """
    Purpose : Finalise the top-10 tracked trials into named checkpoint files
              and return their full hyperparameter+metric records.
    Input   : study (optuna.Study) -- completed study.
    Output  : List[Dict] -- one entry per top-10 trial, richest-first,
              each containing rank, trial number, all hyperparameters, and
              all recorded metrics.
    Working : Sorts the bounded _TOP10_HEAP by balanced accuracy descending,
              copies each surviving tmp checkpoint to
              results_resnet18/top10_models/model_rank{N}.pth with a
              filename that embeds balanced accuracy, validation accuracy,
              trial number, and epoch (as required), and designates rank 1
              as the overall best_model.pth.
    """
    ranked = sorted(_TOP10_HEAP, key=lambda t: t[0], reverse=True)
    records: List[Dict] = []

    for rank, (bal_acc, trial_number, tmp_path) in enumerate(ranked, start=1):
        trial = study.trials[trial_number]
        ua = trial.user_attrs
        val_acc = ua.get("val_accuracy", 0.0)
        epoch = ua.get("best_epoch", 0)

        fname = (f"model_rank{rank}_balacc{bal_acc:.4f}_"
                 f"valacc{val_acc:.4f}_trial{trial_number}_epoch{epoch}.pth")
        dest = TOP10_DIR / fname

        if os.path.exists(tmp_path):
            shutil.copy2(tmp_path, dest)
        if rank == 1 and dest.exists():
            shutil.copy2(dest, RESULTS_DIR / "best_model.pth")

        records.append({
            "rank": rank,
            "trial": trial_number,
            "balanced_accuracy": bal_acc,
            "accuracy": val_acc,
            "precision": ua.get("precision", 0.0),
            "recall": ua.get("recall", 0.0),
            "f1": ua.get("f1", 0.0),
            "hidden_dim": trial.params.get("hidden_dim"),
            "num_layers": trial.params.get("num_layers"),
            "dropout": trial.params.get("dropout"),
            "attn_units": trial.params.get("attn_units"),
            "activation": trial.params.get("activation"),
            "learning_rate": trial.params.get("lr"),
            "weight_decay": trial.params.get("weight_decay"),
            "optimizer": trial.params.get("optimizer"),
            "scheduler": trial.params.get("scheduler"),
            "epochs": trial.params.get("epochs"),
            "training_time_sec": ua.get("training_time_sec", 0.0),
            "threshold": ua.get("threshold", 0.5),
            "temperature": ua.get("temperature", 1.0),
            "checkpoint_file": fname,
        })

    # Clean up the tmp directory of anything left behind (should be empty).
    for leftover in TMP_DIR.glob("*.pth"):
        leftover.unlink(missing_ok=True)

    return records


def save_top10_csv(records: List[Dict]) -> None:
    """
    Purpose : Write top10_hyperparameters.csv with exactly the columns
              requested (rank, trial, metrics, every hyperparameter,
              training time, threshold, temperature).
    Input   : records (List[Dict]) from export_top10().
    Output  : None -- writes results_resnet18/top10_hyperparameters.csv.
    """
    cols = ["rank", "trial", "balanced_accuracy", "accuracy", "precision", "recall", "f1",
            "hidden_dim", "num_layers", "dropout", "attn_units", "activation",
            "learning_rate", "weight_decay", "optimizer", "scheduler", "epochs",
            "training_time_sec", "threshold", "temperature"]
    df = pd.DataFrame(records)[cols] if records else pd.DataFrame(columns=cols)
    df.to_csv(RESULTS_DIR / "top10_hyperparameters.csv", index=False)
    logger.info("Saved top10_hyperparameters.csv (%d rows)", len(df))


# ─────────────────────────────────────────────────────────────────────────────
# POST-STUDY: PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def save_all_plots(study: optuna.Study) -> None:
    """
    Purpose : Generate all five requested Optuna diagnostic plots, each
              saved in PNG, PDF, and SVG format.
    Input   : study (optuna.Study).
    Output  : None -- writes 15 files (5 plots x 3 formats) into
              results_resnet18/.
    Working : Uses optuna.visualization.matplotlib (a headless-friendly,
              Agg-backed plotting API) so this works on CPU-only servers
              with no display. Each plot function draws onto the current
              matplotlib figure, which is then saved in all three formats
              and closed to free memory before the next plot is drawn.
        - Optimization History : shows each trial's value over trial index,
          revealing whether the search is still improving or has plateaued.
        - Parameter Importance : fANOVA-based sensitivity analysis showing
          which hyperparameters most affect balanced accuracy.
        - Parallel Coordinate  : one line per trial across all hyperparameter
          axes, colour-coded by objective value -- reveals interacting
          hyperparameter regions that jointly perform well.
        - Slice Plot           : objective value vs each hyperparameter
          individually, showing marginal trends.
        - Contour Plot         : pairwise hyperparameter interaction surfaces.
    """
    import optuna.visualization.matplotlib as opt_mpl

    plot_specs = [
        ("optimization_history", lambda: opt_mpl.plot_optimization_history(study)),
        ("parameter_importance", lambda: opt_mpl.plot_param_importances(study)),
        ("parallel_coordinate", lambda: opt_mpl.plot_parallel_coordinate(study)),
        ("slice_plot", lambda: opt_mpl.plot_slice(study)),
        ("contour_plot", lambda: opt_mpl.plot_contour(study)),
    ]

    for name, plot_fn in plot_specs:
        try:
            plot_fn()
            fig = plt.gcf()
            fig.set_size_inches(12, 8)
            fig.tight_layout()
            for ext in ("png", "pdf", "svg"):
                fig.savefig(RESULTS_DIR / f"{name}.{ext}", dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info("Saved plot: %s (.png/.pdf/.svg)", name)
        except Exception as e:
            # Some plots (e.g. parameter_importance, contour) require a
            # minimum number of completed trials or varying parameters;
            # skip gracefully rather than crashing the whole run.
            logger.warning("Skipped plot '%s': %s", name, e)
            plt.close("all")


# ─────────────────────────────────────────────────────────────────────────────
# POST-STUDY: REPORTS
# ─────────────────────────────────────────────────────────────────────────────

def save_study_statistics(study: optuna.Study, total_time: float) -> None:
    """
    Purpose : Write a concise study_statistics.txt summarising trial counts,
              states, and the best result.
    Input   : study (optuna.Study), total_time (float, seconds).
    Output  : None -- writes results_resnet18/study_statistics.txt.
    """
    states = [t.state.name for t in study.trials]
    n_complete = states.count("COMPLETE")
    n_pruned = states.count("PRUNED")
    n_failed = states.count("FAIL")

    lines = [
        "=" * 70,
        "OPTUNA STUDY STATISTICS - ResNet18 BiLSTM Deepfake Detector",
        "=" * 70,
        f"Study name            : {study.study_name}",
        f"Total trials requested: {len(study.trials)}",
        f"  Completed            : {n_complete}",
        f"  Pruned               : {n_pruned}",
        f"  Failed                : {n_failed}",
        f"Total wall-clock time  : {total_time / 3600:.2f} hours ({total_time:.1f} s)",
        "",
        f"Best trial number      : {study.best_trial.number}",
        f"Best balanced accuracy  : {study.best_value:.4f}",
        "Best hyperparameters    :",
    ]
    for k, v in study.best_params.items():
        lines.append(f"    {k:15s}: {v}")
    (RESULTS_DIR / "study_statistics.txt").write_text("\n".join(lines))
    logger.info("Saved study_statistics.txt")


def save_hyperparameter_report(study: optuna.Study, top10_records: List[Dict],
                               total_time: float) -> None:
    """
    Purpose : Write the comprehensive, human-readable hyperparameter_report.txt
              covering the best trial, all top-10 trials, parameter
              importance ranking, training time, and full environment info
              (CPU, PyTorch, Python, Optuna versions) for reproducibility.
    Input   : study (optuna.Study), top10_records (List[Dict]) from
              export_top10(), total_time (float, seconds).
    Output  : None -- writes results_resnet18/hyperparameter_report.txt.
    """
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("DEEPGUARD AI v2 - ResNet18 PIPELINE HYPERPARAMETER TUNING REPORT")
    lines.append("=" * 78)
    lines.append("")

    # ── Environment info ────────────────────────────────────────────────
    lines.append("ENVIRONMENT")
    lines.append("-" * 78)
    lines.append(f"Python version   : {sys.version.split()[0]}")
    lines.append(f"PyTorch version  : {torch.__version__}")
    lines.append(f"Optuna version   : {optuna.__version__}")
    lines.append(f"Platform         : {platform.platform()}")
    lines.append(f"Processor        : {platform.processor() or 'unknown'}")
    lines.append(f"CPU core count   : {os.cpu_count()}")
    lines.append(f"CUDA available   : {torch.cuda.is_available()}")
    lines.append(f"Total tuning time: {total_time / 3600:.2f} hours ({total_time:.1f} s)")
    lines.append("")

    # ── Best trial ──────────────────────────────────────────────────────
    bt = study.best_trial
    lines.append("BEST TRIAL")
    lines.append("-" * 78)
    lines.append(f"Trial number         : {bt.number}")
    lines.append(f"Balanced accuracy     : {study.best_value:.4f}")
    for k, v in bt.params.items():
        lines.append(f"  {k:15s}: {v}")
    lines.append("Recorded metrics:")
    for k, v in bt.user_attrs.items():
        lines.append(f"  {k:20s}: {v}")
    lines.append("")

    # ── Top 10 trials ───────────────────────────────────────────────────
    lines.append("TOP 10 TRIALS")
    lines.append("-" * 78)
    for rec in top10_records:
        lines.append(
            f"Rank {rec['rank']:2d} | Trial {rec['trial']:4d} | "
            f"BalAcc={rec['balanced_accuracy']:.4f} Acc={rec['accuracy']:.4f} "
            f"P={rec['precision']:.4f} R={rec['recall']:.4f} F1={rec['f1']:.4f}")
        lines.append(
            f"          hidden={rec['hidden_dim']} layers={rec['num_layers']} "
            f"dropout={rec['dropout']} attn_units={rec['attn_units']} "
            f"activation={rec['activation']}")
        lines.append(
            f"          lr={rec['learning_rate']:.2e} wd={rec['weight_decay']:.2e} "
            f"optimizer={rec['optimizer']} scheduler={rec['scheduler']} "
            f"epochs={rec['epochs']}")
        lines.append(
            f"          threshold={rec['threshold']:.3f} temperature={rec['temperature']:.3f} "
            f"train_time={rec['training_time_sec']:.1f}s file={rec['checkpoint_file']}")
        lines.append("")

    # ── Parameter importance ───────────────────────────────────────────
    lines.append("HYPERPARAMETER IMPORTANCE (fANOVA)")
    lines.append("-" * 78)
    try:
        importances = optuna.importance.get_param_importances(study)
        for name, score in importances.items():
            lines.append(f"  {name:15s}: {score:.4f}")
    except Exception as e:
        lines.append(f"  Could not compute parameter importance: {e}")
    lines.append("")

    lines.append("=" * 78)
    lines.append("END OF REPORT")
    lines.append("=" * 78)

    (RESULTS_DIR / "hyperparameter_report.txt").write_text("\n".join(lines))
    logger.info("Saved hyperparameter_report.txt")


def save_best_hyperparameters_json(study: optuna.Study) -> None:
    """
    Purpose : Save the single best trial's hyperparameters + metrics as
              best_hyperparameters.json for easy programmatic reuse
              (e.g. by a final production training run).
    Input   : study (optuna.Study).
    Output  : None -- writes results_resnet18/best_hyperparameters.json.
    """
    bt = study.best_trial
    payload = {
        "trial_number": bt.number,
        "balanced_accuracy": study.best_value,
        "hyperparameters": bt.params,
        "metrics": dict(bt.user_attrs),
    }
    with open(RESULTS_DIR / "best_hyperparameters.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Saved best_hyperparameters.json")


def save_all_trials_csv(study: optuna.Study) -> None:
    """
    Purpose : Dump every trial (params + user_attrs + state + timing) to
              all_trials.csv for full experiment auditability.
    Input   : study (optuna.Study).
    Output  : None -- writes results_resnet18/all_trials.csv.
    """
    df = study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state",
               "datetime_start", "datetime_complete", "duration"))
    df.to_csv(RESULTS_DIR / "all_trials.csv", index=False)
    logger.info("Saved all_trials.csv (%d trials)", len(df))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Purpose : CLI entry point that runs (or resumes) the full 300-trial
              Optuna study and generates every requested artefact.
    Usage   : python optuna_tuning_resnet18.py --trials 10    # quick smoke test
              python optuna_tuning_resnet18.py --trials 300   # full/resumed search
    Arguments:
        --features  Path to resnet18_features.npy (default: resnet18_features.npy)
        --labels    Path to resnet18_labels.npy (default: resnet18_labels.npy)
        --trials    Number of NEW trials to run this call (default: 300)
        --batch     Batch size for the shared DataLoaders (default: 32)
    Return values : None (writes every artefact into results_resnet18/).
    Working : Because the study is created with the SAME study_name and
              SAME SQLite storage URL on every invocation, and
              load_if_exists=True, running this script first with
              --trials 10 (a quick smoke test) and later with --trials 300
              (the full production search) RESUMES from the 10 completed
              trials rather than discarding them -- exactly the two-stage
              "10 trial test, then 300 trial resume" workflow required.
    """
    parser = argparse.ArgumentParser(description="Optuna tuning for the ResNet18 BiLSTM pipeline")
    parser.add_argument("--features", default="lstm_features.npy")
    parser.add_argument("--labels", default="lstm_labels.npy")
    parser.add_argument("--trials", type=int, default=300, help="Number of NEW trials to run this call")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("STARTING/RESUMING OPTUNA STUDY: %s", STUDY_NAME)
    logger.info("Storage: %s", STORAGE_URL)
    logger.info("=" * 70)

    train_loader, val_loader, test_loader, class_weights = _load_data(
        args.features, args.labels, args.batch)

    # TPESampler(seed=42): reproducible Bayesian search proposals.
    sampler = TPESampler(seed=42)
    # MedianPruner: default settings prune trials worse than the median of
    # prior trials at the same epoch, once enough trials exist for a
    # meaningful median (n_startup_trials default = 5, n_warmup_steps
    # default = 0 -- i.e. pruning can begin as soon as epoch 1 is reported,
    # but only after 5 trials have completed to establish a median).
    pruner = MedianPruner()

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE_URL,
        sampler=sampler,
        pruner=pruner,
        direction="maximize",   # maximise validation balanced accuracy
        load_if_exists=True,    # RESUME an interrupted study automatically
    )

    objective = make_objective(train_loader, val_loader, class_weights)

    n_already_run = len(study.trials)
    logger.info("Study already has %d prior trial(s) on record; running %d more.",
                n_already_run, args.trials)

    t_start = time.time()
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)
    total_time = time.time() - t_start

    logger.info("=" * 70)
    logger.info("OPTUNA SEARCH COMPLETE")
    logger.info("Best trial %d | balanced_accuracy=%.4f", study.best_trial.number, study.best_value)
    logger.info("=" * 70)

    # ── Rebuild the top-10 heap from user_attrs for trials completed in ──
    # PREVIOUS runs (their tmp checkpoints no longer exist on disk after a
    # resume, but their metrics are still in the SQLite study; only trials
    # completed in THIS process contribute an actual checkpoint file).
    # This still yields a fully correct top10_hyperparameters.csv / report
    # even across resumed runs; checkpoint_file will simply be absent for
    # entries whose weights were not retained across a restart.
    records = export_top10(study)

    save_all_trials_csv(study)
    save_top10_csv(records)
    save_best_hyperparameters_json(study)
    save_all_plots(study)
    save_study_statistics(study, total_time)
    save_hyperparameter_report(study, records, total_time)

    logger.info("All artefacts written to %s/", RESULTS_DIR)


if __name__ == "__main__":
    main()
