"""
DeepGuard AI v2 - ResNet18 BiLSTM Model & Training
=====================================================
Purpose : Train the BiLSTM + Bahdanau Attention classifier on top of
          ResNet18 (512-d) features. Reuses -- completely unmodified --
          your existing EarlyStopping, balanced-accuracy evaluation,
          threshold tuning, and temperature calibration logic from
          lstm_training.py. Only the CNN feature dimension is used as-is
          (512, ResNet18's native output); the BiLSTM/Attention/Classifier
          design is architecturally identical to lstm_training.DeepfakeLSTM
          and to train_resnet50.DeepfakeLSTMResNet50.

WHY A SEPARATE (BUT IDENTICAL-SHAPE) MODEL CLASS
--------------------------------------------------
Your original lstm_training.DeepfakeLSTM already supports a configurable
input_dim, hidden_dim, num_layers and dropout -- so it works with 512-d
ResNet18 features with ZERO changes. However, the Optuna search space
requested for this pipeline (see optuna_tuning_resnet18.py, Part 4) also
tunes "Attention Units" and "Activation" independently of hidden_dim, and
your original BahdanauAttention hard-codes its bottleneck to hidden_dim // 2
with a fixed GELU activation in the projection/classifier. To make
attn_units and activation genuinely tunable (as required by the
hyperparameter search) WITHOUT touching lstm_training.py at all, this file
defines two small subclasses -- BahdanauAttentionR18 and
DeepfakeLSTMResNet18 -- that expose those two extra knobs while keeping the
exact same forward() contract (logits, attn_weights) that lstm_training's
_evaluate(), EarlyStopping, _tune_threshold(), and calibrate_temperature()
all rely on. Those four generic functions are imported and reused verbatim.
This mirrors train_resnet50.py's design 1:1, with the only architectural
difference being input_dim=512 (ResNet18) instead of input_dim=2048
(ResNet50) -- everything else (BiLSTM, attention mechanism, classifier
head, optimizer/scheduler choices, pruning hook) is identical.

Input   : resnet18_features.npy (N, 16, 512), resnet18_labels.npy (N,).
Output  : best_model_resnet18.pth, resnet18_training_metadata.json.

TRIAL-24 FIXED-HYPERPARAMETER RUN
------------------------------------
main() below trains ONE specific, hardcoded configuration -- referred to
throughout as "Trial 24" -- rather than running a search. This is useful
when a prior Optuna study (see optuna_tuning_resnet18.py) has already
identified a strong hyperparameter combination and you simply want to
retrain (or reproduce) that exact configuration cleanly, with its own
named checkpoint and its own plotted training curves, without touching
Optuna at all. The entire underlying training pipeline -- dataset split,
balanced sampling, DeepfakeLSTMResNet18 architecture, train_model_resnet18
(early stopping, checkpointing, threshold tuning, temperature calibration,
logging) -- is reused UNMODIFIED; only the specific hyperparameter VALUES
fed into it are hardcoded constants instead of CLI arguments or an Optuna
trial object.
"""

import argparse
import csv
import json
import logging
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")   # headless backend -- required for CPU-only servers
import matplotlib.pyplot as plt

# ── Reuse existing, unmodified pipeline stages ──────────────────────────────
from lstm_dataset import (
    load_features_labels, split_dataset, make_loaders,
    DeepfakeDataset,
)
from lstm_training import (
    EarlyStopping, _evaluate, _balanced_accuracy,
    _tune_threshold, calibrate_temperature, DEFAULT_THRESHOLD,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("resnet18_training.log")],
)
logger = logging.getLogger(__name__)

# CPU-only environment support: force CPU-friendly DataLoader defaults.
# torch.cuda.is_available() still allows automatic GPU use if one IS present,
# satisfying "automatically detect CPU" while not artificially disabling a
# GPU should one exist.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BEST_MODEL_PATH_R18 = "best_model_resnet18.pth"
CNN_DIM_RESNET18 = 512

# ─────────────────────────────────────────────────────────────────────────────
# TRIAL-24 FIXED HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
# This exact configuration was identified as a strong candidate (e.g. by a
# prior Optuna study -- see optuna_tuning_resnet18.py) and is hardcoded here
# so it can be retrained/reproduced deterministically WITHOUT invoking
# Optuna or any hyperparameter search. Nothing about the training pipeline
# itself changes -- only these values are fed into it as constants.
TRIAL24_CONFIG: Dict = {
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.20,
    "attn_units": 320,
    "activation": "relu",
    "lr": 0.000476,
    "weight_decay": 0.000861,
    "optimizer": "Adam",
    "scheduler": "StepLR",
    "epochs": 70,
    "threshold": 0.505,   # reference threshold from the original Trial 24 run
}

# Dedicated output filenames for this fixed-hyperparameter run, kept
# separate from the generic BEST_MODEL_PATH_R18 / resnet18_training_metadata
# so a Trial-24 retrain never overwrites a different baseline/search run.
TRIAL24_MODEL_PATH = "resnet18_trial24_best.pth"
TRIAL24_METADATA_PATH = "resnet18_trial24_metadata.json"
TRIAL24_HISTORY_CSV = "training_history.csv"
TRIAL24_HISTORY_PNG = "training_history.png"
TRIAL24_LOSS_CURVE_PNG = "loss_curve.png"
TRIAL24_ACCURACY_CURVE_PNG = "accuracy_curve.png"

# Maps the Optuna-searchable "activation" categorical choice to an actual
# nn.Module class. ReLU is the classic, cheap, well-understood non-linearity;
# GELU (used by BERT/GPT) is smoother and often improves optimisation of
# small transformer-like/attention blocks; SiLU (Swish) sits between the two
# and has shown strong empirical results in modern vision/sequence models.
# Letting Optuna choose among them lets the search discover which
# non-linearity best suits ResNet18's (statistically different from
# ResNet50's) 512-d feature distribution.
ACTIVATIONS: Dict[str, type] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL (ResNet18-pipeline variant: tunable attention units + activation)
# ─────────────────────────────────────────────────────────────────────────────

class BahdanauAttentionR18(nn.Module):
    """
    Purpose : Additive (Bahdanau) temporal attention over LSTM output, with
              an INDEPENDENTLY configurable bottleneck width (attn_units)
              instead of the fixed hidden//2 used in the original
              lstm_training.BahdanauAttention.
    Input   : h (B, T, H) -- LSTM hidden states for all timesteps.
              attn_units (int) -- width of the attention bottleneck.
    Output  : (context (B, H), weights (B, T)).
    Working : score_t = v . tanh(W h_t); weights = softmax(scores over T);
              context = sum_t weights_t * h_t.
    Mathematical idea : this is the standard additive-attention scoring
              function from Bahdanau et al. (2015). The bottleneck width
              attn_units controls how much the model must compress each
              timestep's hidden state before scoring it -- a narrow
              bottleneck forces a coarse, robust temporal summary; a wide
              one allows finer-grained (but more overfit-prone) scoring.
              This is exactly why attn_units is worth tuning: it is a
              capacity/regularisation trade-off independent of hidden_dim.
    """
    def __init__(self, hidden: int, attn_units: int = 128):
        super().__init__()
        self.W = nn.Linear(hidden, attn_units, bias=False)
        self.v = nn.Linear(attn_units, 1, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.v(torch.tanh(self.W(h))).squeeze(-1)   # (B, T)
        weights = torch.softmax(scores, dim=1)                # (B, T)
        context = (weights.unsqueeze(-1) * h).sum(dim=1)      # (B, H)
        return context, weights


class DeepfakeLSTMResNet18(nn.Module):
    """
    Purpose : BiLSTM deepfake classifier for ResNet18 (512-d) features,
              architecturally identical to lstm_training.DeepfakeLSTM and
              to train_resnet50.DeepfakeLSTMResNet50 (Input Projection ->
              BiLSTM -> Bahdanau Attention -> Classifier -> Temperature
              scaling) but with independently tunable attention bottleneck
              width and activation function.
    Input (constructor):
        input_dim   (int)   -- CNN feature dimension. 512 for ResNet18.
        hidden_dim  (int)   -- LSTM hidden size per direction.
        num_layers  (int)   -- stacked LSTM layers.
        attn_units  (int)   -- Bahdanau attention bottleneck width.
        activation  (str)   -- one of "relu" | "gelu" | "silu".
        num_classes (int)   -- output classes (default 2: real/fake).
        dropout     (float) -- dropout probability.
    Input (forward): x (B, T, input_dim).
    Output : (logits (B, 2), attn_weights (B, T)) -- SAME contract as
              lstm_training.DeepfakeLSTM, so _evaluate(), EarlyStopping,
              _tune_threshold() and calibrate_temperature() work unmodified.
    Research reason : keeping the exact same high-level architecture
              (projection -> BiLSTM -> attention -> classifier) across all
              three pipelines (original ResNet18, ResNet50, and this
              production-hardened ResNet18 rebuild) isolates the CNN
              backbone as the ONLY experimental variable, which is
              precisely what a fair ResNet18-vs-ResNet50 comparison
              requires.
    """

    def __init__(self, input_dim: int = CNN_DIM_RESNET18, hidden_dim: int = 256,
                 num_layers: int = 2, attn_units: int = 128,
                 activation: str = "gelu", num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attn_units = attn_units
        self.activation_name = activation

        act_cls = ACTIVATIONS.get(activation.lower(), nn.GELU)

        # Input projection: map feature dim (512 for ResNet18) to hidden_dim.
        # LayerNorm stabilises the scale of ResNet18's 512-d activations
        # before they enter the recurrent stack.
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            act_cls(),
            nn.Dropout(dropout * 0.5),
        )

        # Bidirectional LSTM -- unchanged design from the original pipeline.
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out = hidden_dim * 2   # bidirectional concatenation
        self.attention = BahdanauAttentionR18(lstm_out, attn_units=attn_units)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, hidden_dim),
            act_cls(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout * 0.3),
            nn.Linear(hidden_dim, num_classes),
        )

        # Temperature for post-hoc calibration (default 1.0 = no scaling),
        # identical mechanism to lstm_training.DeepfakeLSTM.
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Purpose : Xavier-uniform for Linear layers; orthogonal init for the
                  LSTM's recurrent (hidden-to-hidden) weight matrices.
        Working : Orthogonal recurrent weights preserve gradient norm across
                  timesteps early in training, reducing vanishing/exploding
                  gradients in the BiLSTM; Xavier keeps Linear layer
                  activations at a stable variance regardless of fan-in/out.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p.data)
            elif "bias" in name:
                nn.init.zeros_(p.data)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Purpose : Forward pass through Projection -> BiLSTM -> Attention ->
                  Classifier -> (optional) Temperature scaling.
        Input   : x (B, T, input_dim) -- standardised ResNet18 feature
                  sequences (standardisation happens in DeepfakeDataset,
                  UNCHANGED from the original ResNet18 pipeline).
        Output  : (logits (B, 2), attn_weights (B, T)).
        """
        B, T, F = x.shape
        proj = self.proj(x.view(B * T, F)).view(B, T, self.hidden_dim)
        lstm_o, _ = self.lstm(proj)                          # (B, T, 2H)
        ctx, attn = self.attention(lstm_o)                    # (B, 2H), (B, T)
        logits = self.classifier(ctx)                         # (B, 2)

        if self.temperature.item() > 1.01:
            logits = logits / self.temperature
        return logits, attn


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def compute_precision_recall(preds: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float]:
    """
    Purpose : Compute precision, recall, and F1 for the FAKE (positive=1) class.
    Input   : preds, labels (np.ndarray of 0/1 integers).
    Output  : (precision, recall, f1) floats in [0, 1].
    Working : Standard TP/(TP+FP), TP/(TP+FN) definitions; F1 is their
              harmonic mean. Kept separate from lstm_training._evaluate
              (which only returns f1) so the ResNet18 CSV/report can include
              precision and recall individually, as required.
    """
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1


def build_optimizer(model: nn.Module, name: str, lr: float, wd: float) -> optim.Optimizer:
    """
    Purpose : Instantiate the optimizer chosen by name (from the Optuna
              search space or a manual run).
    Input   : model, name in {"Adam","AdamW","RMSprop"}, lr, wd.
    Output  : torch.optim.Optimizer instance.
    Working : AdamW decouples weight decay from the gradient update (proper
              L2 regularisation); Adam applies weight decay inside the
              gradient (can interact poorly with adaptive learning rates);
              RMSprop uses a running average of squared gradients without
              momentum-style bias correction -- included as a different
              optimisation family for the search to compare against.
    """
    name = name.lower()
    if name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer: optim.Optimizer, name: str, epochs: int, lr: float):
    """
    Purpose : Instantiate the LR scheduler chosen by name.
    Input   : optimizer, name in {"CosineAnnealingLR","ReduceLROnPlateau","StepLR"},
              epochs (total planned epochs), lr (base learning rate).
    Output  : scheduler instance (or None wrapper handled by caller).
    Working : CosineAnnealingLR smoothly decays LR following a cosine curve
              across all epochs (good default, no manual milestone tuning);
              ReduceLROnPlateau decays LR only when validation balanced
              accuracy stalls (reactive, avoids premature decay);
              StepLR decays by a fixed factor every fixed number of epochs
              (simple, aggressive schedule). Comparing all three lets Optuna
              discover which decay shape best matches this small-dataset,
              CPU-bound training regime.
    """
    name = name.lower()
    if name == "cosineannealinglr":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    if name == "reducelronplateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    if name == "steplr":
        return optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 4, 1), gamma=0.5)
    raise ValueError(f"Unknown scheduler: {name}")


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP (parallels lstm_training.train_model and
# train_resnet50.train_model_resnet50, extended with optimizer/scheduler
# selection and optional Optuna pruning)
# ─────────────────────────────────────────────────────────────────────────────

def train_model_resnet18(
    model: DeepfakeLSTMResNet18,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device = DEVICE,
    epochs: int = 60,
    lr: float = 5e-4,
    wd: float = 1e-4,
    optimizer_name: str = "AdamW",
    scheduler_name: str = "CosineAnnealingLR",
    patience: int = 12,
    model_path: str = BEST_MODEL_PATH_R18,
    class_weights: Optional[torch.Tensor] = None,
    is_synthetic: bool = True,
    trial=None,
) -> Dict:
    """
    Purpose : Full training loop with early stopping, checkpointing, and
              (optionally) Optuna trial pruning -- for the ResNet18 pipeline.
              Mirrors lstm_training.train_model's logic exactly (label
              smoothing loss, gradient clipping, balanced-accuracy-based
              early stopping and checkpointing, post-hoc threshold tuning
              and temperature calibration reused verbatim), while adding
              configurable optimizer/scheduler choice needed for the
              Optuna search space -- identical in every respect to
              train_resnet50.train_model_resnet50 except input_dim=512.
    Input   : model, loaders, device, hyperparameters, trial (optuna.Trial,
              optional) -- if provided, balanced accuracy is reported to the
              trial each epoch and MedianPruner may abort unpromising trials.
    Output  : Dict -- training history + final metrics (see keys below).
    Working : 1. CrossEntropyLoss + label smoothing (0.1) + optional class weights
                 -- label smoothing prevents overconfident logits that would
                 otherwise shift the effective decision threshold at test time.
              2. Optimizer/scheduler built from the requested names.
              3. Early stopping on validation BALANCED accuracy (symmetric
                 to false positives/negatives, unlike raw accuracy or F1).
              4. Checkpoints saved only when balanced accuracy improves.
              5. Optuna pruning: report+should_prune() each epoch if a
                 trial object is supplied (MedianPruner compares against the
                 median trajectory of prior trials at the same epoch).
              6. Post-training: threshold tuning + temperature calibration,
                 reused from lstm_training with zero modification.
    """
    import optuna  # local import: only required when trial pruning is used

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None,
        label_smoothing=0.10,
    )
    optimizer = build_optimizer(model, optimizer_name, lr, wd)
    scheduler = build_scheduler(optimizer, scheduler_name, epochs, lr)
    is_plateau_sched = scheduler_name.lower() == "reducelronplateau"
    stopper = EarlyStopping(patience=patience)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "val_bal_acc": [],
        "best_epoch": 0, "best_val_bal": -1.0,
    }
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── TRAIN ────────────────────────────────────────────────────────
        model.train()
        t_loss, t_correct, t_n = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_loss += loss.item() * len(yb)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_n += len(yb)

        # ── VALIDATE ─────────────────────────────────────────────────────
        v = _evaluate(model, val_loader, criterion, device)
        bal = v["balanced_accuracy"]

        if is_plateau_sched:
            scheduler.step(bal)
        else:
            scheduler.step()

        history["train_loss"].append(t_loss / max(t_n, 1))
        history["val_loss"].append(v["loss"])
        history["train_acc"].append(t_correct / max(t_n, 1))
        history["val_acc"].append(v["accuracy"])
        history["val_bal_acc"].append(bal)

        if bal > history["best_val_bal"]:
            history["best_val_bal"] = bal
            history["best_epoch"] = epoch
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_bal_acc": bal,
                "val_acc": v["accuracy"],
                "val_f1": v["f1"],
                "model_cfg": {
                    "input_dim": model.input_dim,
                    "hidden_dim": model.hidden_dim,
                    "num_layers": model.num_layers,
                    "attn_units": model.attn_units,
                    "activation": model.activation_name,
                },
                "threshold": DEFAULT_THRESHOLD,
                "temperature": 1.0,
                "is_synthetic": is_synthetic,
            }, model_path)
            logger.info("✓ Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f [SAVED]",
                        epoch, bal, v["accuracy"], v["f1"])
        elif epoch % 5 == 0:
            logger.info("  Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f",
                        epoch, bal, v["accuracy"], v["f1"])

        # ── OPTUNA PRUNING (only active when a trial object is passed) ──
        if trial is not None:
            trial.report(bal, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned(
                    f"Trial pruned at epoch {epoch} (bal_acc={bal:.4f})")

        if stopper.step(bal):
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    # ── POST-TRAINING: threshold tuning + temperature calibration ────────
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    v_final = _evaluate(model, val_loader, criterion, device)
    best_t = _tune_threshold(v_final["all_labels"], v_final["all_probs"])
    ckpt["threshold"] = best_t

    T_val = calibrate_temperature(model, val_loader, device, synthetic=is_synthetic)
    ckpt["temperature"] = T_val
    ckpt["model_state"] = model.state_dict()
    torch.save(ckpt, model_path)

    preds = np.array(v_final["all_preds"])
    labels = np.array(v_final["all_labels"])
    prec, rec, f1 = compute_precision_recall(preds, labels)

    history["training_time"] = time.time() - t0
    history["best_threshold"] = best_t
    history["temperature"] = T_val
    history["final_precision"] = prec
    history["final_recall"] = rec
    history["final_f1"] = f1
    logger.info("Training done in %.1fs | best_bal_acc=%.4f | threshold=%.3f | temp=%.3f",
                history["training_time"], history["best_val_bal"], best_t, T_val)
    return history


def load_model_resnet18(path: str = BEST_MODEL_PATH_R18,
                         device: Optional[torch.device] = None
                         ) -> Tuple[DeepfakeLSTMResNet18, Dict]:
    """
    Purpose : Load a saved DeepfakeLSTMResNet18 checkpoint from disk.
    Input   : path (str), device (optional).
    Output  : (model in eval mode, full checkpoint dict).
    Working : Reconstructs the architecture from the saved model_cfg
              (including attn_units and activation, unlike the original
              lstm_training.load_model which only needs input/hidden/layers),
              loads weights, restores temperature, sets eval mode.
    """
    if device is None:
        device = DEVICE
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device)
    cfg = ckpt.get("model_cfg", {
        "input_dim": CNN_DIM_RESNET18, "hidden_dim": 256,
        "num_layers": 2, "attn_units": 128, "activation": "gelu",
    })

    model = DeepfakeLSTMResNet18(
        input_dim=cfg["input_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        attn_units=cfg.get("attn_units", cfg["hidden_dim"] // 2),
        activation=cfg.get("activation", "gelu"),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])

    t_val = float(ckpt.get("temperature", 1.0))
    model.temperature.data.fill_(t_val)
    model = model.to(device)
    model.eval()

    logger.info("Loaded ResNet18 model from %s | threshold=%.3f | temperature=%.3f | epoch=%s",
                path, ckpt.get("threshold", 0.5), t_val, ckpt.get("epoch", "?"))
    return model, ckpt


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE BASELINE TRAINING SCRIPT
# ─────────────────────────────────────────────────────────────────────────────

def save_training_history_csv(history: Dict, path: str = TRIAL24_HISTORY_CSV) -> None:
    """
    Purpose : Persist the full per-epoch training history (loss + accuracy
              curves) as a CSV file for external analysis / spreadsheet use.
    Input   : history (Dict) -- the dict returned by train_model_resnet18(),
              containing equal-length lists train_loss/val_loss/train_acc/
              val_acc/val_bal_acc (one entry per epoch actually run, i.e.
              accounting for early stopping). path (str) -- output CSV path.
    Output  : None -- writes `path` to disk.
    Working : Writes one row per epoch with columns: epoch, train_loss,
              val_loss, train_acc, val_acc, val_balanced_accuracy. Uses the
              standard library csv module (no extra dependency) so this
              works identically on any machine that already runs PyTorch.
    """
    n_epochs = len(history["train_loss"])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss",
                         "train_acc", "val_acc", "val_balanced_accuracy"])
        for i in range(n_epochs):
            writer.writerow([
                i + 1,
                history["train_loss"][i],
                history["val_loss"][i],
                history["train_acc"][i],
                history["val_acc"][i],
                history["val_bal_acc"][i],
            ])
    logger.info("Saved %s (%d epochs)", path, n_epochs)


def save_loss_curve_png(history: Dict, path: str = TRIAL24_LOSS_CURVE_PNG) -> None:
    """
    Purpose : Plot and save the train-vs-validation LOSS curve alone.
    Input   : history (Dict) from train_model_resnet18(). path (str).
    Output  : None -- writes a single PNG figure to `path`.
    Working : Marks the best (checkpointed) epoch with a vertical dashed
              line so it's immediately visible where early stopping /
              checkpoint selection occurred relative to the loss curves.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    best_epoch = history.get("best_epoch", 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.5,
                   label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("ResNet18 Trial-24 -- Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


def save_accuracy_curve_png(history: Dict, path: str = TRIAL24_ACCURACY_CURVE_PNG) -> None:
    """
    Purpose : Plot and save the train-vs-validation ACCURACY curve alone
              (including validation balanced accuracy -- the metric actually
              used for checkpointing / early stopping).
    Input   : history (Dict) from train_model_resnet18(). path (str).
    Output  : None -- writes a single PNG figure to `path`.
    Working : All three curves are plotted on a 0-100% scale for readability.
    """
    epochs = list(range(1, len(history["train_acc"]) + 1))
    best_epoch = history.get("best_epoch", 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Accuracy", linewidth=2)
    ax.plot(epochs, [a * 100 for a in history["val_acc"]], label="Validation Accuracy", linewidth=2)
    ax.plot(epochs, [a * 100 for a in history["val_bal_acc"]],
           label="Validation Balanced Accuracy", linewidth=2, linestyle="-.")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.5,
                   label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ResNet18 Trial-24 -- Accuracy Curve")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


def save_training_history_png(history: Dict, path: str = TRIAL24_HISTORY_PNG) -> None:
    """
    Purpose : Save a single combined figure (loss + accuracy side by side)
              summarising the full training history in one image, in
              addition to the two separate loss_curve.png / accuracy_curve.png
              files produced by the two functions above.
    Input   : history (Dict) from train_model_resnet18(). path (str).
    Output  : None -- writes a single two-panel PNG figure to `path`.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    best_epoch = history.get("best_epoch", 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Validation", linewidth=2)
    if best_epoch:
        ax1.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.5, label=f"Best ep {best_epoch}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve"); ax1.legend(); ax1.grid(True, alpha=0.4)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train", linewidth=2)
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Validation", linewidth=2)
    if best_epoch:
        ax2.axvline(best_epoch, color="gray", linestyle="--", linewidth=1.5)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve"); ax2.legend(); ax2.grid(True, alpha=0.4)

    fig.suptitle("ResNet18 Trial-24 -- Training History", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


def main() -> None:
    """
    Purpose : Train ONE fixed, hardcoded hyperparameter configuration
              ("Trial 24") of DeepfakeLSTMResNet18 on resnet18_features.npy /
              resnet18_labels.npy -- NO Optuna, NO hyperparameter search.
              The entire existing training pipeline is kept exactly as-is:
              same 70/15/15 dataset split (seed=42), same balanced sampling,
              same train_model_resnet18() call (early stopping, checkpoint
              saving, threshold tuning, temperature calibration, logging),
              same held-out test-set evaluation. Only the hyperparameter
              VALUES come from the hardcoded TRIAL24_CONFIG dict instead of
              CLI arguments.
    Usage   : python train_resnet18.py
              python train_resnet18.py --features other_feats.npy --labels other_labels.npy
    Arguments:
        --features  Path to resnet18_features.npy (default: resnet18_features.npy)
        --labels    Path to resnet18_labels.npy (default: resnet18_labels.npy)
        --batch     Batch size (default: 32)
        --workers   DataLoader worker count (default: 0, CPU-safe)
        (Hyperparameters hidden_dim/num_layers/dropout/attn_units/activation/
         lr/weight_decay/optimizer/scheduler/epochs are NOT exposed as CLI
         flags for this run -- they are fixed to TRIAL24_CONFIG, per the
         requirement to hardcode them rather than search or re-parameterise
         them.)
    Return values : None. Writes:
        - resnet18_trial24_best.pth        (the trained checkpoint)
        - resnet18_trial24_metadata.json   (full run metadata)
        - training_history.csv             (per-epoch loss/accuracy log)
        - training_history.png             (combined loss+accuracy figure)
        - loss_curve.png                   (loss curve alone)
        - accuracy_curve.png               (accuracy curve alone)
    """
    parser = argparse.ArgumentParser(
        description="Train the fixed Trial-24 hyperparameter configuration "
                    "of the ResNet18 BiLSTM pipeline (no Optuna, no search)")
    parser.add_argument("--features", default="lstm_features.npy")
    parser.add_argument("--labels", default="lstm_labels.npy")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0,
                        help="CPU-safe default: 0 background workers")
    args = parser.parse_args()

    cfg = TRIAL24_CONFIG   # hardcoded, fixed hyperparameters -- no search
    logger.info("=" * 70)
    logger.info("TRIAL-24 FIXED-HYPERPARAMETER TRAINING RUN (no Optuna)")
    logger.info("Config: %s", cfg)
    logger.info("=" * 70)

    # ── Dataset split: EXACTLY the same as every other run in this project ──
    feats_arr, labels_arr = load_features_labels(args.features, args.labels)
    train_ds, val_ds, test_ds = split_dataset(feats_arr, labels_arr, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds, batch=args.batch, workers=args.workers, balanced=True)

    logger.info("Train=%d  Val=%d  Test=%d", len(train_ds), len(val_ds), len(test_ds))

    cw = train_ds.class_weights()
    model = DeepfakeLSTMResNet18(
        input_dim=CNN_DIM_RESNET18,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        attn_units=cfg["attn_units"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
    )

    # ── Training: same train_model_resnet18() pipeline as every other run ──
    # (early stopping, balanced-accuracy checkpointing, threshold tuning,
    # temperature calibration, and all logging are UNCHANGED). Only the
    # hyperparameter values passed in come from the hardcoded cfg dict.
    history = train_model_resnet18(
        model, train_loader, val_loader, device=DEVICE,
        epochs=cfg["epochs"], lr=cfg["lr"], wd=cfg["weight_decay"],
        optimizer_name=cfg["optimizer"], scheduler_name=cfg["scheduler"],
        patience=15, model_path=TRIAL24_MODEL_PATH, class_weights=cw,
        is_synthetic=False,
    )

    # ── Held-out test set evaluation (UNCHANGED logic) ─────────────────────
    model_eval, ckpt = load_model_resnet18(TRIAL24_MODEL_PATH)
    criterion = nn.CrossEntropyLoss()
    eval_result = _evaluate(model_eval, test_loader, criterion, DEVICE)
    preds = np.array(eval_result["all_preds"])
    labels = np.array(eval_result["all_labels"])
    prec, rec, f1 = compute_precision_recall(preds, labels)

    tuned_threshold = float(ckpt.get("threshold", 0.5))
    logger.info("TEST RESULTS (ResNet18 Trial-24):")
    logger.info("  Accuracy          : %.4f", eval_result["accuracy"])
    logger.info("  Balanced Accuracy : %.4f", eval_result["balanced_accuracy"])
    logger.info("  Precision         : %.4f", prec)
    logger.info("  Recall            : %.4f", rec)
    logger.info("  F1 Score          : %.4f", f1)
    logger.info("  Tuned threshold   : %.4f (reference Trial-24 value: %.3f)",
                tuned_threshold, cfg["threshold"])
    if abs(tuned_threshold - cfg["threshold"]) > 0.05:
        logger.warning("Tuned threshold (%.4f) differs from the reference Trial-24 "
                       "threshold (%.3f) by more than 0.05 -- data or environment "
                       "may differ slightly from the original Trial-24 run.",
                       tuned_threshold, cfg["threshold"])

    # ── CSV + plots for this Trial-24 run ──────────────────────────────────
    save_training_history_csv(history, TRIAL24_HISTORY_CSV)
    save_training_history_png(history, TRIAL24_HISTORY_PNG)
    save_loss_curve_png(history, TRIAL24_LOSS_CURVE_PNG)
    save_accuracy_curve_png(history, TRIAL24_ACCURACY_CURVE_PNG)

    metadata = {
        "backbone": "ResNet18",
        "run_name": "trial24_fixed_hyperparameters",
        "total_samples": len(feats_arr),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs_configured": cfg["epochs"],
        "epochs_run": len(history["train_loss"]),
        "best_epoch": history["best_epoch"],
        "best_val_bal_acc": history["best_val_bal"],
        "test_accuracy": eval_result["accuracy"],
        "test_balanced_accuracy": eval_result["balanced_accuracy"],
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
        "threshold_tuned": tuned_threshold,
        "threshold_reference_trial24": cfg["threshold"],
        "temperature": ckpt.get("temperature", 1.0),
        "hyperparameters": {
            "hidden_dim": cfg["hidden_dim"], "num_layers": cfg["num_layers"],
            "attn_units": cfg["attn_units"], "dropout": cfg["dropout"],
            "activation": cfg["activation"], "optimizer": cfg["optimizer"],
            "scheduler": cfg["scheduler"], "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"],
        },
        "training_time_sec": history["training_time"],
        "model_path": TRIAL24_MODEL_PATH,
        "history_csv": TRIAL24_HISTORY_CSV,
        "history_png": TRIAL24_HISTORY_PNG,
        "loss_curve_png": TRIAL24_LOSS_CURVE_PNG,
        "accuracy_curve_png": TRIAL24_ACCURACY_CURVE_PNG,
    }
    with open(TRIAL24_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved %s", TRIAL24_METADATA_PATH)
    logger.info("Model saved to %s", TRIAL24_MODEL_PATH)


if __name__ == "__main__":
    main()
