"""
DeepGuard AI v2 - EfficientNet-B0 BiLSTM Model & Fixed-Hyperparameter Training
==================================================================================
Purpose : Train the BiLSTM + Bahdanau Attention classifier on top of
          EfficientNet-B0 (1280-d) features, using ONE fixed, hardcoded
          hyperparameter configuration -- your final selected values --
          rather than any search. Reuses -- completely unmodified -- your
          existing EarlyStopping, balanced-accuracy evaluation, threshold
          tuning, and temperature calibration logic from lstm_training.py.

WHY A SEPARATE (BUT IDENTICAL-SHAPE) MODEL CLASS
--------------------------------------------------
Your original lstm_training.DeepfakeLSTM already supports a configurable
input_dim, hidden_dim, num_layers and dropout -- so it works with 1280-d
EfficientNet-B0 features with ZERO changes. However, your final selected
configuration also fixes an independent "Attention Units" width (112),
and your original BahdanauAttention hard-codes its bottleneck to
hidden_dim // 2 with a fixed GELU activation. To honour attn_units=112
exactly WITHOUT touching lstm_training.py at all, this file defines two
small subclasses -- BahdanauAttentionEfficientNet and
DeepfakeLSTMEfficientNet -- that expose that extra knob while keeping the
exact same forward() contract (logits, attn_weights) that lstm_training's
_evaluate(), EarlyStopping, _tune_threshold(), and calibrate_temperature()
all rely on. Those four generic functions are imported and reused verbatim.
This mirrors train_resnet18.py's design 1:1 -- the only architectural
difference is input_dim=1280 (EfficientNet-B0) instead of input_dim=512
(ResNet18) -- everything else (BiLSTM, attention mechanism, classifier
head, training-loop logic) is identical.

Input   : efficientnet_features.npy (N, 16, 1280), efficientnet_labels.npy (N,).
Output  : best_efficientnet_trial_best.pth, efficientnet_training_metadata.json.

NO OPTUNA -- ONE FIXED TRAINING RUN ONLY
--------------------------------------------
main() below trains ONE specific, hardcoded configuration -- your final
selected hyperparameters -- rather than running a search. This file has
ZERO Optuna dependency (no `import optuna`, no trial object, no pruning
hook) -- unlike train_resnet18.py's train_model_resnet18(), which kept an
optional trial-pruning path for its own Optuna study. The entire
underlying training pipeline -- dataset split, balanced sampling,
DeepfakeLSTMEfficientNet architecture, train_model_efficientnet (early
stopping, checkpointing, threshold tuning, temperature calibration,
logging) -- mirrors train_resnet18.py's design exactly; only the
hyperparameter VALUES are fed in as hardcoded constants, and the unused
Optuna plumbing has been removed entirely per your requirement.
"""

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
              logging.FileHandler("efficientnet_training_log.txt")],
)
logger = logging.getLogger(__name__)

# CPU-only environment support: force CPU-friendly DataLoader defaults.
# torch.cuda.is_available() still allows automatic GPU use if one IS
# present, satisfying "automatically detect CPU" while not artificially
# disabling a GPU should one exist.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CNN_DIM_EFFICIENTNET = 1280

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SELECTED HYPERPARAMETERS (fixed -- NOT searched, NO Optuna)
# ─────────────────────────────────────────────────────────────────────────────
# This exact configuration is your final chosen combination for the
# EfficientNet-B0 pipeline. It is hardcoded here so it can be
# trained/reproduced deterministically WITHOUT invoking any hyperparameter
# search. Nothing about the training pipeline itself changes -- only
# these values are fed into it as constants.
FINAL_CONFIG: Dict = {
    "hidden_dim": 224,
    "num_layers": 1,
    "dropout": 0.40,
    "attn_units": 112,
    "activation": "gelu",
    "lr": 0.000275520,
    "weight_decay": 0.000017542,
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR",
    "epochs": 60,
}

# Dedicated output filenames for this fixed-hyperparameter run.
MODEL_PATH = "best_efficientnet_trial_best.pth"
METADATA_PATH = "efficientnet_training_metadata.json"
HISTORY_CSV = "efficientnet_training_history.csv"
LOSS_CURVE_PNG = "loss_curve.png"
ACCURACY_CURVE_PNG = "accuracy_curve.png"

# Maps the fixed "activation" choice to an actual nn.Module class. GELU
# (used by BERT/GPT) is smoother than ReLU and is your final selected
# non-linearity for this pipeline's projection/classifier layers.
ACTIVATIONS: Dict[str, type] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


# ─────────────────────────────────────────────────────────────────────────────
# MODEL (EfficientNet-B0-pipeline variant: independently configurable
# attention units + activation, mirroring train_resnet18.DeepfakeLSTMResNet18)
# ─────────────────────────────────────────────────────────────────────────────

class BahdanauAttentionEfficientNet(nn.Module):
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
              bottleneck (112, here) forces a coarser, more robust
              temporal summary, and is kept as an explicit, independent
              constructor argument so this class matches
              BahdanauAttentionR18's design exactly.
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


class DeepfakeLSTMEfficientNet(nn.Module):
    """
    Purpose : BiLSTM deepfake classifier for EfficientNet-B0 (1280-d)
              features, architecturally identical to lstm_training.
              DeepfakeLSTM and to train_resnet18.DeepfakeLSTMResNet18
              (Input Projection -> BiLSTM -> Bahdanau Attention ->
              Classifier -> Temperature scaling) but with independently
              configurable attention bottleneck width and activation.
    Input (constructor):
        input_dim   (int)   -- CNN feature dimension. 1280 for EfficientNet-B0.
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
              (projection -> BiLSTM -> attention -> classifier) across both
              pipelines (ResNet18 and EfficientNet-B0) isolates the CNN
              backbone as the ONLY experimental variable, which is
              precisely what a fair ResNet18-vs-EfficientNet-B0 comparison
              requires for your dissertation.
    """

    def __init__(self, input_dim: int = CNN_DIM_EFFICIENTNET, hidden_dim: int = 224,
                 num_layers: int = 1, attn_units: int = 112,
                 activation: str = "gelu", num_classes: int = 2,
                 dropout: float = 0.40):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.attn_units = attn_units
        self.activation_name = activation

        act_cls = ACTIVATIONS.get(activation.lower(), nn.GELU)

        # Input projection: map feature dim (1280 for EfficientNet-B0) to
        # hidden_dim. LayerNorm stabilises the scale of EfficientNet-B0's
        # 1280-d activations before they enter the recurrent stack.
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
        self.attention = BahdanauAttentionEfficientNet(lstm_out, attn_units=attn_units)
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
        Input   : x (B, T, input_dim) -- standardised EfficientNet-B0
                  feature sequences (standardisation happens in
                  DeepfakeDataset, UNCHANGED from the original pipeline).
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
              (which only returns f1) so the EfficientNet-B0 CSV/report can
              include precision and recall individually, matching
              train_resnet18.py's design.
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
    Purpose : Instantiate the optimizer chosen by name.
    Input   : model, name in {"Adam","AdamW","RMSprop"}, lr, wd.
    Output  : torch.optim.Optimizer instance.
    Working : AdamW decouples weight decay from the gradient update (proper
              L2 regularisation) -- this is your final selected optimizer.
              Adam/RMSprop are kept as options for completeness/parity with
              train_resnet18.py, but FINAL_CONFIG always requests "AdamW".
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
    Output  : scheduler instance.
    Working : CosineAnnealingLR smoothly decays LR following a cosine curve
              across all epochs -- this is your final selected scheduler.
              ReduceLROnPlateau/StepLR are kept as options for parity with
              train_resnet18.py, but FINAL_CONFIG always requests
              "CosineAnnealingLR".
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
# train_resnet18.train_model_resnet18 EXACTLY, minus all Optuna plumbing --
# no `import optuna`, no `trial` argument, no pruning hook)
# ─────────────────────────────────────────────────────────────────────────────

def train_model_efficientnet(
    model: DeepfakeLSTMEfficientNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device = DEVICE,
    epochs: int = 60,
    lr: float = 5e-4,
    wd: float = 1e-4,
    optimizer_name: str = "AdamW",
    scheduler_name: str = "CosineAnnealingLR",
    patience: int = 15,
    model_path: str = MODEL_PATH,
    class_weights: Optional[torch.Tensor] = None,
    is_synthetic: bool = False,
) -> Dict:
    """
    Purpose : Full training loop with early stopping and checkpointing for
              the EfficientNet-B0 pipeline -- ONE fixed run, no search.
              Mirrors lstm_training.train_model's logic exactly (label
              smoothing loss, gradient clipping, balanced-accuracy-based
              early stopping and checkpointing, post-hoc threshold tuning
              and temperature calibration reused verbatim), and mirrors
              train_resnet18.train_model_resnet18's optimizer/scheduler
              selection -- WITHOUT any Optuna trial-pruning hook, per your
              requirement to remove all Optuna dependence from this file.
    Input   : model, loaders, device, hyperparameters (all fixed, from
              FINAL_CONFIG via main()).
    Output  : Dict -- training history + final metrics (see keys below).
    Working : 1. CrossEntropyLoss + label smoothing (0.1) + optional class
                 weights -- label smoothing prevents overconfident logits
                 that would otherwise shift the effective decision
                 threshold at test time.
              2. Optimizer/scheduler built from the requested names
                 (AdamW / CosineAnnealingLR for your final configuration).
              3. Early stopping on validation BALANCED accuracy (symmetric
                 to false positives/negatives, unlike raw accuracy or F1).
              4. Checkpoints saved only when balanced accuracy improves.
              5. Post-training: threshold tuning + temperature calibration,
                 reused from lstm_training with zero modification.
    """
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
            logger.info("Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f [SAVED]",
                        epoch, bal, v["accuracy"], v["f1"])
        elif epoch % 5 == 0:
            logger.info("  Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f",
                        epoch, bal, v["accuracy"], v["f1"])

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


def load_model_efficientnet(path: str = MODEL_PATH,
                            device: Optional[torch.device] = None
                            ) -> Tuple[DeepfakeLSTMEfficientNet, Dict]:
    """
    Purpose : Load a saved DeepfakeLSTMEfficientNet checkpoint from disk.
    Input   : path (str), device (optional).
    Output  : (model in eval mode, full checkpoint dict).
    Working : Reconstructs the architecture from the saved model_cfg
              (including attn_units and activation), loads weights,
              restores temperature, sets eval mode. Mirrors
              train_resnet18.load_model_resnet18 exactly.
    """
    if device is None:
        device = DEVICE
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device)
    cfg = ckpt.get("model_cfg", {
        "input_dim": CNN_DIM_EFFICIENTNET, "hidden_dim": 224,
        "num_layers": 1, "attn_units": 112, "activation": "gelu",
    })

    model = DeepfakeLSTMEfficientNet(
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

    logger.info("Loaded EfficientNet-B0 model from %s | threshold=%.3f | temperature=%.3f | epoch=%s",
                path, ckpt.get("threshold", 0.5), t_val, ckpt.get("epoch", "?"))
    return model, ckpt


# ─────────────────────────────────────────────────────────────────────────────
# CSV / PLOT OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────

def save_training_history_csv(history: Dict, path: str = HISTORY_CSV) -> None:
    """
    Purpose : Persist the full per-epoch training history (loss + accuracy
              curves) as a CSV file for external analysis / spreadsheet use.
    Input   : history (Dict) -- the dict returned by train_model_efficientnet(),
              containing equal-length lists train_loss/val_loss/train_acc/
              val_acc/val_bal_acc (one entry per epoch actually run, i.e.
              accounting for early stopping). path (str) -- output CSV path.
    Output  : None -- writes `path` to disk.
    Working : Writes one row per epoch with columns: epoch, train_loss,
              val_loss, train_acc, val_acc, val_balanced_accuracy. Uses the
              standard library csv module (no extra dependency), matching
              train_resnet18.py's save_training_history_csv exactly.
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


def save_loss_curve_png(history: Dict, path: str = LOSS_CURVE_PNG) -> None:
    """
    Purpose : Plot and save the train-vs-validation LOSS curve alone.
    Input   : history (Dict) from train_model_efficientnet(). path (str).
    Output  : None -- writes a single PNG figure to `path`.
    Working : Marks the best (checkpointed) epoch with a vertical dashed
              line, matching train_resnet18.py's save_loss_curve_png style.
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
    ax.set_title("EfficientNet-B0 -- Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


def save_accuracy_curve_png(history: Dict, path: str = ACCURACY_CURVE_PNG) -> None:
    """
    Purpose : Plot and save the train-vs-validation ACCURACY curve alone
              (including validation balanced accuracy -- the metric actually
              used for checkpointing / early stopping).
    Input   : history (Dict) from train_model_efficientnet(). path (str).
    Output  : None -- writes a single PNG figure to `path`.
    Working : All three curves plotted on a 0-100% scale, matching
              train_resnet18.py's save_accuracy_curve_png style exactly.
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
    ax.set_title("EfficientNet-B0 -- Accuracy Curve")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT -- ONE FIXED TRAINING RUN, NO CLI HYPERPARAMETER OVERRIDES
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Purpose : Train ONE fixed, hardcoded hyperparameter configuration (your
              final selected values) of DeepfakeLSTMEfficientNet on
              efficientnet_features.npy / efficientnet_labels.npy -- NO
              Optuna, NO hyperparameter search. The entire existing
              training pipeline is kept exactly as-is: same 70/15/15
              dataset split (seed=42), same balanced sampling, same
              train_model_efficientnet() call (early stopping, checkpoint
              saving, threshold tuning, temperature calibration, logging),
              same held-out test-set evaluation. Hyperparameter VALUES come
              from the hardcoded FINAL_CONFIG dict, not CLI arguments.
    Usage   : python train_efficientnet.py
    Return values : None. Writes:
        - best_efficientnet_trial_best.pth   (the trained checkpoint)
        - efficientnet_training_metadata.json (full run metadata)
        - efficientnet_training_history.csv  (per-epoch loss/accuracy log)
        - loss_curve.png                     (loss curve alone)
        - accuracy_curve.png                 (accuracy curve alone)
        - efficientnet_training_log.txt      (full run log)
    """
    cfg = FINAL_CONFIG   # hardcoded, fixed hyperparameters -- no search, no Optuna
    logger.info("=" * 70)
    logger.info("FIXED-HYPERPARAMETER TRAINING RUN -- EfficientNet-B0 (no Optuna)")
    logger.info("Config: %s", cfg)
    logger.info("=" * 70)

    # ── Dataset split: EXACTLY the same as every other run in this project ──
    feats_arr, labels_arr = load_features_labels("efficientnet_features.npy",
                                                  "efficientnet_labels.npy")
    train_ds, val_ds, test_ds = split_dataset(feats_arr, labels_arr, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds, batch=32, workers=0, balanced=True)

    logger.info("Train=%d  Val=%d  Test=%d", len(train_ds), len(val_ds), len(test_ds))

    cw = train_ds.class_weights()
    model = DeepfakeLSTMEfficientNet(
        input_dim=CNN_DIM_EFFICIENTNET,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        attn_units=cfg["attn_units"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
    )

    # ── Training: same train_model_efficientnet() pipeline as every other ──
    # run (early stopping, balanced-accuracy checkpointing, threshold
    # tuning, temperature calibration, and all logging are UNCHANGED). Only
    # the hyperparameter values passed in come from the hardcoded cfg dict.
    history = train_model_efficientnet(
        model, train_loader, val_loader, device=DEVICE,
        epochs=cfg["epochs"], lr=cfg["lr"], wd=cfg["weight_decay"],
        optimizer_name=cfg["optimizer"], scheduler_name=cfg["scheduler"],
        patience=15, model_path=MODEL_PATH, class_weights=cw,
        is_synthetic=False,
    )

    # ── Held-out test set evaluation (UNCHANGED logic) ─────────────────────
    model_eval, ckpt = load_model_efficientnet(MODEL_PATH)
    criterion = nn.CrossEntropyLoss()
    eval_result = _evaluate(model_eval, test_loader, criterion, DEVICE)
    preds = np.array(eval_result["all_preds"])
    labels = np.array(eval_result["all_labels"])
    prec, rec, f1 = compute_precision_recall(preds, labels)

    tuned_threshold = float(ckpt.get("threshold", 0.5))
    logger.info("TEST RESULTS (EfficientNet-B0, final hyperparameters):")
    logger.info("  Accuracy          : %.4f", eval_result["accuracy"])
    logger.info("  Balanced Accuracy : %.4f", eval_result["balanced_accuracy"])
    logger.info("  Precision         : %.4f", prec)
    logger.info("  Recall            : %.4f", rec)
    logger.info("  F1 Score          : %.4f", f1)
    logger.info("  Tuned threshold   : %.4f", tuned_threshold)

    # ── CSV + plots for this run ────────────────────────────────────────────
    save_training_history_csv(history, HISTORY_CSV)
    save_loss_curve_png(history, LOSS_CURVE_PNG)
    save_accuracy_curve_png(history, ACCURACY_CURVE_PNG)

    metadata = {
        "backbone": "EfficientNet-B0",
        "run_name": "final_fixed_hyperparameters",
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
        "temperature": ckpt.get("temperature", 1.0),
        "hyperparameters": {
            "hidden_dim": cfg["hidden_dim"], "num_layers": cfg["num_layers"],
            "attn_units": cfg["attn_units"], "dropout": cfg["dropout"],
            "activation": cfg["activation"], "optimizer": cfg["optimizer"],
            "scheduler": cfg["scheduler"], "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"],
        },
        "training_time_sec": history["training_time"],
        "model_path": MODEL_PATH,
        "history_csv": HISTORY_CSV,
        "loss_curve_png": LOSS_CURVE_PNG,
        "accuracy_curve_png": ACCURACY_CURVE_PNG,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved %s", METADATA_PATH)
    logger.info("Model saved to %s", MODEL_PATH)


if __name__ == "__main__":
    main()
