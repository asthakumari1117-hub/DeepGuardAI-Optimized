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
"""

import argparse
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

def main() -> None:
    """
    Purpose : Train a baseline DeepfakeLSTMResNet18 model (default
              hyperparameters, no Optuna search) on resnet18_features.npy /
              resnet18_labels.npy, exactly mirroring how train_resnet50.py
              trains its BiLSTM -- same 70/15/15 split (seed=42), same
              balanced sampling, same evaluation on the held-out test set.
    Usage   : python train_resnet18.py --epochs 60 --hidden 256
    Arguments:
        --features   Path to resnet18_features.npy (default: resnet18_features.npy)
        --labels     Path to resnet18_labels.npy (default: resnet18_labels.npy)
        --epochs     Max training epochs (default: 60)
        --batch      Batch size (default: 32)
        --lr         Learning rate (default: 5e-4)
        --hidden     LSTM hidden dim per direction (default: 256)
        --layers     Number of stacked BiLSTM layers (default: 2)
        --attn-units Bahdanau attention bottleneck width (default: 128)
        --dropout    Dropout probability (default: 0.3)
        --activation One of relu|gelu|silu (default: gelu)
        --optimizer  One of Adam|AdamW|RMSprop (default: AdamW)
        --scheduler  One of CosineAnnealingLR|ReduceLROnPlateau|StepLR
        --workers    DataLoader worker count (default: 0, CPU-safe)
    Return values : None (trains the model, writes best_model_resnet18.pth
                    and resnet18_training_metadata.json to disk).
    """
    parser = argparse.ArgumentParser(description="Train BiLSTM on ResNet18 features")
    parser.add_argument("--features", default="resnet18_features.npy")
    parser.add_argument("--labels", default="resnet18_labels.npy")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--attn-units", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--activation", default="gelu", choices=list(ACTIVATIONS.keys()))
    parser.add_argument("--optimizer", default="AdamW", choices=["Adam", "AdamW", "RMSprop"])
    parser.add_argument("--scheduler", default="CosineAnnealingLR",
                        choices=["CosineAnnealingLR", "ReduceLROnPlateau", "StepLR"])
    parser.add_argument("--workers", type=int, default=0,
                        help="CPU-safe default: 0 background workers")
    args = parser.parse_args()

    feats_arr, labels_arr = load_features_labels(args.features, args.labels)
    train_ds, val_ds, test_ds = split_dataset(feats_arr, labels_arr, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds, batch=args.batch, workers=args.workers, balanced=True)

    logger.info("Train=%d  Val=%d  Test=%d", len(train_ds), len(val_ds), len(test_ds))

    cw = train_ds.class_weights()
    model = DeepfakeLSTMResNet18(
        input_dim=CNN_DIM_RESNET18, hidden_dim=args.hidden, num_layers=args.layers,
        attn_units=args.attn_units, activation=args.activation, dropout=args.dropout,
    )

    history = train_model_resnet18(
        model, train_loader, val_loader, device=DEVICE,
        epochs=args.epochs, lr=args.lr, optimizer_name=args.optimizer,
        scheduler_name=args.scheduler, patience=15, class_weights=cw,
        is_synthetic=False,
    )

    # ── Held-out test set evaluation ──────────────────────────────────────
    model_eval, ckpt = load_model_resnet18(BEST_MODEL_PATH_R18)
    criterion = nn.CrossEntropyLoss()
    eval_result = _evaluate(model_eval, test_loader, criterion, DEVICE)
    preds = np.array(eval_result["all_preds"])
    labels = np.array(eval_result["all_labels"])
    prec, rec, f1 = compute_precision_recall(preds, labels)

    logger.info("TEST RESULTS (ResNet18 pipeline):")
    logger.info("  Accuracy          : %.4f", eval_result["accuracy"])
    logger.info("  Balanced Accuracy : %.4f", eval_result["balanced_accuracy"])
    logger.info("  Precision         : %.4f", prec)
    logger.info("  Recall            : %.4f", rec)
    logger.info("  F1 Score          : %.4f", f1)

    metadata = {
        "backbone": "ResNet18",
        "total_samples": len(feats_arr),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs_run": len(history["train_loss"]),
        "best_epoch": history["best_epoch"],
        "best_val_bal_acc": history["best_val_bal"],
        "test_accuracy": eval_result["accuracy"],
        "test_balanced_accuracy": eval_result["balanced_accuracy"],
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
        "threshold": ckpt.get("threshold", 0.5),
        "temperature": ckpt.get("temperature", 1.0),
        "hyperparameters": {
            "hidden_dim": args.hidden, "num_layers": args.layers,
            "attn_units": args.attn_units, "dropout": args.dropout,
            "activation": args.activation, "optimizer": args.optimizer,
            "scheduler": args.scheduler, "lr": args.lr,
        },
        "training_time_sec": history["training_time"],
    }
    with open("resnet18_training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved resnet18_training_metadata.json")
    logger.info("Model saved to %s", BEST_MODEL_PATH_R18)


if __name__ == "__main__":
    main()
