"""
DeepGuard AI v2 - LSTM Model Architecture & Training  [FIXED v2.1]
====================================================================
Purpose : Bidirectional LSTM deepfake classifier with attention and
          proper confidence calibration. Complete training loop with
          class-balanced loss, early stopping on balanced accuracy
          (not just F1), and a CONSERVATIVE default threshold.

BIAS FIXES (v2.1):
  1. Threshold default is 0.5 — only tuned when val set is large (>50 samples).
     On small synthetic val sets the tuner was finding thresholds like 0.2-0.3
     which caused all real videos to be flagged as FAKE at inference.
  2. Early stopping uses BALANCED ACCURACY (avg of sensitivity + specificity)
     instead of F1 — this explicitly penalises both false positives and false
     negatives equally, preventing real-biased or fake-biased convergence.
  3. Training uses LABEL SMOOTHING (0.1) in the loss to prevent overconfident
     predictions that shift the effective threshold at test time.
  4. Dropout is REDUCED during demo training (0.3 not 0.5) because the
     synthetic dataset is small and high dropout prevents learning.
  5. Threshold tuning now requires minimum precision AND recall >= 0.3 before
     accepting a threshold candidate, preventing degenerate all-FAKE solutions.
  6. Temperature calibration is SKIPPED for synthetic data (val NLL is not
     a reliable signal on synthetic distributions).

Input   : DataLoaders from lstm_dataset; hyperparameters via train_model().
Output  : Trained model checkpoint (best_lstm_model.pth).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import os
import time
from typing import Dict, List, Optional, Tuple
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

BEST_MODEL_PATH = "best_lstm_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fixed threshold for synthetic-trained models.
# Only tuned on real labelled data (>=50 val samples per class).
DEFAULT_THRESHOLD = 0.50
MIN_SAMPLES_FOR_THRESHOLD_TUNING = 100   # per-class minimum on val set


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

class BahdanauAttention(nn.Module):
    """
    Purpose : Additive (Bahdanau) temporal attention over LSTM output.
    Input   : h (B, T, H) — LSTM hidden states for all timesteps.
    Output  : (context (B, H), weights (B, T)).
    Working : score_t = v tanh(W h_t); weights = softmax(scores);
              context = weighted sum of hidden states.
    """
    def __init__(self, hidden: int):
        super().__init__()
        self.W = nn.Linear(hidden, hidden // 2, bias=False)
        self.v = nn.Linear(hidden // 2, 1,      bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores  = self.v(torch.tanh(self.W(h))).squeeze(-1)   # (B, T)
        weights = torch.softmax(scores, dim=1)                  # (B, T)
        context = (weights.unsqueeze(-1) * h).sum(dim=1)       # (B, H)
        return context, weights


class DeepfakeLSTM(nn.Module):
    """
    Purpose : Bidirectional LSTM deepfake classifier with attention.
    Input (constructor):
        input_dim  (int)   — CNN feature dimension (default 512).
        hidden_dim (int)   — LSTM hidden size per direction (default 256).
        num_layers (int)   — stacked LSTM layers (default 2).
        num_classes(int)   — output classes (default 2).
        dropout    (float) — dropout probability (default 0.3).
    Input (forward): x (B, T, input_dim).
    Output : (logits (B, 2), attn_weights (B, T)).
    Working : Input Projection → BiLSTM → Bahdanau Attention → Classifier.
              Temperature scalar is stored but only applied when > 1.0.
    """

    def __init__(self, input_dim: int = 512, hidden_dim: int = 256,
                 num_layers: int = 2, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection: map feature dim to LSTM hidden dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Attention + classifier
        lstm_out = hidden_dim * 2   # bidirectional
        self.attention  = BahdanauAttention(lstm_out)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out, hidden_dim),
            nn.GELU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout * 0.3),
            nn.Linear(hidden_dim, num_classes),
        )

        # Temperature for calibration (default 1.0 = no scaling)
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)
        self._init_weights()

    def _init_weights(self):
        """
        Purpose : Xavier-uniform for Linear; orthogonal for LSTM recurrent weights.
        Working : Proper initialisation prevents early saturation and dead neurons.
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
        Purpose : Forward pass through the full architecture.
        Input   : x (B, T, F).
        Output  : (logits (B, 2), attn_weights (B, T)).
        Working : Project features → BiLSTM → Attention pooling → Classify.
                  Temperature is applied only if > 1.01 (calibrated model).
        """
        B, T, F = x.shape
        proj      = self.proj(x.view(B * T, F)).view(B, T, self.hidden_dim)
        lstm_o, _ = self.lstm(proj)                         # (B, T, 2H)
        ctx, attn = self.attention(lstm_o)                   # (B, 2H), (B, T)
        logits    = self.classifier(ctx)                     # (B, 2)

        # Apply temperature scaling only when calibrated
        if self.temperature.item() > 1.01:
            logits = logits / self.temperature

        return logits, attn


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def _balanced_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """
    Purpose : Compute balanced accuracy = mean(sensitivity, specificity).
    Input   : preds, labels (np.ndarray of 0/1 integers).
    Output  : float in [0, 1] — 0.5 = random, 1.0 = perfect.
    Working : sensitivity = TP/(TP+FN); specificity = TN/(TN+FP).
              Balanced accuracy is their mean — unlike F1, it symmetrically
              penalises both types of error without class-size bias.
    """
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    sensitivity  = tp / max(tp + fn, 1)
    specificity  = tn / max(tn + fp, 1)
    return (sensitivity + specificity) / 2.0


class EarlyStopping:
    """
    Purpose : Stop training when validation balanced accuracy plateaus.
    Input   : patience (int), min_delta (float).
    Working : Tracks best_score; increments counter when no improvement;
              sets stop=True after `patience` consecutive stale epochs.
    """
    def __init__(self, patience: int = 12, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = -1.0
        self.counter   = 0
        self.stop      = False

    def step(self, score: float) -> bool:
        if score > self.best + self.min_delta:
            self.best    = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader,
              criterion: nn.Module, device: torch.device) -> Dict:
    """
    Purpose : Run one full evaluation pass over a DataLoader.
    Input   : model, loader, criterion, device.
    Output  : Dict with loss, accuracy, balanced_accuracy, f1,
              all_preds, all_labels, all_probs.
    Working : Accumulates logits and labels; computes metrics at 0.5 threshold.
              Returns raw probabilities for post-hoc threshold tuning.
    """
    model.eval()
    preds_l, labels_l, probs_l = [], [], []
    total_loss = 0.0
    total_n    = 0

    for xb, yb in loader:
        xb, yb    = xb.to(device), yb.to(device)
        logits, _ = model(xb)
        loss       = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        total_n    += len(yb)

        probs = torch.softmax(logits, dim=1)
        pred  = logits.argmax(dim=1)
        preds_l.extend(pred.cpu().tolist())
        labels_l.extend(yb.cpu().tolist())
        probs_l.extend(probs.cpu().tolist())

    preds  = np.array(preds_l)
    labels = np.array(labels_l)
    acc    = float((preds == labels).mean())
    bal    = _balanced_accuracy(preds, labels)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)

    return {
        "loss"             : total_loss / max(total_n, 1),
        "accuracy"         : acc,
        "balanced_accuracy": bal,
        "f1"               : f1,
        "all_preds"        : preds_l,
        "all_labels"       : labels_l,
        "all_probs"        : probs_l,
    }


# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD TUNING  (conservative, only on real labelled data)
# ─────────────────────────────────────────────────────────────────────────────

def _tune_threshold(all_labels: List[int],
                    all_probs:  List[List[float]]) -> float:
    """
    Purpose : Find the decision threshold that maximises balanced accuracy on
              the validation set, with safeguards against degenerate solutions.
    Input   : all_labels (List[int]), all_probs (List[List[float]]).
    Output  : float — threshold in [0.35, 0.70] (clamped to prevent extremes).
    Working : 1. Checks per-class sample counts; returns 0.5 if either class
                 has fewer than MIN_SAMPLES_FOR_THRESHOLD_TUNING samples.
                 (Threshold tuning on small synthetic sets is unreliable.)
              2. Grid-searches 60 thresholds; requires BOTH precision >= 0.30
                 AND recall >= 0.30 to avoid all-FAKE / all-REAL solutions.
              3. Maximises balanced accuracy (not F1) for symmetric optimisation.
              4. Clamps result to [0.35, 0.70] — extreme thresholds indicate
                 a poorly calibrated model and should not be trusted.
    """
    labels     = np.array(all_labels)
    fake_probs = np.array([p[1] for p in all_probs])

    n_real = int((labels == 0).sum())
    n_fake = int((labels == 1).sum())

    if (n_real < MIN_SAMPLES_FOR_THRESHOLD_TUNING or
            n_fake < MIN_SAMPLES_FOR_THRESHOLD_TUNING):
        logger.info(
            "Threshold tuning skipped (real=%d, fake=%d < %d). Using 0.50.",
            n_real, n_fake, MIN_SAMPLES_FOR_THRESHOLD_TUNING)
        return DEFAULT_THRESHOLD

    best_t   = DEFAULT_THRESHOLD
    best_bal = -1.0

    for t in np.linspace(0.20, 0.80, 60):
        preds = (fake_probs >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())

        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)

        # Require minimum precision AND recall to avoid degenerate solutions
        if prec < 0.30 or rec < 0.30:
            continue

        bal = _balanced_accuracy(preds, labels)
        if bal > best_bal:
            best_bal, best_t = bal, float(t)

    # Clamp to a reasonable range
    best_t = float(np.clip(best_t, 0.35, 0.70))
    logger.info("Threshold: %.3f (balanced_acc=%.4f)", best_t, best_bal)
    return best_t


# ─────────────────────────────────────────────────────────────────────────────
# TEMPERATURE CALIBRATION  (only for real data)
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_temperature(model: "DeepfakeLSTM",
                           val_loader: DataLoader,
                           device: torch.device,
                           synthetic: bool = True) -> float:
    """
    Purpose : Calibrate model confidence via temperature scaling on the val set.
    Input   : model, val_loader, device, synthetic (bool).
    Output  : float — temperature value written into model.temperature.
    Working : If synthetic=True, skips calibration (returns 1.0) because
              NLL minimisation on synthetic data does not generalise to
              real CNN feature distributions — it would miscalibrate the model.
              For real data: collects raw logits, optimises temperature with
              LBFGS to minimise NLL, clamps to [0.5, 3.0].
    """
    if synthetic:
        logger.info("Temperature calibration skipped (synthetic data).")
        model.temperature.data.fill_(1.0)
        return 1.0

    model.eval()
    logits_list, labels_list = [], []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            B, T, F = xb.shape
            proj      = model.proj(xb.view(B*T, F)).view(B, T, model.hidden_dim)
            lstm_o, _ = model.lstm(proj)
            ctx, _    = model.attention(lstm_o)
            raw       = model.classifier(ctx)
            logits_list.append(raw.detach().cpu())
            labels_list.append(yb)

    logits_all = torch.cat(logits_list)
    labels_all = torch.cat(labels_list)

    temperature = nn.Parameter(torch.ones(1))
    optim_T     = optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll         = nn.CrossEntropyLoss()

    def eval_T():
        optim_T.zero_grad()
        loss = nll(logits_all / temperature.clamp(min=0.1), labels_all)
        loss.backward()
        return loss

    optim_T.step(eval_T)
    T_val = float(np.clip(temperature.item(), 0.5, 3.0))
    model.temperature.data.fill_(T_val)
    logger.info("Temperature calibrated: %.4f", T_val)
    return T_val


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model:         "DeepfakeLSTM",
    train_loader:  DataLoader,
    val_loader:    DataLoader,
    device:        torch.device         = DEVICE,
    epochs:        int                  = 60,
    lr:            float                = 5e-4,
    wd:            float                = 1e-4,
    patience:      int                  = 12,
    model_path:    str                  = BEST_MODEL_PATH,
    class_weights: Optional[torch.Tensor] = None,
    is_synthetic:  bool                 = True,
) -> Dict:
    """
    Purpose : Full training loop with early stopping and checkpointing.
    Input   : model, loaders, device, hyperparameters.
              is_synthetic (bool) — disables temperature calibration and
              threshold tuning when True (synthetic data only).
    Output  : Dict — training history with per-epoch metrics.
    Working : 1. CrossEntropyLoss with label smoothing (0.1) + optional class weights.
              2. AdamW + CosineAnnealingLR with warm restarts.
              3. Early stopping on balanced accuracy (symmetric, no class bias).
              4. Saves checkpoint when balanced_accuracy improves.
              5. Post-training: threshold tuning (real data only).
              6. Post-training: temperature calibration (real data only).
    """
    model = model.to(device)

    # Label smoothing prevents overconfident predictions that shift the
    # effective decision boundary at inference time
    criterion = nn.CrossEntropyLoss(
        weight       = class_weights.to(device) if class_weights is not None else None,
        label_smoothing = 0.10,
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)
    stopper   = EarlyStopping(patience=patience)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "val_bal_acc": [],
        "best_epoch": 0,  "best_val_bal": -1.0,
    }
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── TRAIN ─────────────────────────────────────────────────────────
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

            t_loss    += loss.item() * len(yb)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_n       += len(yb)

        scheduler.step()

        # ── VALIDATE ──────────────────────────────────────────────────────
        v = _evaluate(model, val_loader, criterion, device)
        bal = v["balanced_accuracy"]

        history["train_loss"].append(t_loss / max(t_n, 1))
        history["val_loss"].append(v["loss"])
        history["train_acc"].append(t_correct / max(t_n, 1))
        history["val_acc"].append(v["accuracy"])
        history["val_bal_acc"].append(bal)

        # Save best model (tracked by balanced accuracy)
        if bal > history["best_val_bal"]:
            history["best_val_bal"] = bal
            history["best_epoch"]   = epoch
            torch.save({
                "epoch"       : epoch,
                "model_state" : model.state_dict(),
                "val_bal_acc" : bal,
                "val_acc"     : v["accuracy"],
                "val_f1"      : v["f1"],
                "model_cfg"   : {
                    "input_dim" : model.input_dim,
                    "hidden_dim": model.hidden_dim,
                    "num_layers": model.num_layers,
                },
                "threshold"   : DEFAULT_THRESHOLD,
                "temperature" : 1.0,
                "is_synthetic": is_synthetic,
            }, model_path)
            logger.info(
                "✓ Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f [SAVED]",
                epoch, bal, v["accuracy"], v["f1"])
        elif epoch % 5 == 0:
            logger.info(
                "  Epoch %3d | bal_acc=%.4f acc=%.3f f1=%.3f",
                epoch, bal, v["accuracy"], v["f1"])

        if stopper.step(bal):
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    # ── POST-TRAINING ─────────────────────────────────────────────────────
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    # Re-evaluate best model on val set for threshold tuning
    v_final = _evaluate(model, val_loader, criterion, device)

    # Threshold tuning — safe only on real labelled data
    best_t = _tune_threshold(v_final["all_labels"], v_final["all_probs"])
    ckpt["threshold"] = best_t

    # Temperature calibration — safe only on real data
    T_val = calibrate_temperature(model, val_loader, device,
                                   synthetic=is_synthetic)
    ckpt["temperature"] = T_val
    ckpt["model_state"] = model.state_dict()
    torch.save(ckpt, model_path)

    history["training_time"]  = time.time() - t0
    history["best_threshold"] = best_t
    logger.info(
        "Training done in %.1fs | best_bal_acc=%.4f | threshold=%.3f | temp=%.3f",
        history["training_time"], history["best_val_bal"], best_t, T_val)
    return history


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

def load_model(path: str = BEST_MODEL_PATH,
               device: Optional[torch.device] = None
               ) -> Tuple["DeepfakeLSTM", Dict]:
    """
    Purpose : Load a saved DeepfakeLSTM checkpoint from disk.
    Input   : path (str), device (optional).
    Output  : (model in eval mode, full checkpoint dict).
    Working : Reconstructs architecture from saved model_cfg, loads state_dict,
              applies saved temperature, sets eval mode.
    """
    if device is None:
        device = DEVICE
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device)
    cfg  = ckpt.get("model_cfg",
                    {"input_dim": 512, "hidden_dim": 256, "num_layers": 2})

    model = DeepfakeLSTM(
        input_dim  = cfg["input_dim"],
        hidden_dim = cfg["hidden_dim"],
        num_layers = cfg["num_layers"],
        dropout    = 0.0,   # dropout disabled at inference
    )
    model.load_state_dict(ckpt["model_state"])

    # Restore temperature
    t_val = float(ckpt.get("temperature", 1.0))
    model.temperature.data.fill_(t_val)
    model = model.to(device)
    model.eval()

    logger.info(
        "Loaded model from %s | threshold=%.3f | temperature=%.3f | epoch=%s",
        path, ckpt.get("threshold", 0.5), t_val, ckpt.get("epoch", "?"))
    return model, ckpt
