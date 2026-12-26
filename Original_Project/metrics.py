"""
DeepGuard AI v2 - Metrics Module  [FIXED v2.2]
================================================
Purpose : Load ACTUAL training metrics from training_metadata.json when
          available. Fall back to evaluating the saved model on test split
          only if no metadata file exists. Never show synthetic fixed values.
Input   : training_metadata.json (written by train_on_dataset.py or _bootstrap).
Output  : Dict of real metrics; matplotlib Figures for dashboard.
"""

import numpy as np
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report,
)
import logging
import io
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)

METADATA_FILE = "training_metadata.json"

C = dict(
    bg="#0D1117", surface="#161B22", card="#1C2128",
    border="#30363D", grid="#21262D",
    blue="#58A6FF", green="#2ECC71", red="#E74C3C",
    orange="#F39C12", purple="#9B59B6", text="#E6EDF3", muted="#8B949E",
)

plt.rcParams.update({
    "figure.facecolor": C["bg"],
    "axes.facecolor":   C["surface"],
    "axes.edgecolor":   C["border"],
    "axes.labelcolor":  C["text"],
    "xtick.color":      C["text"],
    "ytick.color":      C["text"],
    "text.color":       C["text"],
    "grid.color":       C["grid"],
    "grid.alpha":       0.6,
})


def load_training_metadata() -> Optional[Dict]:
    """
    Purpose : Load training_metadata.json written by train_on_dataset.py.
    Output  : Dict or None if file doesn't exist.
    Working : Reads JSON, validates required keys exist.
    """
    if not os.path.exists(METADATA_FILE):
        return None
    try:
        with open(METADATA_FILE) as f:
            data = json.load(f)
        required = ["test_accuracy", "test_f1", "confusion_matrix"]
        if all(k in data for k in required):
            logger.info("Loaded training metadata from %s", METADATA_FILE)
            return data
    except Exception as e:
        logger.warning("Failed to load %s: %s", METADATA_FILE, e)
    return None


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[List[List[float]]] = None,
) -> Dict:
    """
    Purpose : Compute full binary classification metrics from raw predictions.
    Input   : y_true, y_pred (List[int]), y_prob (List[List[float]] optional).
    Output  : Dict with accuracy, precision, recall, f1, roc_auc,
              confusion_matrix, fpr, tpr, n_samples, n_real, n_fake.
    """
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    if len(y_true) == 0:
        return {"error": "No samples"}

    acc  = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec  = float(recall_score   (y_true, y_pred, pos_label=1, zero_division=0))
    f1   = float(f1_score       (y_true, y_pred, pos_label=1, zero_division=0))
    cm   = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cr   = classification_report(y_true, y_pred,
                                  target_names=["Real", "Fake"], zero_division=0)

    fpr = tpr = roc_th = np.array([])
    auc = None
    if y_prob is not None:
        try:
            scores = np.array(y_prob)[:, 1]
            auc    = float(roc_auc_score(y_true, scores))
            fpr, tpr, roc_th = roc_curve(y_true, scores, pos_label=1)
        except Exception as e:
            logger.warning("ROC-AUC failed: %s", e)

    return dict(
        accuracy=acc, precision=prec, recall=rec, f1=f1,
        roc_auc=auc, confusion_matrix=cm,
        classification_report=cr,
        fpr=fpr, tpr=tpr, roc_thresholds=roc_th,
        n_samples=len(y_true),
        n_real=int((y_true == 0).sum()),
        n_fake=int((y_true == 1).sum()),
    )


def metrics_from_metadata(meta: Dict) -> Dict:
    """
    Purpose : Reconstruct a full metrics dict from training_metadata.json.
    Input   : meta (Dict) from load_training_metadata().
    Output  : Metrics Dict compatible with plot functions.
    Working : Recomputes ROC curve from stored all_labels/all_probs so the
              curve is accurate, not approximated.
    """
    cm = np.array(meta["confusion_matrix"])

    y_true = meta.get("all_labels", [])
    y_pred = meta.get("all_preds",  [])
    y_prob = meta.get("all_probs",  None)

    fpr = tpr = roc_th = np.array([])
    auc = meta.get("test_roc_auc")

    if y_true and y_prob:
        try:
            scores = np.array(y_prob)[:, 1]
            auc    = float(roc_auc_score(np.array(y_true), scores))
            fpr, tpr, roc_th = roc_curve(np.array(y_true), scores, pos_label=1)
        except Exception as e:
            logger.warning("ROC recompute failed: %s", e)

    cr = ""
    if y_true and y_pred:
        try:
            cr = classification_report(y_true, y_pred,
                                        target_names=["Real", "Fake"],
                                        zero_division=0)
        except Exception:
            pass

    return dict(
        accuracy            = meta.get("test_accuracy", 0),
        precision           = meta.get("test_precision", 0),
        recall              = meta.get("test_recall", 0),
        f1                  = meta.get("test_f1", 0),
        roc_auc             = auc,
        confusion_matrix    = cm,
        classification_report = cr,
        fpr                 = fpr,
        tpr                 = tpr,
        roc_thresholds      = roc_th,
        n_samples           = meta.get("test_samples", 0),
        n_real              = int(cm[0].sum()) if cm.shape == (2,2) else 0,
        n_fake              = int(cm[1].sum()) if cm.shape == (2,2) else 0,
        # Extra training info
        trained_at          = meta.get("trained_at", ""),
        n_real_videos       = meta.get("n_real_videos", 0),
        n_fake_videos       = meta.get("n_fake_videos", 0),
        train_samples       = meta.get("train_samples", 0),
        val_samples         = meta.get("val_samples", 0),
        best_epoch          = meta.get("best_epoch", 0),
        epochs_run          = meta.get("epochs_run", 0),
        is_real_data        = meta.get("is_real_data", False),
        real_folder         = meta.get("real_folder", ""),
        fake_folder         = meta.get("fake_folder", ""),
    )


def figure_to_bytes(fig: plt.Figure) -> bytes:
    """
    Purpose : Convert matplotlib Figure to PNG bytes.
    Input   : fig (plt.Figure).
    Output  : bytes PNG.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plot_confusion_matrix(cm: np.ndarray, figsize=(5, 4)) -> plt.Figure:
    """
    Purpose : Dark-themed confusion matrix heatmap with TN/FP/FN/TP labels.
    Input   : cm (np.ndarray 2×2), figsize.
    Output  : plt.Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    total = cm.sum()
    norm  = cm / max(total, 1)
    ax.imshow(norm, cmap="RdYlGn", vmin=0, vmax=1)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i,j]}\n({norm[i,j]:.1%})",
                    ha="center", va="center", fontsize=12,
                    color="white", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Real", "Pred Fake"])
    ax.set_yticklabels(["Actual Real", "Actual Fake"])
    ax.set_title("Confusion Matrix", fontsize=13, pad=10)
    fig.tight_layout()
    return fig


def plot_roc(fpr: np.ndarray, tpr: np.ndarray,
             auc: float, figsize=(5, 4)) -> plt.Figure:
    """
    Purpose : ROC curve with AUC annotation.
    Input   : fpr, tpr (np.ndarray), auc (float).
    Output  : plt.Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, color=C["blue"], lw=2.5, label=f"AUC = {auc:.3f}")
    ax.fill_between(fpr, tpr, alpha=0.12, color=C["blue"])
    ax.plot([0, 1], [0, 1], "--", color=C["muted"], lw=1.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=13)
    ax.legend(facecolor=C["card"], edgecolor=C["border"])
    ax.grid(True)
    fig.tight_layout()
    return fig


def plot_metrics_bar(metrics: Dict, figsize=(8, 3.5)) -> plt.Figure:
    """
    Purpose : Horizontal bar chart of main metrics.
    Input   : metrics Dict.
    Output  : plt.Figure.
    """
    keys   = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    if metrics.get("roc_auc") is not None:
        keys.append("roc_auc"); labels.append("ROC AUC")

    vals   = [metrics.get(k) or 0.0 for k in keys]
    colors = [C["green"] if v >= 0.8 else C["blue"] if v >= 0.6
              else C["red"] for v in vals]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(labels, vals, color=colors, edgecolor=C["border"], height=0.55)
    for bar, v in zip(bars, vals):
        ax.text(min(v + 0.01, 1.05), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", color=C["text"],
                fontweight="bold", fontsize=10)
    ax.set_xlim(0, 1.15)
    ax.axvline(0.5, color=C["muted"], lw=1, ls="--")
    ax.set_xlabel("Score")
    ax.set_title("Model Performance", fontsize=13)
    ax.grid(True, axis="x")
    fig.tight_layout()
    return fig


def plot_training_history(history: Dict, figsize=(11, 4)) -> plt.Figure:
    """
    Purpose : Training and validation loss + accuracy curves.
    Input   : history Dict with train_loss, val_loss, train_acc, val_acc, best_epoch.
    Output  : plt.Figure.
    """
    n    = len(history.get("train_loss", []))
    best = history.get("best_epoch", 0)
    eps  = list(range(1, n + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    for ax in (ax1, ax2):
        ax.grid(True)

    ax1.plot(eps, history["train_loss"], color=C["blue"],  lw=2, label="Train")
    ax1.plot(eps, history["val_loss"],   color=C["red"],   lw=2, label="Val")
    if best:
        ax1.axvline(best, color="gold", ls="--", lw=1.5, label=f"Best ep {best}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend(facecolor=C["card"], edgecolor=C["border"])

    ax2.plot(eps, [a * 100 for a in history["train_acc"]],
             color=C["green"],  lw=2, label="Train")
    ax2.plot(eps, [a * 100 for a in history["val_acc"]],
             color=C["orange"], lw=2, label="Val")
    if best:
        ax2.axvline(best, color="gold", ls="--", lw=1.5)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy %")
    ax2.set_title("Accuracy Curve")
    ax2.legend(facecolor=C["card"], edgecolor=C["border"])

    fig.suptitle("Training History", fontsize=14, y=1.02)
    fig.tight_layout()
    return fig


def plot_attention(weights: List[float], figsize=(9, 2.5)) -> plt.Figure:
    """
    Purpose : Attention weights per frame bar chart.
    Input   : weights (List[float] length T).
    Output  : plt.Figure.
    """
    w   = np.array(weights)
    mx  = w.max() + 1e-9
    fig, ax = plt.subplots(figsize=figsize)
    colors = [plt.cm.RdYlGn(1 - v / mx) for v in w]
    ax.bar(range(len(w)), w, color=colors, edgecolor=C["border"])
    ax.set_xticks(range(len(w)))
    ax.set_xticklabels([f"F{i}" for i in range(len(w))], fontsize=8)
    ax.set_ylabel("Attention Weight")
    ax.set_title("Frame Attention Weights (higher = more influential)", fontsize=11)
    ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


def format_metrics(metrics: Dict) -> Dict[str, str]:
    """
    Purpose : Format metric floats as percentage strings.
    Input   : metrics Dict.
    Output  : Dict[str, str].
    """
    def pct(v): return f"{v * 100:.2f}%" if v is not None else "N/A"
    return {
        "Accuracy"  : pct(metrics.get("accuracy")),
        "Precision" : pct(metrics.get("precision")),
        "Recall"    : pct(metrics.get("recall")),
        "F1 Score"  : pct(metrics.get("f1")),
        "ROC AUC"   : pct(metrics.get("roc_auc")),
        "Samples"   : str(metrics.get("n_samples", "N/A")),
        "Real"      : str(metrics.get("n_real",    "N/A")),
        "Fake"      : str(metrics.get("n_fake",    "N/A")),
    }
