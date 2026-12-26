"""
DeepGuard AI v2 - Fallback Metrics Module
============================================
Purpose : `train_on_dataset.py` imports `compute_metrics` from a `metrics.py`
          module that was referenced in your project but not included in
          the files you uploaded. This fallback provides an equivalent
          implementation using scikit-learn so `train_efficientnet.py` and
          `compare_models.py` can run standalone. If your real `metrics.py`
          exists in your project folder, it is used automatically instead
          (see the try/except ImportError blocks in the other scripts) —
          this file is only a safety net.

Input   : labels (List[int]), preds (List[int]), probs (List[List[float]] — [P(real), P(fake)] per sample).
Output  : Dict with accuracy, precision, recall, f1, roc_auc, confusion_matrix (np.ndarray 2x2).
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)


def compute_metrics(labels: List[int], preds: List[int],
                    probs: List[List[float]]) -> Dict:
    """
    Purpose : Compute the standard classification metrics used throughout
              this project's dashboards and reports.
    Input   : labels (ground truth 0/1), preds (predicted 0/1),
              probs (per-class softmax probabilities, index 1 = P(fake)).
    Output  : Dict — accuracy, balanced_accuracy, precision, recall, f1,
              roc_auc (None if only one class present in labels),
              confusion_matrix (np.ndarray shape (2,2): rows=true, cols=pred).
    Working : Thin wrapper around sklearn.metrics with safe handling of the
              degenerate single-class case (ROC AUC is undefined then).
    """
    labels_arr = np.array(labels)
    preds_arr = np.array(preds)
    fake_probs = np.array([p[1] for p in probs])

    roc_auc = None
    if len(np.unique(labels_arr)) == 2:
        roc_auc = float(roc_auc_score(labels_arr, fake_probs))

    return {
        "accuracy": float(accuracy_score(labels_arr, preds_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_arr, preds_arr)),
        "precision": float(precision_score(labels_arr, preds_arr, zero_division=0)),
        "recall": float(recall_score(labels_arr, preds_arr, zero_division=0)),
        "f1": float(f1_score(labels_arr, preds_arr, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(labels_arr, preds_arr, labels=[0, 1]),
    }
