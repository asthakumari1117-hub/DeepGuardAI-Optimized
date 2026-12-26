"""
DeepGuard AI v2 - Train BiLSTM on EfficientNet-B0 Features
=============================================================
Purpose : Load `efficientnet_features.npy` / `efficientnet_labels.npy`
          (produced by extract_efficientnet_features.py) and train the
          SAME BiLSTM + Bahdanau Attention + Classifier architecture from
          `lstm_training.py` — completely unmodified — on top of them.

WHY input_dim=1280 HERE BUT 512 IN THE RESNET18 PIPELINE
-----------------------------------------------------------
`DeepfakeLSTM.__init__` takes `input_dim` as a constructor argument
specifically so the SAME class can sit on top of different CNN backbones.
ResNet18's global-average-pooled output is 512-d; EfficientNet-B0's is
1280-d (it is a wider network). We pass `input_dim=1280` here — this is
a configuration difference, not a code change to lstm_training.py.
Everything else (projection -> BiLSTM -> attention -> classifier ->
training loop -> early stopping -> threshold tuning -> temperature
calibration) is byte-for-byte the same code path as the ResNet18 run.

Usage:
    python train_efficientnet.py --epochs 60 --hidden 256

Output:
    best_efficientnet_lstm_model.pth
    efficientnet_training_metadata.json
    efficientnet_training_log.txt
"""

import argparse
import json
import logging
import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Original_Project"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from datetime import datetime

import torch
import torch.nn as nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("efficientnet_training_log.txt"),
    ],
)
logger = logging.getLogger(__name__)

# EfficientNet-B0's native pooled feature width (see efficientnet_inference.py).
EFFICIENTNET_INPUT_DIM = 1280
MODEL_PATH = "best_efficientnet_lstm_model.pth"


def main():
    parser = argparse.ArgumentParser(
        description="Train the BiLSTM+Attention classifier on EfficientNet-B0 features")
    parser.add_argument("--epochs", type=int, default=60, help="Max training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=256, help="LSTM hidden dim")
    parser.add_argument("--layers", type=int, default=2, help="Number of stacked LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout probability")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--is-synthetic", action="store_true",
                        help="Set this flag ONLY if training on synthetic/demo data "
                             "(disables threshold tuning + temperature calibration, "
                             "same safeguard as the ResNet18 pipeline)")
    args = parser.parse_args()

    # ── STEP 1: LOAD PRE-EXTRACTED EFFICIENTNET FEATURES ───────────────────
    # Reuses lstm_dataset.py completely unmodified — it only cares about
    # array shapes (N, T, F) / (N,), not which CNN produced them.
    logger.info("=" * 60)
    logger.info("STEP 1: Loading EfficientNet-B0 features")
    logger.info("=" * 60)

    from lstm_dataset import load_features_labels, split_dataset, make_loaders

    feats_arr, labels_arr = load_features_labels(
        features_path="efficientnet_features.npy",
        labels_path="efficientnet_labels.npy",
    )

    if feats_arr.shape[-1] != EFFICIENTNET_INPUT_DIM:
        logger.warning(
            "Loaded feature dim %d does not match expected EfficientNet-B0 "
            "dim %d — check that extract_efficientnet_features.py was used.",
            feats_arr.shape[-1], EFFICIENTNET_INPUT_DIM)

    train_ds, val_ds, test_ds = split_dataset(feats_arr, labels_arr, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds,
        batch=args.batch, workers=args.workers, balanced=True)

    logger.info("Train=%d  Val=%d  Test=%d", len(train_ds), len(val_ds), len(test_ds))

    # ── STEP 2: BUILD + TRAIN THE (UNCHANGED) BiLSTM ────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Training BiLSTM + Bahdanau Attention on EfficientNet-B0 features")
    logger.info("=" * 60)

    from lstm_training import DeepfakeLSTM, train_model, load_model, _evaluate

    cw = train_ds.class_weights()
    model = DeepfakeLSTM(
        input_dim=EFFICIENTNET_INPUT_DIM,     # <-- ONLY difference from ResNet18 run
        hidden_dim=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history = train_model(
        model, train_loader, val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        patience=15,
        class_weights=cw,
        model_path=MODEL_PATH,
        is_synthetic=args.is_synthetic,
    )

    # ── STEP 3: TEST-SET EVALUATION ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Evaluating on held-out test set")
    logger.info("=" * 60)

    try:
        # Reused unmodified from the ResNet18 pipeline, if present.
        from metrics import compute_metrics
    except ImportError:
        # metrics.py was not part of the uploaded project files, so we
        # provide an equivalent fallback using scikit-learn so this script
        # still runs standalone. Delete this fallback if your real
        # metrics.py is available — it takes priority via the try block above.
        from _metrics_fallback import compute_metrics
        logger.warning("metrics.py not found — using built-in fallback compute_metrics().")

    model_eval, ckpt = load_model(MODEL_PATH)
    eval_result = _evaluate(model_eval, test_loader, nn.CrossEntropyLoss(),
                             next(model_eval.parameters()).device)

    m = compute_metrics(eval_result["all_labels"], eval_result["all_preds"],
                        eval_result["all_probs"])

    logger.info("TEST RESULTS (EfficientNet-B0 + BiLSTM):")
    logger.info("  Accuracy  : %.4f", m["accuracy"])
    logger.info("  Precision : %.4f", m["precision"])
    logger.info("  Recall    : %.4f", m["recall"])
    logger.info("  F1 Score  : %.4f", m["f1"])
    logger.info("  ROC AUC   : %.4f", m.get("roc_auc") or 0)

    # ── STEP 4: SAVE METADATA (mirrors training_metadata.json exactly) ────
    metadata = {
        "trained_at": datetime.now().isoformat(),
        "backbone": "efficientnet_b0",
        "input_dim": EFFICIENTNET_INPUT_DIM,
        "total_samples": len(feats_arr),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs_run": len(history["train_loss"]),
        "best_epoch": history["best_epoch"],
        "best_val_bal_acc": history["best_val_bal"],
        "training_time_sec": history["training_time"],
        "test_accuracy": m["accuracy"],
        "test_precision": m["precision"],
        "test_recall": m["recall"],
        "test_f1": m["f1"],
        "test_roc_auc": m.get("roc_auc"),
        "threshold": ckpt.get("threshold", 0.5),
        "temperature": ckpt.get("temperature", 1.0),
        "train_history": {
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "train_acc": history["train_acc"],
            "val_acc": history["val_acc"],
        },
        "confusion_matrix": m["confusion_matrix"].tolist(),
        "hyperparameters": {
            "hidden_dim": args.hidden,
            "num_layers": args.layers,
            "dropout": args.dropout,
            "lr": args.lr,
            "batch": args.batch,
            "epochs_requested": args.epochs,
        },
    }

    with open("efficientnet_training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved efficientnet_training_metadata.json")
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("  Model: %s", MODEL_PATH)
    logger.info("  Run compare_models.py to compare against the ResNet18 pipeline.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
