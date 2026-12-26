"""
DeepGuard AI v2 - Train on Your Own Dataset
=============================================
Purpose : Extract CNN features from YOUR real/fake video folders,
          train the BiLSTM on them, and save best_lstm_model.pth
          with the ACTUAL training metrics.
          
Usage:
    python train_on_dataset.py --real path/to/real --fake path/to/fake

Example:
    python train_on_dataset.py --real data/real --fake data/fake

After running this, launch the app:
    streamlit run app.py

The metrics dashboard will then show YOUR actual training results.
"""

import argparse
import os
import sys
import logging
import cv2
import torch
import numpy as np
import json
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training_log.txt"),
    ]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train DeepGuard AI on your own video dataset")
    parser.add_argument("--real",   required=True,
                        help="Path to folder containing REAL videos")
    parser.add_argument("--fake",   required=True,
                        help="Path to folder containing FAKE videos")
    parser.add_argument("--epochs", type=int, default=60,
                        help="Max training epochs (default: 60)")
    parser.add_argument("--batch",  type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--lr",     type=float, default=5e-4,
                        help="Learning rate (default: 5e-4)")
    parser.add_argument("--hidden", type=int, default=256,
                        help="LSTM hidden dim (default: 256)")
    parser.add_argument("--workers",type=int, default=0,
                        help="DataLoader workers (default: 0)")
    args = parser.parse_args()

    # Validate paths
    if not os.path.isdir(args.real):
        logger.error("Real folder not found: %s", args.real)
        sys.exit(1)
    if not os.path.isdir(args.fake):
        logger.error("Fake folder not found: %s", args.fake)
        sys.exit(1)

    real_vids = [f for f in Path(args.real).rglob("*")
                 if f.suffix.lower() in {".mp4",".avi",".mov",".mkv",".webm"}]
    fake_vids = [f for f in Path(args.fake).rglob("*")
                 if f.suffix.lower() in {".mp4",".avi",".mov",".mkv",".webm"}]

    logger.info("Found %d real videos in %s", len(real_vids), args.real)
    logger.info("Found %d fake videos in %s", len(fake_vids), args.fake)

    if len(real_vids) == 0 or len(fake_vids) == 0:
        logger.error("No videos found. Check folder paths and video extensions.")
        sys.exit(1)

    # ── STEP 1: FEATURE EXTRACTION ────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Extracting CNN features from all videos")
    logger.info("=" * 60)

    from lstm_dataset   import DEFAULT_FEATURES, DEFAULT_LABELS

    # Run extraction manually so we handle real/ and fake/ folders cleanly
    from extract_frames  import extract_frames, TARGET_FRAMES
    from detect_faces    import load_detector, detect_faces
    from lstm_inference  import CNNExtractor
    import torch

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector()
    cnn      = CNNExtractor(device)

    all_feats:  list = []
    all_labels: list = []
    EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    # Import pipeline cache saver
    from pipeline_cache import save_video_pipeline
    from face_alignment  import align_and_normalise_batch
    from optical_flow    import compute_flow_features

    def process_folder(folder, label, label_name):
        vids = [f for f in Path(folder).rglob("*") if f.suffix.lower() in EXTS]
        logger.info("Processing %d %s videos...", len(vids), label_name)
        ok = 0; cache_saved = 0
        label_str = "real" if label == 0 else "fake"

        for i, vid in enumerate(vids):
            try:
                frames = extract_frames(str(vid), TARGET_FRAMES)
                crops  = detect_faces(frames, detector)
                feats  = cnn.extract_batch(crops)
                all_feats.append(feats)
                all_labels.append(label)
                ok += 1

                # Save pipeline outputs for viewer (first MAX_PER_CLASS per class)
                if True:  # Cache ALL videos
                    try:
                        _, aligned_display = align_and_normalise_batch(
                            crops, for_display=True)
                        _, _, flow_rgb = compute_flow_features(frames)
                        save_video_pipeline(
                            label      = label_str,
                            video_name = vid.name,
                            frames     = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                                          for f in frames],
                            faces      = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                                          for f in crops],
                            aligned    = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                                          for f in aligned_display],
                            flow_rgb   = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                                          for f in flow_rgb],
                        )
                        cache_saved += 1
                    except Exception as ce:
                        logger.debug("Cache save skipped for %s: %s", vid.name, ce)

                if (i + 1) % 50 == 0:
                    logger.info("  %s: %d/%d processed (cached: %d)",
                                label_name, i+1, len(vids), cache_saved)
            except Exception as e:
                logger.warning("  SKIP %s: %s", vid.name, e)

        logger.info("  %s: %d/%d successful | %d pipeline outputs cached",
                    label_name, ok, len(vids), cache_saved)
        return ok

    n_real = process_folder(args.real, 0, "REAL")
    n_fake = process_folder(args.fake, 1, "FAKE")

    if not all_feats:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    feats_arr  = np.stack(all_feats, axis=0).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)

    # ==========================================================
    # SAVE VIDEO NAMES
    # ==========================================================
    video_names = []
    for f in real_vids:
        video_names.append({
            "video_name": f.name,
            "class": "REAL"

        })
    for f in fake_vids:
        video_names.append({
            "video_name": f.name,
            "class": "FAKE"

        })
    video_names = np.array(video_names, dtype=object)

    # ==========================================================
    # SHUFFLE FEATURES + LABELS + VIDEO NAMES
    # ==========================================================
    rng = np.random.default_rng(42)

    idx = rng.permutation(len(feats_arr))

    feats_arr = feats_arr[idx]
    labels_arr = labels_arr[idx]
    video_names = video_names[idx]

# ==========================================================
# SAVE FEATURES
# ==========================================================

    np.save("lstm_features.npy", feats_arr)
    np.save("lstm_labels.npy", labels_arr)

# ==========================================================
# CREATE TRAIN / VALIDATION / TEST SPLITS
# ==========================================================

    n = len(video_names)

    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    train_videos = video_names[:n_train]
    val_videos = video_names[n_train:n_train+n_val]
    test_videos = video_names[n_train+n_val:]

# ==========================================================
# SAVE SPLIT FILES
# ==========================================================
    with open("train_videos.json", "w") as f:
        json.dump(train_videos.tolist(), f, indent=4)
    with open("val_videos.json", "w") as f:
        json.dump(val_videos.tolist(), f, indent=4)
    with open("test_videos.json", "w") as f:
        json.dump(test_videos.tolist(), f, indent=4)
    logger.info("Saved train_videos.json")
    logger.info("Saved val_videos.json")
    logger.info("Saved test_videos.json")

    logger.info(
        "Train=%d Validation=%d Test=%d",
        len(train_videos),
        len(val_videos),
        len(test_videos)
    )
    logger.info(
        "Saved features: %s labels: %s",
        feats_arr.shape,
        labels_arr.shape
    )







    # ── STEP 2: TRAIN ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Training BiLSTM on extracted features")
    logger.info("=" * 60)

    from lstm_dataset  import load_features_labels, split_dataset, make_loaders
    from lstm_training import DeepfakeLSTM, train_model

    feats_arr, labels_arr = load_features_labels()
    train_ds, val_ds, test_ds = split_dataset(feats_arr, labels_arr, seed=42)
    train_loader, val_loader, test_loader = make_loaders(
        train_ds, val_ds, test_ds,
        batch=args.batch, workers=args.workers, balanced=True)

    logger.info("Train=%d  Val=%d  Test=%d", len(train_ds), len(val_ds), len(test_ds))

    cw    = train_ds.class_weights()
    model = DeepfakeLSTM(input_dim=512, hidden_dim=args.hidden,
                          num_layers=2, dropout=0.4)

    history = train_model(
        model, train_loader, val_loader,
        device       = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        epochs       = args.epochs,
        lr           = args.lr,
        patience     = 15,
        class_weights= cw,
        is_synthetic = False,   # REAL DATA — enable calibration & threshold tuning
    )

    # ── STEP 3: TEST EVALUATION ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Evaluating on held-out test set")
    logger.info("=" * 60)

    import torch.nn as nn
    from lstm_training import load_model, _evaluate
    from metrics       import compute_metrics

    model_eval, ckpt = load_model("best_lstm_model.pth")
    eval_result = _evaluate(model_eval, test_loader,
                             nn.CrossEntropyLoss(),
                             next(model_eval.parameters()).device)

    m = compute_metrics(eval_result["all_labels"],
                        eval_result["all_preds"],
                        eval_result["all_probs"])

    logger.info("TEST RESULTS:")
    logger.info("  Accuracy  : %.4f", m["accuracy"])
    logger.info("  Precision : %.4f", m["precision"])
    logger.info("  Recall    : %.4f", m["recall"])
    logger.info("  F1 Score  : %.4f", m["f1"])
    logger.info("  ROC AUC   : %.4f", m.get("roc_auc") or 0)

    # ── STEP 4: SAVE TRAINING METADATA ────────────────────────────────────
    metadata = {
        "trained_at"       : datetime.now().isoformat(),
        "n_real_videos"    : n_real,
        "n_fake_videos"    : n_fake,
        "total_samples"    : len(feats_arr),
        "train_samples"    : len(train_ds),
        "val_samples"      : len(val_ds),
        "test_samples"     : len(test_ds),
        "epochs_run"       : len(history["train_loss"]),
        "best_epoch"       : history["best_epoch"],
        "best_val_bal_acc" : history["best_val_bal"],
        "test_accuracy"    : m["accuracy"],
        "test_precision"   : m["precision"],
        "test_recall"      : m["recall"],
        "test_f1"          : m["f1"],
        "test_roc_auc"     : m.get("roc_auc"),
        "threshold"        : ckpt.get("threshold", 0.5),
        "temperature"      : ckpt.get("temperature", 1.0),
        "train_history"    : {
            "train_loss" : history["train_loss"],
            "val_loss"   : history["val_loss"],
            "train_acc"  : history["train_acc"],
            "val_acc"    : history["val_acc"],
        },
        "confusion_matrix" : m["confusion_matrix"].tolist(),
        "all_labels"       : eval_result["all_labels"],
        "all_preds"        : eval_result["all_preds"],
        "all_probs"        : [[float(p[0]), float(p[1])]
                               for p in eval_result["all_probs"]],
        "is_real_data"     : True,
        "real_folder"      : str(args.real),
        "fake_folder"      : str(args.fake),
    }

    with open("training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved training_metadata.json")
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info("  Model:    best_lstm_model.pth")
    logger.info("  Features: lstm_features.npy")
    logger.info("  Labels:   lstm_labels.npy")
    logger.info("  Metadata: training_metadata.json")
    logger.info("")
    logger.info("Now run:  streamlit run app.py")
    logger.info("The Metrics page will show YOUR actual results.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()