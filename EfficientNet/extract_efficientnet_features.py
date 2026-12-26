"""
DeepGuard AI v2 - EfficientNet-B0 Feature Extraction Pipeline
================================================================
Purpose : Run frames -> face detection -> EfficientNet-B0 feature
          extraction over your real/fake video folders, and save
          `efficientnet_features.npy` / `efficientnet_labels.npy` in the
          EXACT same (N, T, F) / (N,) format the existing LSTM code
          expects — so `lstm_dataset.py` and `lstm_training.py` work on
          them completely unmodified (only F differs: 1280 vs 512).

DOES NOT TOUCH THE RESNET18 PIPELINE
--------------------------------------
This script never imports or calls `lstm_inference.CNNExtractor`
(the ResNet18 extractor). It only replaces that ONE step with
`EfficientNetExtractor` from `efficientnet_inference.py`. Frame
extraction, face detection, and the split logic are copied verbatim
from `train_on_dataset.py`'s Step 1 so the two pipelines are as
comparable as possible (same videos, same frames, same face crops —
only the CNN differs).

Usage:
    python extract_efficientnet_features.py --real data/real --fake data/fake

Output files (same directory the script is run from):
    efficientnet_features.npy   (N, 16, 1280) float32
    efficientnet_labels.npy     (N,)          int64  (0=real, 1=fake)
    efficientnet_train_videos.json / _val_videos.json / _test_videos.json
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
from datetime import datetime
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("efficientnet_extraction_log.txt"),
    ],
)
logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def process_folder(folder: str, label: int, label_name: str,
                    detector, extractor, all_feats: List, all_labels: List):
    """
    Purpose : Run the full frame->face->EfficientNet pipeline over every
              video in one class folder (real/ or fake/) and accumulate
              per-video (16, 1280) feature sequences.
    Input   : folder (str path), label (0 or 1), label_name ('REAL'/'FAKE'),
              detector (from detect_faces.load_detector), extractor
              (EfficientNetExtractor), all_feats/all_labels (accumulator
              lists, mutated in place — mirrors train_on_dataset.py style).
    Output  : int — number of videos successfully processed.
    Working : For each video: extract 16 frames -> detect+crop faces ->
              EfficientNet-B0 feature vector per frame -> append (16,1280)
              array. Videos that error out (corrupt file, no readable
              frames, etc.) are skipped with a warning, not fatal.
    """
    from extract_frames import extract_frames, TARGET_FRAMES

    vids = [f for f in Path(folder).rglob("*") if f.suffix.lower() in VIDEO_EXTS]
    logger.info("Processing %d %s videos with EfficientNet-B0...", len(vids), label_name)

    ok = 0
    for i, vid in enumerate(vids):
        try:
            # Step 1: sample 16 frames uniformly across the video.
            frames = extract_frames(str(vid), TARGET_FRAMES)

            # Step 2: detect + crop the primary face in each frame
            # (same detector, same 112x112 crops, as the ResNet18 pipeline).
            crops = detector["detect_fn"](frames)

            # Step 3: EfficientNet-B0 feature extraction — the ONLY
            # step that differs from the ResNet18 pipeline.
            feats = extractor.extract_batch(crops)   # (16, 1280)

            all_feats.append(feats)
            all_labels.append(label)
            ok += 1

            if (i + 1) % 50 == 0:
                logger.info("  %s: %d/%d processed", label_name, i + 1, len(vids))
        except Exception as e:
            logger.warning("  SKIP %s: %s", vid.name, e)

    logger.info("  %s: %d/%d videos successfully processed.", label_name, ok, len(vids))
    return ok


def main():
    parser = argparse.ArgumentParser(
        description="Extract EfficientNet-B0 features for the DeepGuard AI BiLSTM pipeline")
    parser.add_argument("--real", default="../Original_Project/videos/real", help="Path to folder of REAL videos")
    parser.add_argument("--fake", default="../Original_Project/videos/fake", help="Path to folder of FAKE videos")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle/split seed (default 42, matches ResNet18 run)")
    args = parser.parse_args()

    if not Path(args.real).is_dir():
        logger.error("Real folder not found: %s", args.real)
        sys.exit(1)
    if not Path(args.fake).is_dir():
        logger.error("Fake folder not found: %s", args.fake)
        sys.exit(1)

    # ── Load face detector (shared with ResNet18 pipeline) ────────────────
    from detect_faces import load_detector, detect_faces
    raw_detector = load_detector()
    # Wrap in a small dict so process_folder() can call it uniformly.
    detector = {"detect_fn": lambda frames: detect_faces(frames, raw_detector)}

    # ── Load EfficientNet-B0 extractor ─────────────────────────────────────
    from efficientnet_inference import EfficientNetExtractor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = EfficientNetExtractor(device)
    logger.info("Running on device: %s", device)

    # ── Extract features for both classes ──────────────────────────────────
    all_feats: List[np.ndarray] = []
    all_labels: List[int] = []

    n_real = process_folder(args.real, 0, "REAL", detector, extractor, all_feats, all_labels)
    n_fake = process_folder(args.fake, 1, "FAKE", detector, extractor, all_feats, all_labels)

    if not all_feats:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    feats_arr = np.stack(all_feats, axis=0).astype(np.float32)   # (N, 16, 1280)
    labels_arr = np.array(all_labels, dtype=np.int64)            # (N,)

    # ── Shuffle (same seed convention as train_on_dataset.py) ──────────────
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(feats_arr))
    feats_arr = feats_arr[idx]
    labels_arr = labels_arr[idx]

    # ── Save features/labels in the SAME format the LSTM code expects ─────
    np.save("efficientnet_features.npy", feats_arr)
    np.save("efficientnet_labels.npy", labels_arr)
    logger.info("Saved efficientnet_features.npy %s", feats_arr.shape)
    logger.info("Saved efficientnet_labels.npy %s", labels_arr.shape)

    # ── Train/Val/Test split bookkeeping (70/15/15, same as ResNet18) ──────
    n = len(feats_arr)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    split_info = {
        "train_count": n_train,
        "val_count": n_val,
        "test_count": n - n_train - n_val,
        "n_real_videos": n_real,
        "n_fake_videos": n_fake,
        "feature_dim": int(feats_arr.shape[-1]),
        "timesteps": int(feats_arr.shape[1]),
        "extracted_at": datetime.now().isoformat(),
        "backbone": "efficientnet_b0",
    }
    with open("efficientnet_extraction_metadata.json", "w") as f:
        json.dump(split_info, f, indent=2)

    logger.info("=" * 60)
    logger.info("EFFICIENTNET-B0 FEATURE EXTRACTION COMPLETE")
    logger.info("  Real videos : %d", n_real)
    logger.info("  Fake videos : %d", n_fake)
    logger.info("  Feature dim : %d (ResNet18 pipeline uses 512)", feats_arr.shape[-1])
    logger.info("  Next step   : python train_efficientnet.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
