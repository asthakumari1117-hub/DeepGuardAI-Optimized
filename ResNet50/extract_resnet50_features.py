"""
DeepGuard AI v2 - ResNet50 Feature Extraction Module
=======================================================
Purpose : Second, parallel CNN feature-extraction pipeline that is IDENTICAL
          to the existing ResNet18 pipeline (lstm_inference.CNNExtractor)
          in every respect except the backbone network. This module never
          touches extract_frames.py / detect_faces.py / face_alignment.py /
          optical_flow.py — it only replaces the CNN feature extractor.

WHY RESNET50 INSTEAD OF RESNET18
---------------------------------
ResNet18 (11.7M params, 512-d avgpool output) is a shallow residual network
that is fast but has limited representational capacity. ResNet50 (25.6M
params, 2048-d avgpool output) uses "bottleneck" residual blocks
(1x1 -> 3x3 -> 1x1 convolutions) instead of the simple 3x3-3x3 basic blocks
of ResNet18. This lets ResNet50 learn substantially richer, more
disentangled visual features (deeper effective network, wider channel
bottleneck expansion of 4x) while still being pretrained on the exact same
ImageNet-1k distribution. For deepfake detection, subtle generation
artefacts (blending seams, texture inconsistencies, unnatural skin
statistics) often live in fine-grained texture/frequency information that
benefits from a deeper feature hierarchy. The trade-off is 2-3x more
compute per frame than ResNet18 -- acceptable here because feature
extraction is done ONCE per video and cached to .npy, not repeated during
BiLSTM hyperparameter search.

Input   : Video files (via --real/--fake folders) or BGR face crops.
Output  : resnet50_features.npy  (N, T=16, F=2048)  float32
          resnet50_labels.npy    (N,)                int64
          The array layout is IDENTICAL to lstm_features.npy / lstm_labels.npy
          (just F=2048 instead of F=512) so lstm_dataset.py, lstm_training.py,
          and all of the BiLSTM/Attention/Threshold/Calibration code work on
          it completely unmodified.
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
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T

# ── Reuse existing, unmodified pipeline stages ──────────────────────────────
from extract_frames import extract_frames, TARGET_FRAMES
from detect_faces import load_detector, detect_faces

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler("resnet50_extraction.log")],
)
logger = logging.getLogger(__name__)

# ResNet50's global-average-pooled feature dimension (2048), vs 512 for ResNet18.
# This is a fixed architectural constant of torchvision's resnet50: the final
# residual stage outputs 2048 channels (512 base channels * 4 bottleneck expansion).
CNN_DIM_RESNET50: int = 2048

DEFAULT_FEATURES_R50 = "results/models/resnet50_features.npy"
DEFAULT_LABELS_R50   = "results/models/resnet50_labels.npy"

EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Identical ImageNet normalisation transform to the ResNet18 pipeline.
# Using the SAME mean/std ensures both backbones see inputs on the same scale
# they were pretrained on, so the only true experimental variable is the
# network architecture itself (ResNet18 vs ResNet50), not preprocessing.
_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


class CNNExtractorResNet50:
    """
    Purpose : Wrap a frozen, pretrained ResNet50 as a 2048-d feature extractor.
              Drop-in structural counterpart to lstm_inference.CNNExtractor,
              with the ONLY difference being resnet50 instead of resnet18.
    Input   : device (torch.device) -- CPU or CUDA, auto-detected by caller.
    Output  : Per-image 2048-d float32 feature vectors via extract_batch().
    Working : Loads torchvision's resnet50 with ImageNet1K pretrained weights,
              replaces the final fully-connected classification layer
              (1000-way ImageNet classifier) with nn.Identity() so the
              output of the network becomes the raw global-average-pooled
              2048-d feature vector instead of class logits. All parameters
              are frozen (requires_grad=False) because we use this purely as
              a fixed feature extractor -- no fine-tuning is performed, which
              keeps the CNN stage identical in spirit to the ResNet18 setup
              (only the downstream BiLSTM is ever trained).
    Mathematical idea : global average pooling collapses the final
              (2048, 7, 7) spatial feature map to a (2048,) vector by
              averaging each channel over its 7x7 spatial extent. This is
              exactly the operation torchvision's resnet.avgpool performs;
              removing only the `fc` layer exposes that pooled vector.
    """

    def __init__(self, device: torch.device):
        self.device = device
        # IMAGENET1K_V2 weights are torchvision's recommended, higher-accuracy
        # ResNet50 weights (obtained via an improved training recipe over the
        # original V1 weights) while remaining trained on the same ImageNet-1k
        # data distribution used for ResNet18 V1 -- so feature *quality* goes
        # up without changing what the network was trained to recognise.
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()          # remove final FC classification layer
        for p in net.parameters():
            p.requires_grad = False     # freeze -- feature extractor only
        self.net = net.to(device).eval()
        logger.info("CNN extractor (ResNet50) loaded on %s | feature_dim=%d",
                    device, CNN_DIM_RESNET50)

    @torch.no_grad()
    def extract_batch(self, faces_bgr: List[np.ndarray]) -> np.ndarray:
        """
        Purpose : Extract 2048-d features from a list of BGR face crops.
        Input   : faces_bgr (List[np.ndarray]) -- uint8 BGR face crops,
                  typically 112x112 output of detect_faces().
        Output  : np.ndarray shape (N, 2048) float32 -- RAW (not standardised).
                  Standardisation is applied later by DeepfakeDataset /
                  the inference pipeline's _standardise_features(), exactly
                  as in the ResNet18 pipeline, so behaviour matches 1:1.
        Working : BGR->RGB conversion, resize to 224x224, ImageNet
                  normalisation, batch stack, single forward pass, return
                  numpy array. Stateless besides the frozen network weights.
        """
        tensors = []
        for face in faces_bgr:
            if face.dtype != np.uint8:
                face = (face * 255).clip(0, 255).astype(np.uint8)
            rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            tensors.append(_TRANSFORM(rgb))

        batch = torch.stack(tensors).to(self.device)
        feats = self.net(batch)
        return feats.cpu().numpy().astype(np.float32)


def build_feature_dataset_resnet50(
    video_dir: str,
    label_map: Dict[str, int],
    out_feats: str = DEFAULT_FEATURES_R50,
    out_labels: str = DEFAULT_LABELS_R50,
    device: torch.device = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Purpose : Offline feature extraction -- build .npy dataset from a single
              video directory tree, inferring labels from path substrings.
              Structural counterpart to lstm_inference.build_feature_dataset.
    Input   : video_dir (str), label_map (Dict[str,int]) e.g. {"real":0,"fake":1},
              out_feats/out_labels (str) output .npy paths, device (optional).
    Output  : (features float32 N x 16 x 2048, labels int64 N).
    Working : Scans for video files, extracts 16 frames (extract_frames,
              UNCHANGED), detects the largest face per frame (detect_faces,
              UNCHANGED), extracts RAW ResNet50 features per frame, stacks
              into (16, 2048) per video, and saves the whole dataset.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    detector = load_detector()
    cnn = CNNExtractorResNet50(device)

    all_feats: List[np.ndarray] = []
    all_labels: List[int] = []

    for vid in Path(video_dir).rglob("*"):
        if vid.suffix.lower() not in EXTS:
            continue
        label = None
        for key, val in label_map.items():
            if key.lower() in str(vid).lower():
                label = val
                break
        if label is None:
            logger.warning("Cannot determine label for %s -- skipping.", vid.name)
            continue
        try:
            frames = extract_frames(str(vid), TARGET_FRAMES)
            crops = detect_faces(frames, detector)
            feats = cnn.extract_batch(crops)   # (16, 2048) RAW
            all_feats.append(feats)
            all_labels.append(label)
            logger.info("OK: %s -> label=%d", vid.name, label)
        except Exception as e:
            logger.error("Failed %s: %s", vid.name, e)

    if not all_feats:
        raise RuntimeError("No videos were processed successfully.")

    feats_arr = np.stack(all_feats, axis=0).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)
    np.save(out_feats, feats_arr)
    np.save(out_labels, labels_arr)
    logger.info("Dataset saved: %s %s | %s %s",
                out_feats, feats_arr.shape, out_labels, labels_arr.shape)
    return feats_arr, labels_arr


def _process_folder(folder: str, label: int, label_name: str,
                     detector: Dict, cnn: CNNExtractorResNet50,
                     all_feats: List[np.ndarray], all_labels: List[int]) -> int:
    """
    Purpose : Process every video in one class folder (real OR fake),
              extracting and appending ResNet50 features in-place.
    Input   : folder (str) directory of videos, label (int 0/1),
              label_name (str, for logging), detector/cnn (loaded once),
              all_feats/all_labels (accumulator lists, mutated in place).
    Output  : int -- number of videos successfully processed.
    Working : Mirrors the process_folder() closure inside train_on_dataset.py,
              but calls the ResNet50 extractor instead of the ResNet18 one.
              Frame extraction and face detection are completely unchanged.
    """
    vids = [f for f in Path(folder).rglob("*") if f.suffix.lower() in EXTS]
    logger.info("Processing %d %s videos...", len(vids), label_name)
    ok = 0
    for i, vid in enumerate(vids):
        try:
            frames = extract_frames(str(vid), TARGET_FRAMES)
            crops = detect_faces(frames, detector)
            feats = cnn.extract_batch(crops)
            all_feats.append(feats)
            all_labels.append(label)
            ok += 1
            if (i + 1) % 50 == 0:
                logger.info("  %s: %d/%d processed", label_name, i + 1, len(vids))
        except Exception as e:
            logger.warning("  SKIP %s: %s", vid.name, e)
    logger.info("  %s: %d/%d successful", label_name, ok, len(vids))
    return ok


def main() -> None:
    """
    Purpose : CLI entry point mirroring train_on_dataset.py's Step 1, but
              producing resnet50_features.npy / resnet50_labels.npy instead
              of lstm_features.npy / lstm_labels.npy, and matching train /
              val / test video-name split files for full parity with the
              ResNet18 pipeline's data provenance tracking.
    Usage   : python extract_resnet50_features.py --real data/real --fake data/fake
    """
    parser = argparse.ArgumentParser(
        description="Extract ResNet50 CNN features for the deepfake BiLSTM pipeline")
    parser.add_argument("--real", default="../Original_Project/videos/real", help="Path to REAL videos folder")
    parser.add_argument("--fake",  default="../Original_Project/videos/fake", help="Path to FAKE videos folder")
    parser.add_argument("--out-features", default=DEFAULT_FEATURES_R50)
    parser.add_argument("--out-labels", default=DEFAULT_LABELS_R50)
    args = parser.parse_args()

    if not os.path.isdir(args.real):
        logger.error("Real folder not found: %s", args.real)
        sys.exit(1)
    if not os.path.isdir(args.fake):
        logger.error("Fake folder not found: %s", args.fake)
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector()
    cnn = CNNExtractorResNet50(device)

    all_feats: List[np.ndarray] = []
    all_labels: List[int] = []

    n_real = _process_folder(args.real, 0, "REAL", detector, cnn, all_feats, all_labels)
    n_fake = _process_folder(args.fake, 1, "FAKE", detector, cnn, all_feats, all_labels)

    if not all_feats:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    feats_arr = np.stack(all_feats, axis=0).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)

    # ── Shuffle with the SAME fixed seed (42) as the ResNet18 pipeline so ──
    # both pipelines can be compared on directly analogous splits.
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(feats_arr))
    feats_arr = feats_arr[idx]
    labels_arr = labels_arr[idx]

    np.save(args.out_features, feats_arr)
    np.save(args.out_labels, labels_arr)

    # ── Train / val / test split video-name bookkeeping (70/15/15) ─────────
    real_vids = [f.name for f in Path(args.real).rglob("*") if f.suffix.lower() in EXTS]
    fake_vids = [f.name for f in Path(args.fake).rglob("*") if f.suffix.lower() in EXTS]
    video_names = np.array(
        [{"video_name": n, "class": "REAL"} for n in real_vids] +
        [{"video_name": n, "class": "FAKE"} for n in fake_vids], dtype=object)
    video_names = video_names[idx[:len(video_names)]] if len(video_names) == len(idx) else video_names

    n = len(feats_arr)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    with open("train_videos_resnet50.json", "w") as f:
        json.dump(list(range(0, n_train)), f, indent=4)
    with open("val_videos_resnet50.json", "w") as f:
        json.dump(list(range(n_train, n_train + n_val)), f, indent=4)
    with open("test_videos_resnet50.json", "w") as f:
        json.dump(list(range(n_train + n_val, n)), f, indent=4)

    logger.info("=" * 60)
    logger.info("RESNET50 FEATURE EXTRACTION COMPLETE")
    logger.info("  Real videos : %d", n_real)
    logger.info("  Fake videos : %d", n_fake)
    logger.info("  Features    : %s -> %s", args.out_features, feats_arr.shape)
    logger.info("  Labels      : %s -> %s", args.out_labels, labels_arr.shape)
    logger.info("  Train/Val/Test = %d/%d/%d", n_train, n_val, n - n_train - n_val)
    logger.info("=" * 60)
    logger.info("Next: python train_resnet50.py")


if __name__ == "__main__":
    main()
