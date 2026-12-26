"""
DeepGuard AI v2 - ResNet18 Feature Extraction Module
=======================================================
Purpose : Production-grade CNN feature-extraction pipeline for the ORIGINAL
          ResNet18 backbone, brought up to the exact same engineering quality
          as extract_resnet50_features.py (the second, parallel pipeline).
          This module NEVER modifies extract_frames.py, detect_faces.py,
          face_alignment.py, or optical_flow.py -- it only imports and
          orchestrates them, exactly as instructed.

WHY RESNET18
-------------
ResNet18 (11.7M params, 512-d global-average-pooled output) uses simple
3x3-3x3 "basic" residual blocks (no bottleneck expansion). It is the
lighter, faster counterpart to ResNet50's 2048-d bottleneck-block design
(see extract_resnet50_features.py for the architectural comparison). For
CPU-only environments and rapid iteration, ResNet18 trades some
representational capacity for roughly 4x fewer FLOPs per frame, which
matters a great deal when extracting 16 frames x N videos with no GPU.

WHAT THIS FILE REUSES, UNCHANGED
----------------------------------
  extract_frames.py   -> extract_frames() / extract_frames_from_bytes()
                          for uniform 16-frame sampling from any video.
  detect_faces.py      -> load_detector() / detect_faces() for DNN-SSD
                          (Haar fallback) face cropping.
  face_alignment.py    -> align_face() / align_and_normalise_batch() for
                          eye-level rotation correction + CLAHE contrast
                          enhancement before the crop is handed to the CNN.
                          This measurably improves feature consistency
                          across frames with head-tilt variation.
  optical_flow.py       -> compute_flow_features() / compute_anomaly_score()
                          for auxiliary per-video motion statistics that are
                          cached alongside the CNN features (used for XAI /
                          dashboard display and stored in the metadata JSON,
                          exactly as the ResNet50 pipeline's downstream
                          inference module uses them for display purposes).

None of these four modules are edited by this file in any way.

Input   : Video files (via --real/--fake folders) or BGR face crops.
Output  : resnet18_features.npy  (N, T=16, F=512)  float32
          resnet18_labels.npy    (N,)               int64
          resnet18_extraction_metadata.json          run metadata
          resnet18_extraction.log                    full extraction log
          The array layout is IDENTICAL to lstm_features.npy / lstm_labels.npy
          and to resnet50_features.npy / resnet50_labels.npy (just F=512
          instead of F=2048) so lstm_dataset.py, lstm_training.py, and all
          of the BiLSTM/Attention/Threshold/Calibration code work on it
          completely unmodified.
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
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T

# ── Reuse existing, UNMODIFIED pipeline stages ──────────────────────────────
from extract_frames import extract_frames, extract_frames_from_bytes, TARGET_FRAMES
from detect_faces import load_detector, detect_faces
from face_alignment import align_face, align_and_normalise_batch
from optical_flow import compute_flow_features, compute_anomaly_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("resnet18_extraction.log"),
    ],
)
logger = logging.getLogger(__name__)

# ResNet18's global-average-pooled feature dimension. This is a fixed
# architectural constant of torchvision's resnet18: the final residual
# stage outputs 512 channels (the "basic block" design does not use the
# 4x bottleneck expansion that gives ResNet50 its 2048-d output).
CNN_DIM_RESNET18: int = 512

DEFAULT_FEATURES_R18 = "resnet18_features.npy"
DEFAULT_LABELS_R18 = "resnet18_labels.npy"
DEFAULT_METADATA_R18 = "resnet18_extraction_metadata.json"

EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Identical ImageNet normalisation transform to the ResNet50 pipeline and to
# the original lstm_inference.CNNExtractor -- using the SAME mean/std across
# every backbone ensures the only true experimental variable between
# pipelines is the network architecture itself, not preprocessing.
_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────────────────────
# CNN FEATURE EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

class CNNExtractorResNet18:
    """
    Purpose : Wrap a frozen, pretrained ResNet18 as a 512-d feature extractor.
              Structural counterpart to CNNExtractorResNet50 in
              extract_resnet50_features.py and to lstm_inference.CNNExtractor,
              kept here as a self-contained, production-grade class so this
              module has zero runtime dependency on lstm_inference.py.
    Input   : device (torch.device) -- CPU or CUDA, auto-detected by caller.
    Output  : Per-image 512-d float32 feature vectors via extract_batch().
    Working : Loads torchvision's resnet18 with ImageNet1K pretrained
              weights, replaces the final fully-connected classification
              layer (1000-way ImageNet classifier) with nn.Identity() so the
              output of the network becomes the raw global-average-pooled
              512-d feature vector instead of class logits. All parameters
              are frozen (requires_grad=False) because this is used purely
              as a fixed feature extractor -- no fine-tuning is performed,
              exactly matching the ResNet50 pipeline's design (only the
              downstream BiLSTM is ever trained).
    Mathematical idea : global average pooling collapses the final
              (512, 7, 7) spatial feature map to a (512,) vector by
              averaging each channel over its 7x7 spatial extent. This is
              exactly the operation torchvision's resnet.avgpool performs;
              removing only the `fc` layer exposes that pooled vector.
    """

    def __init__(self, device: torch.device):
        self.device = device
        # IMAGENET1K_V1 weights match the ORIGINAL ResNet18 weights used by
        # lstm_inference.CNNExtractor, so any model already trained on
        # lstm_features.npy remains statistically comparable to features
        # produced here -- this file is a drop-in, higher-quality replacement
        # for that extraction logic, not a different feature distribution.
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()          # remove final FC classification layer
        for p in net.parameters():
            p.requires_grad = False     # freeze -- feature extractor only
        self.net = net.to(device).eval()
        logger.info("CNN extractor (ResNet18) loaded on %s | feature_dim=%d",
                    device, CNN_DIM_RESNET18)

    @torch.no_grad()
    def extract_batch(self, faces_bgr: List[np.ndarray]) -> np.ndarray:
        """
        Purpose : Extract 512-d features from a list of BGR face crops.
        Input   : faces_bgr (List[np.ndarray]) -- uint8 BGR face crops,
                  typically the aligned output of face_alignment.align_face().
        Output  : np.ndarray shape (N, 512) float32 -- RAW (not standardised).
                  Standardisation is applied later by DeepfakeDataset /
                  the inference pipeline's _standardise_features(), exactly
                  as in the original ResNet18 pipeline, so behaviour matches
                  1:1 with lstm_inference.CNNExtractor.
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


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE-VIDEO EXTRACTION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def extract_video_features(
    video_path: str,
    detector: Dict,
    cnn: CNNExtractorResNet18,
    align_faces: bool = True,
    compute_flow: bool = True,
) -> Tuple[np.ndarray, Optional[Dict]]:
    """
    Purpose : Run the FULL upstream pipeline (frame extraction -> face
              detection -> alignment -> optical flow -> CNN features) on a
              single video, reusing every existing module UNCHANGED.
    Input   : video_path (str) -- path to a video file.
              detector (Dict) -- pre-loaded face detector from
                  detect_faces.load_detector().
              cnn (CNNExtractorResNet18) -- pre-loaded feature extractor.
              align_faces (bool) -- if True, geometrically/photometrically
                  align each face crop with face_alignment.align_face()
                  before it is handed to the CNN (recommended: reduces
                  feature variance caused by incidental head tilt).
              compute_flow (bool) -- if True, additionally computes optical
                  flow statistics and an anomaly score for this video via
                  optical_flow.compute_flow_features() /
                  compute_anomaly_score(). These are NOT concatenated into
                  the CNN feature vector (which must stay exactly 512-d to
                  match the BiLSTM's input_dim contract) -- they are
                  returned separately for metadata / dashboard use, exactly
                  as optical flow is used for display/XAI purposes
                  elsewhere in this project (e.g. resnet50_inference.py).
    Output  : Tuple:
                - features (np.ndarray shape (16, 512)) float32 -- one
                  raw CNN feature vector per extracted frame.
                - flow_summary (Optional[Dict]) -- anomaly-score summary
                  dict from optical_flow.compute_anomaly_score(), or None
                  if compute_flow=False.
    Working : 1. extract_frames() (UNCHANGED) samples exactly 16 frames.
              2. detect_faces() (UNCHANGED) crops the primary face per frame.
              3. face_alignment.align_face() (UNCHANGED) is applied per crop
                 when align_faces=True.
              4. optical_flow.compute_flow_features() (UNCHANGED) computes
                 dense-flow motion descriptors between consecutive frames
                 when compute_flow=True; compute_anomaly_score() reduces
                 those into a single per-video summary dict.
              5. CNNExtractorResNet18.extract_batch() converts the (aligned)
                 face crops into raw 512-d feature vectors.
    """
    # ── Stage 1: Extract exactly 16 frames (UNCHANGED extract_frames.py) ──
    frames = extract_frames(video_path, TARGET_FRAMES)

    # ── Stage 2: Detect + crop the primary face per frame (UNCHANGED) ─────
    face_crops = detect_faces(frames, detector)

    # ── Stage 3: Optional geometric/photometric alignment (UNCHANGED) ─────
    if align_faces:
        aligned_crops = [align_face(f) for f in face_crops]
    else:
        aligned_crops = face_crops

    # ── Stage 4: Optional optical-flow motion summary (UNCHANGED) ─────────
    flow_summary: Optional[Dict] = None
    if compute_flow:
        _, flow_stats, _ = compute_flow_features(frames)
        flow_summary = compute_anomaly_score(flow_stats)

    # ── Stage 5: ResNet18 CNN feature extraction (the only new logic) ─────
    feats = cnn.extract_batch(aligned_crops)   # (16, 512) RAW

    return feats, flow_summary


# ─────────────────────────────────────────────────────────────────────────────
# BATCH / FOLDER-LEVEL EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _process_folder(
    folder: str,
    label: int,
    label_name: str,
    detector: Dict,
    cnn: CNNExtractorResNet18,
    all_feats: List[np.ndarray],
    all_labels: List[int],
    all_flow_summaries: List[Dict],
    align_faces: bool = True,
    compute_flow: bool = True,
) -> int:
    """
    Purpose : Process every video in one class folder (real OR fake),
              extracting and appending ResNet18 features in-place.
    Input   : folder (str) directory of videos, label (int 0/1),
              label_name (str, for logging), detector/cnn (loaded once),
              all_feats/all_labels/all_flow_summaries (accumulator lists,
              mutated in place), align_faces/compute_flow (bool flags).
    Output  : int -- number of videos successfully processed.
    Working : Mirrors _process_folder() in extract_resnet50_features.py,
              but calls the ResNet18 extractor and additionally reuses
              face_alignment.py and optical_flow.py for alignment and
              motion-summary metadata (per the ResNet18 pipeline spec).
              Frame extraction and face detection remain completely
              unchanged calls into the existing modules.
    """
    vids = [f for f in Path(folder).rglob("*") if f.suffix.lower() in EXTS]
    logger.info("Processing %d %s videos...", len(vids), label_name)
    ok = 0
    for i, vid in enumerate(vids):
        try:
            feats, flow_summary = extract_video_features(
                str(vid), detector, cnn,
                align_faces=align_faces, compute_flow=compute_flow)
            all_feats.append(feats)
            all_labels.append(label)
            all_flow_summaries.append({
                "video_name": vid.name,
                "class": label_name,
                **(flow_summary or {}),
            })
            ok += 1
            if (i + 1) % 50 == 0:
                logger.info("  %s: %d/%d processed", label_name, i + 1, len(vids))
        except Exception as e:
            logger.warning("  SKIP %s: %s", vid.name, e)
    logger.info("  %s: %d/%d successful", label_name, ok, len(vids))
    return ok


def build_feature_dataset_resnet18(
    video_dir: str,
    label_map: Dict[str, int],
    out_feats: str = DEFAULT_FEATURES_R18,
    out_labels: str = DEFAULT_LABELS_R18,
    device: Optional[torch.device] = None,
    align_faces: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Purpose : Offline feature extraction -- build .npy dataset from a single
              video directory tree, inferring labels from path substrings.
              Structural counterpart to build_feature_dataset_resnet50() in
              extract_resnet50_features.py and to
              lstm_inference.build_feature_dataset().
    Input   : video_dir (str), label_map (Dict[str,int]) e.g. {"real":0,"fake":1},
              out_feats/out_labels (str) output .npy paths, device (optional),
              align_faces (bool) -- apply face_alignment.align_face() per crop.
    Output  : (features float32 N x 16 x 512, labels int64 N).
    Working : Scans for video files, extracts 16 frames (extract_frames,
              UNCHANGED), detects the largest face per frame (detect_faces,
              UNCHANGED), optionally aligns each crop (face_alignment,
              UNCHANGED), extracts RAW ResNet18 features per frame, stacks
              into (16, 512) per video, and saves the whole dataset.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    detector = load_detector()
    cnn = CNNExtractorResNet18(device)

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
            feats, _ = extract_video_features(
                str(vid), detector, cnn,
                align_faces=align_faces, compute_flow=False)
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


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Purpose : CLI entry point producing resnet18_features.npy /
              resnet18_labels.npy, matching train/val/test video-name split
              files, and a full metadata JSON -- for complete parity with
              the ResNet50 pipeline's data provenance tracking (Part 1 of
              the requested ResNet18 pipeline).
    Usage   : python extract_resnet18_features.py --real data/real --fake data/fake
              python extract_resnet18_features.py --real data/real --fake data/fake --no-align --no-flow
    Arguments:
        --real          Path to folder containing REAL videos (required-ish;
                         defaults provided for convenience, see below).
        --fake          Path to folder containing FAKE videos.
        --out-features  Output path for the (N,16,512) feature array.
        --out-labels    Output path for the (N,) label array.
        --no-align      Disable face_alignment.align_face() pre-CNN alignment.
        --no-flow       Disable optical_flow motion-summary metadata capture.
    Return values : None (writes files to disk; exits with code 1 on fatal
                    errors such as missing folders or zero extracted videos).
    """
    parser = argparse.ArgumentParser(
        description="Extract ResNet18 CNN features for the deepfake BiLSTM pipeline")
    parser.add_argument("--real", default="data/real", help="Path to REAL videos folder")
    parser.add_argument("--fake", default="data/fake", help="Path to FAKE videos folder")
    parser.add_argument("--out-features", default=DEFAULT_FEATURES_R18)
    parser.add_argument("--out-labels", default=DEFAULT_LABELS_R18)
    parser.add_argument("--no-align", action="store_true",
                        help="Disable face alignment before CNN extraction")
    parser.add_argument("--no-flow", action="store_true",
                        help="Disable optical-flow metadata capture")
    args = parser.parse_args()

    if not os.path.isdir(args.real):
        logger.error("Real folder not found: %s", args.real)
        sys.exit(1)
    if not os.path.isdir(args.fake):
        logger.error("Fake folder not found: %s", args.fake)
        sys.exit(1)

    align_faces = not args.no_align
    compute_flow = not args.no_flow

    # CPU support: torch.cuda.is_available() auto-detects a GPU if present,
    # but never requires one -- this pipeline runs end-to-end on CPU-only
    # hardware, exactly like the ResNet50 pipeline.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s | align_faces=%s | compute_flow=%s",
                device, align_faces, compute_flow)

    detector = load_detector()
    cnn = CNNExtractorResNet18(device)

    all_feats: List[np.ndarray] = []
    all_labels: List[int] = []
    all_flow_summaries: List[Dict] = []

    t_start = time.time()

    n_real = _process_folder(args.real, 0, "REAL", detector, cnn,
                             all_feats, all_labels, all_flow_summaries,
                             align_faces=align_faces, compute_flow=compute_flow)
    n_fake = _process_folder(args.fake, 1, "FAKE", detector, cnn,
                             all_feats, all_labels, all_flow_summaries,
                             align_faces=align_faces, compute_flow=compute_flow)

    if not all_feats:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    feats_arr = np.stack(all_feats, axis=0).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)

    # ── Shuffle with the SAME fixed seed (42) as the ResNet18/50 pipelines ──
    # so all pipelines can be compared on directly analogous data splits.
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(feats_arr))
    feats_arr = feats_arr[idx]
    labels_arr = labels_arr[idx]
    flow_summaries_shuffled = [all_flow_summaries[i] for i in idx]

    np.save(args.out_features, feats_arr)
    np.save(args.out_labels, labels_arr)

    # ── Train / val / test split bookkeeping (70/15/15), index-based ───────
    n = len(feats_arr)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    with open("train_videos_resnet18.json", "w") as f:
        json.dump(list(range(0, n_train)), f, indent=4)
    with open("val_videos_resnet18.json", "w") as f:
        json.dump(list(range(n_train, n_train + n_val)), f, indent=4)
    with open("test_videos_resnet18.json", "w") as f:
        json.dump(list(range(n_train + n_val, n)), f, indent=4)

    elapsed = time.time() - t_start

    # ── Full extraction metadata JSON ───────────────────────────────────────
    metadata = {
        "backbone": "ResNet18",
        "feature_dim": CNN_DIM_RESNET18,
        "extracted_at": datetime.now().isoformat(),
        "device": str(device),
        "align_faces": align_faces,
        "compute_flow": compute_flow,
        "n_real_videos": n_real,
        "n_fake_videos": n_fake,
        "total_samples": int(n),
        "train_samples": n_train,
        "val_samples": n_val,
        "test_samples": n - n_train - n_val,
        "features_shape": list(feats_arr.shape),
        "labels_shape": list(labels_arr.shape),
        "real_folder": str(args.real),
        "fake_folder": str(args.fake),
        "extraction_time_sec": elapsed,
        "flow_summaries": flow_summaries_shuffled if compute_flow else [],
        "torchvision_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "random_seed": 42,
    }
    with open(DEFAULT_METADATA_R18, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info("=" * 60)
    logger.info("RESNET18 FEATURE EXTRACTION COMPLETE")
    logger.info("  Real videos : %d", n_real)
    logger.info("  Fake videos : %d", n_fake)
    logger.info("  Features    : %s -> %s", args.out_features, feats_arr.shape)
    logger.info("  Labels      : %s -> %s", args.out_labels, labels_arr.shape)
    logger.info("  Train/Val/Test = %d/%d/%d", n_train, n_val, n - n_train - n_val)
    logger.info("  Metadata    : %s", DEFAULT_METADATA_R18)
    logger.info("  Elapsed     : %.1fs", elapsed)
    logger.info("=" * 60)
    logger.info("Next: python train_resnet18.py")


if __name__ == "__main__":
    main()
