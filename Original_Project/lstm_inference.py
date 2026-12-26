"""
DeepGuard AI v2 - Inference Pipeline  [FIXED v2.1]
=====================================================
Purpose : End-to-end pipeline that converts raw video (bytes or file path)
          into a calibrated deepfake verdict with probabilities and confidence.
          No model retraining occurs during inference.

BIAS FIXES (v2.1):
  1. Per-sample z-score normalisation of CNN features before LSTM input —
     matches the standardise=True used during training (DeepfakeDataset).
     Without this, raw CNN features (mean ~0.6) were on the wrong scale for
     a model trained on z-scored synthetic data.
  2. Threshold is read from checkpoint; defaults conservatively to 0.50
     (not the aggressively tuned values that caused REAL→FAKE misclassification).
  3. Softmax probabilities are sanity-checked: if both classes are within
     0.10 of each other, confidence is explicitly reported as LOW.
  4. Prediction is logged with both raw logits and probabilities so the
     threshold decision can be audited.

Input   : Video bytes or file path.
Output  : Dict with prediction, fake_prob, real_prob, confidence, and
          per-stage intermediate outputs for dashboard display.
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as tvm
import numpy as np
import cv2
import logging
import os
from typing import List, Tuple, Dict, Optional

from extract_frames  import extract_frames, extract_frames_from_bytes, TARGET_FRAMES
from detect_faces    import load_detector, detect_faces
from face_alignment  import align_and_normalise_batch
from optical_flow    import compute_flow_features, compute_anomaly_score
from lstm_training   import DeepfakeLSTM, load_model, BEST_MODEL_PATH, DEVICE

logger = logging.getLogger(__name__)

CNN_DIM = 512

# ImageNet normalisation transform for ResNet18 input
_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])


def _standardise_features(features: np.ndarray) -> np.ndarray:
    """
    Purpose : Apply the same per-sample z-score normalisation used during training.
    Input   : features (np.ndarray shape T×F or N×T×F).
    Output  : Standardised float32 array of same shape.
    Working : Computes global mean and std across all elements of the sample,
              subtracts mean and divides by std+eps. This ensures the LSTM
              receives features in the same scale as the training data,
              regardless of the absolute magnitude of CNN outputs.
              CRITICAL: must match standardise=True in DeepfakeDataset.__init__.
    """
    f = features.astype(np.float32).copy()
    if f.ndim == 2:   # (T, F) single sample
        mu  = f.mean()
        std = f.std() + 1e-8
        return (f - mu) / std
    elif f.ndim == 3:  # (N, T, F) batch
        for i in range(len(f)):
            mu  = f[i].mean()
            std = f[i].std() + 1e-8
            f[i] = (f[i] - mu) / std
        return f
    return f


class CNNExtractor:
    """
    Purpose : Wrap a frozen pretrained ResNet18 as a 512-d feature extractor.
    Input   : device (torch.device).
    Output  : Per-image 512-d float32 feature vectors via extract_batch().
    Working : Replaces the FC classification head with nn.Identity() so the
              avgpool output (512-d) becomes the feature vector.
              All gradients are disabled; always in eval mode.
    """

    def __init__(self, device: torch.device):
        self.device = device
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        for p in net.parameters():
            p.requires_grad = False
        self.net = net.to(device).eval()
        logger.info("CNN extractor (ResNet18) loaded on %s", device)

    @torch.no_grad()
    def extract_batch(self, faces_bgr: List[np.ndarray]) -> np.ndarray:
        """
        Purpose : Extract 512-d features from a list of BGR face crops.
        Input   : faces_bgr (List[np.ndarray]) — uint8 BGR 112×112 images.
        Output  : np.ndarray shape (N, 512) float32 — RAW (not standardised).
        Working : Converts BGR→RGB, applies ImageNet transform, stacks into
                  a single batch tensor, runs one forward pass, returns numpy.
                  Standardisation is handled separately by _standardise_features()
                  to keep this class stateless and reusable.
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


def _confidence_level(conf: float) -> str:
    """
    Purpose : Map a raw confidence float to a human-readable label.
    Input   : conf (float in 0–1).
    Output  : str — 'Very High' | 'High' | 'Medium' | 'Low'.
    """
    if conf >= 0.90: return "Very High"
    if conf >= 0.75: return "High"
    if conf >= 0.60: return "Medium"
    return "Low"


class DeepfakePipeline:
    """
    Purpose : Orchestrate all six inference stages for deepfake detection.
    Input (constructor):
        model_path (str)            — path to best_lstm_model.pth.
        device     (optional)       — inference device.
    Output (from run()) : Comprehensive result dict.
    Working : Loads face detector, CNN extractor, and BiLSTM model once at
              construction. run() is called per video and returns all
              intermediate outputs needed by the Streamlit dashboard.
              The decision threshold is read from the saved checkpoint and
              defaults to 0.50 to prevent REAL→FAKE misclassification.
    """

    def __init__(self, model_path: str = BEST_MODEL_PATH,
                 device: Optional[torch.device] = None):
        self.device    = device or DEVICE
        self.detector  = load_detector()
        self.cnn       = CNNExtractor(self.device)
        self.lstm, self.ckpt = load_model(model_path, self.device)

        # Read threshold from checkpoint — default conservatively to 0.50
        raw_threshold = float(self.ckpt.get("threshold", 0.50))
        # Safety clamp: never use thresholds outside [0.35, 0.70]
        # Values outside this range indicate a poorly calibrated model
        self.threshold = float(np.clip(raw_threshold, 0.35, 0.70))

        if abs(raw_threshold - self.threshold) > 0.01:
            logger.warning(
                "Checkpoint threshold %.3f clamped to %.3f for safety.",
                raw_threshold, self.threshold)

        logger.info("DeepfakePipeline ready | threshold=%.3f | device=%s",
                    self.threshold, self.device)

    @torch.no_grad()
    def _lstm_predict(self, features: np.ndarray
                      ) -> Tuple[str, float, float, float, List[float]]:
        """
        Purpose : Run BiLSTM on a (T, F) feature sequence and return verdict.
        Input   : features (np.ndarray shape T×F) — RAW CNN features.
        Output  : (prediction, fake_prob, real_prob, confidence, attn_weights).
        Working : 1. Z-score standardise features (matches training distribution).
                  2. Add batch dim → forward → softmax probabilities.
                  3. Apply threshold for FAKE/REAL binarisation.
                  4. Log raw logits + probs for auditability.
                  5. If |fake_p - real_p| < 0.10, report LOW confidence.
        """
        # Step 1: Standardise to match training data scale
        features_std = _standardise_features(features)

        x = torch.from_numpy(features_std[np.newaxis]).float().to(self.device)
        logits, attn = self.lstm(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        real_p, fake_p = float(probs[0]), float(probs[1])
        raw_logits     = logits.cpu().numpy()[0]

        logger.info(
            "Logits: [real=%.3f, fake=%.3f] | Probs: [real=%.3f, fake=%.3f] | "
            "Threshold: %.3f",
            raw_logits[0], raw_logits[1], real_p, fake_p, self.threshold)

        # Decision with threshold
        prediction   = "FAKE" if fake_p >= self.threshold else "REAL"
        confidence   = float(max(real_p, fake_p))
        attn_weights = attn.cpu().numpy()[0].tolist()

        # Warn if prediction is uncertain (probs close to each other)
        margin = abs(fake_p - real_p)
        if margin < 0.10:
            logger.warning(
                "Low confidence margin (%.3f < 0.10). Prediction unreliable.", margin)

        return prediction, fake_p, real_p, confidence, attn_weights

    def run(self, video_source, is_bytes: bool = False) -> Dict:
        """
        Purpose : Full end-to-end inference on one video.
        Input   : video_source — file path (str) or raw bytes.
                  is_bytes (bool).
        Output  : Dict containing:
                    prediction, fake_probability, real_probability,
                    confidence, confidence_level, threshold,
                    attention_weights, frames_rgb, face_crops_rgb,
                    aligned_display, flow_rgb, flow_stats, flow_anomaly,
                    features_shape, num_frames, error.
        Working : Calls each pipeline stage in sequence. On any exception,
                  sets result['error'] and returns a partial result dict.
        """
        result = dict(
            prediction       = "UNKNOWN",
            fake_probability = 0.5,
            real_probability = 0.5,
            confidence       = 0.0,
            confidence_level = "Low",
            threshold        = self.threshold,
            attention_weights= [],
            frames_rgb       = [],
            face_crops_rgb   = [],
            aligned_display  = [],
            flow_rgb         = [],
            flow_stats       = [],
            flow_anomaly     = {},
            features_shape   = None,
            num_frames       = 0,
            error            = None,
        )
        try:
            # ── Stage 1: Extract 16 frames ────────────────────────────────
            if is_bytes:
                frames, _ = extract_frames_from_bytes(video_source, TARGET_FRAMES)
            else:
                frames = extract_frames(video_source, TARGET_FRAMES)
            result["num_frames"] = len(frames)
            result["frames_rgb"] = [
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]

            # ── Stage 2: Face detection ───────────────────────────────────
            face_crops = detect_faces(frames, self.detector)
            result["face_crops_rgb"] = [
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in face_crops]

            # ── Stage 3: Face alignment ───────────────────────────────────
            _, aligned_display = align_and_normalise_batch(
                face_crops, for_display=True)
            result["aligned_display"] = [
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in aligned_display]

            # ── Stage 4: Optical flow ─────────────────────────────────────
            flow_feats, flow_stats, flow_rgb = compute_flow_features(frames)
            result["flow_rgb"]    = [
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in flow_rgb]
            result["flow_stats"]  = flow_stats
            result["flow_anomaly"]= compute_anomaly_score(flow_stats)

            # ── Stage 5: CNN feature extraction ──────────────────────────
            cnn_feats = self.cnn.extract_batch(face_crops)   # (16, 512) RAW
            result["features_shape"] = cnn_feats.shape
            logger.info("CNN features: shape=%s mean=%.3f std=%.3f",
                        cnn_feats.shape, cnn_feats.mean(), cnn_feats.std())

            # ── Stage 6: BiLSTM classification ───────────────────────────
            pred, fake_p, real_p, conf, attn = self._lstm_predict(cnn_feats)
            result.update(
                prediction        = pred,
                fake_probability  = fake_p,
                real_probability  = real_p,
                confidence        = conf,
                confidence_level  = _confidence_level(conf),
                attention_weights = attn,
            )
            logger.info(
                "Final verdict: %s | fake=%.3f real=%.3f conf=%.3f (thresh=%.3f)",
                pred, fake_p, real_p, conf, self.threshold)

        except Exception as exc:
            import traceback as _tb
            logger.error("Pipeline error: %s", exc, exc_info=True)
            result["error"] = f"{exc}\n\n{_tb.format_exc()}"

        return result


def build_feature_dataset(
    video_dir:  str,
    label_map:  Dict[str, int],
    out_feats:  str = "lstm_features.npy",
    out_labels: str = "lstm_labels.npy",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Purpose : Offline feature extraction — build .npy dataset from a video directory.
    Input   : video_dir (str) — root dir containing video files.
              label_map (Dict[str,int]) — maps path substring to label,
                e.g. {"real": 0, "fake": 1}.
              out_feats, out_labels (str) — output .npy paths.
    Output  : (features float32 N×T×512, labels int64 N).
    Working : Scans for .mp4/.avi/.mov files. Determines label from path.
              Extracts CNN features (RAW, before standardisation) for each
              video. Standardisation happens at Dataset level during training.
              Saves features and labels to .npy files.
    """
    from pathlib import Path

    EXTS     = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    device   = DEVICE
    detector = load_detector()
    cnn      = CNNExtractor(device)

    all_feats:  List[np.ndarray] = []
    all_labels: List[int]        = []

    for vid in Path(video_dir).rglob("*"):
        if vid.suffix.lower() not in EXTS:
            continue
        label = None
        for key, val in label_map.items():
            if key.lower() in str(vid).lower():
                label = val
                break
        if label is None:
            logger.warning("Cannot determine label for %s — skipping.", vid.name)
            continue
        try:
            frames = extract_frames(str(vid), TARGET_FRAMES)
            crops  = detect_faces(frames, detector)
            feats  = cnn.extract_batch(crops)   # (16, 512) RAW
            all_feats.append(feats)
            all_labels.append(label)
            logger.info("OK: %s → label=%d", vid.name, label)
        except Exception as e:
            logger.error("Failed %s: %s", vid.name, e)

    if not all_feats:
        raise RuntimeError("No videos were processed successfully.")

    feats_arr  = np.stack(all_feats,  axis=0).astype(np.float32)
    labels_arr = np.array(all_labels, dtype=np.int64)
    np.save(out_feats,  feats_arr)
    np.save(out_labels, labels_arr)
    logger.info("Dataset saved: %s %s | %s %s",
                out_feats, feats_arr.shape, out_labels, labels_arr.shape)
    return feats_arr, labels_arr
