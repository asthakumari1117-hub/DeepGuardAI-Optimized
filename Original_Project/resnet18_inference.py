"""
DeepGuard AI v2 - ResNet18 Inference Pipeline
================================================
Purpose : End-to-end inference for the (production-hardened) ResNet18
          pipeline. Structurally identical to resnet50_inference.py's
          DeepfakePipelineResNet50 -- same six stages, same threshold-safety
          clamping, same low-confidence margin warning -- with only the CNN
          extractor swapped for CNNExtractorResNet18 (Part 1) and the BiLSTM
          loaded via train_resnet18.load_model_resnet18 (Part 2), which
          additionally restores attn_units/activation.

Input   : Video bytes or file path.
Output  : Dict with prediction, fake_prob, real_prob, confidence, and
          per-stage intermediate outputs for dashboard display -- SAME
          schema as lstm_inference.DeepfakePipeline.run() and
          resnet50_inference.DeepfakePipelineResNet50.run() so all three
          pipelines can be plugged into the same UI/reporting code
          interchangeably.
"""

import logging
from typing import Dict, List, Optional, Tuple
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import cv2
import numpy as np
import torch

# ── Reuse existing, unmodified pipeline stages ──────────────────────────────
from extract_frames import extract_frames, extract_frames_from_bytes, TARGET_FRAMES
from detect_faces import load_detector, detect_faces
from face_alignment import align_and_normalise_batch
from optical_flow import compute_flow_features, compute_anomaly_score

# Reused, unmodified helper functions from the original ResNet18 inference
# module -- the standardisation and confidence-labelling logic is
# backbone-agnostic (it only operates on the (T, F) feature array /
# probability floats), so it is imported rather than duplicated. This is
# the SAME import resnet50_inference.py uses, keeping all three pipelines'
# standardisation/confidence logic byte-for-byte identical.
from lstm_inference import _standardise_features, _confidence_level

# ResNet18-specific extractor and model loader (Part 1 / Part 2 of this
# pipeline; this file is the third and final production stage).
from extract_resnet18_features import CNNExtractorResNet18, CNN_DIM_RESNET18
from train_resnet18 import (
    DeepfakeLSTMResNet18, load_model_resnet18, BEST_MODEL_PATH_R18, DEVICE,
)

logger = logging.getLogger(__name__)


class DeepfakePipelineResNet18:
    """
    Purpose : Orchestrate all six inference stages for deepfake detection
              using the (production-hardened) ResNet18 CNN backbone.
              Drop-in structural counterpart to
              resnet50_inference.DeepfakePipelineResNet50 and to
              lstm_inference.DeepfakePipeline.
    Input (constructor):
        model_path (str)      -- path to best_model_resnet18.pth.
        device     (optional) -- inference device.
    Output (from run()) : Comprehensive result dict, SAME schema as the
              ResNet50 pipeline's DeepfakePipelineResNet50.run().
    Working : Loads face detector, ResNet18 CNN extractor, and BiLSTM model
              once at construction. run() is called per video and returns
              all intermediate outputs needed by the dashboard. The decision
              threshold is read from the checkpoint and safety-clamped to
              [0.35, 0.70], identical to both the original ResNet18 pipeline
              and the ResNet50 pipeline's logic.
    """

    def __init__(self, model_path: str = BEST_MODEL_PATH_R18,
                 device: Optional[torch.device] = None):
        self.device = device or DEVICE
        self.detector = load_detector()
        self.cnn = CNNExtractorResNet18(self.device)
        self.lstm, self.ckpt = load_model_resnet18(model_path, self.device)

        raw_threshold = float(self.ckpt.get("threshold", 0.50))
        # Same safety clamp as the ResNet50 pipeline: thresholds outside
        # [0.35, 0.70] indicate a poorly calibrated model and should not be
        # trusted at inference time.
        self.threshold = float(np.clip(raw_threshold, 0.35, 0.70))

        if abs(raw_threshold - self.threshold) > 0.01:
            logger.warning("Checkpoint threshold %.3f clamped to %.3f for safety.",
                           raw_threshold, self.threshold)

        logger.info("DeepfakePipelineResNet18 ready | threshold=%.3f | device=%s",
                    self.threshold, self.device)

    @torch.no_grad()
    def _lstm_predict(self, features: np.ndarray
                      ) -> Tuple[str, float, float, float, List[float]]:
        """
        Purpose : Run the BiLSTM on a (T, 512) ResNet18 feature sequence
                  and return the verdict. Logic identical to
                  resnet50_inference.DeepfakePipelineResNet50._lstm_predict
                  and to lstm_inference.DeepfakePipeline._lstm_predict.
        Input   : features (np.ndarray shape T x 512) -- RAW CNN features.
        Output  : (prediction, fake_prob, real_prob, confidence, attn_weights).
        Working : 1. Z-score standardise features (matches training distribution,
                     reusing the exact same _standardise_features() function
                     used by both the original ResNet18 and ResNet50 pipelines).
                  2. Add batch dim -> forward -> softmax probabilities.
                  3. Apply threshold for FAKE/REAL binarisation.
                  4. Log raw logits + probs for auditability.
                  5. If |fake_p - real_p| < 0.10, flag LOW confidence.
        """
        features_std = _standardise_features(features)

        x = torch.from_numpy(features_std[np.newaxis]).float().to(self.device)
        logits, attn = self.lstm(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        real_p, fake_p = float(probs[0]), float(probs[1])
        raw_logits = logits.cpu().numpy()[0]

        logger.info(
            "[ResNet18] Logits: [real=%.3f, fake=%.3f] | Probs: [real=%.3f, fake=%.3f] | "
            "Threshold: %.3f", raw_logits[0], raw_logits[1], real_p, fake_p, self.threshold)

        prediction = "FAKE" if fake_p >= self.threshold else "REAL"
        confidence = float(max(real_p, fake_p))
        attn_weights = attn.cpu().numpy()[0].tolist()

        margin = abs(fake_p - real_p)
        if margin < 0.10:
            logger.warning("[ResNet18] Low confidence margin (%.3f < 0.10). Prediction unreliable.",
                           margin)

        return prediction, fake_p, real_p, confidence, attn_weights

    def run(self, video_source, is_bytes: bool = False) -> Dict:
        """
        Purpose : Full end-to-end ResNet18-pipeline inference on one video.
        Input   : video_source -- file path (str) or raw bytes.
                  is_bytes (bool).
        Output  : Dict -- SAME keys as lstm_inference.DeepfakePipeline.run()
                  and resnet50_inference.DeepfakePipelineResNet50.run():
                    prediction, fake_probability, real_probability,
                    confidence, confidence_level, threshold,
                    attention_weights, frames_rgb, face_crops_rgb,
                    aligned_display, flow_rgb, flow_stats, flow_anomaly,
                    features_shape, num_frames, error, backbone.
        Working : Identical staged pipeline to the ResNet50 version -- frame
                  extraction, face detection, alignment (display only),
                  optical flow (display/XAI only) are all UNCHANGED calls
                  into your existing modules. Only Stage 5 (CNN feature
                  extraction) uses ResNet18, yielding a (16, 512) feature
                  array instead of ResNet50's (16, 2048).
        """
        result = dict(
            prediction="UNKNOWN",
            fake_probability=0.5,
            real_probability=0.5,
            confidence=0.0,
            confidence_level="Low",
            threshold=self.threshold,
            attention_weights=[],
            frames_rgb=[],
            face_crops_rgb=[],
            aligned_display=[],
            flow_rgb=[],
            flow_stats=[],
            flow_anomaly={},
            features_shape=None,
            num_frames=0,
            error=None,
            backbone="ResNet18",
        )
        try:
            # ── Stage 1: Extract 16 frames (UNCHANGED) ────────────────────
            if is_bytes:
                frames, _ = extract_frames_from_bytes(video_source, TARGET_FRAMES)
            else:
                frames = extract_frames(video_source, TARGET_FRAMES)
            result["num_frames"] = len(frames)
            result["frames_rgb"] = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]

            # ── Stage 2: Face detection (UNCHANGED) ───────────────────────
            face_crops = detect_faces(frames, self.detector)
            result["face_crops_rgb"] = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in face_crops]

            # ── Stage 3: Face alignment, display only (UNCHANGED) ─────────
            _, aligned_display = align_and_normalise_batch(face_crops, for_display=True)
            result["aligned_display"] = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in aligned_display]

            # ── Stage 4: Optical flow, display/XAI only (UNCHANGED) ───────
            flow_feats, flow_stats, flow_rgb = compute_flow_features(frames)
            result["flow_rgb"] = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in flow_rgb]
            result["flow_stats"] = flow_stats
            result["flow_anomaly"] = compute_anomaly_score(flow_stats)

            # ── Stage 5: CNN feature extraction -- ResNet18 (the ONLY change) ──
            cnn_feats = self.cnn.extract_batch(face_crops)   # (16, 512) RAW
            result["features_shape"] = cnn_feats.shape
            logger.info("[ResNet18] CNN features: shape=%s mean=%.3f std=%.3f",
                        cnn_feats.shape, cnn_feats.mean(), cnn_feats.std())

            # ── Stage 6: BiLSTM classification (architecture UNCHANGED) ───
            pred, fake_p, real_p, conf, attn = self._lstm_predict(cnn_feats)
            result.update(
                prediction=pred, fake_probability=fake_p, real_probability=real_p,
                confidence=conf, confidence_level=_confidence_level(conf),
                attention_weights=attn,
            )
            logger.info("[ResNet18] Final verdict: %s | fake=%.3f real=%.3f conf=%.3f (thresh=%.3f)",
                        pred, fake_p, real_p, conf, self.threshold)

        except Exception as exc:
            logger.error("[ResNet18] Pipeline error: %s", exc, exc_info=True)
            result["error"] = str(exc)

        return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run the ResNet18 deepfake pipeline on a single video")
    parser.add_argument("video", help="Path to a video file")
    parser.add_argument("--model", default=BEST_MODEL_PATH_R18)
    args = parser.parse_args()

    pipeline = DeepfakePipelineResNet18(model_path=args.model)
    out = pipeline.run(args.video, is_bytes=False)

    # Strip large image arrays before printing a concise console summary.
    summary = {k: v for k, v in out.items()
               if k not in {"frames_rgb", "face_crops_rgb", "aligned_display", "flow_rgb"}}
    print(json.dumps(summary, indent=2, default=str))
