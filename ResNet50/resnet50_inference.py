"""
DeepGuard AI v2 - ResNet50 Inference Pipeline
================================================
Purpose : End-to-end inference for the SECOND (ResNet50) pipeline. Structurally
          identical to lstm_inference.DeepfakePipeline -- same six stages,
          same threshold-safety clamping, same low-confidence margin warning
          -- with only the CNN extractor swapped for CNNExtractorResNet50 and
          the BiLSTM loaded via train_resnet50.load_model_resnet50 (which
          additionally restores attn_units/activation).

Input   : Video bytes or file path.
Output  : Dict with prediction, fake_prob, real_prob, confidence, and
          per-stage intermediate outputs for dashboard display -- SAME
          schema as lstm_inference.DeepfakePipeline.run() so both pipelines
          can be plugged into the same UI/reporting code interchangeably.
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# ── Reuse existing, unmodified pipeline stages ──────────────────────────────
from extract_frames import extract_frames, extract_frames_from_bytes, TARGET_FRAMES
from detect_faces import load_detector, detect_faces
from face_alignment import align_and_normalise_batch
from optical_flow import compute_flow_features, compute_anomaly_score

# Reused, unmodified helper functions from the ResNet18 inference module --
# the standardisation and confidence-labelling logic is backbone-agnostic
# (it only operates on the (T, F) feature array / probability floats), so
# it is imported rather than duplicated.
from lstm_inference import _standardise_features, _confidence_level

# ResNet50-specific extractor and model loader (new files, this pipeline only)
from extract_resnet50_features import CNNExtractorResNet50, CNN_DIM_RESNET50
from train_resnet50 import (
    DeepfakeLSTMResNet50, load_model_resnet50, BEST_MODEL_PATH_R50, DEVICE,
)

logger = logging.getLogger(__name__)


class DeepfakePipelineResNet50:
    """
    Purpose : Orchestrate all six inference stages for deepfake detection
              using the ResNet50 CNN backbone. Drop-in structural
              counterpart to lstm_inference.DeepfakePipeline.
    Input (constructor):
        model_path (str)      -- path to best_model_resnet50.pth.
        device     (optional) -- inference device.
    Output (from run()) : Comprehensive result dict, SAME schema as the
              ResNet18 pipeline's DeepfakePipeline.run().
    Working : Loads face detector, ResNet50 CNN extractor, and BiLSTM model
              once at construction. run() is called per video and returns
              all intermediate outputs needed by the dashboard. The decision
              threshold is read from the checkpoint and safety-clamped to
              [0.35, 0.70], identical to the ResNet18 pipeline's logic.
    """

    def __init__(self, model_path: str = BEST_MODEL_PATH_R50,
                 device: Optional[torch.device] = None):
        self.device = device or DEVICE
        self.detector = load_detector()
        self.cnn = CNNExtractorResNet50(self.device)
        self.lstm, self.ckpt = load_model_resnet50(model_path, self.device)

        raw_threshold = float(self.ckpt.get("threshold", 0.50))
        # Same safety clamp as the ResNet18 pipeline: thresholds outside
        # [0.35, 0.70] indicate a poorly calibrated model and should not be
        # trusted at inference time.
        self.threshold = float(np.clip(raw_threshold, 0.35, 0.70))

        if abs(raw_threshold - self.threshold) > 0.01:
            logger.warning("Checkpoint threshold %.3f clamped to %.3f for safety.",
                           raw_threshold, self.threshold)

        logger.info("DeepfakePipelineResNet50 ready | threshold=%.3f | device=%s",
                    self.threshold, self.device)

    @torch.no_grad()
    def _lstm_predict(self, features: np.ndarray
                      ) -> Tuple[str, float, float, float, List[float]]:
        """
        Purpose : Run the BiLSTM on a (T, 2048) ResNet50 feature sequence
                  and return the verdict. Logic identical to
                  lstm_inference.DeepfakePipeline._lstm_predict.
        Input   : features (np.ndarray shape T x 2048) -- RAW CNN features.
        Output  : (prediction, fake_prob, real_prob, confidence, attn_weights).
        Working : 1. Z-score standardise features (matches training distribution,
                     reusing the exact same _standardise_features() function
                     used by the ResNet18 pipeline).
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
            "[ResNet50] Logits: [real=%.3f, fake=%.3f] | Probs: [real=%.3f, fake=%.3f] | "
            "Threshold: %.3f", raw_logits[0], raw_logits[1], real_p, fake_p, self.threshold)

        prediction = "FAKE" if fake_p >= self.threshold else "REAL"
        confidence = float(max(real_p, fake_p))
        attn_weights = attn.cpu().numpy()[0].tolist()

        margin = abs(fake_p - real_p)
        if margin < 0.10:
            logger.warning("[ResNet50] Low confidence margin (%.3f < 0.10). Prediction unreliable.",
                           margin)

        return prediction, fake_p, real_p, confidence, attn_weights

    def run(self, video_source, is_bytes: bool = False) -> Dict:
        """
        Purpose : Full end-to-end ResNet50-pipeline inference on one video.
        Input   : video_source -- file path (str) or raw bytes.
                  is_bytes (bool).
        Output  : Dict -- SAME keys as lstm_inference.DeepfakePipeline.run():
                    prediction, fake_probability, real_probability,
                    confidence, confidence_level, threshold,
                    attention_weights, frames_rgb, face_crops_rgb,
                    aligned_display, flow_rgb, flow_stats, flow_anomaly,
                    features_shape, num_frames, error.
        Working : Identical staged pipeline to the ResNet18 version -- frame
                  extraction, face detection, alignment (display only),
                  optical flow (display/XAI only) are all UNCHANGED calls
                  into your existing modules. Only Stage 5 (CNN feature
                  extraction) uses ResNet50 instead of ResNet18, yielding a
                  (16, 2048) feature array instead of (16, 512).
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
            backbone="ResNet50",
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

            # ── Stage 5: CNN feature extraction -- ResNet50 (the ONLY change) ──
            cnn_feats = self.cnn.extract_batch(face_crops)   # (16, 2048) RAW
            result["features_shape"] = cnn_feats.shape
            logger.info("[ResNet50] CNN features: shape=%s mean=%.3f std=%.3f",
                        cnn_feats.shape, cnn_feats.mean(), cnn_feats.std())

            # ── Stage 6: BiLSTM classification (architecture UNCHANGED) ───
            pred, fake_p, real_p, conf, attn = self._lstm_predict(cnn_feats)
            result.update(
                prediction=pred, fake_probability=fake_p, real_probability=real_p,
                confidence=conf, confidence_level=_confidence_level(conf),
                attention_weights=attn,
            )
            logger.info("[ResNet50] Final verdict: %s | fake=%.3f real=%.3f conf=%.3f (thresh=%.3f)",
                        pred, fake_p, real_p, conf, self.threshold)

        except Exception as exc:
            logger.error("[ResNet50] Pipeline error: %s", exc, exc_info=True)
            result["error"] = str(exc)

        return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run the ResNet50 deepfake pipeline on a single video")
    parser.add_argument("video", help="Path to a video file")
    parser.add_argument("--model", default=BEST_MODEL_PATH_R50)
    args = parser.parse_args()

    pipeline = DeepfakePipelineResNet50(model_path=args.model)
    out = pipeline.run(args.video, is_bytes=False)

    # Strip large image arrays before printing a concise console summary.
    summary = {k: v for k, v in out.items()
               if k not in {"frames_rgb", "face_crops_rgb", "aligned_display", "flow_rgb"}}
    print(json.dumps(summary, indent=2, default=str))
