"""
multi_model_inference.py
========================
Unified, memory-safe multi-model inference loader for DeepGuard AI 2.0.
Supports:
  - ResNet18 — Hyperparameter Optimized (512-D, Trial 24)
  - ResNet50 — Hyperparameter Optimized (2048-D, Trial 21)
  - EfficientNet-B0 — Hyperparameter Optimized (1280-D, Optuna Best)
  - ResNet18 — Baseline (512-D)
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any, List
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "EfficientNet-B0 — Hyperparameter Optimized": {
        "short_name": "EfficientNet-B0",
        "trial_id": "Optuna Best Trial",
        "backbone": "EfficientNet-B0",
        "feature_dim": 1280,
        "checkpoint": REPO_ROOT / "EfficientNet" / "best_efficientnet_trial_best.pth",
        "eval_metrics": {
            "Accuracy": "68.33%",
            "Precision": "81.05%",
            "Recall": "50.00%",
            "F1-score": "61.85%",
            "ROC-AUC": "77.08%",
        },
        "eval_note": "Final 300-video test evaluation",
    },
    "ResNet18 — Hyperparameter Optimized": {
        "short_name": "ResNet18 (Trial 24)",
        "trial_id": "Trial 24",
        "backbone": "ResNet18",
        "feature_dim": 512,
        "checkpoint": BASE_DIR / "resnet18_trial24_best.pth",
        "eval_metrics": {
            "Accuracy": "64.33%",
            "Precision": "78.31%",
            "Recall": "42.21%",
            "F1-score": "54.85%",
            "ROC-AUC": "75.04%",
        },
        "eval_note": "Final 300-video test evaluation",
    },
    "ResNet50 — Hyperparameter Optimized": {
        "short_name": "ResNet50 (Trial 21)",
        "trial_id": "Trial 21",
        "backbone": "ResNet50",
        "feature_dim": 2048,
        "checkpoint": REPO_ROOT / "ResNet50" / "results_resnet50" / "best_model.pth",
        "eval_metrics": {
            "Val Accuracy": "62.33%",
            "Val Balanced Acc": "62.32%",
        },
        "eval_note": "Optuna validation (Trial 21, Epoch 10)",
    },
    "ResNet18 — Baseline": {
        "short_name": "ResNet18 Baseline",
        "trial_id": "Baseline",
        "backbone": "ResNet18",
        "feature_dim": 512,
        "checkpoint": BASE_DIR / "best_lstm_model.pth",
        "eval_metrics": {},
        "eval_note": "Original baseline model",
    },
}


@st.cache_resource(show_spinner=False)
def load_pipeline_for_model(model_key: str):
    """Load and cache only the requested model pipeline on CPU."""
    import torch
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    cfg = MODEL_CONFIGS[model_key]
    ckpt_path = cfg["checkpoint"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if model_key == "ResNet18 — Baseline":
        from lstm_inference import DeepfakePipeline
        return DeepfakePipeline(str(ckpt_path))

    if model_key == "ResNet18 — Hyperparameter Optimized":
        from resnet18_inference import DeepfakePipelineResNet18
        return DeepfakePipelineResNet18(model_path=str(ckpt_path))

    if model_key == "ResNet50 — Hyperparameter Optimized":
        r50_dir = str(REPO_ROOT / "ResNet50")
        if r50_dir not in sys.path:
            sys.path.insert(0, r50_dir)
        from resnet50_inference import DeepfakePipelineResNet50
        return DeepfakePipelineResNet50(model_path=str(ckpt_path))

    if model_key == "EfficientNet-B0 — Hyperparameter Optimized":
        eff_dir = str(REPO_ROOT / "EfficientNet")
        if eff_dir not in sys.path:
            sys.path.insert(0, eff_dir)
        from efficientnet_inference import EfficientNetExtractor
        from train_efficientnet import load_model_efficientnet as load_eff_model
        return _EfficientNetPipeline(str(ckpt_path), EfficientNetExtractor, load_eff_model)

    raise ValueError(f"Unknown model key: {model_key}")


class _EfficientNetPipeline:
    """CPU inference pipeline for EfficientNet-B0 + BiLSTM + Bahdanau Attention."""

    def __init__(self, model_path: str, extractor_cls, load_fn):
        import torch
        from detect_faces import load_detector
        self.device = torch.device("cpu")
        self.detector = load_detector()
        self.cnn = extractor_cls(device=self.device, freeze=True)
        self.lstm, self.ckpt = load_fn(model_path, device=self.device)
        self.lstm.eval()
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        self.temperature = float(self.ckpt.get("temperature", 1.0))

    def run(self, video_source, is_bytes: bool = False) -> Dict[str, Any]:
        import tempfile, os, torch, numpy as np
        from extract_frames import extract_frames
        from detect_faces import detect_faces
        from face_alignment import align_and_normalise_batch
        from optical_flow import compute_flow_features, compute_anomaly_score

        result: Dict[str, Any] = {
            "prediction": "UNKNOWN",
            "fake_probability": 0.5,
            "real_probability": 0.5,
            "confidence": 0.0,
            "confidence_level": "Low",
            "threshold": self.threshold,
            "frames": [],
            "faces": [],
            "aligned_faces": [],
            "attention_weights": [],
            "flow_summary": {},
            "error": None,
        }
        tmp_path = None
        try:
            if is_bytes:
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                    tf.write(video_source)
                    tmp_path = tf.name
                src = tmp_path
            else:
                src = video_source

            frames = extract_frames(src, 16)
            faces_raw = detect_faces(frames, self.detector)
            aligned, _ = align_and_normalise_batch(faces_raw)
            flow_summary = {}
            feats = self.cnn.extract_batch(list(aligned))  # (16, 1280)

            x = torch.tensor(feats, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits, attn = self.lstm(x)
                probs = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)[0]
                real_p = float(probs[0].item())
                fake_p = float(probs[1].item())

            pred = "FAKE" if fake_p >= self.threshold else "REAL"
            conf = fake_p if pred == "FAKE" else real_p
            clvl = "High" if conf >= 0.75 else ("Medium" if conf >= 0.60 else "Low")

            result.update({
                "prediction": pred,
                "fake_probability": fake_p,
                "real_probability": real_p,
                "confidence": conf,
                "confidence_level": clvl,
                "frames": frames,
                "faces": faces_raw,
                "aligned_faces": aligned,
                "attention_weights": attn[0].cpu().numpy().tolist() if attn is not None else [],
                "flow_summary": flow_summary,
                "cnn_features_shape": list(feats.shape),
            })
        except Exception as exc:
            import traceback as _tb
            result["error"] = f"{exc}\n\n{_tb.format_exc()}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        return result


def run_single_model(model_key: str, video_bytes: bytes) -> Dict[str, Any]:
    """Run inference for a single selected model and attach model metadata."""
    t0 = time.time()
    pipeline = load_pipeline_for_model(model_key)
    res = pipeline.run(video_bytes, is_bytes=True)
    res["inference_time_s"] = round(time.time() - t0, 2)
    res["model_key"] = model_key
    res["trial_id"] = MODEL_CONFIGS[model_key]["trial_id"]
    res["backbone"] = MODEL_CONFIGS[model_key]["backbone"]
    res["feature_dim"] = MODEL_CONFIGS[model_key]["feature_dim"]
    return res


def run_all_three_models(video_bytes: bytes) -> List[Dict[str, Any]]:
    """Run all three hyperparameter-optimized models sequentially."""
    keys = [
        "EfficientNet-B0 — Hyperparameter Optimized",
        "ResNet18 — Hyperparameter Optimized",
        "ResNet50 — Hyperparameter Optimized",
    ]
    results = []
    for k in keys:
        try:
            results.append(run_single_model(k, video_bytes))
        except Exception as exc:
            results.append({
                "model_key": k,
                "trial_id": MODEL_CONFIGS[k]["trial_id"],
                "backbone": MODEL_CONFIGS[k]["backbone"],
                "feature_dim": MODEL_CONFIGS[k]["feature_dim"],
                "prediction": "ERROR",
                "error": str(exc),
                "inference_time_s": 0.0,
            })
    return results


def run_calibrated_ensemble(video_bytes: bytes) -> Dict[str, Any]:
    """
    Validation-calibrated 3-model weighted ensemble:
      0.60 * EfficientNet-B0 + 0.20 * ResNet18 + 0.20 * ResNet50
    Threshold: 0.380 (selected on validation split only).
    Returns INCONCLUSIVE when |P(FAKE) - 0.380| < 0.05.
    """
    results = run_all_three_models(video_bytes)
    by_key = {r["model_key"]: r for r in results if not r.get("error")}
    if len(by_key) < 3:
        return {"prediction": "ERROR", "error": "One or more ensemble models failed to run.", "sub_results": results}

    p_eff = by_key["EfficientNet-B0 — Hyperparameter Optimized"]["fake_probability"]
    p_r18 = by_key["ResNet18 — Hyperparameter Optimized"]["fake_probability"]
    p_r50 = by_key["ResNet50 — Hyperparameter Optimized"]["fake_probability"]

    fake_p = 0.60 * p_eff + 0.20 * p_r18 + 0.20 * p_r50
    real_p = 1.0 - fake_p
    thr = 0.380
    margin = abs(fake_p - thr)

    if margin < 0.05:
        pred = "INCONCLUSIVE"
    else:
        pred = "FAKE" if fake_p >= thr else "REAL"

    return {
        "prediction": pred,
        "fake_probability": float(fake_p),
        "real_probability": float(real_p),
        "confidence": float(max(fake_p, real_p)),
        "threshold": thr,
        "margin": float(margin),
        "sub_results": results,
    }
