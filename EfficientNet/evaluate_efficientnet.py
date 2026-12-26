"""
DeepGuard AI v2 - EfficientNet-B0 Held-Out Test-Set Evaluation
==================================================================
Purpose : Run the trained EfficientNet-B0 + BiLSTM + Bahdanau Attention
          model (best_efficientnet_trial_best.pth) end-to-end on every
          video listed in the OFFICIAL test split (test_videos.json), and
          write a full per-video prediction CSV for auditing, error
          analysis, and reporting. This script NEVER touches train or
          validation videos -- it exclusively evaluates the held-out test
          set that was carved out at feature-extraction / dataset-split
          time. Mirrors evaluate_resnet18.py's structure exactly.

WHY A SEPARATE EVALUATION SCRIPT (RATHER THAN REUSING CACHED FEATURES)
--------------------------------------------------------------------------
train_efficientnet.py's built-in test-set evaluation (inside main())
works on the pre-extracted efficientnet_features.npy array via the fast
DataLoader path -- it never re-runs the raw video pipeline. This script
instead runs the FULL, real inference pipeline (frame extraction -> face
detection -> face alignment -> EfficientNet-B0 -> BiLSTM -> Bahdanau
Attention -> Softmax -> threshold -> verdict) on each ACTUAL test video
file. This is deliberately slower but gives a true end-to-end sanity
check that the full production pipeline (not just the cached-feature
shortcut used during training) reproduces the expected test-set
performance, and it produces per-video artefacts (predicted probability,
confidence, etc.) that the cached-feature path does not expose per named
video.

WHY THE PIPELINE CLASS LIVES IN THIS FILE
--------------------------------------------
evaluate_resnet18.py imports its inference pipeline from a separate
resnet18_inference.py module. That module (and metrics.py, which supplies
compute_metrics/plot_confusion_matrix/plot_roc) were not available to be
reused verbatim for this EfficientNet-B0 script, so their functionality
is reproduced locally below (DeepfakePipelineEfficientNet, and local
metric/plotting helpers with the same dark-themed style and identical
output schema) -- this file does NOT modify or duplicate any other
project file; it only IMPORTS your existing, unmodified stages:
extract_frames.py, detect_faces.py, face_alignment.py,
efficientnet_inference.py (EfficientNetExtractor), and
train_efficientnet.py (DeepfakeLSTMEfficientNet, load_model_efficientnet).

Input   : test_videos.json (the OFFICIAL test split -- see
          train_on_dataset.py, which writes this file as a JSON list of
          {"video_name": ..., "class": "REAL"|"FAKE"} records after the
          70/15/15 train/val/test split). Real/fake video folders
          (videos/real, videos/fake) are searched to resolve each
          video_name to an actual file path.
Output  : evaluation/predictions.csv       (one row per test video)
          evaluation/metrics.csv           (one-row summary metrics)
          evaluation/evaluation_summary.json
          evaluation/confusion_matrix.png
          evaluation/roc_curve.png
          evaluation/classification_report.txt
          evaluation/evaluation.log

Usage:
    python evaluate_efficientnet.py --test-videos test_videos.json --real videos/real --fake videos/fake
"""

import argparse
import csv
import json
import logging
import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Original_Project")
)

# Make Original_Project importable
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    balanced_accuracy_score,
)

# ── Reuse the existing, unmodified upstream pipeline stages ────────────────
from extract_frames import extract_frames, TARGET_FRAMES
from detect_faces import load_detector, detect_faces
from face_alignment import align_face

# ── Reuse the existing, unmodified EfficientNet-B0 feature extractor ───────
from efficientnet_inference import EfficientNetExtractor

# ── Reuse the existing, unmodified BiLSTM+Attention model & loader ─────────
from train_efficientnet import (
    DeepfakeLSTMEfficientNet, load_model_efficientnet, MODEL_PATH,
)

EVAL_DIR = Path("evaluation")
EVAL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TEST_VIDEOS_JSON = "test_videos.json"
DEFAULT_PREDICTIONS_CSV = EVAL_DIR / "predictions.csv"
DEFAULT_SUMMARY_JSON = EVAL_DIR / "evaluation_summary.json"
DEFAULT_CONFUSION_MATRIX_PNG = EVAL_DIR / "confusion_matrix.png"
DEFAULT_ROC_CURVE_PNG = EVAL_DIR / "roc_curve.png"
DEFAULT_CLASSIFICATION_REPORT_TXT = EVAL_DIR / "classification_report.txt"
DEFAULT_METRICS_CSV = EVAL_DIR / "metrics.csv"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(EVAL_DIR / "evaluation.log"),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# END-TO-END INFERENCE PIPELINE (EfficientNet-B0 counterpart of
# resnet18_inference.DeepfakePipelineResNet18)
# ─────────────────────────────────────────────────────────────────────────────

class DeepfakePipelineEfficientNet:
    """
    Purpose : Full six-stage, end-to-end deepfake-detection pipeline for a
              single video file, built entirely from your existing,
              unmodified stage modules -- the EfficientNet-B0 counterpart
              of resnet18_inference.DeepfakePipelineResNet18.
    Input (constructor):
        model_path (str) -- path to the trained checkpoint (default:
                             train_efficientnet.MODEL_PATH, i.e.
                             best_efficientnet_trial_best.pth).
        device (torch.device, optional) -- inference device.
    Input (run): video_path (str), is_bytes (bool, kept for interface
                 parity with DeepfakePipelineResNet18; raw bytes are not
                 used by this evaluation script, which always passes
                 real file paths).
    Output (run): Dict with keys:
        "prediction"       -- "REAL" | "FAKE"
        "fake_probability" -- float, softmax P(fake)
        "real_probability" -- float, softmax P(real)
        "confidence"       -- float, max(real_probability, fake_probability)
        "error"            -- str, present ONLY if inference failed
    Working : Loads the face detector, the EfficientNet-B0 extractor, and
              the trained BiLSTM+Attention model ONCE at construction time
              (mirrors DeepfakePipelineResNet18's design of owning all
              three sub-components for the lifetime of the pipeline
              object, rather than reloading them per video).
              Stage 1: extract_frames()      -- 16 uniformly sampled frames.
              Stage 2: detect_faces()        -- crop the primary face per frame.
              Stage 3: align_face() per frame -- eye-level rotation + CLAHE.
              Stage 4: EfficientNetExtractor.extract_batch() -- (16, 1280)
                       CNN feature sequence.
              Stage 5+6: DeepfakeLSTMEfficientNet forward pass -- BiLSTM +
                       Bahdanau Attention -> logits (temperature-scaled).
              Stage 7: softmax(logits) -> [P(real), P(fake)].
              Stage 8: apply the SAVED, tuned decision threshold (from the
                       checkpoint -- the same threshold produced by
                       lstm_training._tune_threshold() during training) to
                       P(fake) to reach the final REAL/FAKE verdict.
              Stage 9: package the verdict + probabilities + confidence.
              Per-sample z-score standardisation of the (16, 1280) feature
              sequence is applied before the BiLSTM, exactly matching
              lstm_dataset.DeepfakeDataset's standardise=True behaviour at
              training time -- inference MUST use the same normalisation
              the model was trained on, or predictions will be biased.
    """

    def __init__(self, model_path: str = MODEL_PATH, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading face detector...")
        self.detector = load_detector()

        logger.info("Loading EfficientNet-B0 feature extractor...")
        self.extractor = EfficientNetExtractor(self.device)

        logger.info("Loading EfficientNet-B0 BiLSTM+Attention model from %s...", model_path)
        self.model, self.ckpt = load_model_efficientnet(model_path, device=self.device)
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        logger.info("Pipeline ready. Decision threshold (P(fake) >= threshold -> FAKE): %.4f",
                    self.threshold)

    def _standardise(self, feats: np.ndarray) -> np.ndarray:
        """
        Purpose : Per-sample z-score standardisation, matching
                  lstm_dataset.DeepfakeDataset(standardise=True) exactly.
        Input   : feats (np.ndarray shape (T, F)) -- raw CNN feature sequence
                  for ONE video.
        Output  : np.ndarray shape (T, F), zero-mean unit-variance.
        Working : mu/std computed across the FULL (T*F) sample, not per
                  timestep or per channel -- this is the same
                  whole-sample normalisation used at training time, so
                  inference-time feature scale matches what the BiLSTM was
                  trained on.
        """
        feats = feats.astype(np.float32)
        mu = feats.mean()
        std = feats.std() + 1e-8
        return (feats - mu) / std

    @torch.no_grad()
    def run(self, video_path: str, is_bytes: bool = False) -> Dict:
        """
        Purpose : Run the full nine-stage pipeline on one video file.
        Input   : video_path (str) -- path to a real video file on disk.
                  is_bytes (bool) -- unused (kept for interface parity with
                  DeepfakePipelineResNet18); this evaluation script only
                  ever calls run() with real file paths, never raw bytes.
        Output  : Dict -- see class docstring for the schema.
        Working : Wraps the entire pipeline in try/except so a single
                  corrupt/unreadable video never crashes a full 300-video
                  evaluation run -- errors are returned as
                  {"error": <message>} for the caller to log and skip.
        """
        try:
            # Stage 1: frame extraction (16 uniformly sampled frames).
            frames = extract_frames(video_path, TARGET_FRAMES)

            # Stage 2: face detection + crop (112x112 BGR per frame).
            crops = detect_faces(frames, self.detector)

            # Stage 3: face alignment (eye-level rotation + CLAHE per frame).
            aligned = [align_face(c) for c in crops]

            # Stage 4: EfficientNet-B0 feature extraction -> (16, 1280).
            feats = self.extractor.extract_batch(aligned)

            # Standardise exactly as at training time, then run the BiLSTM.
            feats = self._standardise(feats)
            x = torch.from_numpy(feats).unsqueeze(0).to(self.device)   # (1, T, F)

            # Stage 5+6: BiLSTM + Bahdanau Attention -> temperature-scaled logits.
            logits, _attn_weights = self.model(x)

            # Stage 7: softmax -> [P(real), P(fake)].
            probs = Fnn.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            real_p, fake_p = float(probs[0]), float(probs[1])

            # Stage 8: apply the SAVED, tuned threshold to reach a verdict.
            prediction = "FAKE" if fake_p >= self.threshold else "REAL"

            # Stage 9: package the result.
            confidence = max(real_p, fake_p)
            return {
                "prediction": prediction,
                "fake_probability": fake_p,
                "real_probability": real_p,
                "confidence": confidence,
            }
        except Exception as e:
            logger.warning("Inference failed for %s: %s", video_path, e)
            return {"error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# TEST-SPLIT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_test_videos(path: str) -> List[Dict]:
    """
    Purpose : Load and normalise the OFFICIAL test-set manifest written by
              train_on_dataset.py's 70/15/15 split step.
    Input   : path (str) -- path to test_videos.json.
    Output  : List[Dict], each with keys "video_name" (str) and
              "class" (str, "REAL" or "FAKE").
    Working : train_on_dataset.py saves test_videos.json as a JSON list of
              {"video_name": ..., "class": "REAL"|"FAKE"} records. This
              function accepts that exact schema, and additionally
              tolerates a couple of reasonable variants (a bare list of
              filename strings, or records using "label"/"filename" keys)
              so the script does not silently fail on a slightly
              different, but still test_videos.json-shaped, manifest.
    Raises  : FileNotFoundError if `path` does not exist.
              ValueError if the file cannot be parsed into records.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Official test-set manifest not found: {path}. "
            f"This must be the test_videos.json produced by the 70/15/15 "
            f"split step (train_on_dataset.py) -- train/val videos must "
            f"NEVER be evaluated here.")

    with open(path) as f:
        raw = json.load(f)

    records: List[Dict] = []
    for item in raw:
        if isinstance(item, str):
            records.append({"video_name": item, "class": "UNKNOWN"})
        elif isinstance(item, dict):
            name = item.get("video_name") or item.get("filename") or item.get("video")
            cls = item.get("class") or item.get("label") or "UNKNOWN"
            if name is None:
                raise ValueError(f"Cannot find a video name field in record: {item}")
            if isinstance(cls, (int, np.integer)):
                cls = "FAKE" if int(cls) == 1 else "REAL"
            records.append({"video_name": name, "class": str(cls).upper()})
        else:
            raise ValueError(f"Unsupported record type in {path}: {type(item)}")

    logger.info("Loaded %d OFFICIAL test-set video records from %s", len(records), path)
    return records


def resolve_video_path(video_name: str, search_dirs: List[str]) -> Optional[str]:
    """
    Purpose : Resolve a bare video filename (as stored in test_videos.json)
              to an actual file path by searching the provided directories.
    Input   : video_name (str) -- e.g. "video_0123.mp4".
              search_dirs (List[str]) -- candidate root folders to search
              recursively (typically --real and --fake, e.g. videos/real
              and videos/fake).
    Output  : str path to the video file, or None if not found in any of
              the provided directories.
    Working : If video_name is already an existing path, it is returned
              as-is without searching. Otherwise every search_dirs entry
              is scanned recursively (rglob) for a file whose name matches
              exactly, with a stem-based fallback for extension mismatches.
    """
    if os.path.exists(video_name):
        return video_name

    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for candidate in Path(d).rglob(video_name):
            return str(candidate)
        stem = Path(video_name).stem
        for candidate in Path(d).rglob(f"{stem}.*"):
            if candidate.suffix.lower() in VIDEO_EXTS:
                return str(candidate)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_test_set(
    test_records: List[Dict],
    pipeline: DeepfakePipelineEfficientNet,
    search_dirs: List[str],
) -> List[Dict]:
    """
    Purpose : Run full end-to-end inference on every OFFICIAL test-set
              video and collect one result row per video.
    Input   : test_records (List[Dict]) from load_test_videos().
              pipeline (DeepfakePipelineEfficientNet) -- pre-loaded
              inference pipeline.
              search_dirs (List[str]) -- folders to resolve video_name -> path.
    Output  : List[Dict], one row per video, with keys: video_name,
              true_label, predicted_label, prediction_probability,
              confidence, correct_or_wrong. Videos whose file could not be
              located, or that raised an error during inference, are
              still included with an "ERROR" predicted_label so the CSV
              accounts for every listed test video (nothing is silently
              dropped -- if there are 300 test videos, predictions.csv
              has exactly 300 rows).
    Working : For each record:
              1. Resolve the actual video file path.
              2. Run pipeline.run(path) -- the full, nine-stage
                 EfficientNet-B0 inference pipeline.
              3. prediction_probability is the model's raw probability for
                 the PREDICTED class (fake_probability if predicted FAKE,
                 real_probability if predicted REAL) -- i.e. exactly the
                 score that was thresholded to reach the verdict.
              4. confidence is the pipeline's own confidence score
                 (max(real_p, fake_p)).
              5. correct_or_wrong compares predicted_label to true_label
                 (reported as "UNKNOWN" if the manifest's class was not
                 resolvable to REAL/FAKE).
    """
    results: List[Dict] = []
    n_correct, n_wrong, n_errors = 0, 0, 0

    for i, rec in enumerate(test_records, start=1):
        video_name = rec["video_name"]
        true_label = rec["class"]   # "REAL" | "FAKE" | "UNKNOWN"

        video_path = resolve_video_path(video_name, search_dirs)
        if video_path is None:
            logger.warning("[%d/%d] Could not locate video file for '%s' -- SKIPPING inference.",
                           i, len(test_records), video_name)
            results.append({
                "video_name": video_name,
                "true_label": true_label,
                "predicted_label": "ERROR",
                "prediction_probability": "",
                "confidence": "",
                "correct_or_wrong": "ERROR",
            })
            n_errors += 1
            continue

        out = pipeline.run(video_path, is_bytes=False)

        if out.get("error"):
            logger.warning("[%d/%d] Inference error on '%s': %s",
                           i, len(test_records), video_name, out["error"])
            results.append({
                "video_name": video_name,
                "true_label": true_label,
                "predicted_label": "ERROR",
                "prediction_probability": "",
                "confidence": "",
                "correct_or_wrong": "ERROR",
            })
            n_errors += 1
            continue

        predicted_label = out["prediction"]
        fake_p = out["fake_probability"]
        real_p = out["real_probability"]
        confidence = out["confidence"]

        prediction_probability = fake_p if predicted_label == "FAKE" else real_p

        if true_label in ("REAL", "FAKE"):
            correct = (predicted_label == true_label)
            correct_or_wrong = "CORRECT" if correct else "WRONG"
            n_correct += int(correct)
            n_wrong += int(not correct)
        else:
            correct_or_wrong = "UNKNOWN"

        results.append({
            "video_name": video_name,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "prediction_probability": round(float(prediction_probability), 6),
            "confidence": round(float(confidence), 6),
            "correct_or_wrong": correct_or_wrong,
        })

        if i % 25 == 0 or i == len(test_records):
            logger.info("Progress: %d/%d videos evaluated (correct=%d wrong=%d errors=%d)",
                        i, len(test_records), n_correct, n_wrong, n_errors)

    logger.info("Evaluation complete: %d correct | %d wrong | %d errors | %d total",
                n_correct, n_wrong, n_errors, len(test_records))
    return results


def save_predictions_csv(results: List[Dict], path=DEFAULT_PREDICTIONS_CSV) -> None:
    """
    Purpose : Write the required per-video predictions CSV.
    Input   : results (List[Dict]) from evaluate_test_set(). path -- output
              CSV path (default: evaluation/predictions.csv).
    Output  : None -- writes `path` to disk with EXACTLY the required
              columns: video_name, true_label, predicted_label,
              prediction_probability, confidence, correct_or_wrong.
              One row per test video -- e.g. 300 test videos -> 300 rows.
    """
    cols = ["video_name", "true_label", "predicted_label",
            "prediction_probability", "confidence", "correct_or_wrong"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    logger.info("Saved %s (%d rows)", path, len(results))


# ─────────────────────────────────────────────────────────────────────────────
# METRICS (local equivalents of metrics.compute_metrics / plot_confusion_matrix
# / plot_roc, since metrics.py was not available to import unmodified)
# ─────────────────────────────────────────────────────────────────────────────

def compute_full_metrics(results: List[Dict]) -> Dict:
    """
    Purpose : Compute the COMPLETE evaluation metric set -- Accuracy,
              Balanced Accuracy, Precision, Recall, F1, ROC-AUC, Confusion
              Matrix (TP/TN/FP/FN), classification report text, and ROC
              curve arrays -- from the per-video prediction rows.
    Input   : results (List[Dict]) from evaluate_test_set(), each row
              containing true_label ("REAL"/"FAKE"/"UNKNOWN"),
              predicted_label ("REAL"/"FAKE"/"ERROR"), prediction_probability
              (probability of the PREDICTED class), and confidence.
    Output  : Dict with keys: accuracy, balanced_accuracy, precision, recall,
              f1, roc_auc, confusion_matrix (2x2 np.ndarray, rows/cols
              ordered [REAL, FAKE] i.e. sklearn labels=[0,1]),
              classification_report (str), fpr, tpr (np.ndarray, for the
              ROC plot), n_real, n_fake, n_evaluable, n_errors.
    Working : 1. Filters to "evaluable" rows only -- true_label must be a
                 known REAL/FAKE ground truth AND predicted_label must be
                 a valid REAL/FAKE verdict (rows with missing files or
                 inference errors are excluded from every metric, exactly
                 as summarised separately by n_errors).
              2. Reconstructs each video's FULL two-class probability
                 vector [P(real), P(fake)] from the CSV's single
                 prediction_probability column: since this is a binary
                 softmax, P(real) + P(fake) == 1, so whichever probability
                 was NOT the predicted-class probability is recovered as
                 (1 - prediction_probability).
              3. Uses scikit-learn to compute accuracy, precision, recall,
                 f1, roc_auc, confusion_matrix, classification_report --
                 the same metric definitions used throughout this project.
              4. Adds balanced_accuracy_score -- the average of per-class
                 recall (TPR and TNR), making it robust to REAL/FAKE class
                 imbalance in the test set, unlike raw accuracy.
    """
    evaluable = [r for r in results
                if r["true_label"] in ("REAL", "FAKE")
                and r["predicted_label"] in ("REAL", "FAKE")]
    n_errors = len(results) - len(evaluable)

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[List[float]] = []   # [P(real), P(fake)] per video

    for r in evaluable:
        true_i = 1 if r["true_label"] == "FAKE" else 0
        pred_i = 1 if r["predicted_label"] == "FAKE" else 0
        pred_prob = float(r["prediction_probability"])

        if pred_i == 1:   # predicted FAKE -> pred_prob IS P(fake)
            fake_p = pred_prob
            real_p = 1.0 - pred_prob
        else:             # predicted REAL -> pred_prob IS P(real)
            real_p = pred_prob
            fake_p = 1.0 - pred_prob

        y_true.append(true_i)
        y_pred.append(pred_i)
        y_prob.append([real_p, fake_p])

    n_real = sum(1 for t in y_true if t == 0)
    n_fake = sum(1 for t in y_true if t == 1)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    fake_probs = np.array([p[1] for p in y_prob])

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr)) if y_true else 0.0
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr)) if y_true else 0.0
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0)) if y_true else 0.0
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0)) if y_true else 0.0
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0)) if y_true else 0.0

    roc_auc = None
    fpr, tpr = np.array([]), np.array([])
    if y_true and len(np.unique(y_true_arr)) == 2:
        roc_auc = float(roc_auc_score(y_true_arr, fake_probs))
        fpr, tpr, _ = roc_curve(y_true_arr, fake_probs)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]) if y_true else np.zeros((2, 2), dtype=int)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])

    report_txt = classification_report(
        y_true_arr, y_pred_arr, labels=[0, 1], target_names=["REAL", "FAKE"],
        zero_division=0) if y_true else "No evaluable videos."

    return {
        "accuracy": accuracy,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report_txt,
        "fpr": fpr,
        "tpr": tpr,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "n_real": n_real, "n_fake": n_fake,
        "n_evaluable": len(evaluable),
        "n_errors": n_errors,
    }


def save_confusion_matrix_png(m: Dict, path=DEFAULT_CONFUSION_MATRIX_PNG) -> None:
    """
    Purpose : Save the confusion-matrix heatmap as confusion_matrix.png.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk. Dark-themed TN/FP/FN/TP
              heatmap, consistent with the visual style used elsewhere in
              DeepGuard AI's dashboards.
    """
    cm = m["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.5, 5), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    im = ax.imshow(cm, cmap="mako" if "mako" in plt.colormaps() else "Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                   color="white", fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["REAL", "FAKE"], color="white")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["REAL", "FAKE"], color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.set_title("EfficientNet-B0 -- Confusion Matrix", color="white")
    ax.tick_params(colors="white")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved %s", path)


def save_roc_curve_png(m: Dict, path=DEFAULT_ROC_CURVE_PNG) -> None:
    """
    Purpose : Save the ROC curve (with AUC annotation) as roc_curve.png.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk. Skips gracefully (with a
              warning) if ROC could not be computed (e.g. only one class
              present in the evaluable test videos).
    """
    if m.get("roc_auc") is None or len(m.get("fpr", [])) == 0:
        logger.warning("ROC curve could not be computed (missing scores or "
                       "single-class test set) -- skipping roc_curve.png")
        return
    fig, ax = plt.subplots(figsize=(6, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    ax.plot(m["fpr"], m["tpr"], color="#00d4ff", linewidth=2.5,
           label=f"EfficientNet-B0 (AUC = {m['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title("EfficientNet-B0 -- ROC Curve", color="white")
    ax.legend(facecolor="#1c1f26", edgecolor="none", labelcolor="white")
    ax.tick_params(colors="white")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved %s", path)


def save_classification_report_txt(m: Dict, path=DEFAULT_CLASSIFICATION_REPORT_TXT) -> None:
    """
    Purpose : Save the full sklearn classification_report text (per-class
              precision/recall/f1/support for REAL and FAKE) as plain text.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk.
    """
    header = (
        "DeepGuard AI v2 - EfficientNet-B0 -- Classification Report\n"
        "=" * 70 + "\n"
        f"Evaluable videos : {m['n_evaluable']}  "
        f"(REAL={m['n_real']}, FAKE={m['n_fake']}, errors/missing={m['n_errors']})\n"
        "=" * 70 + "\n\n"
    )
    with open(path, "w") as f:
        f.write(header)
        f.write(m["classification_report"])
        f.write("\n")
    logger.info("Saved %s", path)


def save_metrics_csv(m: Dict, path=DEFAULT_METRICS_CSV) -> None:
    """
    Purpose : Save a single-row, spreadsheet-friendly CSV containing
              EXACTLY: Accuracy, Balanced Accuracy, Precision, Recall,
              F1 Score, ROC-AUC, TP, TN, FP, FN, Number of REAL videos,
              Number of FAKE videos.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk as metrics.csv.
    """
    fieldnames = [
        "Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1 Score",
        "ROC-AUC", "TP", "TN", "FP", "FN",
        "Number of REAL videos", "Number of FAKE videos",
    ]
    row = {
        "Accuracy": m["accuracy"],
        "Balanced Accuracy": m["balanced_accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1 Score": m["f1"],
        "ROC-AUC": m.get("roc_auc"),
        "TP": m["tp"],
        "TN": m["tn"],
        "FP": m["fp"],
        "FN": m["fn"],
        "Number of REAL videos": m["n_real"],
        "Number of FAKE videos": m["n_fake"],
    }
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    logger.info("Saved %s", path)


def save_evaluation_summary(m: Dict, path=DEFAULT_SUMMARY_JSON, elapsed: float = 0.0) -> None:
    """
    Purpose : Save evaluation_summary.json storing all metrics using
              EXACTLY these keys: Accuracy, Balanced Accuracy, Precision,
              Recall, F1 Score, ROC-AUC, Confusion Matrix, TP, TN, FP, FN,
              Number of REAL videos, Number of FAKE videos.
    Input   : m (Dict) from compute_full_metrics(). path (str).
              elapsed (float, total evaluation wall-clock seconds -- logged,
              not written into the JSON, to keep the key set exact).
    Output  : None -- writes `path` to disk.
    Working : "Confusion Matrix" is stored as a 2x2 nested list ordered
              [[TN, FP], [FN, TP]] (sklearn's labels=[0,1] convention, row=
              true class, col=predicted class), matching confusion_matrix.png.
    """
    summary = {
        "Accuracy": m["accuracy"],
        "Balanced Accuracy": m["balanced_accuracy"],
        "Precision": m["precision"],
        "Recall": m["recall"],
        "F1 Score": m["f1"],
        "ROC-AUC": m.get("roc_auc"),
        "Confusion Matrix": [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
        "TP": m["tp"],
        "TN": m["tn"],
        "FP": m["fp"],
        "FN": m["fn"],
        "Number of REAL videos": m["n_real"],
        "Number of FAKE videos": m["n_fake"],
    }
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved %s", path)
    logger.info(
        "SUMMARY: accuracy=%.4f bal_acc=%.4f precision=%.4f recall=%.4f "
        "f1=%.4f roc_auc=%s (n=%d, errors=%d, elapsed=%.1fs)",
        m["accuracy"], m["balanced_accuracy"], m["precision"], m["recall"],
        m["f1"], f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A",
        m["n_evaluable"], m["n_errors"], elapsed)


def print_report(m: Dict) -> None:
    """
    Purpose : Print a clean, human-readable evaluation report to the
              terminal, as required.
    Input   : m (Dict) from compute_full_metrics().
    Output  : None -- prints to stdout.
    """
    roc_str = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
    print("\n" + "=" * 38)
    print("EfficientNet-B0 Evaluation")
    print("=" * 38 + "\n")
    print(f"Accuracy:           {m['accuracy']:.4f}")
    print(f"Balanced Accuracy:  {m['balanced_accuracy']:.4f}")
    print(f"Precision:          {m['precision']:.4f}")
    print(f"Recall:             {m['recall']:.4f}")
    print(f"F1 Score:           {m['f1']:.4f}")
    print(f"ROC-AUC:            {roc_str}\n")
    print(f"TP: {m['tp']}")
    print(f"TN: {m['tn']}")
    print(f"FP: {m['fp']}")
    print(f"FN: {m['fn']}\n")
    print(f"REAL Videos: {m['n_real']}")
    print(f"FAKE Videos: {m['n_fake']}\n")
    print("Prediction CSV saved.")
    print("Metrics CSV saved.")
    print("Evaluation completed successfully.\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Purpose : CLI entry point. Loads the OFFICIAL test_videos.json
              manifest, loads best_efficientnet_trial_best.pth via
              DeepfakePipelineEfficientNet, runs full end-to-end inference
              on every listed test video, and writes
              evaluation/predictions.csv plus the full metric suite.
    Usage   : python evaluate_efficientnet.py --test-videos test_videos.json --real videos/real --fake videos/fake
    Arguments:
        --test-videos  Path to the OFFICIAL test-set manifest (default:
                        test_videos.json). NEVER pass a train/val manifest here.
        --real          Folder to search for REAL video files (recursive).
        --fake          Folder to search for FAKE video files (recursive).
        --model         Path to the trained checkpoint (default:
                        best_efficientnet_trial_best.pth).
        --out           Output CSV path (default: evaluation/predictions.csv).
    Return values : None. Writes evaluation/predictions.csv,
                    evaluation/metrics.csv, evaluation/evaluation_summary.json,
                    evaluation/confusion_matrix.png, evaluation/roc_curve.png,
                    evaluation/classification_report.txt, and
                    evaluation/evaluation.log.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the EfficientNet-B0 BiLSTM model on the "
                    "OFFICIAL held-out test_videos.json split")
    parser.add_argument("--test-videos", default=DEFAULT_TEST_VIDEOS_JSON,
                        help="Path to the OFFICIAL test-set manifest (test videos ONLY)")
    parser.add_argument("--real", default="videos/real",
                        help="Folder to search recursively for REAL video files")
    parser.add_argument("--fake", default="videos/fake",
                        help="Folder to search recursively for FAKE video files")
    parser.add_argument("--model", default=MODEL_PATH,
                        help="Path to the trained checkpoint to evaluate")
    parser.add_argument("--out", default=str(DEFAULT_PREDICTIONS_CSV),
                        help="Output path for predictions.csv")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("EFFICIENTNET-B0 -- OFFICIAL TEST-SET EVALUATION")
    logger.info("Test manifest : %s", args.test_videos)
    logger.info("Model         : %s", args.model)
    logger.info("=" * 70)

    # ── Load the OFFICIAL test split ONLY -- never train/val videos ───────
    test_records = load_test_videos(args.test_videos)

    # ── Load the trained model via the end-to-end inference pipeline ──────
    # (owns the face detector, the EfficientNet-B0 extractor, and the
    # BiLSTM -- all loaded exactly once). The model is only ever loaded
    # read-only for inference -- never modified by this script.
    pipeline = DeepfakePipelineEfficientNet(model_path=args.model)

    t0 = time.time()
    results = evaluate_test_set(test_records, pipeline, search_dirs=[args.real, args.fake])
    elapsed = time.time() - t0

    # ── Required per-video CSV (exact schema, one row per test video) ─────
    save_predictions_csv(results, args.out)

    # ── Full metric suite computed once and reused across every output ────
    m = compute_full_metrics(results)
    save_evaluation_summary(m, DEFAULT_SUMMARY_JSON, elapsed)
    save_confusion_matrix_png(m, DEFAULT_CONFUSION_MATRIX_PNG)
    save_roc_curve_png(m, DEFAULT_ROC_CURVE_PNG)
    save_classification_report_txt(m, DEFAULT_CLASSIFICATION_REPORT_TXT)
    save_metrics_csv(m, DEFAULT_METRICS_CSV)

    print_report(m)

    logger.info("=" * 70)
    logger.info("EVALUATION COMPLETE in %.1fs", elapsed)
    logger.info("Predictions CSV : %s", args.out)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
