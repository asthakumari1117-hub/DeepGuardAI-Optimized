
"""
DeepGuard AI v2 - ResNet18 Held-Out Test-Set Evaluation
==========================================================
Purpose : Run the trained Trial-24 ResNet18 BiLSTM model
          (resnet18_trial24_best.pth) end-to-end on every video listed in
          the OFFICIAL test split (test_videos.json), and write a full
          per-video prediction CSV for auditing, error analysis, and
          reporting. This script NEVER touches train or validation videos
          -- it exclusively evaluates the held-out test set that was
          carved out at feature-extraction / dataset-split time.

WHY A SEPARATE EVALUATION SCRIPT (RATHER THAN REUSING CACHED FEATURES)
--------------------------------------------------------------------------
train_resnet18.py's built-in test-set evaluation (inside main()) works on
the pre-extracted resnet18_features.npy array via the fast DataLoader path
-- it never re-runs the raw video pipeline. This script instead runs the
FULL, real inference pipeline (frame extraction -> face detection ->
alignment -> optical flow -> ResNet18 -> BiLSTM) on each ACTUAL test video
file, by reusing resnet18_inference.DeepfakePipelineResNet18 UNCHANGED.
This is deliberately slower but gives a true end-to-end sanity check that
the full production pipeline (not just the cached-feature shortcut used
during training) reproduces the expected test-set performance, and it
produces per-video artefacts (predicted probability, confidence, etc.)
that the cached-feature path does not expose per named video.

Input   : test_videos.json (the OFFICIAL test split -- see
          train_on_dataset.py, which writes this file as a JSON list of
          {"video_name": ..., "class": "REAL"|"FAKE"} records after the
          70/15/15 train/val/test split). Real/fake video folders are
          searched to resolve each video_name to an actual file path.
Output  : evaluation/predictions.csv with columns:
              video_name, true_label, predicted_label,
              prediction_probability, confidence, correct_or_wrong
          evaluation/evaluation_summary.json (Accuracy, Balanced Accuracy,
              Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix,
              TP, TN, FP, FN, Number of REAL videos, Number of FAKE videos)
          evaluation/confusion_matrix.png (dark-themed heatmap, reusing
              metrics.plot_confusion_matrix() unchanged)
          evaluation/roc_curve.png (reusing metrics.plot_roc() unchanged)
          evaluation/classification_report.txt (sklearn per-class report)
          evaluation/metrics.csv (single-row, spreadsheet-friendly metrics)
          evaluation/evaluation.log (full run log)
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score

# ── Reuse the existing, unmodified end-to-end inference pipeline ───────────
from resnet18_inference import DeepfakePipelineResNet18
from train_resnet18 import TRIAL24_MODEL_PATH

# ── Reuse the existing, unmodified metrics/plotting module ─────────────────
# compute_metrics() already implements accuracy/precision/recall/f1/roc_auc/
# confusion_matrix/classification_report exactly as used throughout the rest
# of this project's dashboard; plot_confusion_matrix()/plot_roc() give the
# SAME dark-themed visual style as every other chart in DeepGuard AI, so
# evaluation/confusion_matrix.png and evaluation/roc_curve.png look
# consistent with the rest of the product instead of introducing a new,
# one-off plotting style.
from metrics import compute_metrics, plot_confusion_matrix, plot_roc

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
              {"video_name": ..., "class": "REAL"|"FAKE"} records (see its
              STEP 1 numpy object-array -> .tolist() -> json.dump). This
              function accepts that exact schema, and additionally tolerates
              a couple of reasonable variants (a bare list of filename
              strings, or records using "label"/"filename" keys) so the
              script does not silently fail on a slightly different, but
              still test_videos.json-shaped, manifest.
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
            # Bare filename list -- class unknown, filled in as "UNKNOWN".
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
              recursively (typically --real and --fake).
    Output  : str absolute/relative path to the video file, or None if not found
              in any of the provided directories.
    Working : If video_name is already an existing path (absolute or
              relative to CWD), it is returned as-is without searching.
              Otherwise every search_dirs entry is scanned recursively
              (rglob) for a file whose name matches exactly.
    """
    if os.path.exists(video_name):
        return video_name

    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for candidate in Path(d).rglob(video_name):
            return str(candidate)
        # Fallback: match by stem in case of extension mismatches recorded
        # in the manifest (e.g. manifest says .mp4 but file is .mkv, etc.)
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
    pipeline: DeepfakePipelineResNet18,
    search_dirs: List[str],
) -> List[Dict]:
    """
    Purpose : Run full end-to-end inference on every OFFICIAL test-set video
              and collect one result row per video.
    Input   : test_records (List[Dict]) from load_test_videos().
              pipeline (DeepfakePipelineResNet18) -- pre-loaded inference
              pipeline (Part 3 of the ResNet18 pipeline, UNCHANGED).
              search_dirs (List[str]) -- folders to resolve video_name -> path.
    Output  : List[Dict], one row per video, with keys:
              video_name, true_label, predicted_label,
              prediction_probability, confidence, correct_or_wrong.
              Videos whose file could not be located, or that raised an
              error during inference, are still included with an "ERROR"
              predicted_label so the CSV accounts for every listed test
              video (nothing is silently dropped).
    Working : For each record:
              1. Resolve the actual video file path.
              2. Run pipeline.run(path) -- the full, UNCHANGED six-stage
                 ResNet18 inference pipeline.
              3. prediction_probability is the model's raw probability for
                 the PREDICTED class (fake_probability if predicted FAKE,
                 real_probability if predicted REAL) -- i.e. exactly the
                 score that was thresholded to reach the verdict.
              4. confidence is pipeline's own confidence score
                 (max(real_p, fake_p)), which for a binary softmax equals
                 prediction_probability by construction, but is reported
                 as its own column since it is the pipeline's official
                 confidence metric (and would diverge from
                 prediction_probability for a >2-class extension).
              5. correct_or_wrong compares predicted_label to true_label
                 (skipped / reported as "UNKNOWN" if the manifest's class
                 was not resolvable to REAL/FAKE).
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

        predicted_label = out["prediction"]   # "REAL" | "FAKE"
        fake_p = out["fake_probability"]
        real_p = out["real_probability"]
        confidence = out["confidence"]

        # Probability assigned to the PREDICTED class -- the exact score
        # that was compared against the decision threshold.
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


def save_predictions_csv(results: List[Dict], path: str = DEFAULT_PREDICTIONS_CSV) -> None:
    """
    Purpose : Write the required per-video predictions CSV.
    Input   : results (List[Dict]) from evaluate_test_set().
              path (str) -- output CSV path (default: evaluation/predictions.csv).
    Output  : None -- writes `path` to disk with EXACTLY the required columns:
              video_name, true_label, predicted_label,
              prediction_probability, confidence, correct_or_wrong.
    """
    cols = ["video_name", "true_label", "predicted_label",
            "prediction_probability", "confidence", "correct_or_wrong"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    logger.info("Saved %s (%d rows)", path, len(results))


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
              classification_report (str), fpr, tpr (np.ndarray, for the ROC
              plot), n_real, n_fake, n_evaluable, n_errors.
    Working : 1. Filters to "evaluable" rows only -- true_label must be a
                 known REAL/FAKE ground truth AND predicted_label must be a
                 valid REAL/FAKE verdict (rows with missing files or
                 inference errors are excluded from every metric, exactly
                 as summarised separately by n_errors).
              2. Reconstructs each video's FULL two-class probability vector
                 [P(real), P(fake)] from the CSV's single
                 prediction_probability column: since this is a binary
                 softmax, P(real) + P(fake) == 1, so whichever probability
                 was NOT the predicted-class probability is recovered as
                 (1 - prediction_probability).
              3. Calls metrics.compute_metrics() -- REUSED UNCHANGED from
                 the rest of this project -- to get accuracy, precision,
                 recall, f1, roc_auc, confusion_matrix, classification_report,
                 fpr, tpr in one call, guaranteeing these numbers are
                 computed with the exact same logic used everywhere else in
                 DeepGuard AI.
              4. Adds balanced_accuracy_score (sklearn) since
                 metrics.compute_metrics() does not compute it -- balanced
                 accuracy is the average of per-class recall (TPR and TNR),
                 making it robust to REAL/FAKE class imbalance in the test
                 set, unlike raw accuracy.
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

        # Reconstruct the full [P(real), P(fake)] vector from the single
        # predicted-class probability stored in the CSV (binary softmax
        # sums to 1, so the other class's probability is the complement).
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

    # ── Reused, unmodified project metrics function ─────────────────────
    m = compute_metrics(y_true, y_pred, y_prob)

    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if y_true else 0.0

    cm = m["confusion_matrix"]   # sklearn labels=[0,1] -> [[TN, FP], [FN, TP]]
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])

    m["balanced_accuracy"] = bal_acc
    m["tp"] = tp
    m["tn"] = tn
    m["fp"] = fp
    m["fn"] = fn
    m["n_real"] = n_real
    m["n_fake"] = n_fake
    m["n_evaluable"] = len(evaluable)
    m["n_errors"] = n_errors
    return m


def save_confusion_matrix_png(m: Dict, path: str = DEFAULT_CONFUSION_MATRIX_PNG) -> None:
    """
    Purpose : Save the confusion-matrix heatmap as confusion_matrix.png.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk.
    Working : Reuses metrics.plot_confusion_matrix() UNCHANGED (same
              dark-themed TN/FP/FN/TP heatmap used across the whole project).
    """
    fig = plot_confusion_matrix(m["confusion_matrix"])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Saved %s", path)


def save_roc_curve_png(m: Dict, path: str = DEFAULT_ROC_CURVE_PNG) -> None:
    """
    Purpose : Save the ROC curve (with AUC annotation) as roc_curve.png.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk. Skips gracefully (with a
              warning) if ROC could not be computed (e.g. only one class
              present in the evaluable test videos).
    Working : Reuses metrics.plot_roc() UNCHANGED (same dark-themed ROC
              style used across the whole project).
    """
    if m.get("roc_auc") is None or len(m.get("fpr", [])) == 0:
        logger.warning("ROC curve could not be computed (missing scores or "
                       "single-class test set) -- skipping roc_curve.png")
        return
    fig = plot_roc(m["fpr"], m["tpr"], m["roc_auc"])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Saved %s", path)


def save_classification_report_txt(m: Dict, path: str = DEFAULT_CLASSIFICATION_REPORT_TXT) -> None:
    """
    Purpose : Save the full sklearn classification_report text (per-class
              precision/recall/f1/support for REAL and FAKE) as a plain
              text file.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk.
    """
    header = (
        "DeepGuard AI v2 - ResNet18 Trial-24 -- Classification Report\n"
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


def save_metrics_csv(m: Dict, path: str = DEFAULT_METRICS_CSV) -> None:
    """
    Purpose : Save a single-row, spreadsheet-friendly CSV of every top-line
              metric -- Accuracy, Balanced Accuracy, Precision, Recall,
              F1 Score, ROC-AUC, TP, TN, FP, FN, REAL/FAKE counts.
    Input   : m (Dict) from compute_full_metrics(). path (str).
    Output  : None -- writes `path` to disk as metrics.csv.
    """
    fieldnames = [
        "Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1 Score",
        "ROC-AUC", "TP", "TN", "FP", "FN",
        "Number of REAL videos", "Number of FAKE videos",
        "Evaluable Videos", "Errors or Missing Files",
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
        "Evaluable Videos": m["n_evaluable"],
        "Errors or Missing Files": m["n_errors"],
    }
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
    logger.info("Saved %s", path)


def save_evaluation_summary(m: Dict, path: str = DEFAULT_SUMMARY_JSON,
                            elapsed: float = 0.0) -> None:
    """
    Purpose : Save the complete evaluation_summary.json with EXACTLY the
              required keys: Accuracy, Balanced Accuracy, Precision, Recall,
              F1 Score, ROC-AUC, Confusion Matrix, TP, TN, FP, FN,
              Number of REAL videos, Number of FAKE videos.
    Input   : m (Dict) from compute_full_metrics(). path (str).
              elapsed (float, total evaluation wall-clock seconds).
    Output  : None -- writes `path` to disk.
    Working : "Confusion Matrix" is stored as a 2x2 nested list ordered
              [[TN, FP], [FN, TP]] (sklearn's labels=[0,1] convention, row=
              true class, col=predicted class), matching confusion_matrix.png.
    """
    summary = {
        "model_path": TRIAL24_MODEL_PATH,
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
        "evaluable_videos": m["n_evaluable"],
        "errors_or_missing_files": m["n_errors"],
        "evaluation_time_sec": elapsed,
    }
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Saved %s", path)
    logger.info(
        "SUMMARY: accuracy=%.4f bal_acc=%.4f precision=%.4f recall=%.4f "
        "f1=%.4f roc_auc=%s (n=%d, errors=%d)",
        m["accuracy"], m["balanced_accuracy"], m["precision"], m["recall"],
        m["f1"], f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A",
        m["n_evaluable"], m["n_errors"])


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Purpose : CLI entry point. Loads the OFFICIAL test_videos.json manifest,
              loads resnet18_trial24_best.pth via the unmodified
              DeepfakePipelineResNet18, runs full end-to-end inference on
              every listed test video, and writes evaluation/predictions.csv.
    Usage   : python evaluate_resnet18.py
              python evaluate_resnet18.py --test-videos test_videos.json \\
                  --real data/real --fake data/fake --model resnet18_trial24_best.pth
    Arguments:
        --test-videos  Path to the OFFICIAL test-set manifest (default:
                        test_videos.json). NEVER pass a train/val manifest here.
        --real          Folder to search for REAL video files (recursive).
        --fake          Folder to search for FAKE video files (recursive).
        --model         Path to the trained checkpoint (default:
                        resnet18_trial24_best.pth, i.e. TRIAL24_MODEL_PATH).
        --out           Output CSV path (default: evaluation/predictions.csv).
    Return values : None. Writes evaluation/predictions.csv,
                    evaluation/evaluation_summary.json,
                    evaluation/confusion_matrix.png, evaluation/roc_curve.png,
                    evaluation/classification_report.txt, evaluation/metrics.csv,
                    and evaluation/evaluation.log.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate the Trial-24 ResNet18 BiLSTM model on the "
                    "OFFICIAL held-out test_videos.json split")
    parser.add_argument("--test-videos", default=DEFAULT_TEST_VIDEOS_JSON,
                        help="Path to the OFFICIAL test-set manifest (test videos ONLY)")
    parser.add_argument("--real", default="data/real",
                        help="Folder to search recursively for REAL video files")
    parser.add_argument("--fake", default="data/fake",
                        help="Folder to search recursively for FAKE video files")
    parser.add_argument("--model", default=TRIAL24_MODEL_PATH,
                        help="Path to the trained checkpoint to evaluate")
    parser.add_argument("--out", default=str(DEFAULT_PREDICTIONS_CSV),
                        help="Output path for predictions.csv")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("RESNET18 TRIAL-24 -- OFFICIAL TEST-SET EVALUATION")
    logger.info("Test manifest : %s", args.test_videos)
    logger.info("Model         : %s", args.model)
    logger.info("=" * 70)

    # ── Load the OFFICIAL test split ONLY -- never train/val videos ───────
    test_records = load_test_videos(args.test_videos)

    # ── Load the trained Trial-24 model via the unmodified inference ──────
    # pipeline (Part 3). This single object owns the face detector, the
    # ResNet18 CNN extractor, and the BiLSTM -- all loaded exactly once.
    # NOTE: the model itself is never modified by this script -- it is only
    # loaded (read-only) for inference.
    pipeline = DeepfakePipelineResNet18(model_path=args.model)

    t0 = time.time()
    results = evaluate_test_set(test_records, pipeline, search_dirs=[args.real, args.fake])
    elapsed = time.time() - t0

    # ── Required per-video CSV (unchanged schema) ──────────────────────────
    save_predictions_csv(results, args.out)

    # ── Full metric suite: Accuracy, Balanced Accuracy, Precision, Recall, ──
    # F1, ROC-AUC, Confusion Matrix, TP/TN/FP/FN, REAL/FAKE counts -- plus
    # confusion_matrix.png, roc_curve.png, classification_report.txt, and
    # metrics.csv, all computed once and reused across every output file.
    m = compute_full_metrics(results)
    save_evaluation_summary(m, DEFAULT_SUMMARY_JSON, elapsed)
    save_confusion_matrix_png(m, DEFAULT_CONFUSION_MATRIX_PNG)
    save_roc_curve_png(m, DEFAULT_ROC_CURVE_PNG)
    save_classification_report_txt(m, DEFAULT_CLASSIFICATION_REPORT_TXT)
    save_metrics_csv(m, DEFAULT_METRICS_CSV)

    logger.info("=" * 70)
    logger.info("EVALUATION COMPLETE in %.1fs", elapsed)
    logger.info("Predictions CSV        : %s", args.out)
    logger.info("Evaluation summary JSON: %s", DEFAULT_SUMMARY_JSON)
    logger.info("Confusion matrix PNG   : %s", DEFAULT_CONFUSION_MATRIX_PNG)
    logger.info("ROC curve PNG          : %s", DEFAULT_ROC_CURVE_PNG)
    logger.info("Classification report  : %s", DEFAULT_CLASSIFICATION_REPORT_TXT)
    logger.info("Metrics CSV            : %s", DEFAULT_METRICS_CSV)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()




# """
# DeepGuard AI v2 - ResNet18 Held-Out Test-Set Evaluation
# ==========================================================
# Purpose : Run the trained Trial-24 ResNet18 BiLSTM model
#           (resnet18_trial24_best.pth) end-to-end on every video listed in
#           the OFFICIAL test split (test_videos.json), and write a full
#           per-video prediction CSV for auditing, error analysis, and
#           reporting. This script NEVER touches train or validation videos
#           -- it exclusively evaluates the held-out test set that was
#           carved out at feature-extraction / dataset-split time.

# WHY A SEPARATE EVALUATION SCRIPT (RATHER THAN REUSING CACHED FEATURES)
# --------------------------------------------------------------------------
# train_resnet18.py's built-in test-set evaluation (inside main()) works on
# the pre-extracted resnet18_features.npy array via the fast DataLoader path
# -- it never re-runs the raw video pipeline. This script instead runs the
# FULL, real inference pipeline (frame extraction -> face detection ->
# alignment -> optical flow -> ResNet18 -> BiLSTM) on each ACTUAL test video
# file, by reusing resnet18_inference.DeepfakePipelineResNet18 UNCHANGED.
# This is deliberately slower but gives a true end-to-end sanity check that
# the full production pipeline (not just the cached-feature shortcut used
# during training) reproduces the expected test-set performance, and it
# produces per-video artefacts (predicted probability, confidence, etc.)
# that the cached-feature path does not expose per named video.

# Input   : test_videos.json (the OFFICIAL test split -- see
#           train_on_dataset.py, which writes this file as a JSON list of
#           {"video_name": ..., "class": "REAL"|"FAKE"} records after the
#           70/15/15 train/val/test split). Real/fake video folders are
#           searched to resolve each video_name to an actual file path.
# Output  : evaluation/predictions.csv with columns:
#               video_name, true_label, predicted_label,
#               prediction_probability, confidence, correct_or_wrong
#           evaluation/evaluation.log (full run log)
#           evaluation/evaluation_summary.json (aggregate metrics, bonus)
# """

# import argparse
# import csv
# import json
# import logging
# import os
# import sys
# import time
# from pathlib import Path
# from typing import Dict, List, Optional

# import numpy as np

# # ── Reuse the existing, unmodified end-to-end inference pipeline ───────────
# from resnet18_inference import DeepfakePipelineResNet18
# from train_resnet18 import TRIAL24_MODEL_PATH

# EVAL_DIR = Path("evaluation")
# EVAL_DIR.mkdir(parents=True, exist_ok=True)

# DEFAULT_TEST_VIDEOS_JSON = "test_videos.json"
# DEFAULT_PREDICTIONS_CSV = EVAL_DIR / "predictions.csv"
# DEFAULT_SUMMARY_JSON = EVAL_DIR / "evaluation_summary.json"

# VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s  %(levelname)-8s  %(message)s",
#     handlers=[
#         logging.StreamHandler(sys.stdout),
#         logging.FileHandler(EVAL_DIR / "evaluation.log"),
#     ],
# )
# logger = logging.getLogger(__name__)


# # ─────────────────────────────────────────────────────────────────────────────
# # TEST-SPLIT LOADING
# # ─────────────────────────────────────────────────────────────────────────────

# def load_test_videos(path: str) -> List[Dict]:
#     """
#     Purpose : Load and normalise the OFFICIAL test-set manifest written by
#               train_on_dataset.py's 70/15/15 split step.
#     Input   : path (str) -- path to test_videos.json.
#     Output  : List[Dict], each with keys "video_name" (str) and
#               "class" (str, "REAL" or "FAKE").
#     Working : train_on_dataset.py saves test_videos.json as a JSON list of
#               {"video_name": ..., "class": "REAL"|"FAKE"} records (see its
#               STEP 1 numpy object-array -> .tolist() -> json.dump). This
#               function accepts that exact schema, and additionally tolerates
#               a couple of reasonable variants (a bare list of filename
#               strings, or records using "label"/"filename" keys) so the
#               script does not silently fail on a slightly different, but
#               still test_videos.json-shaped, manifest.
#     Raises  : FileNotFoundError if `path` does not exist.
#               ValueError if the file cannot be parsed into records.
#     """
#     if not os.path.exists(path):
#         raise FileNotFoundError(
#             f"Official test-set manifest not found: {path}. "
#             f"This must be the test_videos.json produced by the 70/15/15 "
#             f"split step (train_on_dataset.py) -- train/val videos must "
#             f"NEVER be evaluated here.")

#     with open(path) as f:
#         raw = json.load(f)

#     records: List[Dict] = []
#     for item in raw:
#         if isinstance(item, str):
#             # Bare filename list -- class unknown, filled in as "UNKNOWN".
#             records.append({"video_name": item, "class": "UNKNOWN"})
#         elif isinstance(item, dict):
#             name = item.get("video_name") or item.get("filename") or item.get("video")
#             cls = item.get("class") or item.get("label") or "UNKNOWN"
#             if name is None:
#                 raise ValueError(f"Cannot find a video name field in record: {item}")
#             if isinstance(cls, (int, np.integer)):
#                 cls = "FAKE" if int(cls) == 1 else "REAL"
#             records.append({"video_name": name, "class": str(cls).upper()})
#         else:
#             raise ValueError(f"Unsupported record type in {path}: {type(item)}")

#     logger.info("Loaded %d OFFICIAL test-set video records from %s", len(records), path)
#     return records


# def resolve_video_path(video_name: str, search_dirs: List[str]) -> Optional[str]:
#     """
#     Purpose : Resolve a bare video filename (as stored in test_videos.json)
#               to an actual file path by searching the provided directories.
#     Input   : video_name (str) -- e.g. "video_0123.mp4".
#               search_dirs (List[str]) -- candidate root folders to search
#               recursively (typically --real and --fake).
#     Output  : str absolute/relative path to the video file, or None if not found
#               in any of the provided directories.
#     Working : If video_name is already an existing path (absolute or
#               relative to CWD), it is returned as-is without searching.
#               Otherwise every search_dirs entry is scanned recursively
#               (rglob) for a file whose name matches exactly.
#     """
#     if os.path.exists(video_name):
#         return video_name

#     for d in search_dirs:
#         if not d or not os.path.isdir(d):
#             continue
#         for candidate in Path(d).rglob(video_name):
#             return str(candidate)
#         # Fallback: match by stem in case of extension mismatches recorded
#         # in the manifest (e.g. manifest says .mp4 but file is .mkv, etc.)
#         stem = Path(video_name).stem
#         for candidate in Path(d).rglob(f"{stem}.*"):
#             if candidate.suffix.lower() in VIDEO_EXTS:
#                 return str(candidate)
#     return None


# # ─────────────────────────────────────────────────────────────────────────────
# # EVALUATION
# # ─────────────────────────────────────────────────────────────────────────────

# def evaluate_test_set(
#     test_records: List[Dict],
#     pipeline: DeepfakePipelineResNet18,
#     search_dirs: List[str],
# ) -> List[Dict]:
#     """
#     Purpose : Run full end-to-end inference on every OFFICIAL test-set video
#               and collect one result row per video.
#     Input   : test_records (List[Dict]) from load_test_videos().
#               pipeline (DeepfakePipelineResNet18) -- pre-loaded inference
#               pipeline (Part 3 of the ResNet18 pipeline, UNCHANGED).
#               search_dirs (List[str]) -- folders to resolve video_name -> path.
#     Output  : List[Dict], one row per video, with keys:
#               video_name, true_label, predicted_label,
#               prediction_probability, confidence, correct_or_wrong.
#               Videos whose file could not be located, or that raised an
#               error during inference, are still included with an "ERROR"
#               predicted_label so the CSV accounts for every listed test
#               video (nothing is silently dropped).
#     Working : For each record:
#               1. Resolve the actual video file path.
#               2. Run pipeline.run(path) -- the full, UNCHANGED six-stage
#                  ResNet18 inference pipeline.
#               3. prediction_probability is the model's raw probability for
#                  the PREDICTED class (fake_probability if predicted FAKE,
#                  real_probability if predicted REAL) -- i.e. exactly the
#                  score that was thresholded to reach the verdict.
#               4. confidence is pipeline's own confidence score
#                  (max(real_p, fake_p)), which for a binary softmax equals
#                  prediction_probability by construction, but is reported
#                  as its own column since it is the pipeline's official
#                  confidence metric (and would diverge from
#                  prediction_probability for a >2-class extension).
#               5. correct_or_wrong compares predicted_label to true_label
#                  (skipped / reported as "UNKNOWN" if the manifest's class
#                  was not resolvable to REAL/FAKE).
#     """
#     results: List[Dict] = []
#     n_correct, n_wrong, n_errors = 0, 0, 0

#     for i, rec in enumerate(test_records, start=1):
#         video_name = rec["video_name"]
#         true_label = rec["class"]   # "REAL" | "FAKE" | "UNKNOWN"

#         video_path = resolve_video_path(video_name, search_dirs)
#         if video_path is None:
#             logger.warning("[%d/%d] Could not locate video file for '%s' -- SKIPPING inference.",
#                            i, len(test_records), video_name)
#             results.append({
#                 "video_name": video_name,
#                 "true_label": true_label,
#                 "predicted_label": "ERROR",
#                 "prediction_probability": "",
#                 "confidence": "",
#                 "correct_or_wrong": "ERROR",
#             })
#             n_errors += 1
#             continue

#         out = pipeline.run(video_path, is_bytes=False)

#         if out.get("error"):
#             logger.warning("[%d/%d] Inference error on '%s': %s",
#                            i, len(test_records), video_name, out["error"])
#             results.append({
#                 "video_name": video_name,
#                 "true_label": true_label,
#                 "predicted_label": "ERROR",
#                 "prediction_probability": "",
#                 "confidence": "",
#                 "correct_or_wrong": "ERROR",
#             })
#             n_errors += 1
#             continue

#         predicted_label = out["prediction"]   # "REAL" | "FAKE"
#         fake_p = out["fake_probability"]
#         real_p = out["real_probability"]
#         confidence = out["confidence"]

#         # Probability assigned to the PREDICTED class -- the exact score
#         # that was compared against the decision threshold.
#         prediction_probability = fake_p if predicted_label == "FAKE" else real_p

#         if true_label in ("REAL", "FAKE"):
#             correct = (predicted_label == true_label)
#             correct_or_wrong = "CORRECT" if correct else "WRONG"
#             n_correct += int(correct)
#             n_wrong += int(not correct)
#         else:
#             correct_or_wrong = "UNKNOWN"

#         results.append({
#             "video_name": video_name,
#             "true_label": true_label,
#             "predicted_label": predicted_label,
#             "prediction_probability": round(float(prediction_probability), 6),
#             "confidence": round(float(confidence), 6),
#             "correct_or_wrong": correct_or_wrong,
#         })

#         if i % 25 == 0 or i == len(test_records):
#             logger.info("Progress: %d/%d videos evaluated (correct=%d wrong=%d errors=%d)",
#                         i, len(test_records), n_correct, n_wrong, n_errors)

#     logger.info("Evaluation complete: %d correct | %d wrong | %d errors | %d total",
#                 n_correct, n_wrong, n_errors, len(test_records))
#     return results


# def save_predictions_csv(results: List[Dict], path: str = DEFAULT_PREDICTIONS_CSV) -> None:
#     """
#     Purpose : Write the required per-video predictions CSV.
#     Input   : results (List[Dict]) from evaluate_test_set().
#               path (str) -- output CSV path (default: evaluation/predictions.csv).
#     Output  : None -- writes `path` to disk with EXACTLY the required columns:
#               video_name, true_label, predicted_label,
#               prediction_probability, confidence, correct_or_wrong.
#     """
#     cols = ["video_name", "true_label", "predicted_label",
#             "prediction_probability", "confidence", "correct_or_wrong"]
#     with open(path, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=cols)
#         writer.writeheader()
#         for row in results:
#             writer.writerow(row)
#     logger.info("Saved %s (%d rows)", path, len(results))


# def save_evaluation_summary(results: List[Dict], path: str = DEFAULT_SUMMARY_JSON,
#                             elapsed: float = 0.0) -> None:
#     """
#     Purpose : Save aggregate evaluation metrics (accuracy, per-class
#               breakdown, error count) as a JSON summary alongside the CSV.
#     Input   : results (List[Dict]) from evaluate_test_set(), path (str),
#               elapsed (float, total evaluation wall-clock seconds).
#     Output  : None -- writes `path` to disk.
#     Working : Only rows with a known true_label ("REAL"/"FAKE") and a valid
#               (non-"ERROR") predicted_label contribute to accuracy/precision/
#               recall/F1 -- videos that could not be located or that errored
#               are counted separately and excluded from the metric denominators.
#     """
#     evaluable = [r for r in results if r["true_label"] in ("REAL", "FAKE")
#                 and r["predicted_label"] in ("REAL", "FAKE")]
#     n_errors = sum(1 for r in results if r["predicted_label"] == "ERROR")

#     n_total = len(evaluable)
#     n_correct = sum(1 for r in evaluable if r["correct_or_wrong"] == "CORRECT")
#     accuracy = n_correct / n_total if n_total else 0.0

#     tp = sum(1 for r in evaluable if r["true_label"] == "FAKE" and r["predicted_label"] == "FAKE")
#     fp = sum(1 for r in evaluable if r["true_label"] == "REAL" and r["predicted_label"] == "FAKE")
#     fn = sum(1 for r in evaluable if r["true_label"] == "FAKE" and r["predicted_label"] == "REAL")
#     tn = sum(1 for r in evaluable if r["true_label"] == "REAL" and r["predicted_label"] == "REAL")

#     precision = tp / max(tp + fp, 1)
#     recall = tp / max(tp + fn, 1)
#     f1 = 2 * precision * recall / max(precision + recall, 1e-9)

#     summary = {
#         "model_path": TRIAL24_MODEL_PATH,
#         "total_videos_in_manifest": len(results),
#         "evaluable_videos": n_total,
#         "errors_or_missing_files": n_errors,
#         "accuracy": accuracy,
#         "precision_fake": precision,
#         "recall_fake": recall,
#         "f1_fake": f1,
#         "confusion_matrix": {"tp_fake": tp, "fp_fake": fp, "fn_fake": fn, "tn_real": tn},
#         "evaluation_time_sec": elapsed,
#     }
#     with open(path, "w") as f:
#         json.dump(summary, f, indent=2)
#     logger.info("Saved %s", path)
#     logger.info("SUMMARY: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f (n=%d, errors=%d)",
#                 accuracy, precision, recall, f1, n_total, n_errors)


# # ─────────────────────────────────────────────────────────────────────────────
# # CLI ENTRY POINT
# # ─────────────────────────────────────────────────────────────────────────────

# def main() -> None:
#     """
#     Purpose : CLI entry point. Loads the OFFICIAL test_videos.json manifest,
#               loads resnet18_trial24_best.pth via the unmodified
#               DeepfakePipelineResNet18, runs full end-to-end inference on
#               every listed test video, and writes evaluation/predictions.csv.
#     Usage   : python evaluate_resnet18.py
#               python evaluate_resnet18.py --test-videos test_videos.json \\
#                   --real data/real --fake data/fake --model resnet18_trial24_best.pth
#     Arguments:
#         --test-videos  Path to the OFFICIAL test-set manifest (default:
#                         test_videos.json). NEVER pass a train/val manifest here.
#         --real          Folder to search for REAL video files (recursive).
#         --fake          Folder to search for FAKE video files (recursive).
#         --model         Path to the trained checkpoint (default:
#                         resnet18_trial24_best.pth, i.e. TRIAL24_MODEL_PATH).
#         --out           Output CSV path (default: evaluation/predictions.csv).
#     Return values : None. Writes evaluation/predictions.csv,
#                     evaluation/evaluation_summary.json, and
#                     evaluation/evaluation.log.
#     """
#     parser = argparse.ArgumentParser(
#         description="Evaluate the Trial-24 ResNet18 BiLSTM model on the "
#                     "OFFICIAL held-out test_videos.json split")
#     parser.add_argument("--test-videos", default=DEFAULT_TEST_VIDEOS_JSON,
#                         help="Path to the OFFICIAL test-set manifest (test videos ONLY)")
#     parser.add_argument("--real", default="data/real",
#                         help="Folder to search recursively for REAL video files")
#     parser.add_argument("--fake", default="data/fake",
#                         help="Folder to search recursively for FAKE video files")
#     parser.add_argument("--model", default=TRIAL24_MODEL_PATH,
#                         help="Path to the trained checkpoint to evaluate")
#     parser.add_argument("--out", default=str(DEFAULT_PREDICTIONS_CSV),
#                         help="Output path for predictions.csv")
#     args = parser.parse_args()

#     logger.info("=" * 70)
#     logger.info("RESNET18 TRIAL-24 -- OFFICIAL TEST-SET EVALUATION")
#     logger.info("Test manifest : %s", args.test_videos)
#     logger.info("Model         : %s", args.model)
#     logger.info("=" * 70)

#     # ── Load the OFFICIAL test split ONLY -- never train/val videos ───────
#     test_records = load_test_videos(args.test_videos)

#     # ── Load the trained Trial-24 model via the unmodified inference ──────
#     # pipeline (Part 3). This single object owns the face detector, the
#     # ResNet18 CNN extractor, and the BiLSTM -- all loaded exactly once.
#     pipeline = DeepfakePipelineResNet18(model_path=args.model)

#     t0 = time.time()
#     results = evaluate_test_set(test_records, pipeline, search_dirs=[args.real, args.fake])
#     elapsed = time.time() - t0

#     save_predictions_csv(results, args.out)
#     save_evaluation_summary(results, DEFAULT_SUMMARY_JSON, elapsed)

#     logger.info("=" * 70)
#     logger.info("EVALUATION COMPLETE in %.1fs", elapsed)
#     logger.info("Predictions CSV: %s", args.out)
#     logger.info("=" * 70)


# if __name__ == "__main__":
#     main()
