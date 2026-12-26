"""
DeepGuard AI v2 - ResNet18 vs EfficientNet-B0 Comparison Report
==================================================================
Purpose : Automatically compare the two trained pipelines:
              Pipeline A: ResNet18      -> BiLSTM + Attention  (best_lstm_model.pth)
              Pipeline B: EfficientNet-B0 -> BiLSTM + Attention (best_efficientnet_lstm_model.pth)
          Both share the exact same BiLSTM+Attention+Classifier code
          (lstm_training.py, unmodified) — only the upstream CNN differs,
          so any performance gap is attributable to the CNN backbone.

Metrics compared:
    Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC AUC,
    Training Time, Inference Time (per video), Model Size (MB),
    Parameter Count, decision Threshold, Temperature,
    Best Hyperparameters, Top-10 hyperparameter tables (if available).

Outputs:
    comparison_report.txt      — full research-style write-up
    comparison_results.csv     — all metrics in tabular form
    comparison_graph.png/.pdf/.svg — bar chart + radar chart panel
    confusion_matrix_comparison.png
    roc_curve_comparison.png
    precision_recall_comparison.png

Usage:
    python compare_models.py
"""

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
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve, precision_recall_curve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

RESNET_MODEL_PATH = "best_lstm_model.pth"
EFFICIENTNET_MODEL_PATH = "best_efficientnet_lstm_model.pth"
RESNET_FEATURES = ("lstm_features.npy", "lstm_labels.npy")
EFFICIENTNET_FEATURES = ("efficientnet_features.npy", "efficientnet_labels.npy")
RESNET_METADATA = "training_metadata.json"
EFFICIENTNET_METADATA = "efficientnet_training_metadata.json"


def _compute_metrics(labels, preds, probs) -> Dict:
    """
    Purpose : Compute classification metrics, preferring the project's own
              metrics.py if present (identical interface), falling back to
              a local scikit-learn implementation otherwise.
    Input   : labels (List[int]), preds (List[int]), probs (List[List[float]]).
    Output  : Dict — see _metrics_fallback.compute_metrics for the schema.
    """
    try:
        from metrics import compute_metrics
        return compute_metrics(labels, preds, probs)
    except ImportError:
        from _metrics_fallback import compute_metrics
        return compute_metrics(labels, preds, probs)


def _evaluate_pipeline(name: str, model_path: str,
                       features_path: str, labels_path: str,
                       metadata_path: str) -> Optional[Dict]:
    """
    Purpose : Load one trained pipeline (model + its own test split) and
              compute every metric needed for the comparison report.
    Input   : name (str, 'ResNet18' or 'EfficientNet-B0'),
              model_path (str, checkpoint path),
              features_path/labels_path (str, .npy files used to build
              this pipeline's test split),
              metadata_path (str, training metadata JSON, for training time).
    Output  : Dict of results, or None if required files are missing
              (so the script can still run a partial comparison).
    Working : 1. Rebuild this pipeline's train/val/test split with the SAME
                 seed=42 used at training time (lstm_dataset.split_dataset),
                 so the test set here matches what the model was actually
                 evaluated on.
              2. Load the checkpoint via lstm_training.load_model().
              3. Run _evaluate() to get predictions/probabilities.
              4. Time a full inference pass to get per-video latency.
              5. Compute parameter count + on-disk model size.
              6. Pull training time / hyperparameters from the metadata JSON.
    """
    if not os.path.exists(model_path):
        logger.warning("[%s] Model checkpoint not found: %s — skipping.", name, model_path)
        return None
    if not (os.path.exists(features_path) and os.path.exists(labels_path)):
        logger.warning("[%s] Feature files not found (%s, %s) — skipping.",
                       name, features_path, labels_path)
        return None

    from lstm_dataset import load_features_labels, split_dataset, make_loaders
    from lstm_training import load_model, _evaluate

    feats, labels = load_features_labels(features_path, labels_path)
    _, _, test_ds = split_dataset(feats, labels, seed=42)
    _, _, test_loader = make_loaders(test_ds, test_ds, test_ds, batch=32,
                                     workers=0, balanced=False)
    # (train_loader/val_loader args are unused here — we only need test_loader,
    #  but make_loaders requires all three Dataset objects, so we pass test_ds
    #  three times; only the third return value, test_loader, is used.)

    device = torch.device("cpu")
    model, ckpt = load_model(model_path, device=device)

    criterion = nn.CrossEntropyLoss()

    # ── Timed inference pass (per-video latency) ────────────────────────────
    t0 = time.perf_counter()
    result = _evaluate(model, test_loader, criterion, device)
    elapsed = time.perf_counter() - t0
    n_videos = len(test_ds)
    inference_time_per_video_ms = (elapsed / max(n_videos, 1)) * 1000.0

    metrics = _compute_metrics(result["all_labels"], result["all_preds"], result["all_probs"])

    # ── Model size on disk + parameter count ────────────────────────────────
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    n_params = sum(p.numel() for p in model.parameters())

    # ── Training metadata (time, hyperparameters), if available ────────────
    training_time_sec = None
    hyperparams = {}
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            meta = json.load(f)
        training_time_sec = meta.get("training_time_sec") or meta.get("training_time")
        hyperparams = meta.get("hyperparameters", {})

    return {
        "name": name,
        "metrics": metrics,
        "n_videos_tested": n_videos,
        "inference_time_ms_per_video": inference_time_per_video_ms,
        "model_size_mb": model_size_mb,
        "n_params": n_params,
        "training_time_sec": training_time_sec,
        "threshold": ckpt.get("threshold", 0.5),
        "temperature": ckpt.get("temperature", 1.0),
        "model_cfg": ckpt.get("model_cfg", {}),
        "hyperparameters": hyperparams,
        "all_labels": result["all_labels"],
        "all_probs": result["all_probs"],
        "all_preds": result["all_preds"],
    }


def _load_top10(path: str):
    """
    Purpose : Load a top-10 Optuna hyperparameter table if it exists.
    Input   : path (str) — e.g. 'optuna_efficientnet_top10.json'.
    Output  : List[Dict] or [] if the file doesn't exist.
    """
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def _bar_and_radar_chart(a: Dict, b: Dict):
    """
    Purpose : Render a two-panel figure: grouped bar chart of core metrics,
              and a radar (spider) chart showing overall shape of performance.
    Input   : a, b (Dict) — results from _evaluate_pipeline() for each pipeline.
    Output  : None — saves comparison_graph.png/.pdf/.svg.
    """
    metric_keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Balanced Acc", "Precision", "Recall", "F1"]
    a_vals = [a["metrics"].get(k, 0) or 0 for k in metric_keys]
    b_vals = [b["metrics"].get(k, 0) or 0 for k in metric_keys]
    if a["metrics"].get("roc_auc") is not None and b["metrics"].get("roc_auc") is not None:
        metric_keys.append("roc_auc")
        metric_labels.append("ROC AUC")
        a_vals.append(a["metrics"]["roc_auc"])
        b_vals.append(b["metrics"]["roc_auc"])

    fig = plt.figure(figsize=(14, 6))

    # ── Panel 1: grouped bar chart ───────────────────────────────────────────
    ax1 = fig.add_subplot(1, 2, 1)
    x = np.arange(len(metric_labels))
    width = 0.35
    ax1.bar(x - width / 2, a_vals, width, label=a["name"], color="#4C72B0")
    ax1.bar(x + width / 2, b_vals, width, label=b["name"], color="#DD8452")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, rotation=20)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Metric-by-Metric Comparison")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # ── Panel 2: radar chart ─────────────────────────────────────────────────
    angles = np.linspace(0, 2 * np.pi, len(metric_labels), endpoint=False).tolist()
    a_radar = a_vals + a_vals[:1]
    b_radar = b_vals + b_vals[:1]
    angles_closed = angles + angles[:1]

    ax2 = fig.add_subplot(1, 2, 2, polar=True)
    ax2.plot(angles_closed, a_radar, "o-", linewidth=2, label=a["name"], color="#4C72B0")
    ax2.fill(angles_closed, a_radar, alpha=0.15, color="#4C72B0")
    ax2.plot(angles_closed, b_radar, "o-", linewidth=2, label=b["name"], color="#DD8452")
    ax2.fill(angles_closed, b_radar, alpha=0.15, color="#DD8452")
    ax2.set_xticks(angles)
    ax2.set_xticklabels(metric_labels)
    ax2.set_ylim(0, 1.0)
    ax2.set_title("Overall Performance Shape")
    ax2.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"comparison_graph.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison_graph.(png/pdf/svg)")


def _confusion_matrices(a: Dict, b: Dict):
    """
    Purpose : Side-by-side confusion matrix heatmaps for both pipelines.
    Output  : confusion_matrix_comparison.png
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, res in zip(axes, [a, b]):
        cm = np.array(res["metrics"]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                       color="black", fontsize=13)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Real", "Fake"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Real", "Fake"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(res["name"])
    fig.tight_layout()
    fig.savefig("confusion_matrix_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion_matrix_comparison.png")


def _roc_and_pr_curves(a: Dict, b: Dict):
    """
    Purpose : Overlay ROC curves and Precision-Recall curves for both
              pipelines on two separate figures.
    Output  : roc_curve_comparison.png, precision_recall_comparison.png
    """
    fig1, ax1 = plt.subplots(figsize=(6, 6))
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    colors = {"a": "#4C72B0", "b": "#DD8452"}

    for tag, res in zip(("a", "b"), (a, b)):
        labels = np.array(res["all_labels"])
        fake_probs = np.array([p[1] for p in res["all_probs"]])
        if len(np.unique(labels)) < 2:
            continue

        fpr, tpr, _ = roc_curve(labels, fake_probs)
        auc = res["metrics"].get("roc_auc") or 0.0
        ax1.plot(fpr, tpr, label=f"{res['name']} (AUC={auc:.3f})", color=colors[tag])

        prec, rec, _ = precision_recall_curve(labels, fake_probs)
        ax2.plot(rec, prec, label=res["name"], color=colors[tag])

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve Comparison"); ax1.legend(); ax1.grid(alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("roc_curve_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig1)

    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve Comparison"); ax2.legend(); ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("precision_recall_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)
    logger.info("Saved roc_curve_comparison.png and precision_recall_comparison.png")


def _write_csv(a: Dict, b: Dict, path: str = "comparison_results.csv"):
    """
    Purpose : Write a flat CSV table of every comparison metric, one row
              per pipeline, so results can be opened in Excel/Sheets.
    """
    import csv
    fields = ["name", "accuracy", "balanced_accuracy", "precision", "recall", "f1",
             "roc_auc", "training_time_sec", "inference_time_ms_per_video",
             "model_size_mb", "n_params", "threshold", "temperature"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for res in (a, b):
            row = {"name": res["name"], **res["metrics"]}
            row.pop("confusion_matrix", None)
            row["training_time_sec"] = res["training_time_sec"]
            row["inference_time_ms_per_video"] = res["inference_time_ms_per_video"]
            row["model_size_mb"] = res["model_size_mb"]
            row["n_params"] = res["n_params"]
            row["threshold"] = res["threshold"]
            row["temperature"] = res["temperature"]
            writer.writerow({k: row.get(k, "") for k in fields})
    logger.info("Saved %s", path)


def _write_report(a: Dict, b: Dict, top10_a, top10_b, path: str = "comparison_report.txt"):
    """
    Purpose : Generate a research-style text report: architecture summary,
              advantages/disadvantages, resource usage, best trial info,
              top-10 trial tables, and an automatic recommendation.
    Working : The recommendation is computed from balanced accuracy first
              (the project's own early-stopping / model-selection metric),
              with F1 and ROC AUC as tie-breakers — this matches the
              selection criterion already used inside lstm_training.py's
              train_model(), for consistency across the whole project.
    """
    def fmt(v, nd=4):
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) and v is not None else "N/A"

    ma, mb = a["metrics"], b["metrics"]

    # Recommendation logic (see docstring): balanced accuracy first, then F1/AUC.
    score_a = (ma.get("balanced_accuracy", 0) or 0, ma.get("f1", 0) or 0, ma.get("roc_auc", 0) or 0)
    score_b = (mb.get("balanced_accuracy", 0) or 0, mb.get("f1", 0) or 0, mb.get("roc_auc", 0) or 0)
    winner = a if score_a >= score_b else b
    loser = b if winner is a else a

    lines = []
    lines.append("=" * 78)
    lines.append("DEEPGUARD AI — MODEL COMPARISON REPORT")
    lines.append("ResNet18 + BiLSTM+Attention  vs  EfficientNet-B0 + BiLSTM+Attention")
    lines.append("=" * 78)
    lines.append("")

    lines.append("1. ARCHITECTURE")
    lines.append("-" * 78)
    lines.append("Shared downstream architecture (identical for both pipelines):")
    lines.append("  Input Projection (Linear+LayerNorm+GELU) -> 2-layer BiLSTM ->")
    lines.append("  Bahdanau Attention -> Classifier (Linear+GELU+BatchNorm+Linear)")
    lines.append("")
    lines.append(f"  {a['name']} CNN feature dim : {a['model_cfg'].get('input_dim', 'N/A')}")
    lines.append(f"  {b['name']} CNN feature dim : {b['model_cfg'].get('input_dim', 'N/A')}")
    lines.append("")

    lines.append("2. CORE METRICS")
    lines.append("-" * 78)
    header = f"{'Metric':<22}{a['name']:>22}{b['name']:>22}"
    lines.append(header)
    for key, label in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Accuracy"),
                       ("precision", "Precision"), ("recall", "Recall"),
                       ("f1", "F1 Score"), ("roc_auc", "ROC AUC")]:
        lines.append(f"{label:<22}{fmt(ma.get(key)):>22}{fmt(mb.get(key)):>22}")
    lines.append("")

    lines.append("3. RESOURCE USAGE")
    lines.append("-" * 78)
    lines.append(f"{'Training Time (s)':<28}{fmt(a['training_time_sec'], 1):>18}{fmt(b['training_time_sec'], 1):>18}")
    lines.append(f"{'Inference Time (ms/video)':<28}{fmt(a['inference_time_ms_per_video'], 2):>18}{fmt(b['inference_time_ms_per_video'], 2):>18}")
    lines.append(f"{'Model Size (MB)':<28}{fmt(a['model_size_mb'], 2):>18}{fmt(b['model_size_mb'], 2):>18}")
    lines.append(f"{'Parameter Count':<28}{a['n_params']:>18,}{b['n_params']:>18,}")
    lines.append(f"{'Decision Threshold':<28}{fmt(a['threshold'], 3):>18}{fmt(b['threshold'], 3):>18}")
    lines.append(f"{'Temperature':<28}{fmt(a['temperature'], 3):>18}{fmt(b['temperature'], 3):>18}")
    lines.append("")

    lines.append("4. ADVANTAGES / DISADVANTAGES")
    lines.append("-" * 78)
    lines.append("ResNet18:")
    lines.append("  + Smaller feature dim (512) -> fewer BiLSTM input-projection params.")
    lines.append("  + Well-established, simple residual blocks; fast on CPU.")
    lines.append("  - Lower representational capacity than EfficientNet-B0.")
    lines.append("EfficientNet-B0:")
    lines.append("  + Compound-scaled MBConv blocks with squeeze-excitation ->")
    lines.append("    typically stronger ImageNet-pretrained features per parameter.")
    lines.append("  + Wider pooled feature vector (1280) can capture more nuance.")
    lines.append("  - More parameters in the CNN backbone -> slower CPU inference,")
    lines.append("    and a larger input-projection layer in the BiLSTM.")
    lines.append("")

    lines.append("5. BEST HYPERPARAMETERS")
    lines.append("-" * 78)
    lines.append(f"{a['name']}: {json.dumps(a['hyperparameters'])}")
    lines.append(f"{b['name']}: {json.dumps(b['hyperparameters'])}")
    lines.append("")

    for res, top10 in [(a, top10_a), (b, top10_b)]:
        if top10:
            lines.append(f"6. TOP-10 OPTUNA TRIALS — {res['name']}")
            lines.append("-" * 78)
            for row in top10[:10]:
                lines.append(f"  Rank {row.get('rank')}: val_bal_acc={row.get('val_balanced_accuracy'):.4f} | "
                            f"hidden={row.get('hidden_dim')} layers={row.get('num_layers')} "
                            f"dropout={row.get('dropout')} lr={row.get('lr')}")
            lines.append("")

    lines.append("7. CONCLUSION & RECOMMENDATION")
    lines.append("-" * 78)
    lines.append(f"Automatically determined best pipeline (by balanced accuracy, "
                f"then F1, then ROC AUC as tie-breakers): {winner['name']}")
    lines.append(f"  {winner['name']} balanced accuracy = {fmt(winner['metrics'].get('balanced_accuracy'))} "
                f"vs {loser['name']} = {fmt(loser['metrics'].get('balanced_accuracy'))}")
    lines.append("Recommendation: deploy the winning pipeline for production inference, "
                "but confirm this holds on a larger held-out test set before finalising, "
                "since balanced accuracy differences on small test splits can be noisy.")
    lines.append("=" * 78)

    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info("Saved %s", path)
    return "\n".join(lines)


def main():
    logger.info("Evaluating ResNet18 pipeline...")
    resnet_result = _evaluate_pipeline(
        "ResNet18", RESNET_MODEL_PATH, *RESNET_FEATURES, RESNET_METADATA)

    logger.info("Evaluating EfficientNet-B0 pipeline...")
    efficientnet_result = _evaluate_pipeline(
        "EfficientNet-B0", EFFICIENTNET_MODEL_PATH, *EFFICIENTNET_FEATURES, EFFICIENTNET_METADATA)

    if resnet_result is None or efficientnet_result is None:
        logger.error(
            "Cannot run comparison — one or both pipelines are missing required "
            "files (trained checkpoint + feature .npy files). Train both pipelines "
            "first (train_on_dataset.py for ResNet18, train_efficientnet.py for "
            "EfficientNet-B0), then re-run compare_models.py.")
        sys.exit(1)

    top10_resnet = _load_top10("optuna_top10.json")            # if you have a ResNet18 Optuna run
    top10_efficientnet = _load_top10("optuna_efficientnet_top10.json")

    _write_csv(resnet_result, efficientnet_result)
    report_text = _write_report(resnet_result, efficientnet_result, top10_resnet, top10_efficientnet)
    _bar_and_radar_chart(resnet_result, efficientnet_result)
    _confusion_matrices(resnet_result, efficientnet_result)
    _roc_and_pr_curves(resnet_result, efficientnet_result)

    print("\n" + report_text)


if __name__ == "__main__":
    main()
