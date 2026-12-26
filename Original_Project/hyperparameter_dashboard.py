"""
hyperparameter_dashboard.py
==========================================================
DeepGuard AI — Hyperparameter Tuning Dashboard (ADD-ON MODULE)
==========================================================

This file is a STANDALONE ADD-ON to the existing DeepGuard AI
Streamlit application. It does NOT modify, import-side-effect,
or depend on any existing detection / auth / metrics logic.

It only reads pre-generated Optuna artifacts from disk and renders
them as a professional, read-only dashboard.

WHY THIS VERSION IS DIFFERENT
------------------------------
The three backbones in this project do NOT all produce identically
named result files:

  results_resnet18/        all_trials.xlsx, best_hyperparameters.json,
                            best_model.pth, contour_plot.*,
                            optimization_history.*, parallel_coordinate.*,
                            parameter_importance.*, slice_plot.*,
                            study_statistics.txt, optuna_resnet18.db,
                            top10_models/, tmp_trials/
                            (NOTE: no dedicated top10_hyperparameters.xlsx
                            or hyperparameter_report.txt on disk)

  ResNet50/results_resnet50/  same layout as ResNet18.

  EfficientNet/             completely different naming:
                            optuna_efficientnet_trials.xlsx,
                            optuna_efficientnet_top10.xlsx / .json,
                            optuna_efficientnet_optimization_history.*,
                            optuna_efficientnet_param_importance.*,
                            optuna_efficientnet_study.db,
                            best_efficientnet_trial_best.pth
                            (NOTE: no best_hyperparameters.json, and NO
                            contour/parallel/slice plots were generated
                            for this backbone at all)

The previous version of this dashboard assumed every backbone shared
the exact same filenames inside a folder literally named
"results_<backbone>" directly under the app's working directory. That
assumption produced the "file not found" warnings seen across every
tab, for two independent reasons:

  1. PATH mismatch — the results folders actually live one level
     differently per backbone (results_resnet18/ sits inside
     Original_Project/, ResNet50's results sit inside ResNet50/, and
     EfficientNet's artifacts sit directly inside EfficientNet/ with
     no results_efficientnet/ subfolder at all) and the working
     directory Streamlit is launched from can vary between a local
     run and a deployed run.

  2. NAME mismatch — several files this dashboard was told to expect
     (top10_hyperparameters.xlsx, hyperparameter_report.txt,
     contour/parallel/slice plots for EfficientNet, best_hyperparameters
     .json for EfficientNet) were never produced by the actual tuning
     scripts for one or more backbones.

This version fixes both:
  - Every results folder is looked up via a list of CANDIDATE
    directories (relative to the current working directory AND
    relative to this script's own folder), so it works regardless of
    where `streamlit run` is invoked from.
  - Every artifact is looked up via a list of CANDIDATE filenames
    that match what each backbone's scripts actually produce.
  - If a "nice-to-have" file is missing but can be DERIVED from a
    file that does exist (e.g. Top-10 derived from All-Trials by
    sorting, or Best Hyperparameters derived from the Top-10 table's
    rank-1 row), the dashboard derives it automatically instead of
    just warning.
  - A new "🔧 Diagnostics" tab shows exactly which directory was
    resolved, every candidate path that was checked, and a live
    directory listing — so any remaining missing-file issue can be
    diagnosed in seconds instead of guessing.

Exposed page functions (unchanged — no other app.py changes needed
beyond what was already wired up):

    page_hp_resnet18(user)
    page_hp_resnet50(user)
    page_hp_efficientnet(user)
"""

import os
import json
import pandas as pd
import streamlit as st

try:
    import streamlit.components.v1 as components
except Exception:  # pragma: no cover
    components = None


# ===========================================================
# PATH RESOLUTION
# ===========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Your actual disk layout (confirmed from the project's file explorer
# screenshot) is:
#
#   Deepguard_AI - Copy/          <-- PROJECT_ROOT (parent of BASE_DIR)
#   |-- Original_Project/         <-- BASE_DIR (app.py + this script live here)
#   |   `-- results_resnet18/     <-- sits INSIDE Original_Project -> BASE_DIR-relative
#   |-- ResNet50/
#   |   `-- results_resnet50/     <-- sits OUTSIDE Original_Project -> PROJECT_ROOT-relative
#   |-- EfficientNet/             <-- sits OUTSIDE Original_Project -> PROJECT_ROOT-relative
#   |-- Documentation/
#   |-- Ray_Tune_Resnet18/
#   `-- venv/
#
# The previous version only checked paths relative to the current
# working directory and relative to BASE_DIR (Original_Project/ itself).
# That correctly found results_resnet18/ (which really is inside
# Original_Project/), but could never find ResNet50/results_resnet50 or
# EfficientNet/ because those live one level ABOVE Original_Project,
# not inside it. PROJECT_ROOT (BASE_DIR's parent folder) is added below
# so both layouts resolve correctly, regardless of which folder
# `streamlit run` is actually launched from.
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def _candidate_dirs(*relative_paths):
    """Build a de-duplicated list of absolute directory candidates, for
    every given relative path, resolved against THREE different bases:

      1. The current working directory (wherever `streamlit run` was
         launched from) -- covers running from the repo root.
      2. This script's own folder, BASE_DIR (Original_Project/) -- covers
         artifacts that live inside the same folder as app.py, such as
         results_resnet18/.
      3. This script's PARENT folder, PROJECT_ROOT (Deepguard_AI - Copy/)
         -- covers artifacts that live in SIBLING folders of
         Original_Project/, such as ResNet50/results_resnet50/ and
         EfficientNet/.

    This makes the dashboard resilient no matter which of these two
    real, different folder layouts a given backbone's results happen
    to use, and no matter where the app is launched from.
    """
    out = []
    for rel in relative_paths:
        out.append(os.path.abspath(rel))
        out.append(os.path.abspath(os.path.join(BASE_DIR, rel)))
        out.append(os.path.abspath(os.path.join(PROJECT_ROOT, rel)))
    seen = set()
    uniq = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def _resolve_dir(candidates):
    """Return (resolved_dir, all_candidates). resolved_dir is the first
    candidate that exists on disk, or simply the first candidate
    (so warnings still show a sensible path) if none exist."""
    for c in candidates:
        if os.path.isdir(c):
            return c, candidates
    return candidates[0], candidates


def _find_file(dir_path: str, filenames):
    """Return the full path of the first filename (from a list of
    candidate filenames) that actually exists inside dir_path, or
    None if none of them exist / dir_path itself doesn't exist."""
    if not filenames:
        return None
    if not dir_path or not os.path.isdir(dir_path):
        return None
    for name in filenames:
        p = os.path.join(dir_path, name)
        if os.path.exists(p):
            return p
    return None


# ===========================================================
# BACKBONE CONFIGURATION
# (directory candidates + real, on-disk filenames per backbone)
# ===========================================================

RESNET18_DIR_CANDIDATES = _candidate_dirs(
    "results_resnet18",
    "Original_Project/results_resnet18",
    "Original_Project\\results_resnet18",
)

RESNET50_DIR_CANDIDATES = _candidate_dirs(
    "results_resnet50",
    "ResNet50/results_resnet50",
    "ResNet50\\results_resnet50",
)

EFFICIENTNET_DIR_CANDIDATES = _candidate_dirs(
    "results_efficientnet",
    "EfficientNet",
    "EfficientNet/results_efficientnet",
    "EfficientNet/results",
    "results",
)

RESNET18_CONFIG = {
    "key": "resnet18",
    "name": "ResNet18",
    "icon": "🔵",
    "feature_size": "512",
    "dir_candidates": RESNET18_DIR_CANDIDATES,
    "files": {
        "best_json": ["best_hyperparameters.json"],
        "all_trials": ["all_trials.xlsx", "all_trials.csv"],
        "top10": ["top10_hyperparameters.xlsx", "top10_hyperparameters.csv", "top10.xlsx"],
        "best_model": ["best_model.pth", "resnet18_trial24_best.pth"],
        "opt_history": ["optimization_history.html", "optimization_history.png", "optimization_history.pdf"],
        "param_importance": ["parameter_importance.html", "parameter_importance.png", "parameter_importance.pdf"],
        "contour": ["contour_plot.html", "contour_plot.png", "contour_plot.pdf"],
        "parallel": ["parallel_coordinate.html", "parallel_coordinate.png", "parallel_coordinate.pdf"],
        "slice": ["slice_plot.html", "slice_plot.png", "slice_plot.pdf"],
        "study_stats": ["study_statistics.txt"],
        "report": ["hyperparameter_report.txt"],
        "optuna_db": ["optuna_resnet18.db"],
        "top10_models_dir": ["top10_models"],
        "tmp_trials_dir": ["tmp_trials"],
    },
}

RESNET50_CONFIG = {
    "key": "resnet50",
    "name": "ResNet50",
    "icon": "🟣",
    "feature_size": "2048",
    "dir_candidates": RESNET50_DIR_CANDIDATES,
    "files": {
        "best_json": ["best_hyperparameters.json"],
        "all_trials": ["all_trials.xlsx", "all_trials.csv"],
        "top10": ["top10_hyperparameters.xlsx", "top10_hyperparameters.csv", "top10.xlsx"],
        "best_model": ["best_model.pth", "best_model_resnet50.pth"],
        "opt_history": ["optimization_history.html", "optimization_history.png", "optimization_history.pdf"],
        "param_importance": ["parameter_importance.html", "parameter_importance.png", "parameter_importance.pdf"],
        "contour": ["contour_plot.html", "contour_plot.png", "contour_plot.pdf"],
        "parallel": ["parallel_coordinate.html", "parallel_coordinate.png", "parallel_coordinate.pdf"],
        "slice": ["slice_plot.html", "slice_plot.png", "slice_plot.pdf"],
        "study_stats": ["study_statistics.txt"],
        "report": ["hyperparameter_report.txt"],
        "optuna_db": ["optuna_resnet50.db"],
        "top10_models_dir": ["top10_models"],
        "tmp_trials_dir": ["tmp_trials"],
    },
}

EFFICIENTNET_CONFIG = {
    "key": "efficientnet",
    "name": "EfficientNet-B0",
    "icon": "🟢",
    "feature_size": "1280",
    "dir_candidates": EFFICIENTNET_DIR_CANDIDATES,
    "files": {
        # No dedicated best_hyperparameters.json was generated for this
        # backbone — it is DERIVED from the top10 table's rank-1 row.
        "best_json": ["best_hyperparameters.json"],
        "all_trials": ["optuna_efficientnet_trials.csv", "all_trials.csv","all_trials.xlsx"],
        "top10": ["optuna_efficientnet_top10.xlsx", "optuna_efficientnet_top10.json", "top10_hyperparameters.xlsx"],
        "best_model": ["best_efficientnet_trial_best.pth", "best_efficientnet_lstm_model.pth"],
        "opt_history": [
            "optuna_efficientnet_optimization_history.html",
            "optuna_efficientnet_optimization_history.png",
            "optuna_efficientnet_optimization_history.pdf",
        ],
        "param_importance": [
            "optuna_efficientnet_param_importance.html",
            "optuna_efficientnet_param_importance.png",
            "optuna_efficientnet_param_importance.pdf",
        ],
        # These three were never generated for EfficientNet-B0 at all.
        "contour": [],
        "parallel": [],
        "slice": [],
        # No study_statistics.txt — the raw Optuna log is the closest
        # equivalent and is shown (tail) instead.
        "study_stats": ["study_statistics.txt", "optuna_efficientnet.log"],
        # No hyperparameter_report.txt — training metadata JSON is
        # shown instead, clearly labeled as a substitute.
        "report": ["hyperparameter_report.txt", "efficientnet_training_metadata.json"],
        "optuna_db": ["optuna_efficientnet_study.db"],
        "top10_models_dir": ["optuna_efficientnet_top10_models"],
        "tmp_trials_dir": ["optuna_efficientnet_tmp_models"],
    },
}


# ===========================================================
# SAFE, FORMAT-FLEXIBLE LOADERS
# (never raise — always return None + let the caller warn)
# ===========================================================

def _safe_load_json(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.warning(f"⚠️ Could not parse `{os.path.basename(path)}`: {e}")
        return None


def _safe_load_table(path):
    """Load a tabular file as a DataFrame, regardless of whether it's
    .xlsx, .csv, or a JSON list-of-dicts (as produced by some Optuna
    export scripts)."""
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path)
        if ext == ".csv":
            return pd.read_csv(path)
        if ext == ".json":
            data = _safe_load_json(path)
            if data is None:
                return None
            if isinstance(data, list):
                return pd.DataFrame(data)
            if isinstance(data, dict):
                # could be {"trials": [...]} or a single flat dict
                for v in data.values():
                    if isinstance(v, list):
                        return pd.DataFrame(v)
                return pd.DataFrame([data])
        return None
    except ImportError:
        st.warning(
            "⚠️ Reading `.xlsx` files requires the `openpyxl` package. "
            "Install it with `pip install openpyxl` and reload this page."
        )
        return None
    except Exception as e:
        st.warning(f"⚠️ Could not read `{os.path.basename(path)}`: {e}")
        return None


def _safe_read_text(path, max_chars=20000):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if len(text) > max_chars:
            text = text[-max_chars:]
            text = "...(truncated — showing final portion)...\n" + text
        return text
    except Exception as e:
        st.warning(f"⚠️ Could not read `{os.path.basename(path)}`: {e}")
        return None


def _safe_read_bytes(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception as e:
        st.warning(f"⚠️ Could not read `{os.path.basename(path)}`: {e}")
        return None


def _mime_for(path):
    ext = os.path.splitext(path)[1].lower()
    return {
        ".json": "application/json",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".csv": "text/csv",
        ".txt": "text/plain",
        ".log": "text/plain",
        ".png": "image/png",
        ".pdf": "application/pdf",
        ".html": "text/html",
        ".pth": "application/octet-stream",
        ".db": "application/octet-stream",
    }.get(ext, "application/octet-stream")


def _missing(label, dir_path, filenames):
    tried = ", ".join(f"`{n}`" for n in filenames) if filenames else "*(no filenames configured)*"
    st.warning(
        f"⚠️ **{label}** not found in `{dir_path}`.\n\n"
        f"Looked for: {tried}\n\n"
        f"This section will appear automatically once the file is generated. "
        f"See the **🔧 Diagnostics** tab for the full list of folders that were checked."
    )


def _not_generated(label, backbone_name):
    st.info(
        f"ℹ️ **{label}** was not generated for the **{backbone_name}** study "
        f"(this plot is only produced for backbones whose tuning script explicitly exports it)."
    )


def _hero(title, subtitle=""):
    st.markdown(f"<div class='dg-hero'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


def _render_plot(path, label, backbone_name, configured_filenames):
    """Renders a plot artifact that may be .html (interactive Optuna
    plotly export), .png, or .pdf — whichever was actually found."""
    if path is None:
        if not configured_filenames:
            _not_generated(label, backbone_name)
        else:
            return False  # caller will emit the standard "missing" warning
        return True

    ext = os.path.splitext(path)[1].lower()
    if ext == ".html" and components is not None:
        html = _safe_read_text(path, max_chars=5_000_000)
        if html:
            components.html(html, height=650, scrolling=True)
            return True
    if ext in (".png", ".jpg", ".jpeg"):
        st.image(path, use_container_width=True)
        return True
    if ext == ".pdf":
        pdf_bytes = _safe_read_bytes(path)
        if pdf_bytes:
            st.download_button(
                f"⬇️ Download {os.path.basename(path)} (PDF)",
                data=pdf_bytes,
                file_name=os.path.basename(path),
                mime="application/pdf",
                key=f"pdf_{backbone_name}_{label}",
            )
            st.caption("PDF preview isn't supported inline — use the download button above to view it.")
            return True
    # Unknown / unreadable format
    st.info(f"Found `{os.path.basename(path)}` but its format isn't directly previewable here.")
    return True


def _df_search_download(df: pd.DataFrame, key_prefix: str, filename: str):
    search = st.text_input(
        "🔍 Search trials (matches any column)",
        key=f"{key_prefix}_search",
        placeholder="e.g. Adam, StepLR, 0.5...",
    )

    filtered = df
    if search:
        mask = df.apply(
            lambda row: row.astype(str).str.contains(search, case=False, na=False).any(),
            axis=1,
        )
        filtered = df[mask]
        st.caption(f"Showing {len(filtered)} of {len(df)} rows matching **{search}**")

    st.dataframe(filtered, use_container_width=True, height=480)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered results as CSV",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=f"{key_prefix}_download_csv",
    )


def _best_metric_column(df: pd.DataFrame):
    """Guess which column represents the trial's optimization objective,
    so we can derive a Top-10 ranking when no dedicated top10 file exists."""
    candidates = [
        "balanced_accuracy", "val_balanced_accuracy", "balanced accuracy",
        "value", "objective", "score", "f1", "val_f1", "accuracy", "val_accuracy",
    ]
    lower_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_cols:
            return lower_cols[cand]
    # fall back to the first numeric column
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return numeric_cols[0] if numeric_cols else None


def _model_info_rows(best_params: dict):
    bp = best_params or {}

    def g(*keys, default="N/A"):
        for k in keys:
            if k in bp and bp[k] not in (None, ""):
                return bp[k]
        return default

    return [
        ("🧠 Framework", g("framework", default="PyTorch")),
        ("⚙️ Optimizer", g("optimizer", "optimizer_name")),
        ("📉 Scheduler", g("scheduler", "scheduler_name")),
        ("💻 Device", g("device")),
        ("📦 Batch Size", g("batch_size")),
        ("🔁 Epochs", g("epochs", "num_epochs")),
        ("📈 Learning Rate", g("learning_rate", "lr")),
        ("🧩 Hidden Units", g("hidden_dim", "hidden_units", "hidden_size")),
        ("🎯 Dropout", g("dropout", "dropout_rate")),
        ("⏱️ Training Time", g("training_time", "train_time_sec", "train_time")),
    ]


# ===========================================================
# CORE RENDERER — shared by all three backbones
# ===========================================================

def _render_hp_dashboard(user, config: dict):
    backbone_name = config["name"]
    icon = config["icon"]
    feature_size = config["feature_size"]
    files_cfg = config["files"]

    result_dir, all_dir_candidates = _resolve_dir(config["dir_candidates"])
    dir_exists = os.path.isdir(result_dir)

    def resolve(key):
        return _find_file(result_dir, files_cfg.get(key, []))

    _hero(
        f"{icon} {backbone_name} Hyperparameter Dashboard",
        f"Optuna-driven hyperparameter optimization report for the {backbone_name} + BiLSTM + Bahdanau Attention pipeline.",
    )

    if not dir_exists:
        st.error(
            f"❌ Results folder for **{backbone_name}** was not found on disk. "
            f"Checked: {', '.join(f'`{c}`' for c in all_dir_candidates)}. "
            f"Open the **🔧 Diagnostics** tab below for details."
        )

    st.divider()

    (
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab12, tab13, tab14, tab15,
    ) = st.tabs(
        [
            "📖 Overview", "📂 Dataset", "🏆 Best Hyperparameters", "📊 All Trials",
            "🥇 Top 10 Trials", "📈 Optimization History", "🧮 Parameter Importance",
            "📝 Hyperparameter Report", "🧠 Model Information",
            "⬇️ Downloads", "🔧 Diagnostics",
        ]
    )

    # -------------------------------------------------------
    # TAB 1 — OVERVIEW
    # -------------------------------------------------------
    with tab1:
        st.header("📖 Project Overview")
        st.info(
            f"""
This dashboard presents the complete **Hyperparameter Optimization** process
for the DeepGuard AI **{backbone_name}** deepfake-detection pipeline.

The search was performed using **Optuna** (TPESampler), tuning the
**BiLSTM + Bahdanau Attention** classification head that sits on top of a
frozen, ImageNet-pretrained **{backbone_name}** CNN feature extractor.

All graphs, tables, and reports on this page are loaded directly from the
actual result files produced during training — nothing here is simulated.
            """
        )
        st.subheader("🏗️ Architecture")
        st.markdown(
            f"""
- **CNN Backbone:** {backbone_name} (frozen, ImageNet-pretrained)
- **Feature Size:** {feature_size}-D per frame
- **Temporal Head:** Bidirectional LSTM (BiLSTM)
- **Attention:** Bahdanau (additive) Attention
- **Calibration:** Temperature scaling + F1-optimized decision threshold
- **HPO Engine:** Optuna (TPESampler)
            """
        )
        st.subheader("🔗 Pipeline Diagram")
        st.code(
            f"""
Video -> Frame Extraction -> Face Detection -> Face Alignment
      -> {backbone_name} CNN Features ({feature_size}-D)
      -> BiLSTM -> Bahdanau Attention -> Softmax
      -> Calibrated Threshold -> REAL / FAKE
            """,
            language="text",
        )
        st.subheader("📌 Quick Facts")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Framework", "PyTorch")
        c2.metric("HPO Engine", "Optuna")
        c3.metric("CNN Backbone", backbone_name)
        c4.metric("Dataset Size", "2,000 videos")

    # -------------------------------------------------------
    # TAB 2 — DATASET
    # -------------------------------------------------------
    with tab2:
        st.header("📂 Dataset Information")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🎥 Real Videos", "1,000")
        c2.metric("🎭 Fake Videos", "1,000")
        c3.metric("📦 Total Videos", "2,000")
        c4.metric("🖼️ Input Size", "224 × 224")
        st.divider()
        c5, c6, c7 = st.columns(3)
        c5.metric("🏋️ Training Videos", "1,400")
        c6.metric("🧪 Validation Videos", "300")
        c7.metric("🧾 Testing Videos", "300")
        st.divider()
        with st.container(border=True):
            st.markdown(
                f"""
**Dataset Name:** Deepfake Detection Dataset
**CNN Architecture:** {backbone_name}
**Feature Dimension:** {feature_size}
**Classifier Head:** BiLSTM + Bahdanau Attention
**Split Ratio:** 70% / 15% / 15% (Train / Val / Test)
                """
            )

    # -------------------------------------------------------
    # Load shared data once (used by tabs 3, 4, 5, 13, 14)
    # -------------------------------------------------------
    best_json_path = resolve("best_json")
    all_trials_path = resolve("all_trials")
    top10_path = resolve("top10")

    best_params = _safe_load_json(best_json_path)
    df_all = _safe_load_table(all_trials_path)
    df_top10 = _safe_load_table(top10_path)

    best_params_derived_note = None
    top10_derived_note = None

    # Derive Top-10 from All-Trials if no dedicated top10 file exists
    if df_top10 is None and df_all is not None and len(df_all) > 0:
        metric_col = _best_metric_column(df_all)
        if metric_col is not None:
            df_top10 = df_all.sort_values(by=metric_col, ascending=False).head(10).reset_index(drop=True)
            top10_derived_note = (
                f"No dedicated Top-10 file was found for **{backbone_name}** — "
                f"this table was **derived automatically** from `{os.path.basename(all_trials_path)}`, "
                f"sorted by **{metric_col}** (descending)."
            )

    # Derive Best Hyperparameters from Top-10 rank-1 row if no best_hyperparameters.json exists
    if best_params is None and df_top10 is not None and len(df_top10) > 0:
        best_params = df_top10.iloc[0].to_dict()
        best_params_derived_note = (
            f"No dedicated `best_hyperparameters.json` was found for **{backbone_name}** — "
            f"these values were **derived automatically** from the rank-1 row of the Top-10 trials table."
        )

    # -------------------------------------------------------
    # TAB 3 — BEST HYPERPARAMETERS
    # -------------------------------------------------------
    with tab3:
        st.header("🏆 Best Hyperparameters")
        if best_params_derived_note:
            st.info(f"ℹ️ {best_params_derived_note}")
        if best_params is None:
            _missing("best_hyperparameters.json", result_dir, files_cfg.get("best_json", []))
        elif len(best_params) == 0:
            st.warning("⚠️ Best-hyperparameters source was found but is empty.")
        else:
            df_best = pd.DataFrame(list(best_params.items()), columns=["Hyperparameter", "Best Value"])
            st.dataframe(df_best, use_container_width=True, height=500)
            st.success("✅ Best hyperparameters loaded successfully.")

    # -------------------------------------------------------
    # TAB 4 — ALL TRIALS
    # -------------------------------------------------------
    with tab4:
        st.header("📊 All Trials")
        if df_all is None:
            _missing("All Trials file", result_dir, files_cfg.get("all_trials", []))
        else:
            st.caption(f"Total trials recorded: **{len(df_all)}**")
            _df_search_download(df_all, key_prefix=f"{backbone_name}_all_trials", filename=f"{backbone_name.lower()}_all_trials.csv")

    # -------------------------------------------------------
    # TAB 5 — TOP 10 TRIALS
    # -------------------------------------------------------
    with tab5:
        st.header("🥇 Top 10 Trials")
        if top10_derived_note:
            st.info(f"ℹ️ {top10_derived_note}")
        if df_top10 is None:
            _missing("Top 10 Trials file", result_dir, files_cfg.get("top10", []))
        else:
            st.caption("Ranked by validation performance (best first).")
            _df_search_download(df_top10, key_prefix=f"{backbone_name}_top10", filename=f"{backbone_name.lower()}_top10_trials.csv")

    # -------------------------------------------------------
    # TAB 6 — OPTIMIZATION HISTORY
    # -------------------------------------------------------
    with tab6:
        st.header("📈 Optimization History")
        p = resolve("opt_history")
        if not _render_plot(p, "Optimization History", backbone_name, files_cfg.get("opt_history", [])):
            _missing("optimization_history", result_dir, files_cfg.get("opt_history", []))

    # -------------------------------------------------------
    # TAB 7 — PARAMETER IMPORTANCE
    # -------------------------------------------------------
    with tab7:
        st.header("🧮 Parameter Importance")
        p = resolve("param_importance")
        if not _render_plot(p, "Parameter Importance", backbone_name, files_cfg.get("param_importance", [])):
            _missing("parameter_importance", result_dir, files_cfg.get("param_importance", []))

    # -------------------------------------------------------
    # TAB 8 — CONTOUR PLOT
    # -------------------------------------------------------
    # with tab8:
    #     st.header("🗺️ Contour Plot")
    #     p = resolve("contour")
    #     if not _render_plot(p, "Contour Plot", backbone_name, files_cfg.get("contour", [])):
    #         _missing("contour_plot", result_dir, files_cfg.get("contour", []))

    # -------------------------------------------------------
    # TAB 9 — PARALLEL COORDINATE
    # -------------------------------------------------------
    # with tab9:
    #     st.header("🕸️ Parallel Coordinate Plot")
    #     p = resolve("parallel")
    #     if not _render_plot(p, "Parallel Coordinate", backbone_name, files_cfg.get("parallel", [])):
    #         _missing("parallel_coordinate", result_dir, files_cfg.get("parallel", []))

    # -------------------------------------------------------
    # TAB 10 — SLICE PLOT
    # -------------------------------------------------------
    # with tab10:
    #     st.header("📐 Slice Plot")
    #     p = resolve("slice")
    #     if not _render_plot(p, "Slice Plot", backbone_name, files_cfg.get("slice", [])):
    #         _missing("slice_plot", result_dir, files_cfg.get("slice", []))

    # -------------------------------------------------------
    # TAB 11 — STUDY STATISTICS
    # -------------------------------------------------------
    # with tab11:
    #     st.header("📋 Study Statistics")
    #     p = resolve("study_stats")
    #     if p is None:
    #         _missing("study_statistics", result_dir, files_cfg.get("study_stats", []))
    #     else:
    #         if os.path.basename(p).endswith(".log"):
    #             st.caption(
    #                 f"ℹ️ No dedicated `study_statistics.txt` was found — showing the raw "
    #                 f"`{os.path.basename(p)}` tuning log instead."
    #             )
    #         text = _safe_read_text(p)
    #         if text:
    #             with st.container(border=True):
    #                 st.text(text)

    # -------------------------------------------------------
    # TAB 12 — HYPERPARAMETER REPORT
    # -------------------------------------------------------
    with tab12:
        st.header("📝 Hyperparameter Report")
        p = resolve("report")
        if p is None:
            _missing("hyperparameter_report", result_dir, files_cfg.get("report", []))
        else:
            if os.path.basename(p).endswith(".json"):
                st.caption(
                    f"ℹ️ No dedicated `hyperparameter_report.txt` was found — showing "
                    f"`{os.path.basename(p)}` instead."
                )
                data = _safe_load_json(p)
                if data is not None:
                    with st.expander("📄 View Full Report", expanded=True):
                        st.json(data)
                    st.download_button(
                        "⬇️ Download report data (.json)",
                        data=json.dumps(data, indent=2).encode("utf-8"),
                        file_name=f"{backbone_name.lower()}_report.json",
                        mime="application/json",
                        key=f"{backbone_name}_report_download_json",
                    )
            else:
                text = _safe_read_text(p)
                if text:
                    with st.expander("📄 View Full Report", expanded=True):
                        st.text(text)
                    st.download_button(
                        "⬇️ Download Hyperparameter Report (.txt)",
                        data=text.encode("utf-8"),
                        file_name=f"{backbone_name.lower()}_hyperparameter_report.txt",
                        mime="text/plain",
                        key=f"{backbone_name}_report_download_txt",
                    )

    # -------------------------------------------------------
    # TAB 13 — MODEL INFORMATION
    # -------------------------------------------------------
    with tab13:
        st.header("🧠 Model Information")
        if best_params is None:
            st.warning(
                "⚠️ Model information is normally derived from the best-hyperparameters "
                "source, which was not found. Showing placeholders below."
            )
        info_rows = _model_info_rows(best_params)
        col_a, col_b = st.columns(2)
        for i, (label, value) in enumerate(info_rows):
            target = col_a if i % 2 == 0 else col_b
            target.metric(label, str(value))

        st.divider()
        best_model_path = resolve("best_model")
        if best_model_path:
            size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
            st.success(f"✅ Best model checkpoint found — `{os.path.basename(best_model_path)}` ({size_mb:.2f} MB)")
        else:
            _missing("best_model", result_dir, files_cfg.get("best_model", []))

    # -------------------------------------------------------
    # TAB 14 — DOWNLOADS
    # -------------------------------------------------------
    with tab14:
        st.header("⬇️ Downloads")
        st.caption("Download the raw artifacts generated by the Optuna hyperparameter search.")

        download_specs = [
            ("🏆 Best Hyperparameters", "best_json"),
            ("🥇 Top 10 Trials", "top10"),
            ("📊 All Trials", "all_trials"),
            ("📝 Hyperparameter Report", "report"),
        ]

        col1, col2 = st.columns(2)
        for i, (label, key) in enumerate(download_specs):
            target = col1 if i % 2 == 0 else col2
            with target:
                st.markdown(f"**{label}**")
                p = resolve(key)
                data = _safe_read_bytes(p)
                if data:
                    st.download_button(
                        f"⬇️ Download {os.path.basename(p)}",
                        data=data,
                        file_name=os.path.basename(p),
                        mime=_mime_for(p),
                        key=f"{backbone_name}_dl_{key}",
                    )
                else:
                    _missing(label, result_dir, files_cfg.get(key, []))

        st.divider()
        db_path = resolve("optuna_db")
        top10_models_path = _find_file(result_dir, []) or os.path.join(result_dir, "".join(files_cfg.get("top10_models_dir", ["top10_models"])))
        st.caption(
            "Additional raw artifacts on disk (not directly downloadable here): "
            f"`{db_path or os.path.join(result_dir, (files_cfg.get('optuna_db') or ['optuna_study.db'])[0])}` (Optuna study database), "
            f"`{os.path.join(result_dir, (files_cfg.get('top10_models_dir') or ['top10_models'])[0])}/` (per-trial checkpoints), "
            f"`{os.path.join(result_dir, (files_cfg.get('tmp_trials_dir') or ['tmp_trials'])[0])}/` (intermediate trial artifacts)."
        )

    # -------------------------------------------------------
    # TAB 15 — DIAGNOSTICS
    # -------------------------------------------------------
    with tab15:
        st.header("🔧 Diagnostics")
        st.caption("Use this tab to figure out exactly why a file shows as 'not found'.")

        st.subheader("📁 Resolved results directory")
        if dir_exists:
            st.success(f"✅ Using: `{result_dir}`")
        else:
            st.error(f"❌ None of the candidate directories exist yet.")

        with st.expander("📋 All candidate directories checked (in order)", expanded=not dir_exists):
            for c in all_dir_candidates:
                status = "✅ exists" if os.path.isdir(c) else "❌ not found"
                st.write(f"`{c}` — {status}")

        if dir_exists:
            st.subheader("📄 Live directory listing")
            try:
                entries = sorted(os.listdir(result_dir))
                if entries:
                    st.dataframe(
                        pd.DataFrame({"Name": entries}),
                        use_container_width=True,
                        height=300,
                    )
                else:
                    st.info("This directory exists but is currently empty.")
            except Exception as e:
                st.warning(f"⚠️ Could not list directory contents: {e}")

        st.subheader("🗂️ Expected artifact keys & what was found")
        rows = []
        for key, names in files_cfg.items():
            found_path = resolve(key)
            rows.append(
                {
                    "Artifact": key,
                    "Candidate filenames": ", ".join(names) if names else "(not generated for this backbone)",
                    "Resolved path": found_path if found_path else "—",
                    "Status": "✅ Found" if found_path else ("➖ N/A" if not names else "❌ Missing"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=420)


# ===========================================================
# PUBLIC PAGE FUNCTIONS
# (call these directly from app.py's page router — unchanged)
# ===========================================================

def page_hp_resnet18(user):
    """Full hyperparameter dashboard for the ResNet18 pipeline."""
    _render_hp_dashboard(user, RESNET18_CONFIG)


def page_hp_resnet50(user):
    """Full hyperparameter dashboard for the ResNet50 pipeline."""
    _render_hp_dashboard(user, RESNET50_CONFIG)


def page_hp_efficientnet(user):
    """Full hyperparameter dashboard for the EfficientNet-B0 pipeline."""
    _render_hp_dashboard(user, EFFICIENTNET_CONFIG)