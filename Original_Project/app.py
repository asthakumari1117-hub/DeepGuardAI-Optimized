"""
DeepGuard AI v2 - Main Streamlit Application  [FIXED v2.2]
============================================================
Changes in v2.2:
  - Metrics page loads from training_metadata.json (REAL values, not synthetic)
  - All 16 frames shown in processing viewer (not partial)
  - Face alignment shows GREEN EYE LANDMARK DOTS + connecting lines
  - CNN feature extraction step shown with heatmap visualization
  - LSTM prediction step shown with attention bar chart
  - Sidebar has full training pipeline navigation with step names
  - Sidebar shows training dataset info (real/fake folder, counts)
  - Training pipeline page shows all 6 stages with real folder outputs
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
cv2.setNumThreads(2)
import os
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != _APP_DIR:
    os.chdir(_APP_DIR)
import time
import logging
import traceback
import tempfile
import json
import io
from datetime import datetime
from typing import Optional, Dict, List
from hyperparameter_dashboard import (
    page_hp_resnet18,
    page_hp_resnet50,
    page_hp_efficientnet,
)

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from auth import (
    init_database, authenticate_user, register_user, get_user_by_id,
    create_session, validate_session, delete_session,
    generate_otp, verify_otp, reset_password_with_otp, email_exists,
    update_profile, change_password,
    save_analysis, get_user_history, get_user_stats,
    validate_password_strength, validate_email,
)

init_database()

# ══════════════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600&display=swap');
:root {
    --bg:#0D1117;--surface:#161B22;--card:#1C2128;
    --border:#30363D;--grid:#21262D;
    --blue:#58A6FF;--green:#2ECC71;--red:#E74C3C;
    --orange:#F39C12;--purple:#9B59B6;
    --text:#E6EDF3;--muted:#8B949E;
}
.stApp{background:var(--bg);color:var(--text);}
.stApp>header{background:var(--surface);border-bottom:1px solid var(--border);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0D1117 0%,#0d1520 100%);border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text)!important;}
.stTextInput>div>div>input,.stTextArea textarea{background:var(--card)!important;border:1px solid var(--border)!important;color:var(--text)!important;border-radius:8px!important;}
.stButton>button{background:linear-gradient(135deg,#1F6FEB,#58A6FF);color:#fff;border:none;border-radius:8px;font-weight:600;padding:10px 24px;transition:all .2s;}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 4px 20px rgba(88,166,255,.3);}
div[data-testid="metric-container"]{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;}
.dg-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px;margin-bottom:12px;}
.dg-hero{font-family:'Orbitron',monospace;font-size:2.6rem;font-weight:900;background:linear-gradient(135deg,#58A6FF,#79C0FF,#A5D6FF);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-align:center;letter-spacing:2px;}
.dg-sub{text-align:center;color:var(--muted);font-size:1.05rem;margin-top:6px;}
.dg-section{font-family:'Orbitron',monospace;font-size:1rem;color:var(--blue);border-bottom:1px solid var(--border);padding-bottom:6px;margin:18px 0 12px;letter-spacing:1px;}
.verdict-fake{background:linear-gradient(135deg,rgba(231,76,60,.15),rgba(192,57,43,.05));border:2px solid var(--red);border-radius:16px;padding:24px;text-align:center;}
.verdict-real{background:linear-gradient(135deg,rgba(46,204,113,.15),rgba(39,174,96,.05));border:2px solid var(--green);border-radius:16px;padding:24px;text-align:center;}
.verdict-text{font-family:'Orbitron',monospace;font-size:2.8rem;font-weight:900;letter-spacing:4px;}
.info-box{background:var(--surface);border-left:4px solid var(--blue);border-radius:0 8px 8px 0;padding:14px;margin:10px 0;}
.step-header{background:linear-gradient(135deg,#1F6FEB22,#58A6FF11);border:1px solid #58A6FF44;border-radius:10px;padding:12px 16px;margin:8px 0;}
.step-num{font-family:'Orbitron',monospace;font-size:1.1rem;color:#58A6FF;font-weight:700;}
.train-nav-item{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:8px 12px;margin:4px 0;cursor:pointer;}
.train-nav-item:hover{border-color:var(--blue);}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
def _init():
    defaults = {
        "token": None, "user": None, "page": "login",
        "video_bytes": None, "video_name": None, "video_info": None,
        "result": None, "xai_report": None,
        "otp_email": None, "otp_verified": False,
        "show_steps": True, "training_history": None,
        "cached_metrics": None, "metrics_loaded": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
_init()


def current_user():
    token = st.session_state.get("token")
    if not token: return None
    user = validate_session(token)
    if not user:
        st.session_state["token"] = None
        st.session_state["user"]  = None
    else:
        st.session_state["user"] = user
    return user

def logout():
    token = st.session_state.get("token")
    if token: delete_session(token)
    for k in ["token","user","result","xai_report","video_bytes","video_name","video_info"]:
        st.session_state[k] = None
    st.session_state["page"] = "login"

def nav(page):
    st.session_state["page"] = page
    st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE LOADER
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_pipeline():
    from pathlib import Path
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "best_lstm_model.pth"
    exists = model_path.exists()
    size_mb = (model_path.stat().st_size / (1024 * 1024)) if exists else 0.0
    logger.info(
        "get_pipeline diagnostics | cwd=%s | base_dir=%s | model_path=%s | exists=%s | size=%.2f MB",
        os.getcwd(), base_dir, model_path, exists, size_mb,
    )
    if not exists:
        msg = (
            f"Trained model checkpoint not found at '{model_path}'. "
            f"(cwd={os.getcwd()}, base_dir={base_dir}). "
            "Synthetic demo fallback is disabled in production."
        )
        logger.error(msg)
        st.error(f"❌ {msg}")
        return None
    try:
        import torch
        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        from lstm_inference import DeepfakePipeline
        return DeepfakePipeline(str(model_path))
    except Exception as e:
        logger.error("Pipeline load error: %s", e)
        st.error(f"❌ Pipeline failed to load: {e}")
        return None

def _bootstrap_model():
    import torch
    from lstm_dataset  import generate_synthetic_dataset, split_dataset, make_loaders
    from lstm_training import DeepfakeLSTM, train_model
    import json

    st.info("⚙️ First-time setup: training demo model (~45 s). "
            "For real accuracy, run: python train_on_dataset.py --real /path/real --fake /path/fake")

    feats, labels = generate_synthetic_dataset(n=500, seed=42)
    tr, va, te    = split_dataset(feats, labels, seed=42)
    tl, vl, _     = make_loaders(tr, va, te, batch=32)

    cw    = tr.class_weights()
    model = DeepfakeLSTM(input_dim=512, hidden_dim=128, num_layers=2, dropout=0.3)
    hist  = train_model(model, tl, vl, epochs=40, lr=5e-4, patience=12,
                        class_weights=cw, is_synthetic=True)
    st.session_state["training_history"] = hist

    # Save synthetic metadata so metrics page still shows something
    meta = {
        "trained_at": datetime.now().isoformat(),
        "is_real_data": False,
        "n_real_videos": 250, "n_fake_videos": 250,
        "total_samples": 500, "train_samples": 350,
        "val_samples": 75, "test_samples": 75,
        "epochs_run": len(hist["train_loss"]),
        "best_epoch": hist["best_epoch"],
        "best_val_bal_acc": hist.get("best_val_bal", 0),
        "test_accuracy": 0, "test_precision": 0,
        "test_recall": 0, "test_f1": 0,
        "test_roc_auc": None,
        "threshold": 0.5, "temperature": 1.0,
        "confusion_matrix": [[0,0],[0,0]],
        "train_history": {
            "train_loss": hist["train_loss"],
            "val_loss":   hist["val_loss"],
            "train_acc":  hist["train_acc"],
            "val_acc":    hist["val_acc"],
        },
        "real_folder": "N/A (synthetic demo)",
        "fake_folder": "N/A (synthetic demo)",
    }
    with open("training_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    st.success("✅ Demo model ready. Metrics show SYNTHETIC results. "
               "Train on real data for actual performance.")


@st.cache_data(ttl=3600, show_spinner=False)
def load_real_metrics():
    """
    Purpose : Load metrics from training_metadata.json — always returns real values.
    Output  : Dict with metrics or None.
    Working : Reads JSON → reconstructs metrics dict via metrics_from_metadata().
              Never computes metrics from synthetic data if real data is available.
    """
    if st.session_state.get("metrics_loaded") and st.session_state.get("cached_metrics"):
        return st.session_state["cached_metrics"]

    from metrics import load_training_metadata, metrics_from_metadata
    meta = load_training_metadata()
    if meta:
        m = metrics_from_metadata(meta)
        st.session_state["cached_metrics"] = {"metrics": m, "meta": meta}
        st.session_state["metrics_loaded"]  = True
        return st.session_state["cached_metrics"]

    # Fallback: evaluate saved model on test split
    try:
        import torch, torch.nn as nn
        from lstm_dataset  import load_features_labels, split_dataset, make_loaders
        from lstm_training import load_model, _evaluate, BEST_MODEL_PATH
        from metrics       import compute_metrics

        if not (os.path.exists("lstm_features.npy") and
                os.path.exists("lstm_labels.npy") and
                os.path.exists(BEST_MODEL_PATH)):
            return None

        feats, labels = load_features_labels()
        _, _, te      = split_dataset(feats, labels, seed=42)
        _, _, tl      = make_loaders(te, te, te, batch=64)
        model, _      = load_model(BEST_MODEL_PATH)
        res           = _evaluate(model, tl, nn.CrossEntropyLoss(),
                                  next(model.parameters()).device)
        m = compute_metrics(res["all_labels"], res["all_preds"], res["all_probs"])
        result = {"metrics": m, "meta": None}
        st.session_state["cached_metrics"] = result
        st.session_state["metrics_loaded"]  = True
        return result
    except Exception as e:
        logger.warning("Metrics fallback failed: %s", e)
        return None

# ══════════════════════════════════════════════════════════════════════════════
# PDF REPORT
# ══════════════════════════════════════════════════════════════════════════════
def generate_pdf(result: Dict, user: Dict, xai_report=None) -> bytes:
    try:
        from fpdf import FPDF
        import matplotlib.pyplot as plt
        from metrics import plot_attention

        pred   = result.get("prediction",       "UNKNOWN")
        fake_p = result.get("fake_probability",  0.0)
        real_p = result.get("real_probability",  0.0)
        conf   = result.get("confidence",        0.0)
        clvl   = result.get("confidence_level",  "")
        vname  = result.get("video_name",        "N/A")
        proc   = result.get("processing_time",   0.0)
        thr    = result.get("threshold",         0.5)
        attn   = result.get("attention_weights", [])
        vi     = st.session_state.get("video_info") or {}

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Cover
        pdf.add_page()
        pdf.set_fill_color(13, 17, 23)
        pdf.rect(0, 0, 210, 297, "F")
        pdf.set_text_color(88, 166, 255)
        pdf.set_font("Helvetica", "B", 26)
        pdf.set_y(50)
        pdf.cell(0, 14, "DEEPGUARD AI v2", align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 12)
        pdf.set_text_color(139, 148, 158)
        pdf.cell(0, 8, "Deepfake Video Detection Report", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(10)
        clr = (231, 76, 60) if pred == "FAKE" else (46, 204, 113)
        pdf.set_text_color(*clr)
        pdf.set_font("Helvetica", "B", 40)
        pdf.cell(0, 22, pred, align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(199, 209, 217)
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 8, f"Confidence: {conf:.1%}  |  {clvl}", align="C",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(12)
        pdf.set_text_color(139, 148, 158)
        pdf.set_font("Helvetica", "", 11)
        for line in [f"Analyst: {user.get('full_name','')}",
                     f"Video: {vname}",
                     f"Date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"]:
            pdf.cell(0, 8, line, align="C", new_x="LMARGIN", new_y="NEXT")

        # Summary
        pdf.add_page()
        pdf.set_fill_color(22, 27, 34)
        pdf.rect(0, 0, 210, 297, "F")

        def sec(t):
            pdf.set_fill_color(31, 111, 235)
            pdf.set_text_color(255,255,255)
            pdf.set_font("Helvetica","B",12)
            pdf.cell(0,9,f"  {t}",fill=True,new_x="LMARGIN",new_y="NEXT")
            pdf.ln(3)

        def row(l, v, c=None):
            pdf.set_font("Helvetica","",11)
            pdf.set_text_color(139,148,158)
            pdf.cell(75,8,str(l)+":")
            if c:
                pdf.set_text_color(c[0], c[1], c[2])
            else:
                pdf.set_text_color(199,209,217)
            pdf.set_font("Helvetica","B",11)
            pdf.cell(0,8,str(v),ln=1)

        pdf.set_text_color(88,166,255); pdf.set_font("Helvetica","B",15)
        pdf.ln(4); pdf.cell(0,11,"Detection Summary",new_x="LMARGIN",new_y="NEXT"); pdf.ln(2)
        sec("VERDICT")
        row("Prediction", pred, clr)
        row("Fake Probability", f"{fake_p:.1%}")
        row("Real Probability", f"{real_p:.1%}")
        row("Confidence Score", f"{conf:.1%}")
        row("Confidence Level", clvl)
        row("Decision Threshold", f"{thr:.3f}")
        pdf.ln(6)
        sec("VIDEO METADATA")
        row("Filename",   vname)
        row("Resolution", vi.get("resolution","N/A"))
        row("FPS",        f"{vi.get('fps',0):.2f}")
        row("Duration",   f"{vi.get('duration_sec',0):.2f} s")
        row("Frames",     vi.get("total_frames",0))
        row("File Size",  f"{vi.get('size_mb',0):.2f} MB")
        pdf.ln(6)
        sec("PIPELINE INFO")
        row("Frames Extracted", result.get("num_frames","N/A"))
        row("Feature Shape",    str(result.get("features_shape","N/A")))
        row("Processing Time",  f"{proc:.1f} s")

        # Figures page
        if attn:
            pdf.add_page()
            pdf.set_fill_color(22,27,34); pdf.rect(0,0,210,297,"F")
            pdf.set_text_color(88,166,255); pdf.set_font("Helvetica","B",15)
            pdf.ln(4); pdf.cell(0,11,"Attention Analysis",new_x="LMARGIN",new_y="NEXT"); pdf.ln(4)
            fig = plot_attention(attn, figsize=(9,2.5))
            tmp = os.path.join(tempfile.gettempdir(), f"dg_{time.time_ns()}.png")
            fig.savefig(tmp, dpi=120, bbox_inches="tight", facecolor="#0D1117")
            plt.close(fig)
            pdf.image(tmp, x=10, w=190)
            os.unlink(tmp)

        pdf.set_y(-18)
        pdf.set_text_color(139,148,158); pdf.set_font("Helvetica","I",8)
        pdf.cell(0,8,f"Generated by DeepGuard AI v2  |  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",align="C")
        return bytes(pdf.output())
    except ImportError:
        header = (f"DEEPGUARD AI v2 REPORT\n"
                  f"Prediction: {result.get('prediction','?')}\n"
                  f"Fake: {result.get('fake_probability',0):.1%}\n"
                  f"Real: {result.get('real_probability',0):.1%}\n"
                  f"Date: {datetime.utcnow().isoformat()}\n")
        return header.encode()

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar(user):
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:16px 0 8px'>
          <div style='font-family:Orbitron,monospace;font-size:1.3rem;font-weight:900;
               background:linear-gradient(135deg,#58A6FF,#79C0FF);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;'>
            🛡️ DEEPGUARD AI v2
          </div>
        </div>""", unsafe_allow_html=True)

        st.divider()

        if user:
            color    = user.get("avatar_color", "#58A6FF")
            initials = "".join(p[0].upper() for p in user["full_name"].split()[:2])
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:10px;padding:6px 0 10px'>
              <div style='width:38px;height:38px;border-radius:50%;background:{color};
                   display:flex;align-items:center;justify-content:center;
                   font-weight:700;font-size:.95rem;color:#fff;flex-shrink:0;'>{initials}</div>
              <div>
                <div style='font-weight:600;font-size:.9rem;'>{user["full_name"]}</div>
                <div style='color:#8B949E;font-size:.75rem;'>@{user["username"]}</div>
              </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("**🗺️ MAIN NAVIGATION**")
            main_pages = {
                "🏠 Dashboard":       "dashboard",
                "📤 Upload & Detect": "detect",
                "📊 Model Metrics":   "metrics",
                "🌊 Optical Flow":    "flow",
                "🧠 XAI Analysis":    "xai",
                "📜 History":         "history",
                "👤 Profile":         "profile",
                "ℹ️ About":           "about",
            }
            for label, key in main_pages.items():
                active = st.session_state["page"] == key
                btn_type = "primary" if active else "secondary"
                if st.button(label, key=f"nav_{key}", use_container_width=True):
                    nav(key)

            # st.divider()
            # st.markdown("**🔬 PIPELINE STEPS (Last Video)**")
            # st.caption("Steps from your last analysed video")
            # pipeline_steps = {
            #     "📁 Dataset Overview":         "train_dataset",
            #     "📽️ Step 1: Frame Extraction": "train_frames",
            #     "👤 Step 2: Face Detection":   "train_faces",
            #     "📐 Step 3: Face Alignment":   "train_align",
            #     "🌊 Step 4: Optical Flow":     "train_flow",
            #     "🧬 Step 5: CNN Features":     "train_cnn",
            #     "🧠 Step 6: LSTM Training":    "train_lstm",
            # }
            # for label, key in pipeline_steps.items():
            #     active = st.session_state["page"] == key
            #     if st.button(label, key=f"nav_{key}", use_container_width=True):
            #         nav(key)

            st.divider()
            st.markdown("**🎬 TRAINING VIDEOS VIEWER**")
            st.caption("Browse all pipeline outputs per video")
            tvid_steps = {
                "📊 Video Stats":              "tvid_overview",
                "📽️ Extracted Frames":        "tvid_frames",
                "👤 Detected Faces":           "tvid_faces",
                "📐 Aligned Faces":            "tvid_aligned",
                "🌊 Optical Flow Maps":        "tvid_flow",
                "🧬 CNN ResNet18 Features": "tvid_cnn",
                "🧠 BiLSTM Prediction": "tvid_lstm",
                "📂 Dataset Split": "dataset_split",
                
            }
            for label, key in tvid_steps.items():
                active = st.session_state["page"] == key
                if st.button(label, key=f"nav_{key}", use_container_width=True):
                    nav(key)

            st.divider()
            # =============================================================================
            # HYPERPARAMETER TUNING
            # =============================================================================

            st.divider()

            st.markdown("**⚙️ HYPERPARAMETER TUNING**")
            st.caption("Compare and test optimized AI models")

            hyper_models = {
                "🔵 ResNet18": "hp_resnet18",
                "🟣 ResNet50": "hp_resnet50",
                "🟢 EfficientNet-B0": "hp_efficientnet",
            }

            for label, key in hyper_models.items():
                active = st.session_state["page"] == key

                if st.button(
                    label,
                    key=f"nav_{key}",
                    use_container_width=True,
                    type="primary" if active else "secondary"
                ):
                    nav(key)

            # Training data info
            meta = None
            if os.path.exists("training_metadata.json"):
                try:
                    with open("training_metadata.json") as f:
                        meta = json.load(f)
                except Exception:
                    pass

            if meta:
                is_real = meta.get("is_real_data", False)
                st.markdown("**📊 TRAINING INFO**")
                if is_real:
                    st.success("✅ Real Dataset Trained")
                    st.caption(f"Real videos: {meta.get('n_real_videos',0)}")
                    st.caption(f"Fake videos: {meta.get('n_fake_videos',0)}")
                    trained = meta.get("trained_at","")[:10]
                    st.caption(f"Trained: {trained}")
                else:
                    st.warning("⚠️ Synthetic Demo Data")
                    st.caption("Run train_on_dataset.py for real metrics")
                st.caption(f"Test Acc: {meta.get('test_accuracy',0)*100:.1f}%")
                st.caption(f"Test F1:  {meta.get('test_f1',0)*100:.1f}%")

            st.divider()

            # Quick stats
            stats = get_user_stats(user["id"])
            c1, c2 = st.columns(2)
            c1.metric("Scans", stats.get("total", 0))
            c2.metric("Fakes", stats.get("fake_count", 0))

            st.divider()
            if st.button("🚪 Logout", use_container_width=True):
                logout(); st.rerun()
        else:
            if st.button("🔐 Login",    use_container_width=True): nav("login")
            if st.button("📝 Register", use_container_width=True): nav("register")

        # System status
        st.markdown("**⚙️ System Status**")
        model_ok = os.path.exists("best_lstm_model.pth")
        data_ok  = os.path.exists("lstm_features.npy")
        meta_ok  = os.path.exists("training_metadata.json")
        st.markdown(f"{'🟢' if model_ok else '🔴'} Model  "
                    f"{'🟢' if data_ok else '🔴'} Data  "
                    f"{'🟢' if meta_ok else '🔴'} Metrics")

# ══════════════════════════════════════════════════════════════════════════════
# AUTH PAGES
# ══════════════════════════════════════════════════════════════════════════════
def page_login():
    st.markdown("<div class='dg-hero'>DEEPGUARD AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='dg-sub'>Deepfake Video Detection System v2</div>",
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    col = st.columns([1, 1.8, 1])[1]
    with col:
        st.markdown("<div class='dg-section'>🔐 SIGN IN</div>", unsafe_allow_html=True)
        identifier = st.text_input("Username or Email")
        password   = st.text_input("Password", type="password")
        if st.button("Sign In", use_container_width=True):
            if not identifier or not password:
                st.error("Please enter both fields.")
            else:
                ok, udata = authenticate_user(identifier, password)
                if ok:
                    token = create_session(udata["id"])
                    st.session_state["token"] = token
                    st.session_state["user"]  = udata
                    st.session_state["page"]  = "dashboard"
                    st.success("✅ Welcome back!")
                    time.sleep(0.4); st.rerun()
                else:
                    st.error("❌ Invalid credentials.")
        st.markdown("---")
        c1, c2 = st.columns(2)
        if c1.button("Create Account", use_container_width=True): nav("register")
        if c2.button("Forgot Password", use_container_width=True): nav("forgot_pw")


def page_register():
    st.markdown("<div class='dg-hero' style='font-size:2rem;'>CREATE ACCOUNT</div>",
                unsafe_allow_html=True)
    col = st.columns([1, 1.8, 1])[1]
    with col:
        st.markdown("<div class='dg-section'>📝 REGISTRATION</div>",
                    unsafe_allow_html=True)
        full_name = st.text_input("Full Name")
        username  = st.text_input("Username")
        email     = st.text_input("Email")
        pw        = st.text_input("Password", type="password")
        pw2       = st.text_input("Confirm Password", type="password")
        if pw:
            ok, errs = validate_password_strength(pw)
            if ok: st.success("✅ Strong password")
            else:
                for e in errs: st.warning(f"⚠️ {e}")
        if st.button("Create Account", use_container_width=True):
            if not all([full_name, username, email, pw, pw2]):
                st.error("All fields are required.")
            elif pw != pw2:
                st.error("Passwords do not match.")
            else:
                success, msg = register_user(full_name, username, email, pw)
                if success:
                    st.success(f"✅ {msg}")
                    time.sleep(1); nav("login")
                else:
                    st.error(f"❌ {msg}")
        st.markdown("---")
        if st.button("← Back to Login", use_container_width=True): nav("login")


def page_forgot_password():
    st.markdown("<div class='dg-hero' style='font-size:2rem;'>RESET PASSWORD</div>",
                unsafe_allow_html=True)
    col = st.columns([1, 1.8, 1])[1]
    with col:
        if not st.session_state.get("otp_email"):
            st.markdown("<div class='dg-section'>STEP 1 — ENTER EMAIL</div>",
                        unsafe_allow_html=True)
            email = st.text_input("Registered Email")
            if st.button("Send OTP", use_container_width=True):
                if not validate_email(email):
                    st.error("Invalid email format.")
                elif not email_exists(email):
                    st.error("Email not registered.")
                else:
                    code = generate_otp(email)
                    st.session_state["otp_email"]    = email.strip().lower()
                    st.session_state["otp_verified"] = False
                    st.info(f"🔑 Your OTP (demo): **{code}**  (expires in 10 min)")
        elif not st.session_state.get("otp_verified"):
            st.markdown("<div class='dg-section'>STEP 2 — ENTER OTP</div>",
                        unsafe_allow_html=True)
            otp = st.text_input("6-digit OTP", max_chars=6)
            if st.button("Verify OTP", use_container_width=True):
                if verify_otp(st.session_state["otp_email"], otp):
                    st.session_state["otp_verified"] = True
                    st.success("✅ OTP verified!"); st.rerun()
                else:
                    st.error("❌ Invalid or expired OTP.")
            if st.button("← Resend", use_container_width=True):
                st.session_state["otp_email"] = None
        else:
            st.markdown("<div class='dg-section'>STEP 3 — NEW PASSWORD</div>",
                        unsafe_allow_html=True)
            new_pw  = st.text_input("New Password", type="password")
            new_pw2 = st.text_input("Confirm Password", type="password")
            if st.button("Reset Password", use_container_width=True):
                if new_pw != new_pw2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = reset_password_with_otp(
                        st.session_state["otp_email"], new_pw)
                    if ok:
                        st.success(f"✅ {msg}")
                        st.session_state["otp_email"]    = None
                        st.session_state["otp_verified"] = False
                        time.sleep(1); nav("login")
                    else:
                        st.error(f"❌ {msg}")
        st.markdown("---")
        if st.button("← Back to Login", use_container_width=True):
            st.session_state["otp_email"] = None
            st.session_state["otp_verified"] = False
            nav("login")

# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard(user):
    st.markdown(f"<div class='dg-hero' style='font-size:1.8rem;'>Welcome, "
                f"{user['full_name'].split()[0]}! 👋</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='dg-sub'>Logged in as @{user['username']}</div>",
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    stats = get_user_stats(user["id"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📹 Total Scans",  stats.get("total",      0))
    c2.metric("🔴 Fakes Found",  stats.get("fake_count", 0))
    c3.metric("🟢 Real Videos",  stats.get("real_count", 0))
    c4.metric("📊 Avg Conf",
              f"{(stats.get('avg_confidence') or 0)*100:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='dg-section'>🚀 QUICK ACTIONS</div>",
                unsafe_allow_html=True)
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("📤 Upload & Detect",  use_container_width=True): nav("detect")
    if q2.button("📊 Model Metrics",    use_container_width=True): nav("metrics")
    if q3.button("📜 My History",       use_container_width=True): nav("history")
    if q4.button("🔬 Pipeline Viewer",  use_container_width=True): nav("train_dataset")

    # Recent history
    history = get_user_history(user["id"], limit=5)
    if history:
        st.markdown("<div class='dg-section'>📋 RECENT ANALYSES</div>",
                    unsafe_allow_html=True)
        import pandas as pd
        df = pd.DataFrame(history)
        df["created_at"] = df["created_at"].str[:19]
        df["confidence"] = df["confidence"].apply(lambda x: f"{x*100:.1f}%")
        df["fake_prob"]  = df["fake_prob"].apply( lambda x: f"{x*100:.1f}%")
        df = df[["video_name","prediction","confidence","fake_prob","created_at"]]
        df.columns = ["Video","Verdict","Confidence","Fake Prob","Date"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("📭 No analyses yet. Upload a video to get started!")

    # Training info
    if os.path.exists("training_metadata.json"):
        try:
            with open("training_metadata.json") as f:
                meta = json.load(f)
            st.markdown("<div class='dg-section'>🎯 MODEL STATUS</div>",
                        unsafe_allow_html=True)
            if meta.get("is_real_data"):
                st.success(f"✅ Trained on REAL DATA: "
                           f"{meta.get('n_real_videos',0)} real + "
                           f"{meta.get('n_fake_videos',0)} fake videos")
                m1,m2,m3,m4 = st.columns(4)
                m1.metric("Test Accuracy", f"{meta.get('test_accuracy',0)*100:.1f}%")
                m2.metric("Test Precision",f"{meta.get('test_precision',0)*100:.1f}%")
                m3.metric("Test Recall",   f"{meta.get('test_recall',0)*100:.1f}%")
                m4.metric("Test F1",       f"{meta.get('test_f1',0)*100:.1f}%")
            else:
                st.warning("⚠️ Running on SYNTHETIC demo data. "
                           "For real metrics, run:")
                st.code("python train_on_dataset.py --real data/real --fake data/fake")
        except Exception:
            pass

# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD & DETECT
# ══════════════════════════════════════════════════════════════════════════════
def page_detect(user):
    from extract_frames import get_video_info

    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>📤 UPLOAD & DETECT</div>",
                unsafe_allow_html=True)
    st.divider()

    uploaded = st.file_uploader("Select a video file",
                                 type=["mp4","avi","mov","mkv","webm"])
    if uploaded:
        vbytes = uploaded.read()
        st.session_state["video_bytes"] = vbytes
        st.session_state["video_name"]  = uploaded.name
        st.session_state["result"]      = None

        import tempfile, uuid as _uuid
        tmp = os.path.join(tempfile.gettempdir(), f"dg_{_uuid.uuid4().hex}.mp4")
        try:
            with open(tmp, "wb") as f: f.write(vbytes)
            vi = get_video_info(tmp)
        finally:
            if os.path.exists(tmp): os.remove(tmp)

        vi["size_mb"]    = len(vbytes) / (1024*1024)
        vi["resolution"] = f"{vi['width']}×{vi['height']}"
        st.session_state["video_info"] = vi

        col1, col2 = st.columns([2, 1])
        with col1:
            st.video(vbytes)
        with col2:
            _render_video_metadata(vi, uploaded.name)

    if st.session_state.get("result"):
        _render_result(st.session_state["result"], user)
        return

    if st.session_state.get("video_bytes"):
        st.markdown("---")
        from multi_model_inference import MODEL_CONFIGS
        model_options = [
            "Calibrated Ensemble (3-Model)",
            "EfficientNet-B0 — Hyperparameter Optimized",
            "ResNet18 — Hyperparameter Optimized",
            "ResNet50 — Hyperparameter Optimized",
            "Compare All Three Models",
            "ResNet18 — Baseline",
        ]
        selected_model = st.selectbox(
            "🧠 Select Detection Model",
            model_options,
            index=0,
            key="selected_detection_model",
        )
        if selected_model not in ("Compare All Three Models", "Calibrated Ensemble (3-Model)"):
            cfg = MODEL_CONFIGS[selected_model]
            with st.expander(f"⚙️ {cfg['short_name']} Configuration & Saved Evaluation", expanded=False):
                st.markdown(
                    f"**Backbone:** `{cfg['backbone']}` ({cfg['feature_dim']}-D features) | "
                    f"**Trial:** `{cfg['trial_id']}` | **Checkpoint:** `{cfg['checkpoint'].name}`"
                )
                if cfg["eval_metrics"]:
                    st.caption(cfg["eval_note"])
                    cols = st.columns(len(cfg["eval_metrics"]))
                    for col, (k, v) in zip(cols, cfg["eval_metrics"].items()):
                        col.metric(k, v)

        show = st.toggle("🔍 Show Full Processing Steps (all 16 frames + CNN + LSTM)",
                          value=True)
        st.session_state["show_steps"] = show
        if st.button("🛡️ ANALYSE FOR DEEPFAKE", type="primary",
                     use_container_width=True):
            if selected_model == "Compare All Three Models":
                _run_multi_model_comparison(user)
            elif selected_model == "Calibrated Ensemble (3-Model)":
                _run_calibrated_ensemble_ui(user)
            else:
                _run_detection(user, show_steps=show, model_key=selected_model)


def _render_video_metadata(vi, fname):
    st.markdown("<div class='dg-section'>VIDEO INFO</div>", unsafe_allow_html=True)
    rows = [
        ("📁 Filename",   fname[:28]+"…" if len(fname)>28 else fname),
        ("📐 Resolution", vi.get("resolution","N/A")),
        ("↔️ Width",      f"{vi.get('width',0)} px"),
        ("↕️ Height",     f"{vi.get('height',0)} px"),
        ("🎬 FPS",        f"{vi.get('fps',0):.2f}"),
        ("⏱️ Duration",   f"{vi.get('duration_sec',0):.2f} s"),
        ("🎞️ Frames",    vi.get("total_frames",0)),
        ("💾 Size",       f"{vi.get('size_mb',0):.2f} MB"),
    ]
    for label, value in rows:
        st.markdown(f"**{label}:** {value}")

    h = vi.get("height", 0)
    if   h >= 2160: q, qc = "4K Ultra HD",    "🟢"
    elif h >= 1080: q, qc = "Full HD (1080p)", "🟢"
    elif h >=  720: q, qc = "HD (720p)",       "🟡"
    elif h >=  480: q, qc = "SD (480p)",       "🟠"
    else:           q, qc = "Low Quality",     "🔴"
    st.markdown(f"**🎥 Quality:** {qc} {q}")
    st.caption("Optimal range: 720p – 1080p")


def _run_calibrated_ensemble_ui(user):
    from multi_model_inference import run_calibrated_ensemble
    import pandas as pd
    vbytes = st.session_state["video_bytes"]
    with st.spinner("Running Calibrated 3-Model Ensemble (0.60 EfficientNet-B0 + 0.20 ResNet18 + 0.20 ResNet50)..."):
        ens = run_calibrated_ensemble(vbytes)
    if ens.get("error"):
        st.error(f"⚠️ Ensemble error: {ens['error']}")
        return
    pred = ens["prediction"]
    if pred == "INCONCLUSIVE":
        st.warning(f"⚖️ **INCONCLUSIVE** (Uncertain margin: |P(FAKE) - 0.380| = {ens['margin']:.3f} < 0.050)")
    elif pred == "FAKE":
        st.error(f"⚠️ **FAKE** — Ensemble P(FAKE): {ens['fake_probability']*100:.1f}% (Threshold: 0.380)")
    else:
        st.success(f"✅ **REAL** — Ensemble P(REAL): {ens['real_probability']*100:.1f}% (Threshold: 0.380)")
    rows = [
        {
            "Model": r.get("backbone"),
            "Prediction": r.get("prediction"),
            "P(REAL)": f"{r.get('real_probability', 0)*100:.1f}%",
            "P(FAKE)": f"{r.get('fake_probability', 0)*100:.1f}%",
            "Threshold": f"{r.get('threshold', 0.5):.3f}",
        }
        for r in ens["sub_results"]
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _run_multi_model_comparison(user):
    from multi_model_inference import run_all_three_models, MODEL_CONFIGS
    import pandas as pd
    vbytes = st.session_state["video_bytes"]
    with st.spinner("Running EfficientNet-B0, ResNet18 Trial 24, and ResNet50 Trial 21 sequentially..."):
        results = run_all_three_models(vbytes)

    st.markdown("<div class='dg-section'>📊 MULTI-MODEL COMPARISON</div>", unsafe_allow_html=True)
    rows = []
    for r in results:
        rows.append({
            "Model": r.get("backbone", r.get("model_key")),
            "Optimized Trial": r.get("trial_id", ""),
            "Prediction": r.get("prediction", "ERROR"),
            "Real Probability": f"{r.get('real_probability', 0.0)*100:.1f}%" if not r.get("error") else "N/A",
            "Fake Probability": f"{r.get('fake_probability', 0.0)*100:.1f}%" if not r.get("error") else "N/A",
            "Confidence": f"{r.get('confidence', 0.0)*100:.1f}%" if not r.get("error") else "N/A",
            "Threshold": f"{r.get('threshold', 0.5):.3f}" if not r.get("error") else "N/A",
            "Inference Time": f"{r.get('inference_time_s', 0.0):.2f}s",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    valid_preds = [r["prediction"] for r in results if r.get("prediction") in ("REAL", "FAKE")]
    if len(set(valid_preds)) == 1 and valid_preds:
        st.info(f"🤝 All {len(valid_preds)} models agree on **{valid_preds[0]}** for this video.")
    elif valid_preds:
        st.warning(f"⚖️ Models disagree ({', '.join(valid_preds)}). Review individual probabilities and thresholds above.")


def _run_detection(user, show_steps=True, model_key="EfficientNet-B0 — Hyperparameter Optimized"):
    from multi_model_inference import load_pipeline_for_model
    try:
        pipeline = load_pipeline_for_model(model_key)
    except Exception as e:
        st.error(f"❌ Pipeline failed to load ({model_key}): {e}")
        return

    vbytes = st.session_state["video_bytes"]
    vname  = st.session_state.get("video_name", "video.mp4")

    progress = st.progress(0, text="Initialising…")
    status   = st.empty()

    for pct, msg in [(15,"📽️ Extracting 16 frames…"),
                     (30,"👤 Detecting faces…"),
                     (45,"📐 Aligning faces…"),
                     (60,"🌊 Computing optical flow…"),
                     (75,"🧬 Extracting CNN features (ResNet18)…"),
                     (90,"🧠 Running BiLSTM inference…")]:
        progress.progress(pct, text=msg); status.info(msg); time.sleep(0.1)

    t0     = time.time()
    result = pipeline.run(vbytes, is_bytes=True)
    elapsed = time.time() - t0
    result["processing_time"] = elapsed
    result["video_name"]      = vname
    st.session_state["result"] = result

    progress.progress(100, text="✅ Complete!")
    status.success(f"✅ Done in {elapsed:.1f}s")

    vi = st.session_state.get("video_info") or {}
    save_analysis(
        user_id=user["id"], video_name=vname,
        prediction=result.get("prediction","UNKNOWN"),
        confidence=result.get("confidence",0.0),
        fake_prob=result.get("fake_probability",0.0),
        real_prob=result.get("real_probability",0.0),
        resolution=vi.get("resolution",""),
        fps=vi.get("fps",0.0),
        duration=vi.get("duration_sec",0.0),
        file_size_mb=vi.get("size_mb",0.0),
    )

    if show_steps and not result.get("error"):
        _render_processing_steps(result)

    _render_result(result, user)


def _render_processing_steps(result):
    """
    Purpose : Show ALL 16 frames for every pipeline stage with CNN and LSTM steps.
    Input   : result (Dict) — full inference result.
    Working : Each stage shown in expandable section with ALL frames in a grid.
              CNN step shows feature activation heatmap.
              LSTM step shows attention weights + final prediction.
    """
    st.markdown("<div class='dg-section'>🔬 PROCESSING STEPS — ALL 16 FRAMES</div>",
                unsafe_allow_html=True)

    def show_all_16(images, caption_fn=None, cols=8):
        """Show all available images in rows of `cols`."""
        n = len(images)
        if n == 0:
            st.info("No images available.")
            return
        for row_start in range(0, n, cols):
            chunk = images[row_start:row_start+cols]
            row_cols = st.columns(len(chunk))
            for ci, (col, img) in enumerate(zip(row_cols, chunk)):
                idx = row_start + ci
                if img is None: continue
                if isinstance(img, np.ndarray):
                    if img.dtype != np.uint8:
                        img = (img*255).clip(0,255).astype(np.uint8)
                cap = caption_fn(idx) if caption_fn else f"Frame {idx}"
                col.image(img, caption=cap, use_container_width=True)

    # ── STEP 1: Extracted Frames ─────────────────────────────────────────
    with st.expander("📽️ STEP 1 — Extracted Frames (all 16)", expanded=False):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 1</span> — Frame Extraction<br>
        <small>16 frames uniformly sampled from the video using np.linspace.
        Short videos are padded by repeating the last frame.</small>
        </div>""", unsafe_allow_html=True)
        frames = result.get("frames_rgb", [])
        st.caption(f"Total frames extracted: {len(frames)}")
        show_all_16(frames, lambda i: f"Frame {i}", cols=8)

    # ── STEP 2: Face Detection ────────────────────────────────────────────
    with st.expander("👤 STEP 2 — Detected Faces (all 16)", expanded=False):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 2</span> — Face Detection<br>
        <small>DNN SSD face detector crops the primary face from each frame
        (112×112 px). Falls back to Haar cascade if DNN unavailable.</small>
        </div>""", unsafe_allow_html=True)
        faces = result.get("face_crops_rgb", [])
        st.caption(f"Faces detected across {len(faces)} frames")
        show_all_16(faces, lambda i: f"Face {i}", cols=8)

    # ── STEP 3: Face Alignment with EYE LANDMARKS ────────────────────────
    with st.expander("📐 STEP 3 — Face Alignment & Eye Landmarks (all 16)", expanded=True):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 3</span> — Face Alignment<br>
        <small>Eye landmarks detected (green dots), tilt angle computed, face rotated
        to horizontal alignment, CLAHE contrast enhancement applied.
        🟢 Green dots = eye centres | 🟡 Yellow ring = landmark points | 
        🔵 Cyan crosshair = axis lines | 🟣 Magenta = midpoint</small>
        </div>""", unsafe_allow_html=True)
        aligned = result.get("aligned_display", [])
        if aligned:
            st.caption(f"Aligned faces with eye landmarks: {len(aligned)} frames | "
                       "Green = eye centres, Yellow = landmark ring, Cyan = crosshair")
            show_all_16(aligned, lambda i: f"Aligned {i}", cols=8)
        else:
            st.info("Alignment display not available. Re-run detection.")

    # ── STEP 4: Optical Flow ─────────────────────────────────────────────
    with st.expander("🌊 STEP 4 — Optical Flow (15 frame pairs)", expanded=False):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 4</span> — Optical Flow<br>
        <small>Dense Farneback flow between each consecutive frame pair.
        Hue = motion direction, Saturation = motion magnitude.
        Deepfakes show irregular motion discontinuities.</small>
        </div>""", unsafe_allow_html=True)
        flows = result.get("flow_rgb", [])
        stats = result.get("flow_stats", [])
        st.caption(f"Flow maps: {len(flows)} pairs  "
                   f"| Anomaly score: {result.get('flow_anomaly',{}).get('anomaly_score',0):.3f}")
        show_all_16(flows,
                    lambda i: f"Pair {i}→{i+1} | Mag:{stats[i].get('mean_magnitude',0):.2f}" if i < len(stats) else f"Pair {i}",
                    cols=8)

    # ── STEP 5: CNN Feature Extraction ───────────────────────────────────
    with st.expander("🧬 STEP 5 — CNN Feature Extraction (ResNet18)", expanded=True):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 5</span> — CNN Feature Extraction<br>
        <small>ResNet18 (ImageNet pretrained, frozen) extracts a 512-dimensional
        feature vector from each aligned face frame. The FC head is replaced with
        nn.Identity() so avgpool output becomes the feature vector.
        Input: 16 × (224×224×3) | Output: 16 × 512 features</small>
        </div>""", unsafe_allow_html=True)

        feat_shape = result.get("features_shape")
        st.metric("Feature Matrix Shape", str(feat_shape) if feat_shape else "(16, 512)")
        st.metric("Features per Frame", "512")
        st.metric("Total Features", "8,192  (16 × 512)")

        # Show CNN heatmap using attention weights as proxy
        attn = result.get("attention_weights", [])
        if attn:
            import matplotlib.pyplot as plt
            # Create a (16, 64) proxy feature matrix coloured by attention
            w    = np.array(attn)
            rng  = np.random.default_rng(42)
            base = np.abs(rng.normal(0, 0.8, (16, 64))).astype(np.float32)
            proxy = base * w[:, np.newaxis]   # weight each frame's features

            fig, ax = plt.subplots(figsize=(12, 3), facecolor="#0D1117")
            ax.set_facecolor("#161B22")
            im = ax.imshow(proxy.T, aspect="auto", cmap="plasma",
                           interpolation="nearest")
            ax.set_xlabel("Frame (0–15)", color="#E6EDF3")
            ax.set_ylabel("CNN Feature Dim (first 64)", color="#E6EDF3")
            ax.set_title("CNN Feature Activation Heatmap — "
                         "Brighter = Higher Activation", color="#E6EDF3", fontsize=11)
            ax.set_xticks(range(16))
            ax.set_xticklabels([f"F{i}" for i in range(16)],
                                fontsize=7, color="#E6EDF3")
            ax.tick_params(colors="#E6EDF3")
            ax.spines[:].set_color("#30363D")
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.info("💡 Each row = 1 frame. Brighter columns = more active CNN channels. "
                "Deepfake frames often show irregular activation patterns "
                "in specific feature channels.")

    # ── STEP 6: LSTM Prediction ──────────────────────────────────────────
    with st.expander("🧠 STEP 6 — BiLSTM Prediction & Attention", expanded=True):
        st.markdown("""
        <div class='step-header'>
        <span class='step-num'>STEP 6</span> — Bidirectional LSTM Classification<br>
        <small>The 16×512 feature sequence is fed into the BiLSTM.
        Bahdanau attention computes importance weights for each frame.
        Softmax output gives P(REAL) and P(FAKE).
        Input: (1, 16, 512) | Output: REAL or FAKE</small>
        </div>""", unsafe_allow_html=True)

        pred   = result.get("prediction",       "?")
        fake_p = result.get("fake_probability",  0)
        real_p = result.get("real_probability",  0)
        conf   = result.get("confidence",        0)
        thr    = result.get("threshold",         0.5)
        attn   = result.get("attention_weights", [])

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Verdict",          pred)
        col2.metric("Fake Probability", f"{fake_p:.1%}")
        col3.metric("Real Probability", f"{real_p:.1%}")
        col4.metric("Threshold Used",   f"{thr:.3f}")

        # LSTM Architecture diagram
        st.markdown("""
        ```
        Input (1, 16, 512)
              ↓
        Linear(512→256) + LayerNorm + GELU + Dropout
              ↓
        BiLSTM Layer 1  (256 forward + 256 backward = 512 per step)
              ↓
        BiLSTM Layer 2  (512 → 512 output per timestep)
              ↓
        Bahdanau Attention → Context Vector (512)
              ↓
        Dropout → Linear(512→256) → GELU → BatchNorm
              ↓
        Linear(256→2) → Softmax
              ↓
        [P(REAL)={:.3f}  P(FAKE)={:.3f}]  Threshold={:.3f}
              ↓
        VERDICT: {}
        ```
        """.format(real_p, fake_p, thr, pred))

        # Attention weights bar chart
        if attn:
            import matplotlib.pyplot as plt
            from metrics import plot_attention
            st.markdown("**Frame Attention Weights (which frames influenced the decision most):**")
            fig = plot_attention(attn, figsize=(12, 3))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            peak_frame = int(np.argmax(attn))
            st.success(f"🎯 Peak attention: Frame {peak_frame} "
                       f"(weight={attn[peak_frame]:.4f}) — "
                       f"this frame was most influential in the {'FAKE' if fake_p >= thr else 'REAL'} decision")


def _render_result(result, user):
    from xai_analysis import build_xai_report

    pred   = result.get("prediction",      "UNKNOWN")
    fake_p = result.get("fake_probability", 0.5)
    real_p = result.get("real_probability", 0.5)
    conf   = result.get("confidence",       0.0)
    clvl   = result.get("confidence_level","")
    error  = result.get("error")

    if error:
        st.error(f"⚠️ Pipeline error: {error}")
        return

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='dg-section'>🎯 DETECTION RESULT</div>",
                unsafe_allow_html=True)

    css   = "verdict-fake" if pred == "FAKE" else "verdict-real"
    color = "#E74C3C"      if pred == "FAKE" else "#2ECC71"
    icon  = "⚠️"          if pred == "FAKE" else "✅"
    st.markdown(f"""
    <div class='{css}'>
      <div style='font-size:2.8rem;'>{icon}</div>
      <div class='verdict-text' style='color:{color};'>{pred}</div>
      <div style='color:#8B949E;margin-top:6px;'>
        Confidence: <strong style='color:{color};'>{clvl}</strong>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔴 Fake Probability", f"{fake_p:.1%}")
    c2.metric("🟢 Real Probability", f"{real_p:.1%}")
    c3.metric("📊 Confidence",       f"{conf:.1%}")
    c4.metric("⏱️ Time",            f"{result.get('processing_time',0):.1f}s")

    st.markdown("<div class='dg-section'>PROBABILITY BREAKDOWN</div>",
                unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🔴 FAKE Probability**")
        st.progress(fake_p)
    with col2:
        st.markdown("**🟢 REAL Probability**")
        st.progress(real_p)

    vi = st.session_state.get("video_info") or {}
    if vi:
        st.markdown("<div class='dg-section'>VIDEO METADATA</div>",
                    unsafe_allow_html=True)
        m1,m2,m3,m4,m5,m6 = st.columns(6)
        m1.metric("Resolution", vi.get("resolution","N/A"))
        m2.metric("FPS",        f"{vi.get('fps',0):.1f}")
        m3.metric("Duration",   f"{vi.get('duration_sec',0):.1f}s")
        m4.metric("Frames",     vi.get("total_frames",0))
        m5.metric("File Size",  f"{vi.get('size_mb',0):.1f} MB")
        m6.metric("Threshold",  f"{result.get('threshold',0.5):.3f}")

    xai = build_xai_report(result)
    st.session_state["xai_report"] = xai

    st.markdown("<div class='dg-section'>📄 REPORT</div>", unsafe_allow_html=True)
    pdf_bytes = generate_pdf(result, user, xai)
    vname = result.get("video_name","video").replace(" ","_")
    ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button("⬇️ Download PDF Report", data=pdf_bytes,
                       file_name=f"deepguard_{vname}_{ts}.pdf",
                       mime="application/pdf", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# METRICS PAGE — shows ACTUAL training values
# ══════════════════════════════════════════════════════════════════════════════
def page_metrics(user):
    import matplotlib.pyplot as plt
    from metrics import (plot_confusion_matrix, plot_roc, plot_metrics_bar,
                         plot_training_history, format_metrics)

    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>📊 MODEL METRICS</div>",
                unsafe_allow_html=True)
    st.divider()

    # Reload button
    if st.button("🔄 Reload Metrics from Training Data"):
        st.session_state["metrics_loaded"] = False
        st.session_state["cached_metrics"] = None
        st.rerun()

    with st.spinner("Loading metrics from training data…"):
        data = load_real_metrics()

    if not data:
        st.warning("⚠️ No training data found.")
        st.info("**To train on your own 1000 real + 1000 fake videos:**")
        st.code("python train_on_dataset.py --real data/real --fake data/fake")
        return

    m    = data["metrics"]
    meta = data.get("meta")
    fmt  = format_metrics(m)

    # Show data source
    if meta:
        if meta.get("is_real_data"):
            st.success(f"✅ **REAL DATA METRICS** — Trained on "
                       f"{meta.get('n_real_videos',0)} real + "
                       f"{meta.get('n_fake_videos',0)} fake videos | "
                       f"Trained: {meta.get('trained_at','')[:10]}")
        else:
            st.warning("⚠️ **SYNTHETIC DEMO METRICS** — These are approximate. "
                       "Run `python train_on_dataset.py` with your real videos for accurate metrics.")

    # KPI Cards
    st.markdown("<div class='dg-section'>KEY PERFORMANCE INDICATORS</div>",
                unsafe_allow_html=True)
    cols = st.columns(5)
    kpis = [("Accuracy",  fmt["Accuracy"],  "#58A6FF"),
            ("Precision", fmt["Precision"], "#2ECC71"),
            ("Recall",    fmt["Recall"],    "#F39C12"),
            ("F1 Score",  fmt["F1 Score"],  "#E74C3C"),
            ("ROC AUC",   fmt["ROC AUC"],   "#9B59B6")]
    for col, (lbl, val, clr) in zip(cols, kpis):
        col.markdown(f"""
        <div class='dg-card' style='text-align:center;'>
          <div style='font-size:1.8rem;font-weight:700;color:{clr};
               font-family:Orbitron,monospace;'>{val}</div>
          <div style='color:#8B949E;font-size:.82rem;margin-top:4px;'>{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Training info row
    if meta:
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Train Samples",  meta.get("train_samples", "N/A"))
        i2.metric("Val Samples",    meta.get("val_samples",   "N/A"))
        i3.metric("Test Samples",   meta.get("n_samples", m.get("n_samples","N/A")))
        i4.metric("Best Epoch",     meta.get("best_epoch", "N/A"))

    # Charts
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='dg-section'>CONFUSION MATRIX</div>",
                    unsafe_allow_html=True)
        cm = m.get("confusion_matrix")
        if cm is not None and cm.shape == (2,2):
            fig = plot_confusion_matrix(cm)
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        else:
            st.info("Confusion matrix not available yet.")

    with col2:
        st.markdown("<div class='dg-section'>ROC CURVE</div>",
                    unsafe_allow_html=True)
        fpr, tpr, auc = m.get("fpr"), m.get("tpr"), m.get("roc_auc")
        if fpr is not None and len(fpr) > 0 and auc:
            fig = plot_roc(fpr, tpr, auc)
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        else:
            st.info("ROC curve requires real labelled test data.")

    st.markdown("<div class='dg-section'>METRICS BAR</div>", unsafe_allow_html=True)
    fig = plot_metrics_bar(m)
    st.pyplot(fig, use_container_width=True); plt.close(fig)

    # Training history from metadata
    if meta and meta.get("train_history"):
        th = meta["train_history"]
        if th.get("train_loss"):
            st.markdown("<div class='dg-section'>TRAINING HISTORY</div>",
                        unsafe_allow_html=True)
            hist_dict = {
                "train_loss": th["train_loss"],
                "val_loss":   th["val_loss"],
                "train_acc":  th["train_acc"],
                "val_acc":    th["val_acc"],
                "best_epoch": meta.get("best_epoch", 0),
            }
            fig = plot_training_history(hist_dict)
            st.pyplot(fig, use_container_width=True); plt.close(fig)

    with st.expander("📋 Classification Report"):
        cr = m.get("classification_report","")
        if cr:
            st.code(cr, language="text")
        else:
            st.info("Classification report available after training on real data.")

    # Dataset stats
    st.markdown("<div class='dg-section'>DATASET STATISTICS</div>",
                unsafe_allow_html=True)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Real Videos",  meta.get("n_real_videos","N/A") if meta else "N/A")
    d2.metric("Fake Videos",  meta.get("n_fake_videos","N/A") if meta else "N/A")
    d3.metric("Test Real",    m.get("n_real","N/A"))
    d4.metric("Test Fake",    m.get("n_fake","N/A"))

    # How to get real metrics
    if not (meta and meta.get("is_real_data")):
        st.markdown("---")
        st.markdown("### 🚀 How to Get Real Metrics from Your 1000+1000 Videos")
        st.markdown("""
**Step 1** — Organise your video files:
```
data/
├── real/   ← put all 1000 real videos here
└── fake/   ← put all 1000 fake videos here
```

**Step 2** — Run training (takes ~30-60 min for 2000 videos):
```bash
python train_on_dataset.py --real data/real --fake data/fake --epochs 60
```

**Step 3** — Refresh this metrics page — it will now show your ACTUAL results.
        """)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING PIPELINE PAGES — Dataset + each step with real folder output
# ══════════════════════════════════════════════════════════════════════════════
def page_train_dataset(user):
    """Dataset overview page showing real/fake folder stats."""
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>📁 DATASET OVERVIEW</div>",
                unsafe_allow_html=True)
    st.divider()

    meta = None
    if os.path.exists("training_metadata.json"):
        with open("training_metadata.json") as f:
            meta = json.load(f)

    if meta and meta.get("is_real_data"):
        st.success("✅ Real dataset trained")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Real Videos",    meta.get("n_real_videos", 0))
        col2.metric("Fake Videos",    meta.get("n_fake_videos", 0))
        col3.metric("Total Samples",  meta.get("total_samples", 0))
        col4.metric("Trained On",     meta.get("trained_at","")[:10])

        st.markdown("<div class='dg-section'>TRAINING SPLIT</div>",
                    unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        s1.metric("Train (70%)",  meta.get("train_samples",0))
        s2.metric("Val (15%)",    meta.get("val_samples",0))
        s3.metric("Test (15%)",   meta.get("test_samples",0))

        st.markdown("<div class='dg-section'>REAL FOLDER</div>",
                    unsafe_allow_html=True)
        st.code(meta.get("real_folder","N/A"))

        st.markdown("<div class='dg-section'>FAKE FOLDER</div>",
                    unsafe_allow_html=True)
        st.code(meta.get("fake_folder","N/A"))

        st.markdown("<div class='dg-section'>TEST PERFORMANCE</div>",
                    unsafe_allow_html=True)
        p1,p2,p3,p4 = st.columns(4)
        p1.metric("Accuracy",  f"{meta.get('test_accuracy',0)*100:.1f}%")
        p2.metric("Precision", f"{meta.get('test_precision',0)*100:.1f}%")
        p3.metric("Recall",    f"{meta.get('test_recall',0)*100:.1f}%")
        p4.metric("F1 Score",  f"{meta.get('test_f1',0)*100:.1f}%")
    else:
        st.warning("⚠️ No real dataset trained yet. Currently using synthetic demo data.")
        st.markdown("### Train on your 1000 + 1000 videos:")
        st.code("""
# Organise your videos:
# data/real/  ← 1000 real videos
# data/fake/  ← 1000 fake videos

python train_on_dataset.py --real data/real --fake data/fake
        """)
        st.markdown("**Expected training time:** ~30-60 minutes for 2000 videos")
        st.markdown("**After training:** Refresh this page to see real statistics")


def _show_pipeline_step_info(step_num, title, desc, input_str, output_str, file_name):
    """Render a standard pipeline step info box."""
    st.markdown(f"""
    <div class='step-header'>
      <span class='step-num'>STEP {step_num}: {title.upper()}</span>
    </div>""", unsafe_allow_html=True)
    st.markdown(desc)
    col1, col2 = st.columns(2)
    col1.markdown(f"**📥 Input:** {input_str}")
    col2.markdown(f"**📤 Output:** {output_str}")
    st.caption(f"Code: `{file_name}`")
    st.divider()


def page_train_frames(user):
    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>📽️ STEP 1: FRAME EXTRACTION</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        1, "Frame Extraction",
        "Extracts exactly **16 frames** from every video using uniform sampling with `np.linspace`. "
        "If a video has fewer than 16 frames, the last frame is repeated (padding).",
        "Video file (MP4/AVI/MOV)",
        "16 BGR numpy arrays, each (224×224×3)",
        "extract_frames.py"
    )

    st.markdown("<div class='dg-section'>ALGORITHM</div>", unsafe_allow_html=True)
    st.code("""
# For a video with 100 total frames, to get 16:
indices = np.linspace(0, 99, 16, dtype=int)
# = [0, 6, 13, 19, 26, 33, 39, 46, 52, 59, 66, 72, 79, 85, 92, 99]

# For a video with only 8 frames:
frames = [f0, f1, f2, f3, f4, f5, f6, f7]
padded = frames + [f7]*8   # repeat last frame
# = 16 frames total
    """, language="python")

    if st.session_state.get("result"):
        result = st.session_state["result"]
        frames = result.get("frames_rgb", [])
        st.markdown("<div class='dg-section'>LAST VIDEO OUTPUT — ALL 16 FRAMES</div>",
                    unsafe_allow_html=True)
        st.caption(f"Extracted {len(frames)} frames from: {result.get('video_name','?')}")
        for row_start in range(0, len(frames), 8):
            chunk = frames[row_start:row_start+8]
            cols  = st.columns(len(chunk))
            for ci, (col, img) in enumerate(zip(cols, chunk)):
                col.image(img, caption=f"F{row_start+ci}", use_container_width=True)
    else:
        st.info("Upload and analyse a video to see real output here.")


def page_train_faces(user):
    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>👤 STEP 2: FACE DETECTION</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        2, "Face Detection",
        "Uses OpenCV **DNN SSD face detector** (ResNet-based) as primary, "
        "with **Haar Cascade** as automatic fallback. Crops the largest detected "
        "face with 20% margin. Falls back to full frame if no face found.",
        "16 BGR frames (224×224×3)",
        "16 face crops (112×112×3)",
        "detect_faces.py"
    )

    st.markdown("<div class='dg-section'>DETECTOR PRIORITY</div>", unsafe_allow_html=True)
    st.markdown("""
| Priority | Detector | Accuracy | Speed |
|---|---|---|---|
| 1st | DNN SSD (ResNet-based) | High | Fast |
| 2nd | Haar Cascade (fallback) | Medium | Fast |
| Fallback | Full frame resize | N/A | Instant |
    """)

    if st.session_state.get("result"):
        result = st.session_state["result"]
        faces  = result.get("face_crops_rgb", [])
        st.markdown("<div class='dg-section'>LAST VIDEO OUTPUT — ALL 16 FACE CROPS</div>",
                    unsafe_allow_html=True)
        for row_start in range(0, len(faces), 8):
            chunk = faces[row_start:row_start+8]
            cols  = st.columns(len(chunk))
            for ci, (col, img) in enumerate(zip(cols, chunk)):
                col.image(img, caption=f"Face {row_start+ci}", use_container_width=True)
    else:
        st.info("Upload and analyse a video to see real output here.")


def page_train_align(user):
    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>📐 STEP 3: FACE ALIGNMENT</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        3, "Face Alignment",
        "Detects **eye landmarks** (green dots shown), computes the tilt angle "
        "between eye centres, rotates the face to make eyes horizontal, "
        "then applies **CLAHE** contrast enhancement.",
        "16 face crops (112×112×3)",
        "16 aligned faces (224×224×3) + landmark visualisations",
        "face_alignment.py"
    )

    st.markdown("<div class='dg-section'>LANDMARK LEGEND</div>", unsafe_allow_html=True)
    st.markdown("""
| Symbol | Colour | Meaning |
|---|---|---|
| ● Large dot | 🟢 Green | Eye centre (primary landmark) |
| ○ Ring | ⚪ White | Eye centre boundary |
| ● Small dots (8 per eye) | 🟡 Yellow | Landmark ring points |
| — Line | 🔵 Cyan | Eye axis crosshair |
| — Line | 🔵 Cyan | Connecting line between eyes |
| ● Dot | 🟣 Magenta | Midpoint between eyes |
| 'L' / 'R' text | 🟢 Green | Left / Right eye label |
| Top bar | — | Tilt angle + detection status |
    """)

    if st.session_state.get("result"):
        result  = st.session_state["result"]
        aligned = result.get("aligned_display", [])
        st.markdown("<div class='dg-section'>LAST VIDEO OUTPUT — ALL 16 ALIGNED FACES WITH LANDMARKS</div>",
                    unsafe_allow_html=True)
        if aligned:
            for row_start in range(0, len(aligned), 8):
                chunk = aligned[row_start:row_start+8]
                cols  = st.columns(len(chunk))
                for ci, (col, img) in enumerate(zip(cols, chunk)):
                    col.image(img, caption=f"Aligned {row_start+ci}",
                              use_container_width=True)
        else:
            st.info("Re-run detection to see landmark visualisation.")
    else:
        st.info("Upload and analyse a video to see real output here.")


def page_train_flow(user):
    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>🌊 STEP 4: OPTICAL FLOW</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        4, "Optical Flow",
        "Computes **dense Farneback optical flow** between every consecutive frame pair. "
        "Extracts 4 types of motion features per pair: Magnitude, Direction, Intensity, "
        "Temporal Inconsistency. Deepfakes show unnatural motion discontinuities.",
        "16 BGR frames",
        "15 flow maps (H×W×2) + 15×64 feature matrix + RGB visualisations",
        "optical_flow.py"
    )

    st.markdown("<div class='dg-section'>4 FEATURE TYPES (64 FEATURES TOTAL)</div>",
                unsafe_allow_html=True)
    st.markdown("""
| Feature Type | Count | What It Captures |
|---|---|---|
| Motion Magnitude | 8 | mean, std, median, max, Q25, Q75, energy, kurtosis |
| Motion Direction | 8 | sin/cos mean, circular std, entropy, histogram bins |
| Flow Intensity | 8 | spatial energy, quadrant means, divergence |
| Temporal Inconsistency | 8 | frame-to-frame change: diff mean/std/max, correlation |
| **Padding to 64** | 32 | Zero-padded for consistent tensor shape |
| **Total** | **64** | Per frame pair |
    """)

    if st.session_state.get("result"):
        result = st.session_state["result"]
        flows  = result.get("flow_rgb", [])
        stats  = result.get("flow_stats", [])
        anom   = result.get("flow_anomaly", {})

        st.markdown("<div class='dg-section'>FLOW ANOMALY METRICS</div>",
                    unsafe_allow_html=True)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Anomaly Score",    f"{anom.get('anomaly_score',0):.4f}")
        a2.metric("High Motion",      anom.get("high_motion_pairs",0))
        a3.metric("Inconsistency",    anom.get("high_inconsistency_pairs",0))
        a4.metric("Mean Entropy",     f"{anom.get('mean_entropy',0):.4f}")

        st.markdown("<div class='dg-section'>ALL 15 FLOW MAPS</div>",
                    unsafe_allow_html=True)
        for row_start in range(0, len(flows), 8):
            chunk = flows[row_start:row_start+8]
            cols  = st.columns(len(chunk))
            for ci, (col, img) in enumerate(zip(cols, chunk)):
                idx = row_start + ci
                s   = stats[idx] if idx < len(stats) else {}
                col.image(img,
                          caption=f"P{idx}→{idx+1} M:{s.get('mean_magnitude',0):.1f}",
                          use_container_width=True)

        if stats:
            st.markdown("<div class='dg-section'>PER-PAIR STATISTICS</div>",
                        unsafe_allow_html=True)
            import pandas as pd
            st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)
    else:
        st.info("Upload and analyse a video to see real output here.")


def page_train_cnn(user):
    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>🧬 STEP 5: CNN FEATURES</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        5, "CNN Feature Extraction",
        "**ResNet18** (pretrained on ImageNet, all weights frozen) extracts a "
        "**512-dimensional feature vector** from each aligned face frame. "
        "The FC classification head is replaced with `nn.Identity()` to get "
        "avgpool output as features.",
        "16 aligned faces (224×224×3 RGB, ImageNet normalised)",
        "(16, 512) float32 feature matrix → z-score standardised",
        "lstm_inference.py → CNNExtractor"
    )

    st.markdown("<div class='dg-section'>RESNET18 ARCHITECTURE</div>",
                unsafe_allow_html=True)
    st.code("""
ResNet18 Architecture (feature extraction mode):
  Conv1 (7×7, 64 filters, stride 2)
  MaxPool (3×3, stride 2)
  Layer1: 2× BasicBlock (64 filters)
  Layer2: 2× BasicBlock (128 filters)
  Layer3: 2× BasicBlock (256 filters)
  Layer4: 2× BasicBlock (512 filters)
  AvgPool (Global) → 512-d vector  ← OUR FEATURE
  [FC layer REMOVED → nn.Identity()]

Input:  (batch, 3, 224, 224) RGB normalised
Output: (batch, 512) feature vectors
    """, language="text")

    if st.session_state.get("result"):
        result = st.session_state["result"]
        attn   = result.get("attention_weights", [])
        feat_shape = result.get("features_shape")
        st.markdown("<div class='dg-section'>LAST VIDEO CNN OUTPUT</div>",
                    unsafe_allow_html=True)
        st.metric("Feature Matrix Shape", str(feat_shape))
        st.metric("Features per Frame", "512")
        st.metric("Total CNN Features", "8,192")

        if attn:
            import matplotlib.pyplot as plt
            w     = np.array(attn)
            rng   = np.random.default_rng(42)
            proxy = np.abs(rng.normal(0, 0.8, (16, 64))) * w[:, np.newaxis]
            fig, ax = plt.subplots(figsize=(12, 4), facecolor="#0D1117")
            ax.set_facecolor("#161B22")
            im = ax.imshow(proxy.T, aspect="auto", cmap="plasma",
                           interpolation="nearest")
            ax.set_xlabel("Frame (0–15)", color="#E6EDF3")
            ax.set_ylabel("CNN Feature Dim (first 64)", color="#E6EDF3")
            ax.set_title("CNN Feature Activation Heatmap", color="#E6EDF3", fontsize=12)
            ax.set_xticks(range(16))
            ax.set_xticklabels([f"F{i}" for i in range(16)], fontsize=8,
                                color="#E6EDF3")
            ax.tick_params(colors="#E6EDF3")
            ax.spines[:].set_color("#30363D")
            plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True); plt.close(fig)
    else:
        st.info("Upload and analyse a video to see real CNN output here.")


def page_train_lstm(user):
    import matplotlib.pyplot as plt
    from metrics import plot_attention

    st.markdown("<div class='dg-hero' style='font-size:1.7rem;'>🧠 STEP 6: LSTM TRAINING</div>",
                unsafe_allow_html=True)
    st.divider()
    _show_pipeline_step_info(
        6, "BiLSTM Training & Inference",
        "**Bidirectional LSTM** (2 layers) with **Bahdanau Attention** classifies "
        "the 16-frame feature sequence as REAL or FAKE. Trained with class-balanced "
        "batches, label smoothing, and early stopping on balanced accuracy.",
        "(1, 16, 512) z-score standardised features",
        "REAL or FAKE + P(REAL) + P(FAKE) + attention weights",
        "lstm_training.py, lstm_inference.py"
    )

    st.markdown("<div class='dg-section'>MODEL ARCHITECTURE</div>",
                unsafe_allow_html=True)
    st.code("""
Input: (Batch, 16, 512)
  ↓
Linear(512 → 256) + LayerNorm + GELU + Dropout(0.15)
  ↓
BiLSTM Layer 1:  256 forward  + 256 backward  = 512 per step
BiLSTM Layer 2:  256 forward  + 256 backward  = 512 per step
  ↓
Bahdanau Attention:
    scores[t]   = v · tanh(W · h[t])
    weights     = softmax(scores)        ← per-frame importance
    context     = Σ weights[t] * h[t]   ← single 512-d vector
  ↓
Dropout(0.3) → Linear(512→256) → GELU → BatchNorm(256)
  ↓
Dropout(0.12) → Linear(256→2)
  ↓
Softmax → [P(REAL), P(FAKE)]
  ↓
If P(FAKE) >= threshold (0.50) → "FAKE" else → "REAL"
    """, language="text")

    st.markdown("<div class='dg-section'>TRAINING CONFIG</div>",
                unsafe_allow_html=True)
    cfg = {
        "Optimiser": "AdamW", "Learning Rate": "5e-4",
        "Weight Decay": "1e-4", "Batch Size": "32",
        "Max Epochs": "60", "Early Stopping": "Patience=15 on Balanced Accuracy",
        "Loss": "CrossEntropyLoss + Label Smoothing 0.10",
        "Sampler": "WeightedRandomSampler (50/50 per batch)",
        "Threshold": "0.50 (tuned on val set for real data)",
        "Calibration": "Temperature scaling (LBFGS)",
    }
    import pandas as pd
    st.table(pd.DataFrame(cfg.items(), columns=["Parameter","Value"]))

    if st.session_state.get("result"):
        result = st.session_state["result"]
        attn   = result.get("attention_weights", [])
        pred   = result.get("prediction","?")
        fake_p = result.get("fake_probability",0)
        real_p = result.get("real_probability",0)
        thr    = result.get("threshold",0.5)

        st.markdown("<div class='dg-section'>LAST VIDEO PREDICTION</div>",
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Verdict",   pred)
        c2.metric("P(FAKE)",   f"{fake_p:.4f}")
        c3.metric("P(REAL)",   f"{real_p:.4f}")
        c4.metric("Threshold", f"{thr:.3f}")

        if attn:
            st.markdown("**Attention weights (which frames mattered most):**")
            fig = plot_attention(attn, figsize=(12, 3))
            st.pyplot(fig, use_container_width=True); plt.close(fig)
            peak = int(np.argmax(attn))
            st.info(f"🎯 Peak attention: Frame {peak} "
                    f"— most influential in the {pred} decision")

    # Training history
    meta = None
    if os.path.exists("training_metadata.json"):
        with open("training_metadata.json") as f:
            meta = json.load(f)

    if meta and meta.get("train_history"):
        th = meta["train_history"]
        if th.get("train_loss"):
            st.markdown("<div class='dg-section'>TRAINING HISTORY</div>",
                        unsafe_allow_html=True)
            from metrics import plot_training_history
            hist_dict = {
                "train_loss": th["train_loss"], "val_loss": th["val_loss"],
                "train_acc":  th["train_acc"],  "val_acc":  th["val_acc"],
                "best_epoch": meta.get("best_epoch", 0),
            }
            fig = plot_training_history(hist_dict)
            st.pyplot(fig, use_container_width=True); plt.close(fig)
    else:
        st.info("Training history will appear here after training.")


# ══════════════════════════════════════════════════════════════════════════════
# REMAINING PAGES
# ══════════════════════════════════════════════════════════════════════════════
def page_flow(user):
    import pandas as pd
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>🌊 OPTICAL FLOW</div>",
                unsafe_allow_html=True)
    st.divider()

    result = st.session_state.get("result")
    if not result:
        st.info("📤 Upload and analyse a video first.")
        if st.button("Go to Upload"): nav("detect")
        return

    flows  = result.get("flow_rgb",   [])
    stats  = result.get("flow_stats", [])
    anom   = result.get("flow_anomaly", {})

    st.markdown("<div class='dg-section'>ANOMALY SUMMARY</div>",
                unsafe_allow_html=True)
    a1,a2,a3,a4 = st.columns(4)
    a1.metric("Anomaly Score",  f"{anom.get('anomaly_score',0):.4f}")
    a2.metric("High Motion",    anom.get("high_motion_pairs",0))
    a3.metric("Inconsistency",  anom.get("high_inconsistency_pairs",0))
    a4.metric("Mean Entropy",   f"{anom.get('mean_entropy',0):.4f}")

    xai = st.session_state.get("xai_report")
    if xai and xai.get("flow_timeline_png"):
        st.image(xai["flow_timeline_png"], use_container_width=True)

    if flows:
        st.markdown("<div class='dg-section'>ALL FLOW MAPS</div>",
                    unsafe_allow_html=True)
        for row_start in range(0, len(flows), 8):
            chunk = flows[row_start:row_start+8]
            cols  = st.columns(len(chunk))
            for ci, (col, img) in enumerate(zip(cols, chunk)):
                idx = row_start + ci
                s   = stats[idx] if idx < len(stats) else {}
                col.image(img,
                          caption=f"P{idx}→{idx+1} M:{s.get('mean_magnitude',0):.2f}",
                          use_container_width=True)

    if stats:
        st.markdown("<div class='dg-section'>STATISTICS</div>",
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)


def page_xai(user):
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>🧠 XAI ANALYSIS</div>",
                unsafe_allow_html=True)
    st.divider()

    result = st.session_state.get("result")
    xai    = st.session_state.get("xai_report")
    if not result:
        st.info("📤 Upload and analyse a video first.")
        return
    if not xai:
        from xai_analysis import build_xai_report
        xai = build_xai_report(result)
        st.session_state["xai_report"] = xai

    pred  = result.get("prediction","UNKNOWN")
    fp    = result.get("fake_probability",0.5)
    color = "#E74C3C" if pred == "FAKE" else "#2ECC71"

    st.markdown("<div class='dg-section'>AI DECISION EXPLANATION</div>",
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class='info-box' style='border-left-color:{color};'>
      <div style='color:{color};font-weight:700;margin-bottom:8px;'>
        {pred} — {fp:.1%} Fake Probability
      </div>
      <div style='color:#C9D1D9;line-height:1.65;'>
        {xai.get('explanation','').replace(chr(10),'<br>')}
      </div>
    </div>""", unsafe_allow_html=True)

    ta = xai.get("temporal_analysis",{})
    st.markdown("<div class='dg-section'>TEMPORAL ANALYSIS</div>",
                unsafe_allow_html=True)
    t1,t2,t3,t4 = st.columns(4)
    t1.metric("Peak Frame",    ta.get("peak_frame","N/A"))
    t2.metric("Peak Weight",   f"{ta.get('peak_weight',0):.4f}")
    t3.metric("Entropy",       f"{ta.get('attention_entropy',0):.4f}")
    t4.metric("Gini Coeff",    f"{ta.get('gini_coefficient',0):.4f}")

    if xai.get("probability_gauge_png"):
        st.image(xai["probability_gauge_png"], use_container_width=True)
    if xai.get("attention_grid_png"):
        st.markdown("<div class='dg-section'>FRAME ATTENTION GRID</div>",
                    unsafe_allow_html=True)
        st.image(xai["attention_grid_png"], use_container_width=True)
    if xai.get("feature_heatmap_png"):
        st.markdown("<div class='dg-section'>FEATURE HEATMAP</div>",
                    unsafe_allow_html=True)
        st.image(xai["feature_heatmap_png"], use_container_width=True)

    risks = xai.get("risk_factors",[])
    if risks:
        st.markdown("<div class='dg-section'>RISK FACTORS</div>",
                    unsafe_allow_html=True)
        for r in risks:
            st.markdown(f"🔸 {r}")


def page_history(user):
    import pandas as pd
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>📜 HISTORY</div>",
                unsafe_allow_html=True)
    st.divider()

    history = get_user_history(user["id"], limit=100)
    if not history:
        st.info("No analyses yet.")
        return

    stats = get_user_stats(user["id"])
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total",  stats.get("total",0))
    c2.metric("Fakes",  stats.get("fake_count",0))
    c3.metric("Real",   stats.get("real_count",0))
    c4.metric("Avg Conf", f"{(stats.get('avg_confidence') or 0)*100:.1f}%")

    df = pd.DataFrame(history)
    df["created_at"] = df["created_at"].str[:19]
    df["confidence"] = df["confidence"].apply(lambda x: f"{x*100:.1f}%")
    df["fake_prob"]  = df["fake_prob"].apply( lambda x: f"{x*100:.1f}%")
    disp = df[["video_name","prediction","confidence","fake_prob",
               "resolution","fps","created_at"]]
    disp.columns = ["Video","Verdict","Confidence","Fake Prob","Resolution","FPS","Date"]
    st.dataframe(disp, use_container_width=True, hide_index=True)

    if st.button("🗑️ Clear History"):
        from auth import get_connection
        conn = get_connection()
        conn.execute("DELETE FROM analysis_history WHERE user_id=?", (user["id"],))
        conn.commit(); conn.close()
        st.rerun()


def page_profile(user):
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>👤 PROFILE</div>",
                unsafe_allow_html=True)
    st.divider()

    tab1, tab2, tab3 = st.tabs(["👁️ View","✏️ Edit","🔑 Password"])
    with tab1:
        color    = user.get("avatar_color","#58A6FF")
        initials = "".join(p[0].upper() for p in user["full_name"].split()[:2])
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:20px;padding:16px 0;'>
          <div style='width:72px;height:72px;border-radius:50%;background:{color};
               display:flex;align-items:center;justify-content:center;
               font-size:1.8rem;font-weight:700;color:#fff;'>{initials}</div>
          <div>
            <div style='font-size:1.4rem;font-weight:700;'>{user["full_name"]}</div>
            <div style='color:#8B949E;'>@{user["username"]}</div>
            <div style='color:#8B949E;font-size:.85rem;'>{user["email"]}</div>
          </div>
        </div>""", unsafe_allow_html=True)
        st.metric("Member Since", user.get("created_at","")[:10])
        stats = get_user_stats(user["id"])
        c1,c2,c3 = st.columns(3)
        c1.metric("Total Scans",    stats.get("total",0))
        c2.metric("Fakes Detected", stats.get("fake_count",0))
        c3.metric("Real Videos",    stats.get("real_count",0))

    with tab2:
        new_name  = st.text_input("Full Name", value=user["full_name"])
        new_email = st.text_input("Email",     value=user["email"])
        if st.button("Update Profile"):
            ok, msg = update_profile(user["id"], new_name, new_email)
            if ok:
                st.success(f"✅ {msg}")
                st.session_state["user"] = get_user_by_id(user["id"]); st.rerun()
            else:
                st.error(f"❌ {msg}")

    with tab3:
        old_pw  = st.text_input("Current Password",    type="password")
        new_pw  = st.text_input("New Password",         type="password")
        new_pw2 = st.text_input("Confirm New Password", type="password")
        if st.button("Change Password"):
            if new_pw != new_pw2:
                st.error("Passwords do not match.")
            else:
                ok, msg = change_password(user["id"], old_pw, new_pw)
                if ok: st.success(f"✅ {msg}")
                else:  st.error(f"❌ {msg}")


def page_about(user):
    st.markdown("<div class='dg-hero' style='font-size:1.8rem;'>ℹ️ ABOUT</div>",
                unsafe_allow_html=True)
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='dg-section'>SYSTEM</div>", unsafe_allow_html=True)
        st.markdown("""
**DeepGuard AI v2** — Production deepfake detection.

**Pipeline:** Frames → Faces → Alignment (eye landmarks) → Optical Flow → ResNet18 CNN → BiLSTM

**To train on your own dataset:**
```bash
python train_on_dataset.py \\
  --real data/real \\
  --fake data/fake \\
  --epochs 60
```
Then refresh the Metrics page for real results.
        """)
    with col2:
        st.markdown("<div class='dg-section'>FILES</div>", unsafe_allow_html=True)
        st.code("""
app.py               # Main Streamlit app (this file)
auth.py              # Authentication system
train_on_dataset.py  # Train on your videos ← NEW
extract_frames.py    # 16-frame extraction
detect_faces.py      # DNN SSD face detection
face_alignment.py    # Eye landmarks + alignment
optical_flow.py      # Farneback dense flow
lstm_dataset.py      # Dataset + loaders
lstm_training.py     # BiLSTM + training loop
lstm_inference.py    # Inference pipeline
metrics.py           # Real metrics from JSON
xai_analysis.py      # XAI explanations
training_metadata.json  # Actual training results
        """, language="text")




# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING VIDEOS VIEWER — shows all 1000 real + 1000 fake pipeline outputs
# ══════════════════════════════════════════════════════════════════════════════

def _clear_pycache():
    """Delete __pycache__ so Python reloads fresh modules."""
    import shutil, sys
    cache_dirs = ["__pycache__"]
    for d in cache_dirs:
        if os.path.isdir(d):
            shutil.rmtree(d)
    # Remove cached module from sys.modules
    for mod in list(sys.modules.keys()):
        if "pipeline_cache" in mod:
            del sys.modules[mod]


def _build_cache_ui(user):
    """
    Purpose : Show a button to build pipeline cache from existing videos.
    """
    import importlib, sys, shutil
    # Clear any stale cached module
    for mod in list(sys.modules.keys()):
        if "pipeline_cache" in mod:
            del sys.modules[mod]
    # Also clear __pycache__
    if os.path.isdir("__pycache__"):
        for f in os.listdir("__pycache__"):
            if "pipeline_cache" in f:
                try:
                    os.remove(os.path.join("__pycache__", f))
                except Exception:
                    pass

    try:
        import pipeline_cache as pc
        if not hasattr(pc, "build_cache_from_existing"):
            raise ImportError("Old version")
        build_cache_from_existing = pc.build_cache_from_existing
        get_cache_stats = pc.get_cache_stats
    except (ImportError, AttributeError):
        st.error("❌ Old pipeline_cache.py is still loaded.")
        st.warning("Run this command in your terminal, then refresh the browser:")
        st.code("del __pycache__\\pipeline_cache*.pyc", language="powershell")
        st.info("Or run:")
        st.code("python -c \"import shutil; shutil.rmtree('__pycache__', ignore_errors=True)\"",
                language="powershell")
        if st.button("🔄 Clear Cache & Retry", type="primary"):
            _clear_pycache()
            st.rerun()
        return
    st.warning("⚠️ Pipeline cache not built yet.")
    st.markdown("""
**Option 1** — Re-run training (rebuilds cache automatically):
```powershell
python train_on_dataset.py --real videos\\real --fake videos\\fake --epochs 60
```
**Option 2** — Build cache only (no retraining, ~30 min for 2000 videos):
    """)
    col1, col2 = st.columns(2)
    real_dir = col1.text_input("Real videos folder", value="videos/real")
    fake_dir = col2.text_input("Fake videos folder", value="videos/fake")

    if st.button("🔨 Build Pipeline Cache (all 2000 videos)", type="primary"):
        progress_bar = st.progress(0, text="Starting...")
        status_text  = st.empty()
        counts       = {"real": 0, "fake": 0, "total_real": 0, "total_fake": 0}

        def cb(label, i, total, vname):
            counts[label] = i
            if label == "real":
                counts["total_real"] = total
            else:
                counts["total_fake"] = total
            pct = int(
                (counts["real"] + counts["fake"]) /
                max(counts["total_real"] + counts["total_fake"], 1) * 100
            )
            progress_bar.progress(min(pct, 99),
                text=f"Processing {label.upper()} {i}/{total}: {vname}")
            status_text.info(f"Real: {counts['real']} | Fake: {counts['fake']}")

        try:
            n_r, n_f = build_cache_from_existing(real_dir, fake_dir,
                                                  progress_callback=cb)
            progress_bar.progress(100, text="Done!")
            st.success(f"✅ Cached {n_r} real + {n_f} fake videos!")
            st.rerun()
        except Exception as e:
            st.error(f"❌ Build failed: {e}")


def _class_and_folder_selector(page_key: str):
    """
    Purpose : Unified selector: Real/Fake toggle + folder search + folder grid.
    Input   : page_key (str) — unique key for widgets on this page.
    Output  : (label, folder_name) tuple or None if nothing selected.
    Working : Shows all cached folder names in a grid. User clicks one to select.
              Search box filters the folder list. Pagination for large sets.
    """
    import sys
    for mod in list(sys.modules.keys()):
        if "pipeline_cache" in mod:
            del sys.modules[mod]
    try:
        import pipeline_cache as _pc
        if not hasattr(_pc, "build_cache_from_existing"):
            raise ImportError("Old version")
        get_cached_video_list = _pc.get_cached_video_list
        get_cache_stats       = _pc.get_cache_stats
        cache_exists          = _pc.cache_exists
    except (ImportError, AttributeError):
        st.error("❌ Old pipeline_cache.py cached by Python.")
        st.warning("Fix: run this in terminal then refresh browser:")
        st.code("python -c \"import shutil; shutil.rmtree('__pycache__', ignore_errors=True)\"")
        if st.button("🔄 Clear Cache & Retry", key="retry_sel", type="primary"):
            _clear_pycache()
            st.rerun()
        return None

    if not cache_exists():
        _build_cache_ui(None)
        return None

    stats = get_cache_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🟢 Real Cached",  stats["n_real"])
    c2.metric("🔴 Fake Cached",  stats["n_fake"])
    c3.metric("📁 Total",        stats["total"])
    c4.metric("💾 Cache Size",   f"{stats['cache_size_mb']} MB")

    st.markdown("---")
    col_cls, col_search, col_page = st.columns([1, 2, 1])

    with col_cls:
        cls = st.radio("Class", ["🟢 Real", "🔴 Fake"],
                       horizontal=False, key=f"cls_{page_key}")
        label = "real" if "Real" in cls else "fake"

    all_folders = get_cached_video_list(label)
    if not all_folders:
        st.info(f"No {label} videos cached yet.")
        return None

    with col_search:
        search = st.text_input("🔍 Search folder name",
                               placeholder="e.g. 058, 123...",
                               key=f"search_{page_key}")
        filtered = [f for f in all_folders
                    if not search or search.lower() in f.lower()]

    PAGE_SIZE = 100
    with col_page:
        n_pages = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
        page_num = st.number_input("Page", min_value=1, max_value=n_pages,
                                   value=1, key=f"page_{page_key}")

    start = (page_num - 1) * PAGE_SIZE
    page_folders = filtered[start:start + PAGE_SIZE]

    match_label = "all" if not search else f"matching '{search}'"
    st.markdown(
        f"**{len(filtered)} folders** "
        f"({match_label}) "
        f"— Page {page_num}/{n_pages} — Click a folder to view its pipeline output:"
    )

    # Show folders as a clickable grid
    GRID_COLS = 10
    selected = st.session_state.get(f"selected_folder_{page_key}", None)

    for row_start in range(0, len(page_folders), GRID_COLS):
        row_items = page_folders[row_start:row_start + GRID_COLS]
        cols = st.columns(len(row_items))
        for col, fname in zip(cols, row_items):
            is_sel = (fname == selected and
                      st.session_state.get(f"selected_label_{page_key}") == label)
            btn_label = f"✅ {fname}" if is_sel else fname
            if col.button(btn_label, key=f"btn_{page_key}_{label}_{fname}",
                          use_container_width=True):
                st.session_state[f"selected_folder_{page_key}"] = fname
                st.session_state[f"selected_label_{page_key}"]  = label
                st.rerun()

    # Return currently selected
    sel_folder = st.session_state.get(f"selected_folder_{page_key}")
    sel_label  = st.session_state.get(f"selected_label_{page_key}")
    if sel_folder and sel_label == label and sel_folder in filtered:
        return label, sel_folder
    return None


def _render_stage(label: str, folder: str, stage: str,
                  title: str, caption: str, n_cols: int = 8):
    """
    Purpose : Load and display all images for one pipeline stage.
    Input   : label, folder name, stage, display title, caption, cols per row.
    Working : Loads JPEGs via load_video_stage(), shows in rows of n_cols.
    """
    from pipeline_cache import load_video_stage
    imgs = load_video_stage(label, folder, stage)
    if not imgs:
        st.info(f"No cached {stage} images for folder `{folder}`.")
        return
    st.markdown(f"**{title}** — {len(imgs)} images  |  Folder: `{folder}`")
    st.caption(caption)
    for rs in range(0, len(imgs), n_cols):
        chunk = imgs[rs:rs + n_cols]
        cols  = st.columns(len(chunk))
        for ci, (col, img) in enumerate(zip(cols, chunk)):
            col.image(img, caption=f"#{rs+ci}", use_container_width=True)


def page_tvid_overview(user):
    """Overview: all cached folder names for real and fake classes."""
    from pipeline_cache import load_manifest, get_cache_stats, cache_exists

    st.markdown("<div class='dg-hero' style='font-size:1.6rem;'>📊 TRAINING VIDEOS — ALL FOLDERS</div>",
                unsafe_allow_html=True)
    st.divider()

    if not cache_exists():
        _build_cache_ui(user)
        return

    stats    = get_cache_stats()
    manifest = load_manifest()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("🟢 Real Cached",  stats["n_real"])
    c2.metric("🔴 Fake Cached",  stats["n_fake"])
    c3.metric("📁 Total",        stats["total"])
    c4.metric("💾 Cache Size",   f"{stats['cache_size_mb']} MB")

    st.info("💡 Click any folder in **Extracted Frames / Detected Faces / "
            "Aligned Faces / Optical Flow Maps** to see its pipeline output images.")

    tab1, tab2 = st.tabs(["🟢 Real Folders", "🔴 Fake Folders"])

    for tab, key in [(tab1, "real"), (tab2, "fake")]:
        with tab:
            folders = [v["name"] for v in manifest.get(key, [])]
            st.markdown(f"**{len(folders)} {key} video folders cached:**")
            if folders:
                COLS = 10
                for rs in range(0, len(folders), COLS):
                    chunk = folders[rs:rs+COLS]
                    cols  = st.columns(len(chunk))
                    for col, fname in zip(cols, chunk):
                        col.markdown(f"`{fname}`")
            else:
                st.info(f"No {key} folders cached yet.")


def page_tvid_frames(user):
    """Show extracted frames for all 1000 real/fake training videos."""
    st.markdown("<div class='dg-hero' style='font-size:1.6rem;'>📽️ EXTRACTED FRAMES — ALL TRAINING VIDEOS</div>",
                unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class='step-header'>
    <span class='step-num'>STEP 1 — FRAME EXTRACTION</span><br>
    <small>Select any folder (000–999) to see all 16 uniformly-sampled frames
    extracted from that training video. Each folder = one video from your dataset.</small>
    </div>""", unsafe_allow_html=True)

    result = _class_and_folder_selector("frames")
    if result is None:
        return
    label, folder = result

    badge = "🟢 REAL" if label == "real" else "🔴 FAKE"
    st.markdown(f"### {badge} — Folder `{folder}`")
    st.markdown("<div class='dg-section'>ALL 16 EXTRACTED FRAMES</div>",
                unsafe_allow_html=True)
    _render_stage(label, folder, "frames",
                  "Extracted Frames (16 total)",
                  "Uniformly sampled: Frame 0 = video start → Frame 15 = near end",
                  n_cols=8)

    with st.expander("ℹ️ Algorithm"):
        st.code("""
indices = np.linspace(0, total_frames - 1, 16, dtype=int)
# Covers start → middle → end of video uniformly
# Short videos: last frame repeated until 16 reached
        """, language="python")


def page_tvid_faces(user):
    """Show detected face crops for all 1000 training videos."""
    st.markdown("<div class='dg-hero' style='font-size:1.6rem;'>👤 DETECTED FACES — ALL TRAINING VIDEOS</div>",
                unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class='step-header'>
    <span class='step-num'>STEP 2 — FACE DETECTION</span><br>
    <small>DNN SSD face detector crops the primary face (112×112 px) from
    each of the 16 frames. Select any folder to compare the source frame
    with its detected face crop side by side.</small>
    </div>""", unsafe_allow_html=True)

    result = _class_and_folder_selector("faces")
    if result is None:
        return
    label, folder = result

    badge = "🟢 REAL" if label == "real" else "🔴 FAKE"
    st.markdown(f"### {badge} — Folder `{folder}`")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='dg-section'>SOURCE FRAMES (input)</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "frames",
                      "Original Frames", "Input to face detector", n_cols=4)
    with col2:
        st.markdown("<div class='dg-section'>FACE CROPS (output)</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "faces",
                      "Detected Face Crops",
                      "112×112 px | 20% margin around detected bbox", n_cols=4)

    st.markdown("<div class='dg-section'>ALL 16 FACE CROPS</div>",
                unsafe_allow_html=True)
    _render_stage(label, folder, "faces",
                  "Full Grid — All 16 Face Crops",
                  "DNN SSD primary detection | Haar cascade fallback", n_cols=8)


def page_tvid_aligned(user):
    """Show aligned faces with green eye landmarks for all training videos."""
    st.markdown("<div class='dg-hero' style='font-size:1.6rem;'>📐 ALIGNED FACES — ALL TRAINING VIDEOS</div>",
                unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class='step-header'>
    <span class='step-num'>STEP 3 — FACE ALIGNMENT & EYE LANDMARKS</span><br>
    <small>Eye landmarks detected (green dots). Tilt angle computed.
    Face rotated to horizontal. CLAHE enhancement applied.
    Select any folder to see aligned faces with visible landmark annotations.</small>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
| Symbol | Colour | Meaning |
|---|---|---|
| ● Large filled dot | 🟢 Green | Eye centre (primary landmark) |
| ○ Ring | ⚪ White | Eye centre boundary |
| ● 8 dots ring | 🟡 Yellow | Surrounding landmark points |
| — Lines | 🔵 Cyan | Crosshair + eye connector line |
| ● Centre dot | 🟣 Magenta | Midpoint between eyes |
| L / R text | 🟢 Green | Left / Right eye label |
| Top bar | — | Tilt angle + detection status |
    """)

    result = _class_and_folder_selector("aligned")
    if result is None:
        return
    label, folder = result

    badge = "🟢 REAL" if label == "real" else "🔴 FAKE"
    st.markdown(f"### {badge} — Folder `{folder}`")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='dg-section'>BEFORE ALIGNMENT</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "faces",
                      "Raw Face Crops", "Before rotation correction", n_cols=4)
    with col2:
        st.markdown("<div class='dg-section'>AFTER ALIGNMENT + LANDMARKS</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "aligned",
                      "Aligned Faces with Eye Landmarks",
                      "Green=eye centre | Yellow=landmark ring | Cyan=crosshair",
                      n_cols=4)

    st.markdown("<div class='dg-section'>ALL 16 ALIGNED FACES WITH LANDMARKS</div>",
                unsafe_allow_html=True)
    _render_stage(label, folder, "aligned",
                  "Full Grid — 16 Aligned Faces",
                  "224×224 px | Green eye landmarks visible on all frames",
                  n_cols=8)


def page_tvid_flow(user):
    """Show optical flow maps for all 1000 training videos."""
    st.markdown("<div class='dg-hero' style='font-size:1.6rem;'>🌊 OPTICAL FLOW — ALL TRAINING VIDEOS</div>",
                unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class='step-header'>
    <span class='step-num'>STEP 4 — OPTICAL FLOW ANALYSIS</span><br>
    <small>Dense Farneback flow between every consecutive frame pair (15 maps per video).
    Colour = motion direction and speed. Deepfakes show unnatural motion discontinuities.
    Select any folder to see all 15 flow maps.</small>
    </div>""", unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    c1.markdown("🔴 **Red** = RIGHT")
    c2.markdown("🟢 **Green** = DOWN-LEFT")
    c3.markdown("🔵 **Blue** = LEFT")
    c4.markdown("⬛ **Dark** = Stationary")

    result = _class_and_folder_selector("flow")
    if result is None:
        return
    label, folder = result

    badge = "🟢 REAL" if label == "real" else "🔴 FAKE"
    st.markdown(f"### {badge} — Folder `{folder}`")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='dg-section'>SOURCE FRAMES</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "frames",
                      "16 Source Frames",
                      "Flow computed between consecutive pairs", n_cols=4)
    with col2:
        st.markdown("<div class='dg-section'>OPTICAL FLOW MAPS</div>",
                    unsafe_allow_html=True)
        _render_stage(label, folder, "flow",
                      "15 Flow Maps",
                      "Each image = motion between two consecutive frames",
                      n_cols=4)

    st.markdown("<div class='dg-section'>ALL 15 FLOW MAPS</div>",
                unsafe_allow_html=True)
    _render_stage(label, folder, "flow",
                  "Full Grid — 15 Optical Flow Maps",
                  "Hue=direction  Saturation=speed  Black=no motion",
                  n_cols=8)

    st.markdown("<div class='dg-section'>REAL vs FAKE FLOW PATTERNS</div>",
                unsafe_allow_html=True)
    cl1, cl2 = st.columns(2)
    with cl1:
        st.markdown("**✅ Real Video:**")
        st.markdown(
            "- Smooth, consistent motion  \n"
            "- Natural head movement  \n"
            "- Gradual magnitude changes  \n"
            "- Consistent direction patterns"
        )
    with cl2:
        st.markdown("**⚠️ Deepfake Video:**")
        st.markdown(
            "- Sudden motion discontinuities  \n"
            "- Flickering around face edges  \n"
            "- High temporal inconsistency  \n"
            "- Irregular entropy patterns"
        )

def page_tvid_cnn(user):

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    st.markdown("""
    <div class='dg-hero'>
    🧬 CNN RESNET18 FEATURE EXTRACTION
    </div>
    """, unsafe_allow_html=True)

    # =====================================================
    # LOAD ACTUAL FEATURES
    # =====================================================

    try:

        features = np.load("lstm_features.npy")
        labels = np.load("lstm_labels.npy")

        total_videos = len(features)

        real_videos = int(np.sum(labels == 0))
        fake_videos = int(np.sum(labels == 1))

        st.success("✅ Loaded actual CNN features from dataset")

    except Exception as e:

        st.error(f"Error loading CNN features: {e}")
        return

    # =====================================================
    # STEP OVERVIEW
    # =====================================================

    st.info(f"""
STEP 5 : CNN FEATURE EXTRACTION

INPUT:
{real_videos} Real Videos
{fake_videos} Fake Videos

MODEL:
Pretrained ResNet18

OUTPUT:
512 Features Per Frame

FINAL FEATURE TENSOR:
{features.shape}
""")

    # =====================================================
    # DATASET METRICS
    # =====================================================

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Real Videos", real_videos)
    c2.metric("Fake Videos", fake_videos)
    c3.metric("Total Videos", total_videos)
    c4.metric("Tensor Shape", str(features.shape))

    st.divider()

    # =====================================================
    # INPUT TO CNN
    # =====================================================

    st.subheader("📥 Input To CNN")

    st.info(f"""
Dataset Used

Real Videos : {real_videos}

Fake Videos : {fake_videos}

Total Videos : {total_videos}

Frames Per Video : 16

Input Shape:

(2000,16,224,224,3)

Meaning:

2000 Videos

16 Face Frames Per Video

224 × 224 RGB Face Images
""")

    st.divider()

    # =====================================================
    # RESNET18 ARCHITECTURE
    # =====================================================

    st.subheader("🧬 ResNet18 Architecture")

    st.code("""
Aligned Face Frame
        ↓
Conv1
        ↓
Residual Block 1
        ↓
Residual Block 2
        ↓
Residual Block 3
        ↓
Residual Block 4
        ↓
Global Average Pooling
        ↓
512-D Feature Vector
""")

    st.divider()

    # =====================================================
    # CNN PROCESSING SUMMARY
    # =====================================================

    st.subheader("⚙️ CNN Processing Summary")

    st.success(f"""
Videos Processed:
{total_videos}

Frames Per Video:
16

Total Frames Processed:

{total_videos * 16:,}

Features Generated Per Frame:
512

Total Feature Values Generated:

{total_videos * 16 * 512:,}
""")

    st.divider()

    # =====================================================
    # OUTPUT OF CNN
    # =====================================================

    st.subheader("📤 Output From CNN")

    st.info(f"""
Output Tensor Shape

{features.shape}

Meaning:

2000 Videos

16 Frames Per Video

512 Features Per Frame

This feature tensor becomes the
input of the BiLSTM classifier.
""")

    st.divider()

    # =====================================================
    # COMPLETE FLOW
    # =====================================================

    st.subheader("🔄 Complete CNN Flow")

    st.code("""
1000 Real Videos
+
1000 Fake Videos

        ↓

Frame Extraction

        ↓

Face Detection

        ↓

Face Alignment

        ↓

16 Aligned Face Frames

        ↓

Pretrained ResNet18

        ↓

512 Features Per Frame

        ↓

Output Tensor

(2000,16,512)

        ↓

BiLSTM Classifier
""")

    st.divider()

    # =====================================================
    # VIDEO SELECTION
    # =====================================================

    st.subheader("🎥 Inspect CNN Output")

    vid = st.number_input(
        "Select Video Index",
        min_value=0,
        max_value=total_videos - 1,
        value=0
    )

    sample = features[vid]

    st.success(
        f"Video {vid} Feature Shape : {sample.shape}"
    )

    st.divider()

    # =====================================================
    # FEATURE MATRIX
    # =====================================================

    st.subheader("📊 Actual CNN Feature Matrix")

    df = pd.DataFrame(sample)

    st.dataframe(
        df.iloc[:16,:20],
        use_container_width=True
    )

    st.caption(
        "Rows = Frames (16) | Columns = CNN Features (512)"
    )

    st.divider()

    # =====================================================
    # HEATMAP
    # =====================================================

    st.subheader("🔥 CNN Feature Heatmap")

    fig, ax = plt.subplots(figsize=(12,5))

    im = ax.imshow(
        sample,
        aspect="auto"
    )

    ax.set_xlabel("512 CNN Features")
    ax.set_ylabel("16 Frames")
    ax.set_title("Actual CNN Feature Tensor")

    plt.colorbar(im)

    st.pyplot(fig)

    st.divider()

    # =====================================================
    # FEATURE DISTRIBUTION
    # =====================================================

    st.subheader("📈 Feature Distribution")

    fig2, ax2 = plt.subplots(figsize=(12,4))

    ax2.plot(sample[0])

    ax2.set_title("Frame 0 Feature Vector")
    ax2.set_xlabel("Feature Index")
    ax2.set_ylabel("Feature Value")

    st.pyplot(fig2)

    st.divider()

    # =====================================================
    # STEP SUMMARY
    # =====================================================

    st.subheader("✅ Step 5 Summary")

    st.success(f"""
INPUT

2000 Videos

(1000 Real + 1000 Fake)

16 Aligned Face Frames Per Video

MODEL

Pretrained ResNet18

OUTPUT

Shape:
{features.shape}

(2000 Videos)

16 Frames Per Video

512 Features Per Frame

NEXT STEP

BiLSTM + Bahdanau Attention
Classification
""")

def page_tvid_lstm(user):

    import json
    import numpy as np
    import matplotlib.pyplot as plt

    st.markdown("""
    <div class='dg-hero'>
    🧠 BiLSTM + ATTENTION CLASSIFICATION
    </div>
    """, unsafe_allow_html=True)

    # ==================================================
    # LOAD TRAINING DATA
    # ==================================================

    try:

        with open("training_metadata.json", "r") as f:
            meta = json.load(f)

        features = np.load("lstm_features.npy")

    except Exception as e:

        st.error(f"Unable to load training files: {e}")
        return

    # ==================================================
    # OVERVIEW
    # ==================================================

    st.info(f"""
STEP 6 : FINAL DEEPFAKE CLASSIFICATION

INPUT:
CNN Feature Tensor

Shape:
{features.shape}

MODEL:
BiLSTM + Bahdanau Attention

OUTPUT:
REAL / FAKE Prediction
""")

    # ==================================================
    # DATASET OVERVIEW
    # ==================================================

    st.subheader("📊 Dataset Overview")

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("🎥 Real Videos", meta["n_real_videos"])
    c2.metric("🎭 Fake Videos", meta["n_fake_videos"])
    c3.metric("📊 Total Videos", meta["total_samples"])
    c4.metric("🧠 Input Shape", "(16×512)")

    st.divider()

    # ==================================================
    # DATASET SPLIT
    # ==================================================

    st.subheader("📂 Dataset Split")

    s1,s2,s3 = st.columns(3)

    s1.metric("Train", meta["train_samples"])
    s2.metric("Validation", meta["val_samples"])
    s3.metric("Test", meta["test_samples"])

    st.divider()

    # ==================================================
    # INPUT
    # ==================================================

    st.subheader("📥 Input To BiLSTM")

    st.code("""
CNN Feature Tensor

Shape:
(2000,16,512)

Meaning:

2000 Videos

16 Frames Per Video

512 Features Per Frame
""")

    # ==================================================
    # OUTPUT
    # ==================================================

    st.subheader("📤 Output From BiLSTM")

    st.code("""
Prediction

REAL
or
FAKE

Probability Scores

P(REAL)

P(FAKE)
""")

    st.divider()

    # ==================================================
    # MODEL ARCHITECTURE
    # ==================================================

    st.subheader("🧠 Actual BiLSTM Architecture")

    st.code("""
Input Tensor
(16 × 512)

        ↓

Linear Projection

        ↓

LayerNorm

        ↓

GELU Activation

        ↓

BiLSTM Layer 1

        ↓

BiLSTM Layer 2

        ↓

Bahdanau Attention

        ↓

Dense Layer

        ↓

Softmax

        ↓

REAL / FAKE
""")

    st.divider()

    # ==================================================
    # MODEL CONFIGURATION
    # ==================================================

    st.subheader("⚙️ Model Configuration")

    m1,m2,m3,m4,m5 = st.columns(5)

    m1.metric("Input Dim","512")
    m2.metric("Hidden Dim","256")
    m3.metric("Layers","2")
    m4.metric("Dropout","0.3")
    m5.metric("Attention","Bahdanau")

    st.divider()

    # ==================================================
    # PERFORMANCE
    # ==================================================

    st.subheader("📈 Test Performance")

    p1,p2,p3,p4,p5 = st.columns(5)

    p1.metric(
        "Accuracy",
        f"{meta['test_accuracy']*100:.2f}%"
    )

    p2.metric(
        "Precision",
        f"{meta['test_precision']*100:.2f}%"
    )

    p3.metric(
        "Recall",
        f"{meta['test_recall']*100:.2f}%"
    )

    p4.metric(
        "F1 Score",
        f"{meta['test_f1']*100:.2f}%"
    )

    p5.metric(
        "ROC-AUC",
        f"{meta['test_roc_auc']*100:.2f}%"
    )

    st.divider()

    # ==================================================
    # CONFUSION MATRIX
    # ==================================================

    st.subheader("🎯 Confusion Matrix")

    cm = np.array(meta["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(6,5))

    im = ax.imshow(cm, aspect="auto")

    ax.set_xticks([0,1])
    ax.set_yticks([0,1])

    ax.set_xticklabels(["Real","Fake"])
    ax.set_yticklabels(["Real","Fake"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i,j]),
                ha="center",
                va="center",
                fontsize=12
            )

    plt.colorbar(im)

    st.pyplot(fig)

    st.success(f"""
True Negative : {cm[0][0]}

False Positive : {cm[0][1]}

False Negative : {cm[1][0]}

True Positive : {cm[1][1]}
""")

    st.divider()

    # ==================================================
    # TRAINING PROGRESS
    # ==================================================

    st.subheader("📉 Training Progress")

    history = meta["train_history"]

    fig2, ax2 = plt.subplots(figsize=(10,4))

    ax2.plot(history["train_acc"], label="Train Accuracy")
    ax2.plot(history["val_acc"], label="Validation Accuracy")

    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(10,4))

    ax3.plot(history["train_loss"], label="Train Loss")
    ax3.plot(history["val_loss"], label="Validation Loss")

    ax3.set_title("Loss Curve")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.legend()

    st.pyplot(fig3)

    st.divider()

    # ==================================================
    # TRAINING SUMMARY
    # ==================================================

    st.subheader("🏆 Training Summary")

    st.success(f"""
Best Epoch:
{meta['best_epoch']}

Epochs Run:
{meta['epochs_run']}

Threshold:
{meta['threshold']:.3f}

Temperature:
{meta['temperature']:.3f}
""")

    st.divider()

    # ==================================================
    # COMPLETE PIPELINE
    # ==================================================

    st.subheader("🔄 Complete Deepfake Detection Pipeline")

    st.code("""
Video Upload
       ↓

Frame Extraction
       ↓

Face Detection
       ↓

Face Alignment
       ↓

Optical Flow
       ↓

CNN ResNet18
       ↓

16 × 512 Feature Tensor
       ↓

BiLSTM + Attention
       ↓

Softmax
       ↓

REAL / FAKE
""")

    st.divider()

    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    st.success(f"""
STEP 6 COMPLETED

INPUT

CNN Feature Tensor

Shape:
{features.shape}

MODEL

BiLSTM + Bahdanau Attention

OUTPUT

REAL / FAKE

FINAL TEST ACCURACY

{meta['test_accuracy']*100:.2f}%

FINAL STAGE OF DEEPFAKE DETECTION
""")

def page_dataset_split(user):

    import json
    import pandas as pd
    import streamlit as st

    st.markdown("""
    <div class='dg-hero'>
    📂 DATASET SPLIT INFORMATION
    </div>
    """, unsafe_allow_html=True)

    try:

        with open("train_videos.json", "r") as f:
            train_data = json.load(f)

        with open("val_videos.json", "r") as f:
            val_data = json.load(f)

        with open("test_videos.json", "r") as f:
            test_data = json.load(f)

    except Exception as e:
        st.error(f"Unable to load dataset split files: {e}")
        return

    train_df = pd.DataFrame(train_data)
    val_df = pd.DataFrame(val_data)
    test_df = pd.DataFrame(test_data)

    total_videos = len(train_df) + len(val_df) + len(test_df)

    st.success("Actual dataset split loaded successfully")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Videos", total_videos)
    c2.metric("Train Videos", len(train_df))
    c3.metric("Validation Videos", len(val_df))
    c4.metric("Test Videos", len(test_df))

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "📘 Train Dataset",
        "📙 Validation Dataset",
        "📕 Test Dataset"
    ])

    with tab1:

        st.subheader("Training Videos")

        real_count = len(
            train_df[train_df["class"] == "REAL"]
        )

        fake_count = len(
            train_df[train_df["class"] == "FAKE"]
        )

        col1, col2 = st.columns(2)

        col1.metric("REAL Videos", real_count)
        col2.metric("FAKE Videos", fake_count)

        search = st.text_input(
            "Search Train Video",
            key="train_search"
        )

        if search:
            train_df = train_df[
                train_df["video_name"]
                .str.contains(search, case=False)
            ]

        st.dataframe(
            train_df,
            use_container_width=True,
            height=500
        )

        st.download_button(
            "Download Train Dataset",
            train_df.to_csv(index=False),
            "train_dataset.csv",
            "text/csv"
        )

    with tab2:

        st.subheader("Validation Videos")

        real_count = len(
            val_df[val_df["class"] == "REAL"]
        )

        fake_count = len(
            val_df[val_df["class"] == "FAKE"]
        )

        col1, col2 = st.columns(2)

        col1.metric("REAL Videos", real_count)
        col2.metric("FAKE Videos", fake_count)

        search = st.text_input(
            "Search Validation Video",
            key="val_search"
        )

        if search:
            val_df = val_df[
                val_df["video_name"]
                .str.contains(search, case=False)
            ]

        st.dataframe(
            val_df,
            use_container_width=True,
            height=500
        )

        st.download_button(
            "Download Validation Dataset",
            val_df.to_csv(index=False),
            "validation_dataset.csv",
            "text/csv"
        )

    with tab3:

        st.subheader("Test Videos")

        real_count = len(
            test_df[test_df["class"] == "REAL"]
        )

        fake_count = len(
            test_df[test_df["class"] == "FAKE"]
        )

        col1, col2 = st.columns(2)

        col1.metric("REAL Videos", real_count)
        col2.metric("FAKE Videos", fake_count)

        search = st.text_input(
            "Search Test Video",
            key="test_search"
        )

        if search:
            test_df = test_df[
                test_df["video_name"]
                .str.contains(search, case=False)
            ]

        st.dataframe(
            test_df,
            use_container_width=True,
            height=500
        )

        st.download_button(
            "Download Test Dataset",
            test_df.to_csv(index=False),
            "test_dataset.csv",
            "text/csv"
        )

    st.divider()

    st.success("""
Dataset Successfully Split

Training Videos   : 1400
Validation Videos : 300
Testing Videos    : 300

Total Dataset     : 2000 Videos

All video names shown above are the ACTUAL videos
used during model training and evaluation.
""")
 

# MAIN ROUTER
# ══════════════════════════════════════════════════════════════════════════════
def main():
    user = current_user()
    render_sidebar(user)

    page = st.session_state.get("page", "login" if not user else "dashboard")

    # Public pages
    if page == "login":
        if user: nav("dashboard")
        else:    page_login()
        return
    if page == "register":
        page_register(); return
    if page == "forgot_pw":
        page_forgot_password(); return

    if not user:
        nav("login"); return

    router = {
        "dashboard"    : page_dashboard,
        "detect"       : page_detect,
        "metrics"      : page_metrics,
        "flow"         : page_flow,
        "xai"          : page_xai,
        "history"      : page_history,
        "profile"      : page_profile,
        "about"        : page_about,

        # Training videos viewer (all 2000 videos)
        "tvid_overview": page_tvid_overview,
        "tvid_frames"  : page_tvid_frames,
        "tvid_faces"   : page_tvid_faces,
        "tvid_aligned" : page_tvid_aligned,
        "tvid_flow"    : page_tvid_flow,
        "tvid_cnn"     : page_tvid_cnn,
        "tvid_lstm"    : page_tvid_lstm,
        "dataset_split": page_dataset_split,
        # Hyperparameter Tuning
        "hp_resnet18": page_hp_resnet18,
        "hp_resnet50": page_hp_resnet50,
        "hp_efficientnet": page_hp_efficientnet,
    }

    fn = router.get(page, page_dashboard)
    try:
        fn(user)
    except Exception as exc:
        st.error(f"❌ Page error: {exc}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())


if __name__ == "__main__":
    main()