# 🛡️ DeepGuard AI 2.0 — Hyperparameter Optimized Deepfake Detection

🚀 **Live App:** [https://deepguardai1102.streamlit.app](https://deepguardai1102.streamlit.app)

An advanced deepfake video detection framework developed at **C-DAC Mohali** and extended through **three additional months of intensive research, experimentation, and automated hyperparameter optimization** using **ResNet18**, **ResNet50**, **EfficientNet-B0**, **BiLSTM**, **Bahdanau Attention**, **Ray Tune**, and **Optuna**.

---

## 📋 Table of Contents

- [Project Introduction](#project-introduction)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Research Background](#research-background)
- [System Architecture](#system-architecture)
- [Dataset Information](#dataset-information)
- [Preprocessing & Feature Extraction Pipeline](#preprocessing--feature-extraction-pipeline)
- [Classification Architecture](#classification-architecture)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Final Model Selection & 300-Video Evaluation](#final-model-selection--300-video-evaluation)
- [Explainable AI & Application Features](#explainable-ai--application-features)
- [Project Folder Structure](#project-folder-structure)
- [Installation & Execution](#installation--execution)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## 🎯 Project Introduction

**DeepGuard AI 2.0** is a multimedia forensics and computer vision system designed to detect manipulated (deepfake) videos by combining spatial facial feature extraction with temporal sequence modeling and attention mechanisms. Building upon the original DeepGuard AI internship project at **C-DAC Mohali**, this 2.0 release introduces multi-backbone CNN comparison, automated hyperparameter search with Ray Tune and Optuna, probability calibration, and an interactive Streamlit application with Explainable AI (XAI) and PDF forensic reporting.

---

## ❗ Problem Statement

Modern generative models produce highly realistic facial manipulations that are difficult to detect with the naked eye or single-frame classifiers. Frame-level detectors often miss temporal inconsistencies across video sequences (such as unnatural blinking, micro-expression jitter, or optical flow anomalies), while uncalibrated models suffer from high false-positive or false-negative rates on unseen videos.

---

## 🚀 Project Objectives

1. Build an end-to-end deepfake video detection pipeline combining spatial CNN features with temporal BiLSTM + Bahdanau Attention.
2. Compare three CNN backbone architectures: **ResNet18** (512-d), **ResNet50** (2048-d), and **EfficientNet-B0** (1280-d).
3. Perform automated hyperparameter optimization using **Ray Tune** and **Optuna** across multiple trial configurations.
4. Evaluate and compare the top-10 hyperparameter configurations and select the best-performing models for final 300-video testing.
5. Provide an interactive **Streamlit** forensic application featuring optical flow analysis, Explainable AI, SQLite authentication, and downloadable **FPDF** reports.

---

## 🔬 Research Background

- **Organization:** C-DAC Mohali (Centre for Development of Advanced Computing)
- **Domain:** Artificial Intelligence, Deep Learning, Computer Vision, and Multimedia Forensics
- **Research Extension:** Three additional months of post-internship research, experimentation, backbone comparison, and hyperparameter optimization beyond the original DeepGuard AI baseline.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[Frame Extraction: 16 Frames/Video]
    B --> C[SSD Face Detection: res10_300x300]
    C --> D[Face Alignment & Cropping]
    D --> E[Farneback Optical Flow Analysis]
    D --> F[CNN Feature Extraction]
    F --> F1[ResNet18: 512-d]
    F --> F2[ResNet50: 2048-d]
    F --> F3[EfficientNet-B0: 1280-d]
    F1 & F2 & F3 --> G[Bidirectional LSTM]
    G --> H[Bahdanau Attention]
    H --> I[Probability Calibration & Optimized Threshold]
    I --> J[Binary Classification: REAL / FAKE]
    J --> K[Streamlit UI + XAI + PDF Report]
```

---

## 📊 Dataset Information

The models were trained, validated, and evaluated on a balanced dataset of **2,000 videos**:

| Split | Videos |
|---|---:|
| **Training** | 1,400 |
| **Validation** | 300 |
| **Testing** | 300 |
| **Total** | **2,000** (1,000 Real / 1,000 Fake) |

- **Frames per video:** 16 uniformly sampled frames.
- **Note:** Raw dataset videos and large extracted `.npy` feature arrays are excluded from this repository.

---

## ⚙️ Preprocessing & Feature Extraction Pipeline

1. **Frame Extraction (`extract_frames.py`):** Extracts 16 representative frames per video.
2. **SSD Face Detection (`detect_faces.py`):** Uses OpenCV's DNN SSD face detector (`res10_300x300_ssd.caffemodel`) to localize faces.
3. **Face Alignment (`face_alignment.py`):** Aligns and normalizes detected face regions.
4. **Farneback Optical Flow (`optical_flow.py`):** Computes dense optical flow across consecutive frames to capture temporal motion artifacts.
5. **CNN Feature Extraction:**
   - **ResNet18:** 512-dimensional feature vectors (`Original_Project/extract_resnet18_features.py`)
   - **ResNet50:** 2048-dimensional feature vectors (`ResNet50/extract_resnet50_features.py`)
   - **EfficientNet-B0:** 1280-dimensional feature vectors (`EfficientNet/extract_efficientnet_features.py`)

---

## 🧠 Classification Architecture

- **Bidirectional LSTM (BiLSTM):** Captures forward and backward temporal dependencies across the 16-frame sequence.
- **Bahdanau Attention:** Learns frame-level attention weights to focus on the most discriminative frames.
- **Binary Classification:** Outputs calibrated probabilities for `REAL` vs `FAKE` with an optimized decision threshold.

---

## 🔍 Hyperparameter Optimization

Automated hyperparameter tuning was conducted separately from final video-level evaluation using:
- **Ray Tune** (`Ray_Tune_Resnet18/ray_tune_lstm.py`)
- **Optuna** (`Original_Project/optuna_tuning_resnet18.py`, `ResNet50/optuna_tuning_resnet50.py`, `EfficientNet/optuna_tuning_efficientnet.py`)

Multiple trial configurations were evaluated, the **top-10 configurations** were compared (`optuna_efficientnet_top10.csv`, `top10_hyperparameters.csv`), and the two most suitable configurations were selected and retrained for final evaluation:
1. **EfficientNet-B0 + BiLSTM + Bahdanau Attention**
2. **ResNet18 Trial 24 + BiLSTM + Bahdanau Attention**

---

## 🏆 Final Model Selection & 300-Video Evaluation

*(Results below are from the final 300-video test evaluation, kept distinct from hyperparameter tuning and training-time validation metrics.)*

| Metric | EfficientNet-B0 | ResNet18 Trial 24 |
|---|---:|---:|
| **Accuracy** | **68.33%** | 64.33% |
| **Precision** | **81.05%** | 78.31% |
| **Recall** | **50.00%** | 42.21% |
| **F1-score** | **61.85%** | 54.85% |
| **Reported ROC-AUC** | **77.08%** | 75.04% |

### EfficientNet-B0 Confusion Matrix (300 Test Videos: 146 REAL, 154 FAKE)
- **True Positives (TP):** 77
- **True Negatives (TN):** 128
- **False Positives (FP):** 18
- **False Negatives (FN):** 77

---

## 🌐 Independent External Evaluation (Celeb-DF v2 — 518 Unseen Videos)

All 5 frozen models were evaluated on the official **Celeb-DF v2** test set (`518` videos: `178` REAL, `340` FAKE) with zero retraining or threshold tuning:

| Model | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1-score | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet18 Baseline** | 64.48% | 53.94% | 67.73% | 87.65% | 20.22% | 76.41% | 52.48% | 65.48% | 142 | 42 |
| **ResNet18 Trial 24** | 57.72% | 53.34% | 67.95% | 67.35% | 39.33% | 67.65% | 51.28% | 64.51% | 108 | 111 |
| **ResNet50 Trial 21** | 37.07% | 50.05% | 65.91% | 8.53% | 91.57% | 15.10% | 50.14% | 65.82% | 15 | 311 |
| **EfficientNet-B0** | 53.47% | 53.58% | 68.82% | 53.24% | 53.93% | 60.03% | 55.22% | **69.77%** | 82 | 159 |
| **Calibrated Ensemble (3-Model)** | 59.85% | **54.15%** | 68.33% | 72.35% | 35.96% | 70.29% | **55.47%** | 68.86% | 114 | 94 |

- **Calibrated Ensemble (`INCONCLUSIVE` ±0.050 band):** Coverage = `77.41%`, Abstention = `22.59%`, Accuracy on Decided = `61.10%`.
- **Key Takeaway:** Cross-dataset generalization from the 2,000-video training set to Celeb-DF v2 drops ROC-AUC from `77.08%` to `55.47%` because the CNN backbones are frozen on ImageNet weights. Joint CNN + BiLSTM fine-tuning (Option B, backed up at `Option_B_Training_Backup`) is required to learn generalizable manipulation artifacts.

---

## 💡 Explainable AI & Application Features

- **Explainable AI (`xai_analysis.py`):** Highlights frame-level attention and spatial cues contributing to the prediction.
- **Optical Flow Visualization:** Displays motion consistency maps.
- **Hyperparameter Dashboard (`hyperparameter_dashboard.py`):** Interactive comparison of tuning trials.
- **Authentication (`auth.py`):** SQLite-backed user authentication with `bcrypt` password hashing.
- **PDF Forensic Reports:** Generates downloadable PDF analysis reports using `fpdf2`.

---

## 📁 Project Folder Structure

```text
DeepGuardAI-Optimized/
├── EfficientNet/               # EfficientNet-B0 feature extraction, Optuna tuning, training & 300-video evaluation
│   ├── evaluation/             # Classification report, confusion matrix, ROC curve, metrics.csv
│   ├── extract_efficientnet_features.py
│   ├── optuna_tuning_efficientnet.py
│   ├── train_efficientnet.py
│   ├── evaluate_efficientnet.py
│   └── efficientnet_inference.py
├── Original_Project/           # Streamlit app, ResNet18 pipeline, XAI, optical flow, auth & PDF reporting
│   ├── app.py
│   ├── auth.py
│   ├── detect_faces.py
│   ├── extract_frames.py
│   ├── face_alignment.py
│   ├── optical_flow.py
│   ├── xai_analysis.py
│   ├── hyperparameter_dashboard.py
│   └── requirements.txt
├── Ray_Tune_Resnet18/          # Ray Tune hyperparameter search for ResNet18 + BiLSTM
│   ├── ray_tune_lstm.py
│   └── top10_hyperparameters.csv
├── ResNet50/                   # ResNet50 feature extraction, Optuna tuning & training
│   ├── extract_resnet50_features.py
│   ├── optuna_tuning_resnet50.py
│   ├── train_resnet50.py
│   └── results_resnet50/
├── .gitignore
└── README.md
```

---

## 🛠️ Installation & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/asthakumari1117-hub/DeepGuardAI-Optimized.git
cd DeepGuardAI-Optimized
```

### 2. Install Dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r Original_Project/requirements.txt
# For EfficientNet + Optuna pipeline:
pip install -r EfficientNet/requirements_efficientnet.txt
```

### 3. Run the Streamlit Application
```bash
cd Original_Project
streamlit run app.py
```

---

## ⚠️ Limitations & Future Improvements

- **Recall Trade-off:** The primary EfficientNet-B0 model achieves high precision (81.05%) with 50.00% recall on the 300-video test set; further threshold calibration or focal loss tuning can improve recall.
- **Dataset Scope:** Evaluated on 2,000 balanced videos; future work includes cross-dataset generalization (e.g., FaceForensics++, Celeb-DF, DFDC) and Vision Transformer (ViT) backbones.
