# 🛡️ DeepGuard AI — Deepfake Video Detection System

### CNN (ResNet18 / ResNet50 / EfficientNet‑B0) + BiLSTM + Bahdanau Attention + Streamlit

> A Final Year Research Project that detects deepfake videos by combining spatial CNN features with temporal BiLSTM + Bahdanau Attention modeling, wrapped in a fully authenticated Streamlit web application with explainable‑AI (XAI) visualizations, optical‑flow analysis, and PDF reporting.

 

 

## 🎯 Project Description

**DeepGuard AI** is a deepfake video detection system that classifies short videos as **REAL** or **FAKE**. The system extracts a fixed number of frames from a video, detects and aligns the face in every frame, passes the aligned faces through a pretrained CNN backbone (ResNet18, ResNet50, or EfficientNet‑B0) to obtain per‑frame feature vectors, and then feeds the resulting feature sequence into a **Bidirectional LSTM (BiLSTM)** enhanced with **Bahdanau (additive) attention** to model how the visual evidence evolves across time. The final softmax probability is corrected with **temperature scaling** and thresholded using an **F1/balanced‑accuracy‑optimized decision threshold** instead of the naive 0.5 cutoff.

The research/experimentation side of the project (feature extraction, Optuna‑based hyperparameter search, training, calibration, evaluation) is implemented as a set of Python scripts and Jupyter‑style pipelines that operate on a labeled dataset of **1,000 real** and **1,000 fake** videos. The application side of the project is a **Streamlit** web app (`app.py`) with a complete **user authentication system** (`auth.py`), a video upload/detection workflow, a metrics dashboard, an XAI (explainable AI) analysis page, optical‑flow visualization, PDF report generation, and a training‑pipeline viewer that lets a user step through exactly what happened to any of the 2,000 training videos (frame extraction → face detection → alignment → optical flow → CNN features → BiLSTM/attention prediction).

> 

 

## ✨ Features

| Category | Features |
|---|---|
| 🔐 **Authentication** | Register · Login (username or email) · Forgot Password with 6‑digit OTP · Session tokens (24h expiry) · Profile view/edit · Change password |
| 🎞️ **Detection Pipeline** | 16‑frame uniform extraction with padding · DNN‑SSD face detection (Haar cascade fallback) · Eye‑landmark face alignment (CLAHE + affine rotation) · CNN feature extraction (ResNet18 / ResNet50 / EfficientNet‑B0) · BiLSTM + Bahdanau Attention classifier |
| ⚖️ **Anti‑Bias Measures** | Weighted random sampler · class‑weighted loss · early stopping on validation **balanced accuracy / F1** (not raw loss) · F1‑optimized decision threshold · temperature‑scaled calibration |
| 📊 **Dashboards** | Verdict card (REAL/FAKE) · class probabilities · confidence level · video metadata (resolution, fps, duration, size) |
| 🖥️ **Processing Viewer** | Step‑by‑step visual replay of all pipeline stages for an uploaded video or any of the 2,000 training videos |
| 🌊 **Optical Flow Analysis** | Farneback dense optical flow · motion magnitude, direction, intensity, and temporal‑inconsistency features · anomaly timeline |
| 🧠 **Explainable AI (XAI)** | Attention‑weight bar chart per frame · CNN feature heatmaps · plain‑language explanation of the verdict · risk‑factor breakdown |
| 📈 **Metrics Dashboard** | Accuracy, Precision, Recall, F1, Balanced Accuracy, ROC‑AUC, confusion matrix, ROC curve, training loss/accuracy curves — loaded from **actual** `training_metadata.json`, never synthetic placeholders |
| 🗂️ **History** | Per‑user, database‑backed analysis log with aggregate statistics |
| 🧾 **Reports** | Multi‑page PDF export of a detection result (verdict, probabilities, metadata, figures) |
| 🧪 **Hyperparameter Optimization Dashboard** | Optuna trial tables, optimization‑history plots, hyperparameter‑importance charts, Top‑10 configuration tables per backbone |
| 🚀 **Deployment** | Streamlit Cloud ready · Docker ready · GitHub ready |

---

## 🛠️ Technology Stack

### Core Libraries

| Library | Role |
|---|---|
| `torch`, `torchvision` | Deep learning framework; pretrained CNN backbones (ResNet18/50, EfficientNet‑B0); BiLSTM implementation |
| `streamlit` | Web application framework for the entire user‑facing product |
| `opencv-python-headless` (`cv2`) | Video I/O, DNN‑SSD + Haar cascade face detection, affine face alignment, Farneback optical flow |
| `optuna` | Automated hyperparameter search (TPE sampler, pruning) |
| `scikit-learn` | Metrics (accuracy, precision, recall, F1, ROC‑AUC), confusion matrix, train/val/test splitting utilities |
| `numpy`, `scipy` | Numerical processing of feature tensors and optical‑flow statistics |
| `pandas` | Tabular handling of Optuna trial results and training history |
| `matplotlib` | Dark‑themed plots: loss/accuracy curves, confusion matrix, ROC curve, hyperparameter‑importance charts |
| `bcrypt` | Password hashing (cost factor 12) with a PBKDF2‑HMAC‑SHA256 fallback |
| `fpdf2` | Multi‑page PDF report generation |
| `sqlite3` (stdlib) | Local relational database for users, sessions, OTP codes, and analysis history |
| `Pillow`, `tqdm`, `requests` | Image handling, progress bars, HTTP downloads (DNN face‑detector weights) |

> See [`requirements.txt`](#requirementstxt) for exact version pins.

---

## 📁 Folder Structure

```text
DeepGuard_AI/
│
├── __pycache__/
│   ├── auth.cpython-310.pyc
│   ├── detect_faces.cpython-310.pyc
│   ├── extract_frames.cpython-310.pyc
│   ├── face_alignment.cpython-310.pyc
│   ├── lstm_dataset.cpython-310.pyc
│   ├── lstm_inference.cpython-310.pyc
│   ├── lstm_training.cpython-310.pyc
│   ├── metrics.cpython-310.pyc
│   ├── optical_flow.cpython-310.pyc
│   ├── pipeline_cache.cpython-310.pyc
│   └── xai_analysis.cpython-310.pyc
│
├── EfficientNet/
│   ├── __pycache__/
│   ├── evaluation/
│   ├── models/
│   │   ├── deploy.prototxt
│   │   └── res10_300x300_ssd.caffemodel
│   │
│   ├── optuna_efficientnet_tmp_models/
│   ├── optuna_efficientnet_top10_models/
│   │
│   ├── metrics_fallback.py
│   ├── accuracy_curve.png
│   ├── best_efficientnet_lstm_model.pth
│   ├── best_efficientnet_trial_best.pth
│   ├── compare_models.py
│   ├── efficientnet_extraction.log
│   ├── efficientnet_extraction_metadata.json
│   ├── efficientnet_features.npy
│   ├── efficientnet_inference.py
│   ├── efficientnet_labels.npy
│   ├── efficientnet_training_history.xlsx
│   ├── efficientnet_training.log
│   ├── efficientnet_training_metadata.json
│   ├── evaluate_efficientnet.py
│   ├── extract_efficientnet_features.py
│   ├── loss_curve.png
│   ├── optuna_efficientnet.log
│   ├── optuna_efficientnet_optimization_history.pdf
│   ├── optuna_efficientnet_optimization_history.png
│   ├── optuna_efficientnet_optimization_history.html
│   ├── optuna_efficientnet_param_importance.pdf
│   ├── optuna_efficientnet_param_importance.png
│   ├── optuna_efficientnet_param_importance.html
│   ├── optuna_efficientnet_study.db
│   ├── optuna_efficientnet_top10.xlsx
│   ├── optuna_efficientnet_top10.json
│   ├── optuna_efficientnet_trials.xlsx
│   ├── optuna_tuning_efficientnet.py
│   ├── requirements_efficientnet.txt
│   ├── train_efficientnet.py
│   └── train_efficientnet_HT.py
│
├── Original_Project/
│   ├── __pycache__/
│   ├── evaluation/
│   ├── models/
│   │   ├── deploy.prototxt
│   │   └── res10_300x300_ssd.caffemodel
│   │
│   ├── pipeline_cache/
│   │   ├── fake/
│   │   ├── real/
│   │   └── manifest.json
│   │
│   ├── results_resnet18/
│   │   ├── tmp_trials/
│   │   ├── top10_models/
│   │   ├── all_trials.xlsx
│   │   ├── best_hyperparameters.json
│   │   ├── best_model.pth
│   │   ├── contour_plot.*
│   │   ├── optimization_history.*
│   │   ├── parallel_coordinate.*
│   │   ├── parameter_importance.*
│   │   ├── slice_plot.*
│   │   ├── study_statistics.txt
│   │   └── optuna_resnet18.db
│   │
│   ├── videos/
│   │   ├── fake/
│   │   └── real/
│   │
│   ├── accuracy_curve.png
│   ├── app.py
│   ├── auth.py
│   ├── best_hyperparameters.json
│   ├── best_lstm_model.pth
│   ├── best_model_resnet18.pth
│   ├── deepguard.db
│   ├── detect_faces.py
│   ├── evaluate_resnet18.py
│   ├── extract_frames.py
│   ├── extract_resnet18_features.py
│   ├── face_alignment.py
│   ├── loss_curve.png
│   ├── lstm_dataset.py
│   ├── lstm_features.npy
│   ├── lstm_inference.py
│   ├── lstm_labels.npy
│   ├── lstm_training.py
│   ├── metrics.py
│   ├── optical_flow.py
│   ├── optuna_tuning_resnet18.py
│   ├── pipeline_cache.py
│   ├── README.md
│   ├── requirements.txt
│   ├── resnet18_extraction.log
│   ├── resnet18_inference.py
│   ├── resnet18_training.log
│   ├── resnet18_training_metadata.json
│   ├── resnet18_trial24_best.pth
│   ├── resnet18_trial24_metadata.json
│   ├── runtime.txt
│   ├── test_videos.json
│   ├── train_on_dataset.py
│   ├── train_resnet18.py
│   ├── train_resnet18_HT.py
│   ├── train_videos.json
│   ├── training_history.xlsx
│   ├── training_history.png
│   ├── training_log.txt
│   ├── training_metadata.json
│   ├── val_videos.json
│   └── xai_analysis.py
│
├── prev_code/
│   └── 7_deepfake_detection_model_deepguard/
│       ├── aligned_faces/
│       ├── processed_dataset/
│       ├── processed_faces/
│       ├── app.py
│       ├── best_lstm_model.pth
│       ├── lstm_features.npy
│       ├── lstm_labels.npy
│       ├── README.md
│       ├── requirements.txt
│       ├── step1_extract_frames.py
│       ├── step2_detect_faces.py
│       ├── step3_face_alignment.py
│       ├── step4_build_dataset.py
│       └── step5_train.py
│
├── Ray_Tune_ResNet18/
│   ├── best_tuned_lstm_model.pth
│   ├── ray_tune_lstm.py
│   └── top10_hyperparameters.xlsx
│
├── ResNet50/
│   ├── __pycache__/
│   ├── models/
│   │   ├── deploy.prototxt
│   │   └── res10_300x300_ssd.caffemodel
│   │
│   ├── results/
│   │   ├── models/
│   │   │   ├── resnet50_features.npy
│   │   │   └── resnet50_labels.npy
│   │
│   ├── results_resnet50/
│   │   ├── top10_models/
│   │   ├── all_trials.xlsx
│   │   ├── best_hyperparameters.json
│   │   ├── best_model.pth
│   │   ├── contour_plot.*
│   │   ├── optimization_history.*
│   │   ├── parallel_coordinate.*
│   │   ├── parameter_importance.*
│   │   ├── slice_plot.*
│   │   ├── study_statistics.txt
│   │   └── optuna_resnet50.db
│   │
│   ├── best_model_resnet50.pth
│   ├── extract_resnet50_features.py
│   ├── optuna_tuning_resnet50.py
│   ├── resnet50_extraction.log
│   ├── resnet50_inference.py
│   ├── resnet50_training.log
│   ├── resnet50_training_metadata.json
│   ├── test_videos_resnet50.json
│   ├── train_resnet50.py
│   ├── train_videos_resnet50.json
│   └── val_videos_resnet50.json
│
└── venv/
    ├── Include/
    ├── Lib/
    ├── Scripts/
    ├── etc/
    ├── share/
    └── pyvenv.cfg                                   
```

 
## 🗃️ Dataset

| Property | Value |
|---|---|
| **Total videos** | 2,000 |
| **Real videos** | 1,000 |
| **Fake videos** | 1,000 |
| **Video format** | MP4 |
| **Frames sampled per video** | 16 (uniform `np.linspace` sampling; last‑frame padding if a clip has fewer than 16 frames) |
| **Class balance** | 50 / 50 (real / fake) at the dataset level |

### Dataset Split

| Split | Videos | Percentage |
|---|---|---|
| **Training** | 1,400 | 70% |
| **Validation** | 300 | 15% |
| **Testing** | 300 | 15% |

> On the held‑out test set the class distribution observed during evaluation was **146 Real / 154 Fake** (300 total).

 

## 🏗️ Pipeline Architecture

```text
                     ┌──────────────────────────┐
   Video Input  ───▶ │  STEP 1 — Frame Extraction │
   (MP4)              │  extract_frames.py         │
                     └──────────────┬─────────────┘
                                    │ 16 × (H,W,3) BGR frames
                                    ▼
                     ┌──────────────────────────┐
                     │  STEP 2 — Face Detection   │
                     │  detect_faces.py            │
                     │  OpenCV DNN-SSD (Haar fb.)   │
                     └──────────────┬─────────────┘
                                    │ 16 × 112×112×3 (display) /
                                    │ 224×224×3 (CNN input) face crops
                                    ▼
                     ┌──────────────────────────┐
                     │  STEP 3 — Face Alignment   │
                     │  face_alignment.py           │
                     │  Haar eye landmarks + Affine  │
                     │  rotation + CLAHE              │
                     └──────────────┬─────────────┘
                                    │ 16 × 224×224×3 aligned faces
                        ┌───────────┴────────────┐
                        ▼                         ▼
        ┌───────────────────────┐   ┌───────────────────────────┐
        │ STEP 4a — Optical Flow │   │ STEP 4b — CNN Feature       │
        │ optical_flow.py          │   │ Extraction                  │
        │ Farneback dense flow      │   │ ResNet18 / ResNet50 /        │
        │ → 64-D motion features/pair│   │ EfficientNet-B0 (frozen)     │
        └───────────────────────┘   │ → 512 / 2048 / 1280-D vector │
                                     │    per frame                 │
                                     └──────────────┬──────────────┘
                                                    │ (16, F) sequence
                                                    ▼
                                     ┌───────────────────────────┐
                                     │ STEP 5 — BiLSTM + Bahdanau  │
                                     │ Attention                    │
                                     │ lstm_training.py               │
                                     └──────────────┬──────────────┘
                                                    │ softmax logits (N,2)
                                                    ▼
                                     ┌───────────────────────────┐
                                     │ STEP 6 — Calibration &       │
                                     │ Thresholding                  │
                                     │ Temperature scaling +          │
                                     │ F1/Balanced-Acc threshold       │
                                     └──────────────┬──────────────┘
                                                    ▼
                                          ✅ REAL   /   🚨 FAKE
                                     + probabilities + confidence
                                     + attention weights (XAI)
```

### Stage‑by‑Stage Input → Parameter → Output

| Step | Input | Parameters | Hyperparameters | Output |
|---|---|---|---|---|
| **1 — Frame Extraction** | 2,000 videos (1,000 real + 1,000 fake), MP4 | OpenCV `VideoCapture` | `MAX_FRAMES = 16` | 32,000 frames, shape `(2000, 16, H, W, 3)` |
| **2 — Face Detection** | 32,000 frames | OpenCV DNN SSD face detector, input resized to 300×300 (required by the SSD model) | Confidence threshold = 0.45–0.50, mean subtraction = (104, 177, 123), 20% crop margin | 32,000 face crops, shape `(32000, 224, 224, 3)` (or 112×112 for lightweight display crops) |
| **3 — Face Alignment** | 32,000 face crops, `(32000, 224, 224, 3)` | Haar cascade eye detector + affine transform + CLAHE | Eye‑landmark detection enabled; rotation angle computed dynamically per face | 32,000 aligned faces, `(32000, 224, 224, 3)` |
| **4 — CNN Feature Extraction** | 32,000 aligned faces | ResNet18 / ResNet50 / EfficientNet‑B0 (ImageNet‑pretrained, frozen), PyTorch | ImageNet normalization mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, batch size 1–16 | CNN feature tensor `(2000, 16, F)` where F = 512 / 2048 / 1280 |
| **5 — BiLSTM + Attention** | CNN features `(2000, 16, F)` | Bidirectional LSTM + Bahdanau additive attention | Hidden dim (128–512, tuned), layers (1–4, tuned), dropout (0.1–0.5, tuned), attention units (64–512, tuned) | Prediction scores `(2000, 2)` |
| **6 — Final Prediction** | BiLSTM output logits | Softmax + temperature scaling | Decision threshold (tuned per backbone, e.g. 0.454–0.700) | REAL or FAKE + calibrated probability + confidence |

### Why Each Design Choice Was Made

<details>
<summary><strong>Click to expand: Parameter vs. Hyperparameter rationale</strong></summary>

| Stage | Parameter | Why Used | Hyperparameter | Value | Why This Value |
|---|---|---|---|---|---|
| Frame Extraction | OpenCV | Reads videos and extracts frames | `MAX_FRAMES` | 16 | Captures sufficient temporal information while limiting compute/memory |
| Face Detection | SSD Face Detector | Locates the face in each frame | Confidence Threshold | 0.45–0.50 | Rejects weak detections while keeping valid faces |
| Face Detection | OpenCV DNN | Executes the SSD model | Mean Values | (104, 177, 123) | Normalizes the image before SSD processing |
| Face Detection | Input Size | 300×300 required by the SSD model | Input Size | 300×300 | The SSD detector was trained on 300×300 images |
| Face Alignment | Haar Cascade | Detects eye positions | Eye Landmark Detection | Enabled | Accurately locates eye coordinates for alignment |
| Face Alignment | Affine Transform | Rotates the face upright | Rotation Angle (θ) | Computed dynamically | Makes the eyes horizontal, standardizing orientation |
| Face Alignment | Face Size | Standardizes crop size | Face Size | 224 × 224 | Required input size for the CNN backbones |
| CNN Feature Extraction | ResNet18/50 or EfficientNet‑B0 | Extracts deep visual features | Normalization mean/std | ImageNet standard values | Matches the pretraining distribution |
| CNN Feature Extraction | Output Feature Vector | Compact per‑frame representation | Output Dimension | 512 / 2048 / 1280 | Backbone‑specific feature width |
| BiLSTM Classification | BiLSTM | Learns temporal relationships between frames | Input Dimension | Matches backbone output | Matches the CNN feature vector size |
| BiLSTM Classification | Bahdanau Attention | Focuses on the most informative frames | Hidden / Attention Units | Tuned per backbone | Balances learning capacity and compute cost |
| BiLSTM Classification | Bidirectional Processing | Learns forward + backward temporal context | Bidirectional | True | Uses both past and future frame information |
| BiLSTM Classification | Dropout | Prevents overfitting | Dropout | 0.10–0.50 (tuned) | Randomly disables a fraction of neurons during training |
| Final Prediction | Softmax Layer | Converts logits into probabilities | Decision Threshold | Backbone‑specific (tuned) | Selected from validation results to balance precision & recall |
| Dataset Split | Train / Val / Test | Model learning, tuning, and unbiased evaluation | Split Ratio | 70% / 15% / 15% | Standard proportions for reliable training and evaluation |

</details>
 

---

## 🧠 Model Backbones — ResNet18 vs ResNet50 vs EfficientNet‑B0

Three independent CNN → BiLSTM → Attention pipelines were built and tuned, sharing the same dataset, split, and downstream architecture family but differing in the frozen CNN feature extractor.

### ResNet18 Pipeline

- **Feature dimension:** 512‑D per frame
- **Path:** `results_resnet18/`
- ResNet18 is used as a lightweight residual backbone; its 512‑D output feeds a BiLSTM tuned specifically for this feature width.

### ResNet50 Pipeline

- **Feature dimension:** 2,048‑D per frame
- **Path:** `ResNet50/results_resnet50/`
- ResNet50 is a deeper 50‑layer residual network chosen for its stronger feature‑learning capacity via skip connections that avoid vanishing gradients, producing richer semantic representations of facial texture and generation artifacts.

### EfficientNet‑B0 Pipeline

- **Feature dimension:** 1,280‑D per frame
- **Path:** `EfficientNet/`
- EfficientNet‑B0 offers a strong accuracy‑to‑compute trade‑off via compound scaling, and was evaluated as the third backbone candidate. In this project's experiments it produced the **highest ROC‑AUC (0.7708)** of the three backbones on its held‑out test split, and was selected as the primary deployment model.

>  

---

## 🔬 Hyperparameter Optimization (Optuna)

### Why Optuna

Optuna was chosen over manual grid search because it uses a **Tree‑structured Parzen Estimator (TPE)** sampler to intelligently propose promising hyperparameter combinations, and supports **early pruning** of unpromising trials (visible in the ResNet50 study, where multiple trials were marked `Pruned`), saving significant compute time versus exhaustive search.

### Search Space

| Hyperparameter | Range / Choices |
|---|---|
| Hidden Dimension | 128 – 512 |
| Number of LSTM Layers | 1 – 4 |
| Dropout | 0.10 – 0.50 |
| Attention Units | 64 – 512 |
| Activation Function | ReLU, GELU, SiLU |
| Learning Rate | ~1×10⁻⁴ – 1×10⁻³ |
| Weight Decay | ~1×10⁻⁵ – 1×10⁻³ |
| Optimizer | Adam, AdamW, RMSprop |
| Scheduler | StepLR, CosineAnnealingLR, ReduceLROnPlateau |
| Epochs (configured budget) | 40 – 80 |
| Number of Trials | 30 (ResNet18, ResNet50) · 10 (EfficientNet‑B0) |

### ResNet18 — Top 10 of 30 Trials (ranked by Validation Balanced Accuracy)

| Rank (Trial) | Hidden Dim | Layers | Dropout | Attn Units | Activation | LR | Weight Decay | Optimizer | Scheduler | Epochs | Threshold | Bal. Acc | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 (Trial 3) | 352 | 1 | 0.50 | 416 | ReLU | 8.35×10⁻⁴ | 1.50×10⁻⁵ | RMSprop | StepLR | 55 | 0.495 | **0.6433** | 0.6400 | 0.7018 | 0.5195 | 0.5970 | 0.6598 |
| 2 (Trial 21) | 160 | 1 | 0.30 | 384 | ReLU | 8.00×10⁻⁴ | 8.72×10⁻⁴ | Adam | StepLR | 65 | 0.454 | 0.6426 | 0.6400 | 0.6885 | 0.5455 | 0.6087 | 0.6767 |
| 3 (Trial 24) | 128 | 2 | 0.20 | 320 | ReLU | 4.76×10⁻⁴ | 8.61×10⁻⁴ | Adam | StepLR | 70 | 0.505 | 0.6318 | 0.6333 | 0.6310 | 0.6883 | 0.6584 | 0.6758 |
| 4 (Trial 11) | 128 | 2 | 0.25 | 192 | ReLU | 8.62×10⁻⁴ | 1.64×10⁻⁴ | RMSprop | CosineAnnealingLR | 55 | 0.546 | 0.6288 | 0.6300 | 0.6303 | 0.6753 | 0.6520 | 0.6662 |
| 5 (Trial 18) | 192 | 1 | 0.30 | 384 | ReLU | 7.60×10⁻⁴ | 9.38×10⁻⁴ | Adam | StepLR | 65 | 0.495 | 0.6197 | 0.6167 | 0.6667 | 0.5065 | 0.5756 | 0.6445 |
| 6 (Trial 23) | 160 | 1 | 0.25 | 512 | ReLU | 6.69×10⁻⁴ | 1.68×10⁻⁴ | Adam | StepLR | 50 | 0.505 | 0.6163 | 0.6167 | 0.6258 | 0.6299 | 0.6278 | 0.6340 |
| 7 (Trial 8) | 128 | 3 | 0.25 | 160 | SiLU | 2.10×10⁻⁴ | 1.09×10⁻⁴ | RMSprop | CosineAnnealingLR | 50 | 0.556 | 0.6145 | 0.6133 | 0.6377 | 0.5714 | 0.6027 | 0.6451 |
| 8 (Trial 1) | 224 | 3 | 0.25 | 192 | ReLU | 2.32×10⁻⁴ | 8.17×10⁻⁵ | Adam | StepLR | 45 | 0.505 | 0.6143 | 0.6133 | 0.6357 | 0.5779 | 0.6054 | 0.6384 |
| 9 (Trial 2) | 128 | 4 | 0.50 | 448 | SiLU | 2.76×10⁻⁴ | 1.75×10⁻⁵ | RMSprop | ReduceLROnPlateau | 60 | 0.373 | 0.6112 | 0.6100 | 0.6350 | 0.5649 | 0.5979 | 0.6393 |
| 10 (Trial 4) | 224 | 3 | 0.15 | 448 | GELU | 1.58×10⁻⁴ | 1.03×10⁻⁵ | Adam | CosineAnnealingLR | 45 | 0.700 | 0.5576 | 0.5600 | 0.5618 | 0.6494 | 0.6024 | 0.6347 |

All 30 raw trial results are archived in `results_resnet18/optuna_resnet18.db` and the corresponding CSV/JSON exports.

 

### ResNet50 — Top 10 of 30 Trials

| Rank (Trial) | Balanced Acc | Accuracy | Precision | Recall | F1 | Hidden Dim | LSTM Layers | Dropout | Attn Units | Activation | LR | Weight Decay | Optimizer | Scheduler | Epochs | Train Time (s) | Threshold | Temperature |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 (21) ⭐ | **0.6232** | 0.6233 | 0.6340 | 0.6299 | 0.6319 | 192 | 2 | 0.30 | 128 | ReLU | 4.842×10⁻⁴ | 1.643×10⁻⁴ | AdamW | ReduceLROnPlateau | 65 | 93.44 | 0.4542 | 1.2044 |
| 2 (6) | 0.6093 | 0.6100 | 0.6164 | 0.6364 | 0.6262 | 320 | 2 | 0.10 | 96 | GELU | 3.225×10⁻⁴ | 6.533×10⁻⁴ | RMSprop | StepLR | 45 | 154.14 | 0.4847 | 1.1825 |
| 3 (19) | 0.6092 | 0.6067 | 0.6475 | 0.5130 | 0.5725 | 160 | 2 | 0.30 | 192 | ReLU | 3.216×10⁻⁴ | 1.748×10⁻⁴ | AdamW | ReduceLROnPlateau | 65 | 88.16 | 0.4949 | 1.2035 |
| 4 (28) | 0.6054 | 0.6100 | 0.5911 | 0.7792 | 0.6723 | 256 | 2 | 0.30 | 160 | ReLU | 6.611×10⁻⁴ | 9.35×10⁻⁵ | AdamW | ReduceLROnPlateau | 60 | 141.33 | 0.6475 | 1.2172 |
| 5 (14) | 0.6014 | 0.6067 | 0.5857 | 0.7987 | 0.6758 | 288 | 1 | 0.30 | 128 | ReLU | 9.689×10⁻⁴ | 2.106×10⁻⁴ | RMSprop | StepLR | 55 | 90.94 | 0.6271 | 1.2146 |
| 6 (3) | 0.5951 | 0.6000 | 0.5825 | 0.7792 | 0.6667 | 352 | 1 | 0.50 | 416 | ReLU | 8.354×10⁻⁴ | 1.50×10⁻⁵ | RMSprop | StepLR | 55 | 114.86 | 0.5661 | 1.1645 |
| 7 (10) | 0.5913 | 0.5933 | 0.5920 | 0.6688 | 0.6280 | 384 | 2 | 0.10 | 64 | GELU | 1.093×10⁻⁴ | 4.77×10⁻⁵ | AdamW | StepLR | 80 | 152.22 | 0.3831 | 1.1952 |
| 8 (1) | 0.5892 | 0.5867 | 0.6230 | 0.4935 | 0.5507 | 224 | 3 | 0.25 | 192 | ReLU | 2.325×10⁻⁴ | 8.17×10⁻⁵ | Adam | StepLR | 45 | 151.16 | 0.3932 | 1.2115 |
| 9 (2) | 0.5833 | 0.5833 | 0.5960 | 0.5844 | 0.5902 | 128 | 4 | 0.50 | 448 | SiLU | 2.755×10⁻⁴ | 1.75×10⁻⁵ | RMSprop | ReduceLROnPlateau | 60 | 127.21 | 0.5356 | 1.2341 |
| 10 (4) | 0.5819 | 0.5833 | 0.5868 | 0.6364 | 0.6106 | 224 | 3 | 0.15 | 448 | GELU | 1.580×10⁻⁴ | 1.03×10⁻⁵ | Adam | CosineAnnealingLR | 45 | 133.39 | 0.3831 | 1.1954 |

> Trial 21 was selected as the **Best** trial (starred ⭐ in the Optuna study) with a validation balanced accuracy of 0.6232.

 
### EfficientNet‑B0 — Top 10 of 10 Trials

| Rank | Val. Balanced Acc | Hidden Dim | Layers | Dropout | LR | Weight Decay | Epochs | Activation | Attn Units | Optimizer | Scheduler |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **0.6498** | 256 | 4 | 0.40 | 3.969×10⁻⁴ | 2.051×10⁻⁵ | 45 | GELU | 128 | AdamW | CosineAnnealingLR |
| 2 | 0.6481 | 288 | 2 | 0.35 | 1.379×10⁻⁴ | 3.840×10⁻⁵ | 55 | GELU | 144 | AdamW | CosineAnnealingLR |
| 3 | 0.6476 | 352 | 1 | 0.50 | 5.958×10⁻⁴ | 7.568×10⁻⁴ | 80 | GELU | 176 | AdamW | CosineAnnealingLR |
| 4 | 0.6415 | 352 | 1 | 0.10 | 8.890×10⁻⁴ | 8.536×10⁻⁴ | 75 | GELU | 176 | AdamW | CosineAnnealingLR |
| 5 | 0.6284 | 128 | 4 | 0.35 | 5.106×10⁻⁴ | 1.099×10⁻⁵ | 80 | GELU | 64 | AdamW | CosineAnnealingLR |
| 6 | 0.6253 | 352 | 4 | 0.10 | 1.570×10⁻⁴ | 1.232×10⁻⁵ | 50 | GELU | 176 | AdamW | CosineAnnealingLR |
| 7 | 0.6193 | 288 | 4 | 0.15 | 3.268×10⁻⁴ | 1.530×10⁻⁴ | 40 | GELU | 144 | AdamW | CosineAnnealingLR |
| 8 | 0.6159 | 128 | 4 | 0.20 | 4.598×10⁻⁴ | 4.202×10⁻⁵ | 60 | GELU | 64 | AdamW | CosineAnnealingLR |
| 9 | 0.6158 | 224 | 1 | 0.40 | 2.755×10⁻⁴ | 1.754×10⁻⁵ | 60 | GELU | 112 | AdamW | CosineAnnealingLR |
| 10 | 0.6107 | 448 | 1 | 0.15 | 1.525×10⁻⁴ | 4.060×10⁻⁵ | 60 | GELU | 224 | AdamW | CosineAnnealingLR |

**Hyperparameter importance (EfficientNet‑B0 study):** Learning Rate contributed **37%** of the variance in validation performance, followed by Dropout (**24%**), Hidden Dimension (**19%**), Weight Decay (**9%**), Epochs (**7%**), and Number of Layers (**5%**).

> The model actually selected for the final EfficientNet‑B0 pipeline used a **fixed hyperparameter set** derived from an earlier search (`hidden_dim=224, num_layers=1, attn_units=112, dropout=0.4, lr=2.7552×10⁻⁴, weight_decay=1.7542×10⁻⁵, activation=GELU, optimizer=AdamW, scheduler=CosineAnnealingLR`) — see [Model Comparison](#-model-comparison) for its final test‑set results.

>  

---

 

### ResNet18 — Selected Final Model (Trial 24 hyperparameters)

Hyperparameters: `hidden_dim=128, num_layers=2, attn_units=320, dropout=0.2, activation=relu, optimizer=Adam, scheduler=StepLR, lr=4.76×10⁻⁴, weight_decay=8.61×10⁻⁴`

**Training history (first 20 of 25 epochs run; configured budget 70 epochs, best epoch = 10):**

| Epoch | Train Loss | Val Loss | Train Acc | Val Acc | Val Balanced Acc |
|---|---|---|---|---|---|
| 1 | 0.8399 | 0.8468 | 0.5480 | 0.5133 | 0.5002 |
| 3 | 0.6993 | 0.6962 | 0.6061 | 0.5767 | 0.5733 |
| 7 | 0.6329 | 0.7677 | 0.6526 | 0.6000 | 0.6004 |
| **10 (best)** | 0.6202 | 0.8148 | 0.6926 | 0.5967 | **0.6034** |
| 14 | 0.5601 | 0.9509 | 0.7427 | 0.5767 | 0.5843 |
| 20 | 0.4332 | 1.0479 | 0.8510 | 0.5267 | 0.5254 |

*(Full 25‑epoch history is stored in `results_resnet18/training_history.csv`.)*

**Final test‑set evaluation (300 held‑out videos, threshold = 0.5153, temperature = 1.1852):**

| Metric | Value |
|---|---|
| Accuracy | **64.33%** |
| Precision (FAKE) | 78.31% |
| Recall (FAKE) | 42.21% |
| F1‑Score (FAKE) | 54.85% |
| ROC‑AUC | 75.04% |
| True Positives (FAKE) | 65 |
| False Positives | 18 |
| False Negatives | 89 |
| True Negatives (REAL) | 128 |
| Evaluation time | ≈ 19.37 minutes (1,161.92 s) |
 

### EfficientNet‑B0 — Selected Final Model (fixed hyperparameters)

Hyperparameters: `hidden_dim=224, num_layers=1, attn_units=112, dropout=0.4, activation=GELU, optimizer=AdamW, scheduler=CosineAnnealingLR, lr=2.7552×10⁻⁴, weight_decay=1.7542×10⁻⁵`

- Training ran for 36 epochs (early stopping), restoring the best weights from **Epoch 21** (peak validation balanced accuracy **0.6193**).
- Training loss fell from 0.9363 (Epoch 1) to 0.3133 (Epoch 28); training accuracy rose from 54.65% to 94.40% — a visible overfitting gap after Epoch 21, correctly caught by early stopping.
- Calibrated threshold = **0.5153**, temperature = **1.2308**.

**Final held‑out test metrics (2 reporting passes are present in the source material — see note below):**

| Metric | Value (initial test pass) | Value (final reported pass) |
|---|---|---|
| Accuracy | 56.00% | 68.33% |
| Precision | 54.40% | 81.05% |
| Recall | 47.55% | 50.00% |
| F1‑Score | 50.75% | 61.85% |
| ROC‑AUC | — | 77.08% |
| TP / TN / FP / FN | — | 77 / 128 / 18 / 77 |

> ℹ️ The source experiment log contains two evaluation snapshots for the final EfficientNet‑B0 model (one immediately after training, one from the dedicated evaluation/report step with confusion matrix + ROC curve). Both are reproduced here rather than reconciled, since only one of the two provided the confusion‑matrix breakdown. If you re‑run `evaluate_efficientnet.py`, treat the confusion‑matrix‑backed numbers (right‑hand column) as authoritative.

 
 
  

## 📊 Model Comparison

| Metric | **ResNet18** (Trial 24) | **ResNet50** (Trial 21, val.) | **EfficientNet‑B0** (final, test) |
|---|---|---|---|
| Feature Dimension | 512 | 2,048 | 1,280 |
| Best Val. Balanced Accuracy | 0.6034 | 0.6232 | 0.6193 |
| Test Accuracy | 64.33% | — *(see note)* | 56.00% / 68.33% |
| Test Precision | 78.31% | — | 54.40% / 81.05% |
| Test Recall | 42.21% | — | 47.55% / 50.00% |
| Test F1 | 54.85% | 0.6319 (val.) | 50.75% / 61.85% |
| Test ROC‑AUC | 75.04% | — | 77.08% |
| Decision Threshold | 0.5153 | 0.4542 | 0.5153 |
| Calibration Temperature | 1.1852 | 1.2044 | 1.2308 |

> **Note:** The uploaded source material provides full test‑set confusion‑matrix results for ResNet18 and EfficientNet‑B0, but only Optuna validation‑set results for ResNet50 (the best trial's validation balanced accuracy/F1 shown above). Re‑run `evaluate_resnet50.py` against `results_resnet50/best_model_resnet50.pth` and the 300‑video test manifest to populate the missing test‑set cells — do not assume the validation numbers equal test numbers.

**Takeaways:**
- **EfficientNet‑B0** achieved the highest ROC‑AUC (77.08%) and was selected as the primary deployment backbone due to its balanced overall performance.
- **ResNet18** achieved the highest raw test accuracy (64.33%) and precision (78.31%) among the models with full test evaluation, but at the cost of lower recall (42.21%) — it under‑detects fakes relative to EfficientNet‑B0.
- **ResNet50**, despite its larger 2,048‑D feature space, achieved a comparable validation balanced accuracy (0.6232) to the other two backbones — suggesting that, for this dataset size (2,000 videos), backbone depth alone does not guarantee a proportional accuracy gain, and the temporal (BiLSTM + Attention) head is the shared bottleneck/driver of performance.

 

---

 
### Auth Feature Summary

| Feature | Details |
|---|---|
| Register | Full name · username · email · password (strength‑validated via `validate_password_strength`) |
| Login | Username **or** email + password; session token stored in `sessions` |
| Forgot Password | Email → 6‑digit OTP (`generate_otp`, 10‑minute expiry via `otp_codes`) → `verify_otp` → `reset_password_with_otp` |
| Session | 24‑hour expiry, validated via `validate_session` on every page load; `delete_session` on logout |
| Password Hashing | bcrypt (cost 12) via `hash_password` / `verify_password`, PBKDF2 fallback |
| Profile | `get_user_by_id`, `update_profile`, `change_password` |
| History | `save_analysis`, `get_user_history`, `get_analysis_by_id`, `delete_analysis`, `get_user_stats` |

> **Production note:** In the demo build, the OTP is shown directly in the Streamlit UI (`st.info(code)`) inside `page_forgot_password()` for ease of testing. For production, replace this with a real email delivery call (e.g. `smtplib` or a transactional email API such as SendGrid).
 
---

## 🎨 Streamlit Application — Pages

`app.py` implements a single‑file multi‑page Streamlit app with a `main()` router keyed off `st.session_state["page"]`.

| Page (router key) | Function | Description |
|---|---|---|
| `login` | `page_login()` | Username/email + password sign‑in |
| `register` | `page_register()` | New account creation with password‑strength meter |
| `forgot_pw` | `page_forgot_password()` | 3‑step OTP‑based password reset |
| `dashboard` | `page_dashboard(user)` | Welcome panel, quick stats, recent history, quick actions |
| `detect` | `page_detect(user)` | Video upload, metadata preview, and full detection run with optional step‑by‑step viewer |
| `metrics` | `page_metrics(user)` | KPI cards, confusion matrix, ROC curve, metric bar chart, training‑history plot — sourced from real `training_metadata.json` |
| `flow` | `page_flow(user)` | Optical‑flow maps, statistics table, motion anomaly timeline |
| `xai` | `page_xai(user)` | Attention grid, CNN feature heatmap, plain‑language explanation, risk factors (via `xai_analysis.build_xai_report`) |
| `history` | `page_history(user)` | Full per‑user analysis log with aggregate stats |
| `profile` | `page_profile(user)` | View/edit profile, change password |
| `about` | `page_about(user)` | Architecture summary, tech stack, file structure |
| `train_dataset`, `train_frames`, `train_faces`, `train_align`, `train_flow`, `train_cnn`, `train_lstm` | `page_train_*(user)` | Step‑through of the training pipeline for the **most recently processed** training video |
| `tvid_overview`, `tvid_frames`, `tvid_faces`, `tvid_aligned`, `tvid_flow`, `tvid_cnn`, `tvid_lstm` | `page_tvid_*(user)` | Browse pipeline outputs for **any of the 2,000** training videos via a paginated folder/class selector |
| `dataset_split` | `page_dataset_split(user)` | Visualizes the train/val/test split and class balance |

**Key supporting functions:** `_init()` (session bootstrap), `current_user()` / `logout()` / `nav()` (navigation helpers), `get_pipeline()` / `_bootstrap_model()` (lazy‑load or auto‑train a demo model), `load_real_metrics()` (reads `training_metadata.json`), `generate_pdf()` (PDF report builder), `render_sidebar()` (navigation UI), `_class_and_folder_selector()` / `_render_stage()` (Training Videos Viewer grid + pagination), `_clear_pycache()` / `_build_cache_ui()` (pipeline‑cache housekeeping controls).

 

---

## 📄 File‑by‑File Documentation

> Files marked **(uploaded)** were provided directly for this documentation pass and inspected in full. Files marked **(from project source log)** are documented from the project's own compiled build log / experiment report, which includes their full docstrings and source; they were not re‑uploaded individually in this pass but are real, existing files referenced throughout `app.py` and the README.

### `app.py` **(uploaded)**

| | |
|---|---|
| **Purpose** | Main Streamlit application: routes between all pages, manages session state, orchestrates detection runs, and renders every dashboard/visualization. |
| **Input** | User interactions (uploads, form submissions, navigation clicks); reads `deepguard.db`, `best_lstm_model.pth`, `training_metadata.json`, `pipeline_cache/`. |
| **Output** | Rendered Streamlit UI; writes new rows to `analysis_history`; writes generated PDF reports. |
| **Working** | `main()` reads `st.session_state["page"]`, dispatches to the corresponding `page_*` function through a `router` dict, and wraps each call in a `try/except` that surfaces tracebacks inside an expander rather than crashing the app. |
| **Dependencies** | `streamlit`, `numpy`, `opencv-python-headless`, `torch`, `auth.py`, `metrics.py`, `xai_analysis.py`, `lstm_inference.py` |
| **Command to run** | `streamlit run app.py` |
| **Expected output** | A browser tab opens at `http://localhost:8501` showing the login screen (or dashboard, if a session is active). |

### `auth.py` **(uploaded)**

| | |
|---|---|
| **Purpose** | Full authentication backend: registration, login, OTP password reset, session management, and analysis‑history persistence. |
| **Input** | Function‑level — e.g. `register_user(full_name, username, email, password)`. |
| **Output** | Function‑level — e.g. `authenticate_user(...) -> Tuple[bool, Optional[Dict]]`. |
| **Working** | All user data lives in `deepguard.db` (SQLite, WAL mode). Passwords hashed with bcrypt (cost 12). OTPs are 6 digits, 10‑minute expiry. Sessions are 24‑hour tokens validated on every page load. |
| **Dependencies** | `sqlite3` (stdlib), `bcrypt`, `hashlib`, `secrets`, `re` |
| **Example** | `python -c "import auth; auth.init_database()"` creates `deepguard.db` with all four tables if it doesn't already exist. |
| **Expected output** | A `deepguard.db` file containing `users`, `sessions`, `otp_codes`, and `analysis_history` tables. |

### `extract_frames.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | Extract exactly `TARGET_FRAMES` (16) frames from any video file, handling short clips, corrupt videos, and raw‑bytes input (e.g. a Streamlit `UploadedFile`). |
| **Input** | Video file path or raw bytes. |
| **Output** | List of exactly 16 BGR NumPy arrays, shape `(H, W, 3)` each. |
| **Working** | Uses `cv2.VideoCapture`. Computes sample indices with `np.linspace` when the video has more than 16 frames (uniform coverage of start/middle/end); repeats the last frame to pad when it has fewer than 16. All frames resized to `FRAME_SIZE = (224, 224)`. Includes a sequential‑read fallback for videos where seeking by frame index fails. |
| **Dependencies** | `opencv-python-headless (cv2)`, `numpy` |
| **Key functions** | `get_video_info()`, `extract_frames()`, `extract_frames_from_bytes()`, `frames_to_rgb()` |
| **Command to run** | `python -c "from extract_frames import extract_frames; print(len(extract_frames('sample.mp4')))"` |
| **Expected output** | `16` |

### `detect_faces.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | Detect and crop the primary (largest/highest‑confidence) face from each video frame. |
| **Input** | List of BGR frames (from `extract_frames`). |
| **Output** | List of 112×112×3 BGR face crops, one per input frame (full‑frame fallback resize if no face is found, so the pipeline never stalls). |
| **Working** | Primary detector: OpenCV DNN SSD (`res10_300x300_ssd_iter_140000.caffemodel`, auto‑downloaded to `models/` on first run). Confidence threshold `0.45`. Falls back automatically to a Haar cascade (`haarcascade_frontalface_default.xml`, ships with OpenCV) if the DNN weights can't be downloaded/loaded. Adds a 20% margin around the bounding box before cropping, resized with `INTER_LANCZOS4`. |
| **Dependencies** | `opencv-python-headless`, `urllib.request` |
| **Key functions** | `load_detector()`, `detect_faces()`, `annotate_detections()` |
| **Command to run** | `python -c "from detect_faces import load_detector, detect_faces; import extract_frames as ef; d = load_detector(); print(len(detect_faces(ef.extract_frames('sample.mp4'), d)))"` |
| **Expected output** | `16` (one crop per frame) |

### `face_alignment.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | Geometrically align face crops (eye‑level rotation) and photometrically enhance them (CLAHE), and draw visible green eye‑landmark dots + connecting lines for the UI's processing viewer. |
| **Input** | List of 112×112×3 BGR face crops. |
| **Output** | Aligned face images + annotated landmark‑visualization images for display. |
| **Working** | Detects left/right eye centers with a Haar cascade eye detector, computes the rotation angle needed to make the eye line horizontal, applies an affine transform, then applies CLAHE for contrast normalization. |
| **Dependencies** | `opencv-python-headless`, `numpy` |
| **Command to run** | `python -c "from face_alignment import align_faces"` *(see module for the exact public function signature)* |
| **Expected output** | Aligned 224×224×3 face images with horizontally‑leveled eyes |

### `optical_flow.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | Compute dense optical flow between consecutive frames and extract discriminative motion features — deepfakes often show subtle temporal inconsistencies in how pixel regions move between frames. |
| **Input** | List of BGR video frames. |
| **Output** | Flow feature matrix of shape `(N‑1, 64)`, per‑pair flow statistics, and RGB flow visualizations. |
| **Working** | Uses Farneback dense optical flow. Extracts 4 feature groups per consecutive frame pair (8 features each): **Motion Magnitude** (mean, std, median, max, Q25, Q75, energy, kurtosis), **Motion Direction** (sin‑mean, cos‑mean, circular‑std, dominant bin, entropy, 3 histogram bins), **Flow Intensity** (global energy, gradient magnitude, std, 4 quadrant means, divergence proxy), **Temporal Inconsistency** (diff mean/std/max, Pearson correlation, cosine similarity, absolute sum, relative change, variance). |
| **Dependencies** | `opencv-python-headless`, `numpy`, `scipy` |
| **Command to run** | `python -c "from optical_flow import compute_optical_flow_features"` *(see module for exact signature)* |
| **Expected output** | A `(15, 64)` feature matrix for a 16‑frame video |

### `lstm_dataset.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | PyTorch `Dataset`/`DataLoader` wrappers around the pre‑extracted CNN feature arrays. |
| **Input** | `.npy` feature file `(N, T, F)` and label file `(N,)`. |
| **Output** | Train / Val / Test `Dataset` objects and corresponding `DataLoader` instances. |
| **Working** | `DeepfakeDataset` wraps `(N,T,F)` features + `(N,)` binary labels, optionally applying augmentation per sample. Computes per‑class weights inversely proportional to class frequency (feeds the weighted sampler / weighted loss). Validates array shapes/label values on load (`{0,1}` only, matching counts) and raises `FileNotFoundError` if a required `.npy` file is missing. Provides a stratified train/val/test splitter and a loader‑builder that wraps everything in `DataLoader`s with a configurable batch size and worker count. Also includes a synthetic balanced dataset generator matching the real ResNet18 feature distribution, for pipeline smoke‑testing without the full dataset. |
| **Dependencies** | `torch`, `numpy` |
| **Key functions** | `DeepfakeDataset`, `load_features_labels()`, `split_dataset()`, `make_loaders()` |
| **Command to run** | `python -c "from lstm_dataset import load_features_labels; f,l = load_features_labels(); print(f.shape, l.shape)"` |
| **Expected output** | `(2000, 16, 512) (2000,)` (for the ResNet18 feature file) |

### `lstm_training.py` *(from project source log — labeled "BiLSTM Model Architecture & Training" in the build log)*

| | |
|---|---|
| **Purpose** | Defines the Bidirectional LSTM + Bahdanau‑attention deepfake classifier and its complete training loop, with class‑balanced loss, early stopping on **balanced accuracy** (not just F1/loss), and a conservative default decision threshold. |
| **Input** | `DataLoader`s from `lstm_dataset.py`; hyperparameters passed into `train_model()`. |
| **Output** | Trained model checkpoint (`best_lstm_model.pth` for the demo pipeline; backbone‑specific checkpoints such as `resnet18_trial24_best.pth`, `best_model_resnet50.pth`, `best_efficientnet_trial_best.pth` for the tuned pipelines). |
| **Working** | Defines the `DeepfakeLSTM` module (bidirectional multi‑layer LSTM → Bahdanau additive attention over the 16 time‑steps → linear classification head), a class‑weighted `CrossEntropyLoss`, an optimizer/scheduler selected per the tuned hyperparameters, an early‑stopping callback that tracks validation balanced accuracy, post‑training temperature‑scaling calibration (LBFGS on the validation logits), and threshold search (grid search over `0.1–0.9` maximizing validation F1/balanced accuracy). |
| **Dependencies** | `torch`, `torch.nn`, `numpy`, `scikit-learn` |
| **Key class/functions** | `DeepfakeLSTM(input_dim, hidden_dim, num_layers, ...)`, `train_model(model, train_loader, val_loader, epochs, lr, patience, class_weights)` |
| **Command to run** | See the [programmatic retraining example](#-how-to-run--train--tune--evaluate) below. |
| **Expected output** | Console log of per‑epoch train/val loss & balanced accuracy, followed by the saved `.pth` checkpoint and JSON metadata. |

### `lstm_inference.py` *(from project source log — "Inference Pipeline [FIXED v2.1]")*

| | |
|---|---|
| **Purpose** | End‑to‑end pipeline that turns a raw video (file path or bytes) into a calibrated REAL/FAKE verdict with probabilities and confidence — no retraining occurs at inference time. |
| **Input** | Video file path or bytes; a trained checkpoint path (e.g. `best_lstm_model.pth`). |
| **Output** | Dict with `prediction`, `fake_probability`, `real_probability`, `confidence`, `confidence_level`, plus intermediate artifacts (frames, face crops, aligned faces, attention weights) for the UI's processing viewer. |
| **Working** | Chains `extract_frames` → `detect_faces` → `face_alignment` → CNN feature extraction → `DeepfakeLSTM` forward pass → temperature‑scaled softmax → thresholding. Applies **per‑sample z‑score normalization** of CNN features before the LSTM (one of the v2.1 bias fixes) to reduce any real/fake feature‑scale bias baked into the frozen CNN. |
| **Dependencies** | `torch`, `opencv-python-headless`, `numpy`, `extract_frames.py`, `detect_faces.py`, `face_alignment.py`, `lstm_training.py` |
| **Key class/functions** | `DeepfakePipeline(model_path)`, `.run(video_path)`, `build_feature_dataset(video_dir, label_map)` |
| **Command to run** | See [Programmatic Usage](#-how-to-run--train--tune--evaluate). |
| **Expected output** | `{'prediction': 'FAKE', 'fake_probability': 0.71, 'real_probability': 0.29, 'confidence': 0.71, 'confidence_level': 'High'}` (illustrative) |

### `train_on_dataset.py` *(from project source log — "Train on Own Dataset")*

| | |
|---|---|
| **Purpose** | CLI script that extracts CNN features from the user's own real/fake video folders, trains the BiLSTM on them, and saves `best_lstm_model.pth` along with **actual** training metrics (so the in‑app Metrics dashboard reflects real numbers, not placeholders). |
| **Input** | `--real <path/to/real videos>`, `--fake <path/to/fake videos>` |
| **Output** | `best_lstm_model.pth`, `training_metadata.json`, `pipeline_cache/` thumbnails for every processed video. |
| **Working** | Iterates every video in both folders, running the full pipeline end‑to‑end per video (with `pipeline_cache.py` snapshotting every stage), builds the feature/label arrays, splits, trains, calibrates, and evaluates. |
| **Dependencies** | `argparse`, `extract_frames.py`, `detect_faces.py`, `face_alignment.py`, `lstm_dataset.py`, `lstm_training.py`, `pipeline_cache.py` |
| **Command to run** | `python train_on_dataset.py --real data/real --fake data/fake` |
| **Expected output** | Console training log, then: *"After running this, launch the app: `streamlit run app.py` — the metrics dashboard will then show YOUR actual training results."* |

### `metrics.py` *(from project source log)*

| | |
|---|---|
| **Purpose** | Loads **actual** training metrics from `training_metadata.json` when available; only falls back to live re‑evaluation of the saved model on the test split if no metadata file exists. Never fabricates synthetic fixed values. |
| **Input** | `training_metadata.json` (written by `train_on_dataset.py` or the app's bootstrap routine). |
| **Output** | Dict of real metrics; matplotlib `Figure` objects for the dashboard (confusion matrix, ROC curve, metric bar chart, training‑history plot) rendered in a dark theme matching the app UI. |
| **Working** | Uses `sklearn.metrics` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`, `roc_curve`, `classification_report`) against stored predictions/labels, or reads pre‑computed values straight from the metadata JSON. |
| **Dependencies** | `numpy`, `json`, `matplotlib` (Agg backend), `scikit-learn` |
| **Command to run** | Invoked internally by `app.py`'s `page_metrics()` / `load_real_metrics()`. |
| **Expected output** | A set of matplotlib figures embedded in the Streamlit Metrics page. |

### `xai_analysis.py` *(from project source log — imported by `app.py` as `from xai_analysis import build_xai_report`)*

| | |
|---|---|
| **Purpose** | Builds the explainable‑AI report shown on the XAI Analysis page: attention‑weight breakdown per frame, CNN feature heatmaps, a plain‑language explanation of the verdict, and a risk‑factor summary. |
| **Input** | The BiLSTM/attention outputs and intermediate CNN features produced by `lstm_inference.py` for a given video. |
| **Output** | A structured XAI report dict/object consumed by `page_xai()` to render charts and text. |
| **Working** | Aggregates per‑frame attention weights into a bar chart, projects CNN feature activations into a heatmap, and converts the numeric verdict + attention distribution into a natural‑language explanation of which frames/regions most influenced the decision. |
| **Dependencies** | `numpy`, `matplotlib` |
| **Command to run** | Invoked internally by `app.py`'s `page_xai()`. |
| **Expected output** | Attention bar chart + heatmap figures + explanation text rendered in the Streamlit UI. |

### `pipeline_cache.py` *(from project source log — "Pipeline Cache Module [v2.3]")*

| | |
|---|---|
| **Purpose** | Save and load per‑video pipeline outputs during training so the **Training Videos Viewer** can display real outputs for all 2,000 videos, organized by folder (`000`–`999`). |
| **Input** | Video name, pipeline stage name, list of BGR images. |
| **Output** | JPEG thumbnails written to `pipeline_cache/real|fake/<folder_name>/<stage>/`. |
| **Working** | Called at every stage of `train_on_dataset.py`'s per‑video loop; writes small JPEGs for `frames`, `faces`, `aligned`, and `flow` stages so the app can browse them later without re‑running the pipeline. |
| **Dependencies** | `opencv-python-headless`, `os` |
| **Command to run** | Invoked internally during training; not intended for direct CLI use. |
| **Expected output** | A populated `pipeline_cache/` directory tree. |

### `optuna_tuning_resnet18.py`, `optuna_tuning_resnet50.py`, `optuna_tuning_efficientnet.py` *(referenced by the HPO reports; not included in this upload batch)*

| | |
|---|---|
| **Purpose** | Run a fixed number of Optuna trials (30 for ResNet18/ResNet50, 10 for EfficientNet‑B0) over the shared BiLSTM+Attention hyperparameter search space, ranking trials by validation balanced accuracy and saving the Top‑10 configurations. |
| **Input** | `<backbone>_features.npy`, `<backbone>_labels.npy`, the train/val split, and the defined Optuna search space. |
| **Output** | `optuna_<backbone>.db` study database, all‑trials CSV/JSON, `optimization_history.png`, `<backbone>_param_importance.png`, and the Top‑10 hyperparameter table. |
| **Working** | Uses Optuna's TPE sampler with pruning; each trial trains a `DeepfakeLSTM` instance with sampled hyperparameters and reports validation balanced accuracy back to the study. |
| **Command to run** | `python optuna_tuning_resnet18.py` *(mirrors for the other two backbones)* |
| **Expected output** | Terminal log of each trial's status (`Complete`/`Pruned`) and final "Best trial" summary. |

### `evaluate_resnet18.py`, `evaluate_resnet50.py`, `evaluate_efficientnet.py` *(referenced by the evaluation reports; not included in this upload batch)*

| | |
|---|---|
| **Purpose** | Load a backbone's final trained checkpoint and evaluate it on the 300‑video held‑out test manifest, producing the confusion matrix, ROC curve, and full metric table. |
| **Input** | Trained model checkpoint (e.g. `resnet18_trial24_best.pth`), `test_videos.json` manifest. |
| **Output** | `confusion_matrix.png`, `roc_curve.png`, printed evaluation summary (accuracy, precision, recall, F1, ROC‑AUC, TP/FP/FN/TN). |
| **Command to run** | `python evaluate_resnet18.py --model results_resnet18/resnet18_trial24_best.pth --manifest test_videos.json` |
| **Expected output** | Console evaluation summary matching the [Training, Calibration & Evaluation](#-training-calibration--evaluation) tables above. |

> ⚠️ Per project instructions, the three `optuna_tuning_*.py` and three `evaluate_*.py` scripts are referenced consistently throughout the HPO/evaluation experiment reports (paths, inputs, and outputs are documented above from those reports) but their source code was **not** included in this specific upload batch, so no code‑level "Working" detail beyond what the reports describe is claimed here. Re‑upload them for a fully code‑verified entry.

---

## ⚙️ Installation Guide

### `requirements.txt`

```text
# ── Web Framework ────────────────────────────────────────────────────────────
streamlit>=1.32.0

# ── Deep Learning ────────────────────────────────────────────────────────────
torch>=2.1.0
torchvision>=0.16.0

# ── Computer Vision ──────────────────────────────────────────────────────────
opencv-python-headless>=4.8.0
Pillow>=10.0.0

# ── Scientific Computing ─────────────────────────────────────────────────────
numpy>=1.24.0
scipy>=1.11.0

# ── Machine Learning & Metrics ───────────────────────────────────────────────
scikit-learn>=1.3.0

# ── Data Handling ────────────────────────────────────────────────────────────
pandas>=2.0.0

# ── Visualization ────────────────────────────────────────────────────────────
matplotlib>=3.7.0

# ── Authentication & Security ────────────────────────────────────────────────
bcrypt>=4.0.0

# ── PDF Report Generation ────────────────────────────────────────────────────
fpdf2>=2.7.6

# ── Utilities ────────────────────────────────────────────────────────────────
tqdm>=4.66.0
requests>=2.31.0
```

> `optuna` is required separately to reproduce the hyperparameter‑search notebooks/scripts (`pip install optuna`) — it is not needed to simply run the Streamlit app against an already‑trained checkpoint.

### Virtual Environment (recommended)

```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS / Linux)
source venv/bin/activate
```

 


## ▶️ How to Run / Train / Tune / Evaluate

### How to Run (inference app)

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**, register an account (or log in), upload a video on the **Upload & Detect** page, and view the verdict, XAI breakdown, and optional PDF report.

### How to Train on Your Own Dataset

```bash
python train_on_dataset.py --real data/real --fake data/fake
```

This regenerates `best_lstm_model.pth` and `training_metadata.json` from your own labeled videos; relaunch `streamlit run app.py` afterward so the Metrics dashboard reflects the new run.

### How to Tune Hyperparameters (per backbone)

```bash
python optuna_tuning_resnet18.py        # 30 trials
python optuna_tuning_resnet50.py        # 30 trials
python optuna_tuning_efficientnet.py    # 10 trials
```

Each run writes an Optuna study database, a Top‑10 configuration table, and optimization/importance plots into its respective `results_<backbone>/` folder.

### How to Evaluate a Trained Backbone

```bash
python evaluate_resnet18.py       --model results_resnet18/resnet18_trial24_best.pth       --manifest test_videos.json
python evaluate_resnet50.py       --model ResNet50/results_resnet50/best_model_resnet50.pth --manifest test_videos.json
python evaluate_efficientnet.py   --model EfficientNet/best_efficientnet_trial_best.pth     --manifest test_videos.json
```

 

### Acknowledgements

- Built with **PyTorch**, **OpenCV**, **Streamlit**, **Optuna**, **scikit‑learn**, **fpdf2**, and **SQLite**.
- ImageNet‑pretrained ResNet18 / ResNet50 / EfficientNet‑B0 weights via `torchvision.models`.
- OpenCV community for the DNN SSD face‑detector weights and Haar cascade classifiers.

---

<div align="center">

**DeepGuard AI** — *Detecting what the eye cannot.*
  

</div>