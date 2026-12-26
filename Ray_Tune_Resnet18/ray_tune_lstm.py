import os
import json
import tempfile
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import ray
from ray import tune
from ray.tune import TuneConfig, RunConfig
from ray.tune.schedulers import ASHAScheduler

warnings.filterwarnings("ignore")

# ============================================================
# WINDOWS RAY PATH FIX
# ============================================================
# Keep these paths very short to avoid Windows long-path errors
# (WinError 206: filename or extension is too long)
RAY_TMP = r"C:\t"
RAY_RESULTS = r"C:\r"

os.makedirs(RAY_TMP, exist_ok=True)
os.makedirs(RAY_RESULTS, exist_ok=True)

os.environ["RAY_TMPDIR"] = RAY_TMP
os.environ["TMPDIR"] = RAY_TMP
tempfile.tempdir = RAY_TMP

# ============================================================
# FILE PATHS
# ============================================================
FEATURES_PATH = "lstm_features.npy"
LABELS_PATH = "lstm_labels.npy"

TOP5_CSV = "top5_hyperparameters.csv"
BEST_JSON = "best_hyperparameters.json"
BEST_MODEL_PATH = "best_tuned_lstm_model.pth"

# ============================================================
# GLOBAL SETTINGS
# ============================================================
SEED = 42
NUM_CLASSES = 2

NUM_SAMPLES = 20             # top 20 trials
CPU_PER_TRIAL = 1            # keep 1 for Windows stability
GPU_PER_TRIAL = 0            # set 0 -> CPU-only training for now
MAX_CONCURRENT_TRIALS = 1    # IMPORTANT for Windows stability

torch.manual_seed(SEED)
np.random.seed(SEED)

# Training runs strictly on CPU for now (GPU_PER_TRIAL = 0).
# Hardcoding this avoids a trial accidentally grabbing a local GPU
# that Ray did not actually reserve for it.
DEVICE = torch.device("cpu")


# ============================================================
# DATASET
# ============================================================
class LSTMFeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# ============================================================
# BAHDANAU ATTENTION
# ============================================================
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim * 2, hidden_dim)
        self.V = nn.Linear(hidden_dim, 1)

    def forward(self, encoder_outputs):
        # encoder_outputs: [B, T, 2H]
        score = torch.tanh(self.W(encoder_outputs))              # [B, T, H]
        attention_weights = torch.softmax(self.V(score), dim=1)  # [B, T, 1]
        context = torch.sum(attention_weights * encoder_outputs, dim=1)  # [B, 2H]
        return context, attention_weights


# ============================================================
# BiLSTM + Attention MODEL
# ============================================================
class DeepfakeLSTM(nn.Module):
    def __init__(
        self,
        input_dim=512,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        attention_dim=256,   # kept for search-space consistency
        num_classes=2
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=lstm_dropout
        )

        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # attention_dim is kept in the config/search space for tunability,
        # even though this Bahdanau block derives its internal size from hidden_dim.
        self.attention = BahdanauAttention(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, x):
        # x: [B, T, 512]
        lstm_out, _ = self.lstm(x)                   # [B, T, 2H]
        context, attention_weights = self.attention(lstm_out)
        context = self.dropout(context)
        logits = self.fc(context)
        return logits, attention_weights


# ============================================================
# METRICS
# ============================================================
def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return acc, prec, rec, f1


# ============================================================
# TRAIN / VALIDATE
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs, _ = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(len(loader), 1)
    acc, prec, rec, f1 = calculate_metrics(all_labels, all_preds)
    return avg_loss, acc, prec, rec, f1


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            outputs, _ = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(len(loader), 1)
    acc, prec, rec, f1 = calculate_metrics(all_labels, all_preds)
    return avg_loss, acc, prec, rec, f1


# ============================================================
# LOAD DATA
# ============================================================
def load_data():
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(f"{FEATURES_PATH} not found")
    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"{LABELS_PATH} not found")

    X = np.load(FEATURES_PATH)
    y = np.load(LABELS_PATH)

    print(f"Loaded features shape: {X.shape}")
    print(f"Loaded labels shape:   {y.shape}")

    # Expected X shape: (2000, 16, 512)
    # Expected y shape: (2000,)
    return X, y


# ============================================================
# SPLIT DATA
# ============================================================
def split_data(X, y):
    # 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print("\nDataset split:")
    print(f"Train: {len(X_train)}")
    print(f"Val:   {len(X_val)}")
    print(f"Test:  {len(X_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# TRAINABLE FUNCTION FOR RAY TUNE
# ============================================================
def train_tune_model(config, X_train=None, X_val=None, y_train=None, y_val=None):
    device = DEVICE  # CPU-only, matches GPU_PER_TRIAL = 0

    train_dataset = LSTMFeatureDataset(X_train, y_train)
    val_dataset = LSTMFeatureDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0
    )

    model = DeepfakeLSTM(
        input_dim=512,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        bidirectional=config["bidirectional"],
        attention_dim=config["attention_dim"],
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    for epoch in range(config["epochs"]):
        train_loss, train_acc, train_prec, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
            model, val_loader, criterion, device
        )

        # Modern Ray Tune (2.x) reporting style: pass a single dict.
        # Do NOT use tune.report(loss=..., accuracy=...) keyword-argument style —
        # that is what caused: TypeError: report() got an unexpected keyword argument 'loss'
        tune.report({
            "loss": float(val_loss),
            "accuracy": float(val_acc),
            "precision": float(val_prec),
            "recall": float(val_rec),
            "f1": float(val_f1),
            "train_loss": float(train_loss),
            "train_f1": float(train_f1),
            "epoch": int(epoch + 1)
        })


# ============================================================
# TRAIN FINAL MODEL USING BEST CONFIG
# ============================================================
def train_final_model(best_config, X_train, y_train, X_val, y_val, X_test, y_test):
    print("\n" + "=" * 60)
    print("TRAINING FINAL MODEL WITH BEST HYPERPARAMETERS")
    print("=" * 60)

    device = DEVICE

    # combine train + val for final training
    X_train_final = np.concatenate([X_train, X_val], axis=0)
    y_train_final = np.concatenate([y_train, y_val], axis=0)

    train_dataset = LSTMFeatureDataset(X_train_final, y_train_final)
    test_dataset = LSTMFeatureDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=best_config["batch_size"],
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=best_config["batch_size"],
        shuffle=False,
        num_workers=0
    )

    model = DeepfakeLSTM(
        input_dim=512,
        hidden_dim=best_config["hidden_dim"],
        num_layers=best_config["num_layers"],
        dropout=best_config["dropout"],
        bidirectional=best_config["bidirectional"],
        attention_dim=best_config["attention_dim"],
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=best_config["lr"],
        weight_decay=best_config["weight_decay"]
    )

    epochs = best_config["epochs"]

    for epoch in range(epochs):
        train_loss, train_acc, train_prec, train_rec, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Train F1: {train_f1:.4f}"
        )

    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(
        model, test_loader, criterion, device
    )

    print("\n================ FINAL TEST RESULTS ================")
    print(f"Test Loss      : {test_loss:.4f}")
    print(f"Test Accuracy  : {test_acc:.4f}")
    print(f"Test Precision : {test_prec:.4f}")
    print(f"Test Recall    : {test_rec:.4f}")
    print(f"Test F1-score  : {test_f1:.4f}")

    torch.save(model.state_dict(), BEST_MODEL_PATH)
    print(f"\nBest tuned model saved to: {BEST_MODEL_PATH}")

    return {
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1": test_f1
    }


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("DEEPGUARD LSTM HYPERPARAMETER TUNING (RAY TUNE)")
    print("=" * 70)
    print(f"Using device: {DEVICE}")

    # ---------------- Ray init (Windows-safe, short temp dir) ----------------
    # Explicitly initializing Ray with a short _temp_dir is the reliable fix for
    # WinError 206 (filename or extension too long) — setting only the env vars
    # above is not always honored by every Ray subsystem on Windows.
    ray.init(
        _temp_dir=RAY_TMP,
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=max(CPU_PER_TRIAL * MAX_CONCURRENT_TRIALS, 1),
    )

    # ---------------- Load data ----------------
    X, y = load_data()

    # ---------------- Split data ----------------
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # ---------------- Search space ----------------
    search_space = {
        "hidden_dim": tune.choice([128, 256, 384]),
        "num_layers": tune.choice([1, 2, 3]),
        "dropout": tune.choice([0.3, 0.4, 0.5]),
        "bidirectional": tune.choice([True]),
        "attention_dim": tune.choice([128, 256]),
        "lr": tune.choice([1e-4, 5e-4, 1e-3]),
        "weight_decay": tune.choice([0.0, 1e-6, 1e-5, 1e-4]),
        "batch_size": tune.choice([8, 16, 32]),
        "epochs": tune.choice([10, 15, 20]),
    }

    # ---------------- Scheduler ----------------
    # IMPORTANT:
    # Do NOT pass metric/mode here because they are already passed in TuneConfig.
    # Passing them in both places causes:
    # ValueError: You passed a metric or mode argument to Tuner(...),
    # but the scheduler already had metric/mode.
    scheduler = ASHAScheduler(
        max_t=20,
        grace_period=5,
        reduction_factor=2
    )

    # ---------------- Wrap trainable ----------------
    trainable = tune.with_parameters(
        train_tune_model,
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val
    )

    print("\nStarting Ray Tune...\n")

    # ---------------- Tuner ----------------
    # NOTE: trial_name_creator / trial_dirname_creator belong on TuneConfig,
    # NOT on RunConfig. Passing them to RunConfig is what previously raised:
    # TypeError: RunConfig.__init__() got an unexpected keyword argument 'trial_name_creator'
    # They are needed here because Ray's DEFAULT trial dirname embeds the entire
    # config as text (e.g. "..._attention_dim=128,batch_size=32,...") which is what
    # actually blows the Windows path-length limit — short RAY_TMP/RAY_RESULTS
    # roots alone are not enough to prevent that. Forcing the dirname to just the
    # short trial_id fixes it.
    def _short_trial_name(trial):
        return trial.trial_id

    tuner = tune.Tuner(
        tune.with_resources(
            trainable,
            {"cpu": CPU_PER_TRIAL, "gpu": GPU_PER_TRIAL}
        ),
        param_space=search_space,
        tune_config=TuneConfig(
            metric="f1",
            mode="max",
            scheduler=scheduler,
            num_samples=NUM_SAMPLES,
            max_concurrent_trials=MAX_CONCURRENT_TRIALS,
            trial_name_creator=_short_trial_name,
            trial_dirname_creator=_short_trial_name,
        ),
        run_config=RunConfig(
            name="dg",
            storage_path=RAY_RESULTS,
            verbose=1
        )
    )

    # ---------------- Fit ----------------
    results = tuner.fit()
    result_grid = results

    if len(result_grid) == 0:
        print("No Ray Tune results found.")
        return

    # ---------------- Convert results to a plain DataFrame ----------------
    all_rows = []

    for res in result_grid:
        row = {}
        row.update(res.config)

        metrics = res.metrics if hasattr(res, "metrics") and res.metrics else {}

        row["loss"] = metrics.get("loss", None)
        row["accuracy"] = metrics.get("accuracy", None)
        row["precision"] = metrics.get("precision", None)
        row["recall"] = metrics.get("recall", None)
        row["f1"] = metrics.get("f1", None)
        row["train_loss"] = metrics.get("train_loss", None)
        row["train_f1"] = metrics.get("train_f1", None)
        row["epoch"] = metrics.get("epoch", None)

        all_rows.append(row)

    df = pd.DataFrame(all_rows)

    if df.empty:
        print("Results dataframe is empty.")
        return

    if "f1" in df.columns:
        df = df.sort_values("f1", ascending=False)
    else:
        print("No 'f1' column found in results.")
        print(df.head())
        return

    # Save top 10
    top5_df = df.head(10).reset_index(drop=True)
    top5_df.to_csv(TOP5_CSV, index=False)

    # Best result
    best_result = result_grid.get_best_result(metric="f1", mode="max")
    best_config = best_result.config
    best_metrics = best_result.metrics if best_result.metrics else {}

    best_data = {
        "best_config": best_config,
        "best_metrics": {
            "loss": best_metrics.get("loss", None),
            "accuracy": best_metrics.get("accuracy", None),
            "precision": best_metrics.get("precision", None),
            "recall": best_metrics.get("recall", None),
            "f1": best_metrics.get("f1", None),
            "train_loss": best_metrics.get("train_loss", None),
            "train_f1": best_metrics.get("train_f1", None),
            "epoch": best_metrics.get("epoch", None),
        }
    }

    with open(BEST_JSON, "w") as f:
        json.dump(best_data, f, indent=4)

    print("\n" + "=" * 60)
    print("TOP 10 HYPERPARAMETER RESULTS")
    print("=" * 60)
    print(top5_df)

    print("\n" + "=" * 60)
    print("BEST HYPERPARAMETERS")
    print("=" * 60)
    for k, v in best_config.items():
        print(f"{k}: {v}")

    print("\n" + "=" * 60)
    print("BEST VALIDATION METRICS")
    print("=" * 60)
    for k, v in best_data["best_metrics"].items():
        print(f"{k}: {v}")

    print(f"\nSaved top-5 results to: {TOP5_CSV}")
    print(f"Saved best hyperparameters to: {BEST_JSON}")

    # ---------------- Train final model using best config ----------------
    final_metrics = train_final_model(
        best_config,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )

    print("\n" + "=" * 60)
    print("FINAL TEST METRICS OF BEST TUNED MODEL")
    print("=" * 60)
    for k, v in final_metrics.items():
        print(f"{k}: {v}")

    ray.shutdown()


if __name__ == "__main__":
    main()