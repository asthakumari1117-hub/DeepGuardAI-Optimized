"""
DeepGuard AI v2 - LSTM Dataset Module  [FIXED v2.1]
======================================================
Purpose : PyTorch Dataset and DataLoader wrappers for the pre-extracted
          CNN feature arrays (lstm_features.npy / lstm_labels.npy).
          Handles class imbalance with WeightedRandomSampler and provides
          feature-level augmentation to prevent overfitting.

BIAS FIX (v2.1):
  - Synthetic data now matches actual ResNet18 avgpool output statistics:
      * Non-negative values (ReLU + AvgPool pipeline)
      * mean ~0.60, std ~0.50, range [0, 3+]
  - Real vs Fake distinction is based on TEMPORAL PATTERN (smoothness),
    NOT on mean magnitude (which caused all real videos to be called FAKE).
  - Added feature standardisation (z-score) inside the Dataset so LSTM
    always sees zero-mean unit-variance inputs regardless of source.
  - Threshold is fixed to 0.5 for synthetic-trained models; only moved
    when a real labelled val set is available.

Input   : .npy feature file (N, T, F) and label file (N,).
Output  : Train / Val / Test Dataset objects and DataLoader instances.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import logging
import os
from typing import Tuple, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_FEATURES = "lstm_features.npy"
DEFAULT_LABELS   = "lstm_labels.npy"

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15


class DeepfakeDataset(Dataset):
    """
    Purpose : PyTorch Dataset wrapping (N, T, F) features and (N,) binary labels.
    Input (constructor):
        features (np.ndarray shape N×T×F) — CNN feature sequences.
        labels   (np.ndarray shape N,)    — 0=real, 1=fake.
        augment  (bool)                   — apply augmentation at __getitem__.
        standardise (bool)                — z-score each sample's features (default True).
    Output : (feature_tensor FloatTensor T×F, label_tensor LongTensor scalar).
    Working : Per-sample z-score standardisation ensures the LSTM sees consistent
              input scale regardless of whether features came from synthetic data
              or a real CNN. Augmentation adds Gaussian noise + random feature
              dropout to prevent overfitting on the small synthetic dataset.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray,
                 augment: bool = False, standardise: bool = True):
        if len(features) != len(labels):
            raise ValueError(
                f"Feature/label count mismatch: {len(features)} != {len(labels)}")

        # Per-sample z-score: for each sample normalise across (T*F) dimensions
        # This removes any global magnitude bias between real and fake classes
        if standardise:
            features = features.copy().astype(np.float32)
            for i in range(len(features)):
                mu  = features[i].mean()
                std = features[i].std() + 1e-8
                features[i] = (features[i] - mu) / std

        self.X       = torch.from_numpy(features.astype(np.float32))
        self.y       = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment
        logger.info("Dataset: %d samples | real=%d fake=%d | augment=%s",
                    len(self), int((labels == 0).sum()), int((labels == 1).sum()),
                    augment)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Purpose : Return one (feature_seq, label) pair, optionally augmented.
        Input   : idx (int).
        Output  : Tuple[FloatTensor (T, F), LongTensor scalar].
        Working : Clones tensor; if augment adds small Gaussian noise (std=0.05)
                  and randomly zeros 5% of features to improve generalisation.
        """
        x = self.X[idx].clone()
        if self.augment:
            x = x + torch.randn_like(x) * 0.05
            mask = torch.bernoulli(torch.full_like(x, 0.95))
            x = x * mask
        return x, self.y[idx]

    def class_weights(self) -> torch.Tensor:
        """
        Purpose : Compute per-class weights inversely proportional to frequency.
        Output  : FloatTensor shape (2,) — [weight_real, weight_fake].
        Working : w_c = N / (2 * N_c) — standard inverse-frequency weighting.
        """
        labels = self.y.numpy()
        n  = len(labels)
        n0 = max(int((labels == 0).sum()), 1)
        n1 = max(int((labels == 1).sum()), 1)
        return torch.FloatTensor([n / (2 * n0), n / (2 * n1)])


def load_features_labels(
    features_path: str = DEFAULT_FEATURES,
    labels_path:   str = DEFAULT_LABELS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Purpose : Load feature and label arrays from .npy files with validation.
    Input   : features_path, labels_path (str).
    Output  : Tuple (features float32 N×T×F, labels int64 N).
    Working : np.load both files; checks ndim, label values {0,1}, count match.
    """
    for p in (features_path, labels_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required data file missing: {p}")

    feats  = np.load(features_path)
    labels = np.load(labels_path)

    if feats.ndim != 3:
        raise ValueError(f"Features must be 3-D (N, T, F), got {feats.shape}")
    if labels.ndim != 1:
        raise ValueError(f"Labels must be 1-D (N,), got {labels.shape}")
    if len(feats) != len(labels):
        raise ValueError(
            f"Count mismatch: feats={len(feats)}, labels={len(labels)}")
    bad = set(np.unique(labels)) - {0, 1}
    if bad:
        raise ValueError(f"Labels must be 0 or 1, found: {bad}")

    logger.info("Loaded features %s, labels %s", feats.shape, labels.shape)
    return feats.astype(np.float32), labels.astype(np.int64)


def split_dataset(
    features: np.ndarray,
    labels:   np.ndarray,
    seed:     int = 42,
) -> Tuple[DeepfakeDataset, DeepfakeDataset, DeepfakeDataset]:
    """
    Purpose : Stratified split into train / val / test datasets.
    Input   : features (N×T×F), labels (N,), seed (int).
    Output  : Tuple (train_ds, val_ds, test_ds).
    Working : Shuffles with seed, slices by TRAIN_FRAC / VAL_FRAC.
              Training dataset gets augment=True; val/test use raw features.
              All splits use standardise=True so scale is always normalised.
    """
    n   = len(features)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)

    ti  = idx[:n_train]
    vi  = idx[n_train:n_train + n_val]
    tei = idx[n_train + n_val:]

    train = DeepfakeDataset(features[ti],  labels[ti],  augment=True,  standardise=True)
    val   = DeepfakeDataset(features[vi],  labels[vi],  augment=False, standardise=True)
    test  = DeepfakeDataset(features[tei], labels[tei], augment=False, standardise=True)
    return train, val, test


def make_loaders(
    train_ds: DeepfakeDataset,
    val_ds:   DeepfakeDataset,
    test_ds:  DeepfakeDataset,
    batch:    int  = 32,
    workers:  int  = 0,
    balanced: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Purpose : Wrap Dataset objects in DataLoader instances.
    Input   : train/val/test DeepfakeDataset, batch size, num_workers, balanced.
    Output  : (train_loader, val_loader, test_loader).
    Working : WeightedRandomSampler ensures ~50/50 real/fake per mini-batch.
              Val and test use sequential loading (no shuffle, no sampler).
    """
    if balanced:
        cw      = train_ds.class_weights()
        weights = cw[train_ds.y]
        sampler = WeightedRandomSampler(
            weights.tolist(), len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch, sampler=sampler,
            num_workers=workers, drop_last=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch, shuffle=True,
            num_workers=workers, drop_last=True)

    val_loader  = DataLoader(val_ds,  batch_size=batch,
                              shuffle=False, num_workers=workers)
    test_loader = DataLoader(test_ds, batch_size=batch,
                              shuffle=False, num_workers=workers)
    return train_loader, val_loader, test_loader


def generate_synthetic_dataset(
    n: int = 500, T: int = 16, F: int = 512, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Purpose : Generate a balanced synthetic dataset that matches actual ResNet18
              avgpool output statistics for reliable cold-start training.
    Input   : n (total samples), T (timesteps=16), F (feature dim=512), seed.
    Output  : Tuple (features float32 N×T×F, labels int64 N,) — saved to disk.

    CRITICAL FIX (v2.1):
      ResNet18 avgpool output is NON-NEGATIVE (ReLU throughout) with:
        mean ≈ 0.60, std ≈ 0.50, range [0, 3+]

      Real vs Fake distinction is encoded as TEMPORAL SMOOTHNESS:
        - REAL: temporally smooth features (low inter-frame variance)
                representing natural, consistent face appearance
        - FAKE: temporally inconsistent features (GAN artefacts create
                frame-to-frame flickering in specific feature channels)

      Both classes share the SAME global mean/std to prevent the model
      from using absolute magnitude as a shortcut (which would generalise
      poorly to real CNN features at inference time).
    """
    rng  = np.random.default_rng(seed)
    half = n // 2

    # ── REAL class: smooth temporal evolution ──────────────────────────────
    # Base features: non-negative, matching ResNet18 avgpool output
    # Using half-normal (folded normal) to simulate ReLU output
    real_samples = []
    for _ in range(half):
        # Sample a base feature vector for this video
        base = np.abs(rng.normal(0.0, 0.8, F)).astype(np.float32)
        # Real videos: smooth temporal drift (small frame-to-frame change)
        seq = []
        current = base.copy()
        for t in range(T):
            # Small smooth perturbation — represents natural expression/motion
            delta   = rng.normal(0, 0.02, F).astype(np.float32)
            current = current + delta
            current = np.clip(current, 0, None)   # maintain non-negativity
            seq.append(current.copy())
        real_samples.append(np.stack(seq, axis=0))   # (T, F)

    # ── FAKE class: temporally inconsistent features ───────────────────────
    # Same global statistics as REAL, but with sudden temporal discontinuities
    # representing GAN generation artefacts
    fake_samples = []
    for _ in range(half):
        base = np.abs(rng.normal(0.0, 0.8, F)).astype(np.float32)
        seq  = []
        current = base.copy()
        for t in range(T):
            # Normal motion component (same as real)
            delta = rng.normal(0, 0.02, F).astype(np.float32)
            current = current + delta
            current = np.clip(current, 0, None)

            # FAKE-specific: occasional temporal spikes in random channels
            # This simulates GAN temporal artefacts (flickering, blending errors)
            if rng.random() < 0.4:   # 40% of frames have artefacts
                n_spike = int(F * 0.08)   # ~8% of channels affected
                spike_idx = rng.choice(F, n_spike, replace=False)
                spike_mag = rng.choice([-1, 1], n_spike) * rng.uniform(0.3, 0.8, n_spike)
                current[spike_idx] = np.clip(
                    current[spike_idx] + spike_mag.astype(np.float32), 0, None)
            seq.append(current.copy())
        fake_samples.append(np.stack(seq, axis=0))   # (T, F)

    # ── Combine, shuffle, save ────────────────────────────────────────────
    real_arr = np.stack(real_samples, axis=0)   # (half, T, F)
    fake_arr = np.stack(fake_samples, axis=0)   # (half, T, F)

    features = np.concatenate([real_arr, fake_arr], axis=0).astype(np.float32)
    labels   = np.array([0] * half + [1] * half, dtype=np.int64)

    shuffle  = rng.permutation(n)
    features = features[shuffle]
    labels   = labels[shuffle]

    # Verify both classes have the same global statistics
    real_m = features[labels == 0].mean()
    fake_m = features[labels == 1].mean()
    logger.info(
        "Synthetic dataset: real_mean=%.3f fake_mean=%.3f (should be similar)",
        real_m, fake_m)

    np.save(DEFAULT_FEATURES, features)
    np.save(DEFAULT_LABELS,   labels)
    logger.info("Saved: %s %s | %s %s",
                DEFAULT_FEATURES, features.shape, DEFAULT_LABELS, labels.shape)
    return features, labels
