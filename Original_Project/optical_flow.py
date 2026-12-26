"""
DeepGuard AI v2 - Optical Flow Module
=======================================
Purpose : Compute dense optical flow between consecutive video frames and
          extract discriminative motion features for deepfake detection.
          Deepfakes often exhibit subtle temporal inconsistencies in how
          pixel regions move between frames that flow analysis can expose.
Input   : List of BGR video frames (numpy arrays).
Output  : Flow feature matrix (N-1, 64), flow stats list, RGB visualisations.
Working : Uses cv2.calcOpticalFlowFarneback for dense flow between frame pairs.
          Extracts four motion descriptors per pair:
            1. Motion Magnitude  — mean & std of pixel displacement magnitude.
            2. Motion Direction  — circular mean & entropy of flow angles.
            3. Flow Intensity    — energy of the flow field (sum of magnitude²).
            4. Temporal Inconsistency — inter-frame magnitude variance.
          These are combined into a 64-d feature vector per pair.
          RGB colour-wheel visualisation encodes direction (hue) & magnitude (sat).
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

# Farneback parameters (tuned for 224×224 face-region flow)
_FB = dict(pyr_scale=0.5, levels=3, winsize=15,
           iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

FEATURE_DIM : int = 64   # output feature vector size per flow pair


def _flow_pair(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    """
    Purpose : Compute dense optical flow between two BGR frames.
    Input   : f1, f2 (BGR np.ndarray — same spatial size).
    Output  : Flow field np.ndarray shape (H, W, 2); channels are (u, v) displacements.
    Working : Converts both frames to greyscale, calls cv2.calcOpticalFlowFarneback
              with the tuned Farneback parameter dict _FB.
    """
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]))
    return cv2.calcOpticalFlowFarneback(g1, g2, None,
                                        _FB["pyr_scale"], _FB["levels"],
                                        _FB["winsize"],   _FB["iterations"],
                                        _FB["poly_n"],    _FB["poly_sigma"],
                                        _FB["flags"])


def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """
    Purpose : Convert a (H,W,2) optical flow field to a colour-wheel BGR image.
    Input   : flow (np.ndarray shape H×W×2).
    Output  : BGR uint8 image (H×W×3) — hue = direction, saturation = magnitude.
    Working : Computes polar form (magnitude, angle) with cv2.cartToPolar.
              Sets HSV channels: H = angle/2, S = normalised magnitude, V = 255.
              Converts HSV → BGR for display.
    """
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)              # hue
    hsv[..., 1] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _motion_magnitude_features(mag: np.ndarray) -> List[float]:
    """
    Purpose : Compute 8 statistical features from the magnitude map.
    Input   : mag (np.ndarray shape H×W) — per-pixel displacement magnitude.
    Output  : List[float] length 8: mean, std, median, max, q25, q75, energy, kurtosis.
    Working : Uses np stats and np.percentile for robust statistics covering
              the full distribution of pixel-level motion.
    """
    flat = mag.ravel()
    return [
        float(np.mean(flat)),
        float(np.std(flat)),
        float(np.median(flat)),
        float(np.max(flat)),
        float(np.percentile(flat, 25)),
        float(np.percentile(flat, 75)),
        float(np.sum(flat**2)),          # energy
        float(_safe_kurtosis(flat)),
    ]


def _motion_direction_features(ang: np.ndarray) -> List[float]:
    """
    Purpose : Compute 8 features characterising the distribution of flow angles.
    Input   : ang (np.ndarray shape H×W) — per-pixel flow angle in radians.
    Output  : List[float] length 8: sin mean, cos mean, circular std,
              dominant bin, direction entropy, and 3 histogram bins.
    Working : Circular statistics are used (mean of sin/cos) to avoid angle wrap.
              8-bin histogram captures the distribution of motion directions.
    """
    s, c = np.sin(ang.ravel()), np.cos(ang.ravel())
    sin_m, cos_m = float(np.mean(s)), float(np.mean(c))
    circ_std = float(np.sqrt(-2.0 * np.log(max(np.hypot(sin_m, cos_m), 1e-9))))
    hist, _ = np.histogram(ang.ravel(), bins=8, range=(0, 2*np.pi), density=True)
    dom_bin  = float(np.argmax(hist))
    entropy  = float(-np.sum(hist[hist > 0] * np.log(hist[hist > 0] + 1e-9)))
    return [sin_m, cos_m, circ_std, dom_bin, entropy] + hist[:3].tolist()


def _flow_intensity_features(flow: np.ndarray) -> List[float]:
    """
    Purpose : Compute 8 spatial flow-intensity features from a flow field.
    Input   : flow (np.ndarray H×W×2).
    Output  : List[float] length 8: global energy, gradient of mag, std of grad,
              4 quadrant means, and a divergence proxy.
    Working : Divides the frame into 4 quadrants and computes mean magnitude per
              quadrant to capture spatial asymmetry in motion (common in GAN faces).
    """
    u, v = flow[..., 0], flow[..., 1]
    mag  = np.sqrt(u**2 + v**2)
    h, w = mag.shape
    qmeans = [
        float(np.mean(mag[:h//2, :w//2])),
        float(np.mean(mag[:h//2, w//2:])),
        float(np.mean(mag[h//2:, :w//2])),
        float(np.mean(mag[h//2:, w//2:])),
    ]
    grad   = np.gradient(mag)
    gdiv   = float(np.mean(np.abs(grad[0])) + np.mean(np.abs(grad[1])))
    energy = float(np.sum(mag**2))
    gstd   = float(np.std(np.abs(grad[0]) + np.abs(grad[1])))
    return [energy, gdiv, gstd] + qmeans + [float(np.mean(np.abs(u - v)))]


def _temporal_inconsistency_features(mag_prev: Optional[np.ndarray],
                                     mag_curr: np.ndarray) -> List[float]:
    """
    Purpose : Compute 8 features measuring how much the motion field changes
              between successive frame pairs (temporal inconsistency).
    Input   : mag_prev (np.ndarray or None) — magnitude from previous pair.
              mag_curr (np.ndarray) — magnitude from current pair.
    Output  : List[float] length 8: diff mean, diff std, diff max,
              correlation, cosine sim, abs sum, relative change, var.
    Working : If mag_prev is None (first pair), returns zeros. Otherwise
              computes element-wise and aggregate difference statistics.
    """
    if mag_prev is None:
        return [0.0] * 8
    diff     = mag_curr - mag_prev
    diff_m   = float(np.mean(np.abs(diff)))
    diff_s   = float(np.std(diff))
    diff_max = float(np.max(np.abs(diff)))
    # Pearson-like correlation
    a, b = mag_prev.ravel(), mag_curr.ravel()
    denom = (np.std(a) * np.std(b) + 1e-9)
    corr  = float(np.mean((a - a.mean()) * (b - b.mean())) / denom)
    # Cosine similarity
    dot   = float(np.dot(a, b))
    cos   = dot / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    abs_s = float(np.sum(np.abs(diff)))
    rel   = float(np.mean(np.abs(diff)) / (np.mean(mag_prev) + 1e-9))
    var   = float(np.var(diff))
    return [diff_m, diff_s, diff_max, corr, cos, abs_s, rel, var]


def _safe_kurtosis(x: np.ndarray) -> float:
    """
    Purpose : Fisher kurtosis with safe zero-variance handling.
    Input   : x (1-D np.ndarray).
    Output  : float — kurtosis value (0.0 if std ~ 0).
    Working : Manual formula: E[(x-mu)^4] / sigma^4 - 3.
    """
    mu = np.mean(x)
    s4 = np.mean((x - mu) ** 4)
    v  = np.var(x)
    return float(s4 / (v**2 + 1e-9) - 3)


def compute_flow_features(frames: List[np.ndarray]) -> Tuple[
        np.ndarray, List[Dict], List[np.ndarray]]:
    """
    Purpose : Full optical flow feature extraction pipeline for a video clip.
    Input   : frames (List[np.ndarray]) — 16 BGR frames from extract_frames.
    Output  : Tuple:
                - features (np.ndarray shape (N-1, FEATURE_DIM=64)) — one row per pair.
                - stats    (List[Dict]) — human-readable stats per pair.
                - flow_rgb (List[np.ndarray]) — BGR colour-wheel visualisations.
    Working : For each consecutive pair:
                1. Compute Farneback flow.
                2. Compute polar form (magnitude, angle).
                3. Concatenate feature groups (8+8+8+8 = 32 → padded to 64).
                4. Build stats dict for dashboard display.
                5. Render colour-wheel image.
              Temporal inconsistency uses the magnitude from the previous pair.
    """
    if len(frames) < 2:
        dummy = np.zeros((1, FEATURE_DIM), dtype=np.float32)
        return dummy, [{}], []

    all_feats : List[np.ndarray] = []
    all_stats : List[Dict]       = []
    all_rgb   : List[np.ndarray] = []
    prev_mag  : Optional[np.ndarray] = None

    for i in range(len(frames) - 1):
        flow = _flow_pair(frames[i], frames[i+1])
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        f_mag   = _motion_magnitude_features(mag)          # 8
        f_dir   = _motion_direction_features(ang)          # 8
        f_int   = _flow_intensity_features(flow)           # 8
        f_temp  = _temporal_inconsistency_features(prev_mag, mag)  # 8
        raw32   = f_mag + f_dir + f_int + f_temp           # 32 features

        # Pad/trim to FEATURE_DIM
        feat = np.array(raw32 + [0.0] * (FEATURE_DIM - len(raw32)), dtype=np.float32)
        feat = feat[:FEATURE_DIM]
        all_feats.append(feat)

        all_stats.append({
            "pair"                   : f"{i}→{i+1}",
            "mean_magnitude"         : round(f_mag[0], 4),
            "std_magnitude"          : round(f_mag[1], 4),
            "max_magnitude"          : round(f_mag[3], 4),
            "direction_entropy"      : round(f_dir[4], 4),
            "flow_intensity"         : round(f_int[0], 4),
            "temporal_inconsistency" : round(f_temp[0], 4),
        })

        all_rgb.append(flow_to_rgb(flow))
        prev_mag = mag

    return np.stack(all_feats, axis=0), all_stats, all_rgb


def compute_anomaly_score(stats: List[Dict]) -> Dict:
    """
    Purpose : Summarise flow statistics into a single anomaly score for XAI.
    Input   : stats (List[Dict]) from compute_flow_features.
    Output  : Dict with anomaly_score (float 0-1), high_motion_pairs (int),
              high_inconsistency_pairs (int), mean_entropy (float).
    Working : Flags pairs with mean_magnitude > 15 or temporal_inconsistency > 5.
              anomaly_score = flagged / total.
    """
    if not stats:
        return {"anomaly_score": 0.0, "high_motion_pairs": 0,
                "high_inconsistency_pairs": 0, "mean_entropy": 0.0}

    hi_mot = sum(1 for s in stats if s.get("mean_magnitude", 0) > 15)
    hi_inc = sum(1 for s in stats if s.get("temporal_inconsistency", 0) > 5)
    m_ent  = float(np.mean([s.get("direction_entropy", 0) for s in stats]))
    score  = min(1.0, (hi_mot + hi_inc) / (2 * len(stats)))

    return {
        "anomaly_score"            : round(score, 4),
        "high_motion_pairs"        : hi_mot,
        "high_inconsistency_pairs" : hi_inc,
        "mean_entropy"             : round(m_ent, 4),
    }
