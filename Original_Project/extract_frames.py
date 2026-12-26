"""
DeepGuard AI v2 - Frame Extraction Module
==========================================
Purpose : Extract exactly TARGET_FRAMES (16) frames from any video file.
          Handles all edge cases: very short clips, corrupt videos, bytes input.
Input   : Video file path or raw bytes.
Output  : List of exactly 16 BGR numpy arrays of shape (H, W, 3).
Working : Uses OpenCV VideoCapture. If total frames < 16, the last frame is
          repeated (padding). If > 16, np.linspace uniform sampling is used.
          All returned frames are resized to FRAME_SIZE for downstream CNN.
"""

import cv2
import numpy as np
import os
import tempfile
import uuid
import logging
from typing import List, Tuple, Optional, Dict

logger = logging.getLogger(__name__)

TARGET_FRAMES: int = 16
FRAME_SIZE: Tuple[int, int] = (224, 224)   # (width, height) for CNN input


def get_video_info(video_path: str) -> Dict:
    """
    Purpose : Extract technical metadata from a video file.
    Input   : video_path (str) — path to a readable video file.
    Output  : Dict with keys: total_frames, fps, width, height, duration_sec.
    Working : Opens VideoCapture, reads CAP_PROP_* properties, releases cap.
              Returns zeros on failure so callers can handle gracefully.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"total_frames": 0, "fps": 0.0, "width": 0, "height": 0, "duration_sec": 0.0}

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duration = total / fps if fps > 0 else 0.0
    return {"total_frames": total, "fps": fps, "width": w, "height": h, "duration_sec": duration}


def _sample_indices(total: int, target: int = TARGET_FRAMES) -> List[int]:
    """
    Purpose : Compute which frame indices to read from a video.
    Input   : total (int) — actual frame count; target (int) — desired count.
    Output  : List[int] — sorted list of frame indices to extract.
    Working : If total <= target, returns range(total) (padding applied later).
              Otherwise uses np.linspace to space indices uniformly across
              the video so content from start, middle, and end is covered.
    """
    if total <= 0:
        return [0] * target
    if total <= target:
        return list(range(total))
    return sorted(np.linspace(0, total - 1, target, dtype=int).tolist())


def _pad_to_target(frames: List[np.ndarray], target: int = TARGET_FRAMES) -> List[np.ndarray]:
    """
    Purpose : Ensure the frame list has exactly `target` entries by repeating the last frame.
    Input   : frames (List[np.ndarray]) — extracted frames (at least 1).
              target (int) — required length.
    Output  : List[np.ndarray] of length exactly `target`.
    Working : Appends copies of frames[-1] until length == target.
              If already >= target, slices to target.
    """
    if not frames:
        raise ValueError("Cannot pad empty frame list.")
    if len(frames) >= target:
        return frames[:target]
    padded = list(frames)
    while len(padded) < target:
        padded.append(frames[-1].copy())
    return padded


def extract_frames(
    video_path: str,
    target: int = TARGET_FRAMES,
    size: Tuple[int, int] = FRAME_SIZE,
) -> List[np.ndarray]:
    """
    Purpose : Extract exactly `target` BGR frames from a video file.
    Input   : video_path (str), target (int, default 16),
              size (Tuple[int,int], default (224,224)).
    Output  : List of `target` BGR numpy arrays shaped (size[1], size[0], 3).
    Working : 1. Reads video info to get total frame count.
              2. Computes indices via _sample_indices.
              3. Seeks to each index with CAP_PROP_POS_FRAMES and reads frame.
              4. Resizes each frame to `size`.
              5. Pads with _pad_to_target if fewer frames were read than needed.
    Raises  : FileNotFoundError if video_path doesn't exist.
              RuntimeError if no frames could be read.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    info = get_video_info(video_path)
    total = max(info["total_frames"], 0)
    indices = _sample_indices(total, target)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ret, frame = cap.read()
        if not ret:
            # Try sequential fallback
            ret, frame = cap.read()
        if ret and frame is not None:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(frame)
    cap.release()

    # Sequential fallback for very short / problematic videos
    if not frames:
        cap = cv2.VideoCapture(video_path)
        while len(frames) < target:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(frame)
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames could be extracted from: {video_path}")

    return _pad_to_target(frames, target)


def extract_frames_from_bytes(
    video_bytes: bytes,
    target: int = TARGET_FRAMES,
    size: Tuple[int, int] = FRAME_SIZE,
) -> Tuple[List[np.ndarray], Dict]:
    """
    Purpose : Extract frames from raw video bytes (e.g., Streamlit UploadedFile).
    Input   : video_bytes (bytes), target (int), size (Tuple).
    Output  : Tuple[List[np.ndarray], Dict] — (frames, video_info_dict).
    Working : Writes bytes to a unique temp file, calls extract_frames(), reads
              video_info(), then deletes the temp file. Returns both frames and
              metadata so the caller can display video statistics without keeping
              the temp file around.
    """
    suffix = ".mp4"
    tmp = os.path.join(tempfile.gettempdir(), f"dg_{uuid.uuid4().hex}{suffix}")
    try:
        with open(tmp, "wb") as f:
            f.write(video_bytes)
        info = get_video_info(tmp)
        frames = extract_frames(tmp, target, size)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return frames, info


def frames_to_rgb(frames: List[np.ndarray]) -> List[np.ndarray]:
    """
    Purpose : Convert a list of BGR frames to RGB for display in Streamlit.
    Input   : frames (List[np.ndarray]) — BGR frames.
    Output  : List[np.ndarray] — RGB frames (same shape).
    Working : Applies cv2.cvtColor BGR2RGB to each frame.
    """
    return [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
