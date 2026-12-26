"""
DeepGuard AI v2 - Pipeline Cache Module  [v2.3]
=================================================
Purpose : Save and load per-video pipeline outputs during training so
          the Training Videos Viewer can display real outputs for ALL
          2000 videos organized by folder (000, 001, 002 ... 999).
Input   : Video name, pipeline stage, list of BGR images.
Output  : JPEG thumbnails in pipeline_cache/real|fake/folder_name/stage/
Working : During train_on_dataset.py, for EVERY video processed:
            pipeline_cache/
              real/
                000/  ← folder name from your videos/real/000/
                  frames/   00.jpg 01.jpg ... 15.jpg  (16 images)
                  faces/    00.jpg ... 15.jpg
                  aligned/  00.jpg ... 15.jpg
                  flow/     00.jpg ... 14.jpg  (15 flow maps)
                001/
                  ...
              fake/
                000/
                  ...
          manifest.json tracks all processed folders.
          MAX_PER_CLASS is now 1000 to cache ALL videos.
"""

import os
import json
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Optional, Dict, Tuple

logger = logging.getLogger(__name__)

CACHE_DIR     = "pipeline_cache"
MANIFEST      = os.path.join(CACHE_DIR, "manifest.json")
MAX_PER_CLASS = 1000    # Cache ALL videos (1000 real + 1000 fake)
THUMB_SIZE    = (160, 160)   # Larger thumbnails for better visibility


def _safe_name(name: str) -> str:
    """Convert video name/path to safe filesystem name."""
    # Extract just the parent folder name if it's a path like 058/058_039.mp4
    p = Path(name)
    # Use parent folder name (e.g. "058") if available
    if p.parent.name and p.parent.name not in (".", "real", "fake", "videos"):
        return p.parent.name
    # Otherwise use stem of filename
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in p.stem)
    return safe[:60]


def _video_cache_dir(label: str, video_name: str) -> str:
    """Return cache dir for a video, organised by folder name."""
    return os.path.join(CACHE_DIR, label, _safe_name(video_name))


def save_video_pipeline(
    label: str,
    video_name: str,
    frames: List[np.ndarray],
    faces: List[np.ndarray],
    aligned: List[np.ndarray],
    flow_rgb: List[np.ndarray],
) -> bool:
    """
    Purpose : Save all pipeline stage images for one video to disk.
    Input   : label ('real'/'fake'), video_name (str),
              frames/faces/aligned/flow_rgb (List of RGB uint8 images).
    Output  : bool — True on success.
    Working : Creates CACHE_DIR/label/folder_name/stage/ directories.
              Saves each image as JPEG at THUMB_SIZE resolution.
              Updates manifest.json with the entry.
    """
    try:
        vdir = _video_cache_dir(label, video_name)
        for stage in ("frames", "faces", "aligned", "flow"):
            os.makedirs(os.path.join(vdir, stage), exist_ok=True)

        def _save(imgs, sub):
            for i, img in enumerate(imgs):
                if img is None:
                    continue
                if img.dtype != np.uint8:
                    img = (img * 255).clip(0, 255).astype(np.uint8)
                # Convert RGB → BGR for cv2.imwrite
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) \
                      if img.shape[2] == 3 else img
                thumb = cv2.resize(bgr, THUMB_SIZE, interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(vdir, sub, f"{i:02d}.jpg"), thumb,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])

        _save(frames,  "frames")
        _save(faces,   "faces")
        _save(aligned, "aligned")
        _save(flow_rgb,"flow")

        _update_manifest(label, _safe_name(video_name), vdir)
        return True
    except Exception as e:
        logger.warning("Cache save failed %s/%s: %s", label, video_name, e)
        return False


def _update_manifest(label: str, folder_name: str, vdir: str):
    """Add entry to manifest.json, avoiding duplicates."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    manifest = {}
    if os.path.exists(MANIFEST):
        try:
            with open(MANIFEST) as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    if label not in manifest:
        manifest[label] = []

    existing = {v["name"] for v in manifest[label]}
    if folder_name not in existing:
        manifest[label].append({"name": folder_name, "dir": vdir})
        manifest[label].sort(key=lambda x: x["name"])  # keep sorted

    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)


def load_manifest() -> Dict:
    """Load the full manifest of cached videos."""
    if not os.path.exists(MANIFEST):
        return {"real": [], "fake": []}
    try:
        with open(MANIFEST) as f:
            return json.load(f)
    except Exception:
        return {"real": [], "fake": []}


def load_video_stage(label: str, folder_name: str,
                     stage: str) -> List[np.ndarray]:
    """
    Purpose : Load all saved JPEG images for one pipeline stage.
    Input   : label, folder_name (e.g. '058'), stage name.
    Output  : List of RGB uint8 numpy arrays.
    Working : Reads JPEGs from CACHE_DIR/label/folder_name/stage/,
              converts BGR→RGB for Streamlit display.
    """
    sdir = os.path.join(CACHE_DIR, label, folder_name, stage)
    if not os.path.isdir(sdir):
        return []
    images = []
    for fname in sorted(os.listdir(sdir)):
        if fname.endswith(".jpg"):
            bgr = cv2.imread(os.path.join(sdir, fname))
            if bgr is not None:
                images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return images


def get_cached_video_list(label: str) -> List[str]:
    """Return sorted list of cached folder names for a class."""
    manifest = load_manifest()
    return [v["name"] for v in manifest.get(label, [])]


def cache_exists() -> bool:
    """True if manifest exists and has at least one entry."""
    if not os.path.exists(MANIFEST):
        return False
    try:
        with open(MANIFEST) as f:
            m = json.load(f)
        return bool(m.get("real") or m.get("fake"))
    except Exception:
        return False


def get_cache_stats() -> Dict:
    """Return summary stats: n_real, n_fake, total, cache_size_mb."""
    manifest = load_manifest()
    n_real = len(manifest.get("real", []))
    n_fake = len(manifest.get("fake", []))
    size   = 0
    if os.path.isdir(CACHE_DIR):
        for root, _, files in os.walk(CACHE_DIR):
            for f in files:
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except Exception:
                    pass
    return {
        "n_real"        : n_real,
        "n_fake"        : n_fake,
        "total"         : n_real + n_fake,
        "cache_size_mb" : round(size / (1024 * 1024), 1),
    }


def build_cache_from_existing(
    real_dir: str, fake_dir: str,
    max_per_class: int = MAX_PER_CLASS,
    progress_callback=None,
) -> Tuple[int, int]:
    """
    Purpose : Build the pipeline cache from existing video folders WITHOUT
              re-training. Processes videos from real_dir and fake_dir,
              runs frame extraction + face detection + alignment + flow,
              and saves results to pipeline_cache/.
    Input   : real_dir (str), fake_dir (str),
              max_per_class (int, default 1000),
              progress_callback (callable(label, i, total) or None).
    Output  : Tuple (n_real_cached, n_fake_cached).
    Working : Called by the app's "Build Cache" button so users don't need
              to re-train just to populate the Training Videos Viewer.
    """
    import torch
    from extract_frames  import extract_frames, TARGET_FRAMES
    from detect_faces    import load_detector, detect_faces
    from face_alignment  import align_and_normalise_batch
    from optical_flow    import compute_flow_features
    from lstm_inference  import CNNExtractor

    EXTS     = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = load_detector()
    # CNNExtractor not needed for cache — skip to save memory

    def process_dir(folder, label, max_n):
        vids = sorted([f for f in Path(folder).rglob("*")
                       if f.suffix.lower() in EXTS])[:max_n]
        saved = 0
        for i, vid in enumerate(vids):
            try:
                frames = extract_frames(str(vid), TARGET_FRAMES)
                crops  = detect_faces(frames, detector)
                _, aligned_bgr = align_and_normalise_batch(crops, for_display=True)
                _, _, flow_rgb = compute_flow_features(frames)

                save_video_pipeline(
                    label      = label,
                    video_name = str(vid),
                    frames     = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
                    faces      = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in crops],
                    aligned    = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in aligned_bgr],
                    flow_rgb   = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in flow_rgb],
                )
                saved += 1
                if progress_callback:
                    progress_callback(label, i + 1, len(vids), vid.name)
            except Exception as e:
                logger.warning("Skip %s: %s", vid.name, e)
        return saved

    n_real = process_dir(real_dir, "real", max_per_class)
    n_fake = process_dir(fake_dir, "fake", max_per_class)
    return n_real, n_fake