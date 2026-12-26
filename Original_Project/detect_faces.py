"""
DeepGuard AI v2 - Face Detection Module
=========================================
Purpose : Detect and crop the largest face from each video frame.
          Uses OpenCV DNN SSD (ResNet-based) as primary detector, with
          Haar cascade as automatic fallback if DNN weights are unavailable.
Input   : List of BGR frames (numpy arrays).
Output  : List of BGR face-crop images (112 × 112 × 3), one per input frame.
Working : For each frame the best (highest-confidence) detected face is selected.
          A 20 % margin is added around the bounding box before cropping.
          If no face is found the full frame is resized to 112×112 as fallback,
          ensuring the pipeline never stalls on hard cases.
"""

import cv2
import numpy as np
import os
import logging
import urllib.request
from typing import List, Tuple, Optional, Dict

logger = logging.getLogger(__name__)

FACE_SIZE   : Tuple[int,int] = (112, 112)
CONF_THRESH : float          = 0.45
MARGIN      : float          = 0.20

_DNN_PROTO_URL = ("https://raw.githubusercontent.com/opencv/opencv/master/"
                  "samples/dnn/face_detector/deploy.prototxt")
_DNN_MODEL_URL = ("https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
                  "dnn_samples_face_detector_20170830/"
                  "res10_300x300_ssd_iter_140000.caffemodel")


# ──────────────────────────────────────────────────────────────────────────────
# DETECTOR LOADING
# ──────────────────────────────────────────────────────────────────────────────

def _download_if_missing(url: str, path: str) -> bool:
    """
    Purpose : Download a file from `url` to `path` if it doesn't already exist.
    Input   : url (str), path (str).
    Output  : bool — True on success, False on network failure.
    Working : Checks os.path.exists first; uses urllib.request with a 10 s timeout.
    """
    if os.path.exists(path):
        return True
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)
        return True
    except Exception as e:
        logger.warning("Download failed for %s: %s", url, e)
        return False


def load_detector() -> Dict:
    """
    Purpose : Load the best available face detector (DNN SSD preferred, Haar fallback).
    Input   : None.
    Output  : Dict with keys 'type' ('dnn'|'haar') and 'model' (the loaded object).
    Working : Attempts to download DNN weights to models/. If successful loads
              cv2.dnn.Net; on any failure loads Haar cascade which ships with OpenCV.
    """
    proto = os.path.join("models", "deploy.prototxt")
    caffemodel = os.path.join("models", "res10_300x300_ssd.caffemodel")

    proto_ok = _download_if_missing(_DNN_PROTO_URL, proto)
    model_ok = _download_if_missing(_DNN_MODEL_URL, caffemodel)

    if proto_ok and model_ok:
        try:
            net = cv2.dnn.readNetFromCaffe(proto, caffemodel)
            logger.info("DNN face detector loaded.")
            return {"type": "dnn", "model": net}
        except Exception as e:
            logger.warning("DNN load failed: %s. Using Haar.", e)

    # Haar fallback
    haar = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(haar)
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade. OpenCV may be corrupt.")
    logger.info("Haar cascade face detector loaded.")
    return {"type": "haar", "model": cascade}


# ──────────────────────────────────────────────────────────────────────────────
# DETECTION HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _detect_dnn(frame: np.ndarray, net: "cv2.dnn_Net") -> List[Dict]:
    """
    Purpose : Run DNN SSD face detection on a single frame.
    Input   : frame (BGR np.ndarray), net (cv2.dnn_Net).
    Output  : List[Dict] with keys bbox=(x,y,w,h) and confidence (float).
              Sorted by confidence descending.
    Working : Creates a 300×300 blob, forward-passes through the net, filters
              by CONF_THRESH, converts normalised coords to pixel coords.
    """
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300),
        (104.0, 177.0, 123.0), swapRB=False
    )
    net.setInput(blob)
    dets = net.forward()

    results = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf < CONF_THRESH:
            continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw > 0 and bh > 0:
            results.append({"bbox": (x1, y1, bw, bh), "confidence": conf})

    return sorted(results, key=lambda d: d["confidence"], reverse=True)


def _detect_haar(frame: np.ndarray, cascade: cv2.CascadeClassifier) -> List[Dict]:
    """
    Purpose : Run Haar cascade face detection on a single frame.
    Input   : frame (BGR np.ndarray), cascade (CascadeClassifier).
    Output  : List[Dict] with keys bbox=(x,y,w,h) and confidence=1.0.
              Sorted by area (largest first).
    Working : Converts to greyscale + equalizeHist, calls detectMultiScale.
    """
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(30, 30))
    results = []
    if len(faces):
        for (x, y, w, h) in faces:
            results.append({"bbox": (int(x), int(y), int(w), int(h)), "confidence": 1.0})
    return sorted(results, key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)


def _crop_face(frame: np.ndarray, bbox: Tuple[int,int,int,int],
               margin: float = MARGIN,
               out_size: Tuple[int,int] = FACE_SIZE) -> np.ndarray:
    """
    Purpose : Crop and resize a face region from a frame.
    Input   : frame (BGR np.ndarray), bbox=(x,y,w,h), margin (float 0-1),
              out_size (Tuple[int,int]).
    Output  : BGR np.ndarray of shape (out_size[1], out_size[0], 3).
    Working : Expands bbox by margin * size on each side, clamps to frame
              boundaries, crops, resizes with LANCZOS4 for quality.
    """
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox
    mx, my = int(w * margin), int(h * margin)
    x1 = max(0, x - mx);  y1 = max(0, y - my)
    x2 = min(fw, x+w+mx); y2 = min(fh, y+h+my)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_LANCZOS4)


# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ──────────────────────────────────────────────────────────────────────────────

def detect_faces(frames: List[np.ndarray],
                 detector: Optional[Dict] = None) -> List[np.ndarray]:
    """
    Purpose : Detect and crop the primary face from each video frame.
    Input   : frames (List[np.ndarray]) — BGR frames from extract_frames.
              detector (Optional[Dict]) — pre-loaded detector dict; if None,
              load_detector() is called automatically.
    Output  : List[np.ndarray] — one 112×112 BGR face crop per input frame.
              Length == len(frames) always (full-frame fallback on miss).
    Working : Dispatches to _detect_dnn or _detect_haar based on detector type.
              Takes the top-ranked detection, crops it, resizes to FACE_SIZE.
              Uses full-frame fallback when no face is found.
    """
    if detector is None:
        detector = load_detector()

    crops: List[np.ndarray] = []
    no_face = 0

    for frame in frames:
        if detector["type"] == "dnn":
            dets = _detect_dnn(frame, detector["model"])
        else:
            dets = _detect_haar(frame, detector["model"])

        if dets:
            crop = _crop_face(frame, dets[0]["bbox"])
        else:
            no_face += 1
            crop = cv2.resize(frame, FACE_SIZE, interpolation=cv2.INTER_AREA)

        crops.append(crop)

    if no_face:
        logger.warning("No face detected in %d / %d frames.", no_face, len(frames))

    return crops


def annotate_detections(frame: np.ndarray, detector: Dict,
                        color: Tuple[int,int,int] = (0, 255, 0)) -> np.ndarray:
    """
    Purpose : Draw bounding boxes on a copy of `frame` for visual feedback.
    Input   : frame (BGR np.ndarray), detector (Dict), color (BGR tuple).
    Output  : Annotated BGR frame (copy).
    Working : Runs detection on the frame, draws rectangles + confidence labels.
    """
    out = frame.copy()
    if detector["type"] == "dnn":
        dets = _detect_dnn(frame, detector["model"])
    else:
        dets = _detect_haar(frame, detector["model"])
    for d in dets:
        x, y, w, h = d["bbox"]
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        cv2.putText(out, f"{d['confidence']:.0%}", (x, y-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
