"""
DeepGuard AI v2 - Face Alignment Module  [FIXED v2.2]
=======================================================
Purpose : Align detected face crops geometrically (eye-level rotation) and
          photometrically (CLAHE). Now draws visible GREEN EYE LANDMARK DOTS
          and connecting lines on display images so the user can clearly see
          which eye points the model focused on for alignment.
Input   : List of BGR face-crop images (112 × 112 × 3).
Output  : Aligned faces + annotated landmark images for display.
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

OUTPUT_SIZE: Tuple[int, int] = (224, 224)  # Larger for better visibility

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_eye_cascade() -> Optional[cv2.CascadeClassifier]:
    """
    Purpose : Load the OpenCV Haar eye cascade classifier.
    Output  : cv2.CascadeClassifier or None if unavailable.
    """
    path = cv2.data.haarcascades + "haarcascade_eye.xml"
    casc = cv2.CascadeClassifier(path)
    return None if casc.empty() else casc


_EYE_CASCADE = _load_eye_cascade()


def _find_eye_centers(face: np.ndarray
                      ) -> Tuple[Optional[Tuple], Optional[Tuple], list]:
    """
    Purpose : Detect left and right eye centres plus all landmark points.
    Input   : face (BGR uint8).
    Output  : (left_eye_xy, right_eye_xy, all_eye_rects)
              Returns (None, None, []) if fewer than 2 eyes found.
    Working : Haar cascade on equalised grayscale. Returns all eye bboxes
              so the caller can draw detailed landmarks.
    """
    if _EYE_CASCADE is None:
        return None, None, []

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    eyes = _EYE_CASCADE.detectMultiScale(gray, 1.05, 4, minSize=(8, 8))

    if len(eyes) < 2:
        return None, None, list(eyes) if len(eyes) else []

    # Sort by area, keep top 2
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    eyes = sorted(eyes, key=lambda e: e[0])   # left → right

    lc = (int(eyes[0][0] + eyes[0][2] // 2), int(eyes[0][1] + eyes[0][3] // 2))
    rc = (int(eyes[1][0] + eyes[1][2] // 2), int(eyes[1][1] + eyes[1][3] // 2))
    return lc, rc, list(eyes)


def draw_eye_landmarks(face_bgr: np.ndarray,
                       scale: float = 2.0) -> np.ndarray:
    """
    Purpose : Draw clearly visible green eye landmark dots, circles, and
              connecting line on a face image for display.
    Input   : face_bgr (BGR uint8), scale — upscale factor for visibility.
    Output  : Annotated BGR image (upscaled to OUTPUT_SIZE).
    Working :
        1. Upscales the face for better landmark visibility.
        2. Detects eyes and draws:
           - Filled green circles at each eye centre (radius 6)
           - Green rectangle around each eye region
           - White dotted connecting line between eye centres
           - Small cyan dots at 8 points around each eye pupil (landmark ring)
           - Green text labels "L" and "R" above each eye
           - Angle annotation at top showing tilt correction
        3. If no eyes found, draws a yellow "No Face Detected" banner.
    """
    # Upscale for visibility
    h, w = face_bgr.shape[:2]
    display = cv2.resize(face_bgr, OUTPUT_SIZE, interpolation=cv2.INTER_LANCZOS4)
    sx = OUTPUT_SIZE[0] / w
    sy = OUTPUT_SIZE[1] / h

    lc, rc, eye_rects = _find_eye_centers(face_bgr)

    if lc is None or rc is None:
        # No face found — show yellow warning
        cv2.rectangle(display, (0, 0), (OUTPUT_SIZE[0], 30), (0, 200, 200), -1)
        cv2.putText(display, "No Eyes Detected — Using Full Frame",
                    (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        return display

    # Scale landmarks to display size
    lx, ly = int(lc[0] * sx), int(lc[1] * sy)
    rx, ry = int(rc[0] * sx), int(rc[1] * sy)

    # ── Draw eye BOUNDING BOXES ──────────────────────────────────────────
    for (ex, ey, ew, eh) in eye_rects:
        x1 = int(ex * sx); y1 = int(ey * sy)
        x2 = int((ex + ew) * sx); y2 = int((ey + eh) * sy)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ── Connecting LINE between eye centres ──────────────────────────────
    cv2.line(display, (lx, ly), (rx, ry), (0, 255, 255), 2)

    # ── LANDMARK RING — 8 dots around each eye pupil ─────────────────────
    ring_r = 10
    for cx, cy in [(lx, ly), (rx, ry)]:
        for angle_deg in range(0, 360, 45):
            rad = np.radians(angle_deg)
            px = int(cx + ring_r * np.cos(rad))
            py = int(cy + ring_r * np.sin(rad))
            cv2.circle(display, (px, py), 3, (255, 255, 0), -1)

    # ── Large filled EYE CENTRE DOTS ─────────────────────────────────────
    cv2.circle(display, (lx, ly), 8,  (0, 255, 0),   -1)   # filled green
    cv2.circle(display, (lx, ly), 10, (255, 255, 255), 2)   # white ring
    cv2.circle(display, (rx, ry), 8,  (0, 255, 0),   -1)
    cv2.circle(display, (rx, ry), 10, (255, 255, 255), 2)

    # ── Eye centre CROSSHAIR ─────────────────────────────────────────────
    for cx, cy in [(lx, ly), (rx, ry)]:
        cv2.line(display, (cx - 14, cy), (cx + 14, cy), (0, 200, 255), 1)
        cv2.line(display, (cx, cy - 14), (cx, cy + 14), (0, 200, 255), 1)

    # ── L / R TEXT LABELS ────────────────────────────────────────────────
    cv2.putText(display, "L", (lx - 5, ly - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(display, "R", (rx - 5, ry - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # ── TILT ANGLE annotation ─────────────────────────────────────────────
    dx, dy = rc[0] - lc[0], rc[1] - lc[1]
    angle  = float(np.degrees(np.arctan2(dy, dx)))
    cv2.rectangle(display, (0, 0), (OUTPUT_SIZE[0], 26), (0, 0, 0), -1)
    cv2.putText(display, f"Eye Tilt: {angle:.1f} deg  |  Landmarks: DETECTED",
                (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (0, 255, 120), 1, cv2.LINE_AA)

    # ── MIDPOINT dot ─────────────────────────────────────────────────────
    mx, my = (lx + rx) // 2, (ly + ry) // 2
    cv2.circle(display, (mx, my), 4, (255, 0, 255), -1)
    cv2.putText(display, "mid", (mx + 5, my + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 0, 255), 1)

    return display


def align_face(face_bgr: np.ndarray,
               output_size: Tuple[int, int] = OUTPUT_SIZE) -> np.ndarray:
    """
    Purpose : Correct in-plane head tilt using eye landmark alignment.
    Input   : face_bgr (BGR uint8), output_size.
    Output  : Aligned BGR image of shape (output_size[1], output_size[0], 3).
    Working : Detect eyes → compute tilt angle → rotate if > 1 degree → CLAHE.
    """
    lc, rc, _ = _find_eye_centers(face_bgr)

    if lc is not None and rc is not None:
        dx, dy = rc[0] - lc[0], rc[1] - lc[1]
        angle  = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) > 1.0:
            h, w = face_bgr.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            face_bgr = cv2.warpAffine(face_bgr, M, (w, h),
                                       flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)

    # CLAHE contrast enhancement
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    face_bgr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    return cv2.resize(face_bgr, output_size, interpolation=cv2.INTER_LANCZOS4)


def normalise_face(face_bgr: np.ndarray) -> np.ndarray:
    """
    Purpose : ImageNet normalise an aligned BGR face for CNN input.
    Input   : face_bgr (BGR uint8).
    Output  : float32 (OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3) RGB normalised.
    """
    face = cv2.resize(face_bgr, OUTPUT_SIZE, interpolation=cv2.INTER_LANCZOS4)
    rgb  = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (rgb - _MEAN) / _STD


def align_and_normalise_batch(
        faces: List[np.ndarray],
        for_display: bool = False
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Purpose : Align and normalise a batch of face crops.
    Input   : faces (List[np.ndarray] BGR), for_display (bool).
    Output  : (normalised_batch float32 N×H×W×3, landmark_display_list BGR uint8).
    Working : for_display=True returns annotated landmark images with green dots.
    """
    norm_list:    List[np.ndarray] = []
    display_list: List[np.ndarray] = []

    for i, face in enumerate(faces):
        try:
            aligned = align_face(face)
        except Exception as e:
            logger.warning("align_face failed for idx %d: %s", i, e)
            aligned = cv2.resize(face, OUTPUT_SIZE, interpolation=cv2.INTER_AREA)

        if for_display:
            # Draw full landmark visualisation on the original (pre-align) face
            landmark_img = draw_eye_landmarks(face)
            display_list.append(landmark_img)

        try:
            normed = normalise_face(aligned)
        except Exception:
            normed = (aligned.astype(np.float32) / 255.0 - _MEAN) / _STD

        norm_list.append(normed)

    return np.stack(norm_list, axis=0), display_list
