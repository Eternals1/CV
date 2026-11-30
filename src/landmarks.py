"""MediaPipe Hand Landmarker wrapper and wrist-centered landmark normalization.

Follows Proposal Section 5.5 and Section 6.1:
- Runs MediaPipe HandLandmarker (num_hands=1).
- Supports IMAGE mode (dataset extraction / static images) and VIDEO mode (webcam).
- Normalizes 21 (x, y, z) landmarks:
    1. Translate so wrist (landmark 0) is the origin.
    2. Divide all coordinates by the 2D (x, y) distance from wrist (0) to
       middle finger MCP (landmark 9), clamped with eps=1e-6.
    3. Flatten into a 63-dim float32 feature vector.
- Includes clean OpenCV skeleton drawing independent of legacy mp.solutions.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import HAND_LANDMARKER_MODEL

# Standard MediaPipe 21-landmark hand skeleton connections
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]


@dataclass
class HandDetectionResult:
    detected: bool
    features: Optional[np.ndarray]          # shape (63,), float32
    landmarks_2d: Optional[np.ndarray]      # shape (21, 2), normalized [0, 1] image coords
    raw_landmarks: Optional[np.ndarray]     # shape (21, 3), float32
    handedness: Optional[str]               # "Left" / "Right" (diagnostic only, NOT an MLP feature)


def normalize_landmarks(raw_landmarks: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize (21, 3) landmarks relative to wrist (0) and wrist->middle_mcp (9) scale.

    Returns a float32 vector of shape (63,).
    """
    pts = np.asarray(raw_landmarks, dtype=np.float32)
    wrist = pts[0].copy()
    rel = pts - wrist
    scale = float(np.hypot(rel[9, 0], rel[9, 1]))
    if scale < eps:
        scale = eps
    norm = rel / scale
    return norm.reshape(-1).astype(np.float32)


class HandLandmarkExtractor:
    """Wrapper around MediaPipe HandLandmarker Tasks API."""

    def __init__(
        self,
        model_path: Path = HAND_LANDMARKER_MODEL,
        running_mode: str = "IMAGE",
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        upscale_to: Optional[int] = None,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not Path(model_path).exists():
            raise FileNotFoundError(f"MediaPipe hand_landmarker.task not found at {model_path}")

        self._mp = mp
        self.running_mode = running_mode.upper()
        self.upscale_to = upscale_to
        self._last_timestamp_ms = 0

        mode_enum = (
            vision.RunningMode.VIDEO
            if self.running_mode == "VIDEO"
            else vision.RunningMode.IMAGE
        )
        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mode_enum,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def extract_rgb(
        self,
        rgb_image: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """Extract normalized 63-dim features from an RGB uint8 numpy image."""
        img = rgb_image
        if self.upscale_to is not None:
            h, w = img.shape[:2]
            if min(h, w) < self.upscale_to:
                img = cv2.resize(
                    img,
                    (self.upscale_to, self.upscale_to),
                    interpolation=cv2.INTER_CUBIC,
                )
        if not img.flags["C_CONTIGUOUS"]:
            img = np.ascontiguousarray(img)

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=img)

        if self.running_mode == "VIDEO":
            if timestamp_ms is None:
                self._last_timestamp_ms += 33
                ts = self._last_timestamp_ms
            else:
                ts = max(int(timestamp_ms), self._last_timestamp_ms + 1)
                self._last_timestamp_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return HandDetectionResult(
                detected=False,
                features=None,
                landmarks_2d=None,
                raw_landmarks=None,
                handedness=None,
            )

        lm_list = result.hand_landmarks[0]
        raw = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
        features = normalize_landmarks(raw)
        landmarks_2d = raw[:, :2].copy()

        handedness = None
        if result.handedness and len(result.handedness[0]) > 0:
            handedness = result.handedness[0][0].category_name

        return HandDetectionResult(
            detected=True,
            features=features,
            landmarks_2d=landmarks_2d,
            raw_landmarks=raw,
            handedness=handedness,
        )

    def extract_bgr(
        self,
        bgr_image: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """Convenience wrapper for OpenCV BGR frames."""
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return self.extract_rgb(rgb, timestamp_ms=timestamp_ms)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandLandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_hand_skeleton(
    bgr_frame: np.ndarray,
    landmarks_2d: np.ndarray,
    mirror_x: bool = False,
    line_color: Tuple[int, int, int] = (80, 220, 140),
    point_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Draw 21-point hand skeleton onto a BGR OpenCV frame."""
    h, w = bgr_frame.shape[:2]
    pts = []
    for x, y in landmarks_2d:
        px = int((1.0 - x) * w) if mirror_x else int(x * w)
        py = int(y * h)
        pts.append((px, py))

    for i, j in HAND_CONNECTIONS:
        cv2.line(bgr_frame, pts[i], pts[j], line_color, 2, cv2.LINE_AA)

    for idx, (px, py) in enumerate(pts):
        radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
        color = (0, 200, 255) if idx == 0 else point_color
        cv2.circle(bgr_frame, (px, py), radius, color, -1, cv2.LINE_AA)
        cv2.circle(bgr_frame, (px, py), radius, (30, 30, 30), 1, cv2.LINE_AA)

    return bgr_frame
