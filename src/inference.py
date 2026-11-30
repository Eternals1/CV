"""Unified inference engine for MediaPipe Hands + MLP and MobileNetV3-Small.

Used by both app_webcam.py (desktop OpenCV) and app_web.py (FastAPI web app).
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .config import (
    CLASSES,
    HAND_LANDMARKER_MODEL,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MOBILENET_IMG_SIZE,
    MODELS_DIR,
    NOTHING_CLASS,
)
from .landmarks import HandLandmarkExtractor
from .models import LandmarkMLP, build_mobilenetv3_small


@dataclass
class PredictionResult:
    model_name: str
    label: str
    confidence: float
    top3: List[Tuple[str, float]]
    hand_detected: bool
    landmarks_2d: Optional[np.ndarray]  # shape (21, 2) in input-image coords [0, 1]
    handedness: Optional[str]
    latency_ms: float


class ASLTranslatorEngine:
    """Loads both trained models and runs lightweight real-time inference."""

    def __init__(
        self,
        mlp_path: Path = MODELS_DIR / "mlp_best.pt",
        mobilenet_path: Path = MODELS_DIR / "mobilenetv3_small.pt",
        running_mode: str = "IMAGE",
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            # CPU is super fast for batch=1 real-time inference and avoids GPU spin-up overhead,
            # while CUDA works seamlessly if requested.
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.running_mode = running_mode.upper()
        self.mlp_model: Optional[LandmarkMLP] = None
        self.mlp_ckpt: Optional[Dict] = None
        self.mlp_to_global: Optional[np.ndarray] = None
        self.extractor: Optional[HandLandmarkExtractor] = None

        self.mobilenet_model: Optional[torch.nn.Module] = None
        self.mobilenet_ckpt: Optional[Dict] = None

        self._mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self._std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

        if mlp_path.exists():
            self._load_mlp(mlp_path)
        if mobilenet_path.exists():
            self._load_mobilenet(mobilenet_path)

    def _load_mlp(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        model = LandmarkMLP(
            input_dim=ckpt["input_dim"],
            hidden_dims=ckpt["hidden_dims"],
            num_classes=ckpt["num_mlp_classes"],
            dropout=ckpt["dropout"],
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self.mlp_model = model
        self.mlp_ckpt = ckpt
        self.mlp_to_global = np.array(ckpt["mlp_to_global"], dtype=np.int64)

        min_conf = float(ckpt.get("mediapipe_min_conf", 0.5))
        upscale_to = ckpt.get("mediapipe_upscale_to", None)
        self.extractor = HandLandmarkExtractor(
            model_path=HAND_LANDMARKER_MODEL,
            running_mode=self.running_mode,
            min_detection_confidence=min_conf,
            min_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
            upscale_to=upscale_to,
        )

    def _load_mobilenet(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        model = build_mobilenetv3_small(num_classes=ckpt["num_classes"], pretrained=False).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.mobilenet_model = model
        self.mobilenet_ckpt = ckpt

    @property
    def has_mlp(self) -> bool:
        return self.mlp_model is not None and self.extractor is not None

    @property
    def has_mobilenet(self) -> bool:
        return self.mobilenet_model is not None

    def recommended_tau(self, model_name: str) -> float:
        if model_name == "mobilenet" and self.mobilenet_ckpt:
            return float(self.mobilenet_ckpt.get("recommended_tau", 0.75))
        if self.mlp_ckpt:
            return float(self.mlp_ckpt.get("recommended_tau", 0.75))
        return 0.75

    def predict_mlp_rgb(
        self,
        rgb_image: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> PredictionResult:
        if not self.has_mlp:
            raise RuntimeError("MediaPipe + MLP model is not loaded.")

        t0 = time.perf_counter()
        det = self.extractor.extract_rgb(rgb_image, timestamp_ms=timestamp_ms)

        if not det.detected or det.features is None:
            dt = (time.perf_counter() - t0) * 1000.0
            return PredictionResult(
                model_name="mediapipe_mlp",
                label=NOTHING_CLASS,
                confidence=1.0,
                top3=[(NOTHING_CLASS, 1.0)],
                hand_detected=False,
                landmarks_2d=None,
                handedness=None,
                latency_ms=dt,
            )

        with torch.no_grad():
            x = torch.from_numpy(det.features).unsqueeze(0).to(self.device)
            logits = self.mlp_model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_local = np.argsort(probs)[::-1][:3]
        top3 = [
            (CLASSES[int(self.mlp_to_global[idx])], float(probs[idx]))
            for idx in top_local
        ]
        dt = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            model_name="mediapipe_mlp",
            label=top3[0][0],
            confidence=top3[0][1],
            top3=top3,
            hand_detected=True,
            landmarks_2d=det.landmarks_2d,
            handedness=det.handedness,
            latency_ms=dt,
        )

    def predict_mobilenet_rgb(self, rgb_roi: np.ndarray) -> PredictionResult:
        if not self.has_mobilenet:
            raise RuntimeError("MobileNetV3-Small model is not loaded.")

        t0 = time.perf_counter()
        resized = cv2.resize(
            rgb_roi,
            (MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )
        arr = (resized.astype(np.float32) / 255.0 - self._mean) / self._std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.mobilenet_model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = np.argsort(probs)[::-1][:3]
        top3 = [(CLASSES[int(idx)], float(probs[idx])) for idx in top_idx]
        dt = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            model_name="mobilenet",
            label=top3[0][0],
            confidence=top3[0][1],
            top3=top3,
            hand_detected=(top3[0][0] != NOTHING_CLASS),
            landmarks_2d=None,
            handedness=None,
            latency_ms=dt,
        )

    def close(self) -> None:
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None
