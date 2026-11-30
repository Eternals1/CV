"""Real-time ASL Alphabet Translator — Desktop OpenCV Webcam Application.

Supports physical webcams AND virtual cameras (e2eSoft iVCam, DroidCam, OBS).

Usage:
    python app_webcam.py                        # Live webcam (default: MediaPipe + MLP)
    python app_webcam.py --model mobilenet      # Start with MobileNetV3-Small (ROI box)
    python app_webcam.py --camera 0             # Select webcam index
    python app_webcam.py --image path/to/A.jpg  # Predict a single image with both models

Controls (webcam mode):
    M           Switch model (MediaPipe Hands + MLP <-> MobileNetV3-Small)
    F           Toggle flip of model input frame (orientation compatibility)
    C           Clear composed text
    SPACE       Insert space manually
    BACKSPACE   Delete last character manually
    + / -       Increase / decrease stability frames (N)
    Q / ESC     Quit
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.inference import ASLTranslatorEngine
from src.landmarks import draw_hand_skeleton
from src.stabilizer import PredictionStabilizer


def open_camera_robust(preferred_idx: int = 0) -> Tuple[Optional[cv2.VideoCapture], int, str]:
    """Open webcam robustly across DirectShow, MSMF, and fallback indices (iVCam-friendly)."""
    candidate_indices = [preferred_idx] + [i for i in range(4) if i != preferred_idx]
    backends = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)]

    for idx in candidate_indices:
        for bname, backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            # Warm up a few reads (virtual cameras like iVCam sometimes need 1-3 reads)
            ok = False
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, idx, bname
                time.sleep(0.05)
            cap.release()

    return None, -1, ""


def get_roi_box(frame_w: int, frame_h: int, box_ratio: float = 0.52):
    """Return square ROI guide box (x1, y1, x2, y2) placed cleanly on the right side."""
    side = int(min(frame_w, frame_h) * box_ratio)
    x2 = frame_w - 36
    x1 = max(290, x2 - side)
    y1 = max(72, (frame_h - side) // 2)
    y2 = min(frame_h - 110, y1 + side)
    side = max(120, min(x2 - x1, y2 - y1))
    x1 = x2 - side
    y2 = y1 + side
    return x1, y1, x2, y2


def draw_hud(
    canvas: np.ndarray,
    active_model: str,
    pred,
    stab_state,
    fps: float,
    flip_input: bool,
    roi_box,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    overlay = canvas.copy()

    # Top header bar
    cv2.rectangle(overlay, (0, 0), (w, 56), (18, 24, 38), -1)
    # Left prediction card
    cv2.rectangle(overlay, (14, 70), (270, 314), (18, 24, 38), -1)
    # Bottom word composer bar
    cv2.rectangle(overlay, (0, h - 98), (w, h), (18, 24, 38), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    # Header text
    model_title = (
        "Model Utama: MediaPipe Hands + MLP"
        if active_model == "mediapipe_mlp"
        else "Model Pembanding: MobileNetV3-Small (ROI)"
    )
    cv2.putText(canvas, "ASL Alphabet Translator", (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, model_title, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (147, 197, 253), 1, cv2.LINE_AA)

    perf_txt = f"FPS: {fps:4.1f} | {pred.latency_ms:4.1f} ms | Selfie: {'ON' if flip_input else 'OFF'}"
    cv2.putText(canvas, perf_txt, (max(320, w - 375), 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (167, 243, 208), 1, cv2.LINE_AA)

    # Main predicted letter
    lbl_color = (160, 174, 192) if pred.label == "nothing" else (74, 222, 128)
    cv2.putText(canvas, "PREDIKSI:", (28, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, pred.label, (28, 152), cv2.FONT_HERSHEY_SIMPLEX, 1.85, lbl_color, 3, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Conf: {pred.confidence*100:5.1f}%",
        (28, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 236, 245),
        1,
        cv2.LINE_AA,
    )

    # Stability progress bar
    cv2.putText(
        canvas,
        f"Stabilisasi ({stab_state.streak}/{stab_state.required_frames} frame):",
        (28, 206),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (180, 190, 210),
        1,
        cv2.LINE_AA,
    )
    bar_x, bar_y, bar_w, bar_h = 28, 214, 224, 14
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 65, 81), -1)
    fill_w = int(bar_w * stab_state.progress)
    if fill_w > 0:
        bar_col = (34, 197, 94) if stab_state.progress >= 1.0 else (59, 130, 246)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)

    # Top-3 predictions
    cv2.putText(canvas, "Top-3 Kandidat:", (28, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 190, 210), 1, cv2.LINE_AA)
    for idx, (c_lbl, c_prob) in enumerate(pred.top3[:3]):
        y_row = 268 + idx * 18
        cv2.putText(
            canvas,
            f"{idx+1}. {c_lbl:<7s} {c_prob*100:5.1f}%",
            (28, y_row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (220, 228, 240),
            1,
            cv2.LINE_AA,
        )

    # ROI guide box for MobileNetV3-Small
    if active_model == "mobilenet" and roi_box is not None:
        x1, y1, x2, y2 = roi_box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 185, 129), 2)
        cv2.putText(
            canvas,
            "Posisikan tangan di dalam kotak ROI",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (167, 243, 208),
            1,
            cv2.LINE_AA,
        )

    # Bottom composed text area
    cv2.putText(canvas, "TEKS HASIL:", (16, h - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (147, 197, 253), 1, cv2.LINE_AA)
    display_text = stab_state.text[-45:] if stab_state.text else "(tunjukkan isyarat huruf ASL...)"
    txt_col = (255, 255, 255) if stab_state.text else (130, 140, 160)
    cv2.putText(canvas, display_text + ("_" if stab_state.text else ""), (16, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.92, txt_col, 2, cv2.LINE_AA)

    help_bar = "[M] Ganti Model  |  [F] Flip Tangan  |  [C] Hapus Teks  |  [+/-] Frame N  |  [Q] Keluar"
    cv2.putText(canvas, help_bar, (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 180, 200), 1, cv2.LINE_AA)

    return canvas


def run_single_image(image_path: Path) -> None:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        print(f"Error: Cannot read image at {image_path}")
        sys.exit(1)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    engine = ASLTranslatorEngine(running_mode="IMAGE")

    print(f"\n=== Prediction for: {image_path} ===")
    if engine.has_mlp:
        r_mlp = engine.predict_mlp_rgb(rgb)
        print(
            f"MediaPipe Hands + MLP : {r_mlp.label} ({r_mlp.confidence*100:.2f}%) | "
            f"detected={r_mlp.hand_detected} | {r_mlp.latency_ms:.2f} ms | top3={[(l, round(p, 3)) for l, p in r_mlp.top3]}"
        )
    if engine.has_mobilenet:
        r_mob = engine.predict_mobilenet_rgb(rgb)
        print(
            f"MobileNetV3-Small     : {r_mob.label} ({r_mob.confidence*100:.2f}%) | "
            f"{r_mob.latency_ms:.2f} ms | top3={[(l, round(p, 3)) for l, p in r_mob.top3]}"
        )
    engine.close()


def run_webcam(camera_idx: int, initial_model: str, frames_n: int, tau: Optional[float]) -> None:
    engine = ASLTranslatorEngine(running_mode="VIDEO")
    if not engine.has_mlp and not engine.has_mobilenet:
        print("Error: No trained models found in models/. Run training first.")
        sys.exit(1)

    active_model = initial_model
    if active_model == "mediapipe_mlp" and not engine.has_mlp:
        active_model = "mobilenet"
    if active_model == "mobilenet" and not engine.has_mobilenet:
        active_model = "mediapipe_mlp"

    effective_tau = tau if tau is not None else engine.recommended_tau(active_model)
    stabilizer = PredictionStabilizer(required_frames=frames_n, confidence_threshold=effective_tau)

    cap, used_idx, used_backend = open_camera_robust(camera_idx)
    if cap is None:
        print(
            "Error: Tidak dapat membuka kamera (indeks 0..3).\n"
            "Pastikan iVCam / webcam aktif dan tidak sedang dikunci aplikasi lain."
        )
        engine.close()
        sys.exit(1)

    # Preview is mirrored naturally (selfie view). In the Kaggle ASL Alphabet dataset,
    # images were recorded in selfie orientation (thumb points right for letter 'L',
    # MediaPipe handedness ~93% "Right"), so flip_model_input=True matches a right-handed user
    # out of the box. Press [F] to toggle for left-hand / unmirrored camera input.
    flip_model_input = True
    fps_smooth = 0.0
    prev_time = time.perf_counter()
    start_time = prev_time
    consecutive_failures = 0

    win_name = "ASL Alphabet Translator (USU Computer Vision)"
    print(
        f"Webcam aktif! camera_idx={used_idx} ({used_backend}) | model={active_model} | "
        f"N={frames_n} | tau={effective_tau:.2f}"
    )
    print("Tekan M ganti model, F flip tangan kiri/kanan, C hapus teks, Q keluar.")

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                consecutive_failures += 1
                if consecutive_failures > 40:
                    print("Kamera terputus terlalu lama. Menutup aplikasi.")
                    break
                time.sleep(0.03)
                continue
            consecutive_failures = 0

            # Scale display cleanly to >= 900px width so HUD never overlaps on 640x480 iVCam
            rh, rw = raw_frame.shape[:2]
            if rw < 900:
                scale = 960.0 / rw
                raw_frame = cv2.resize(raw_frame, (960, int(rh * scale)), interpolation=cv2.INTER_LINEAR)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_time, 1e-6)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            prev_time = now
            ts_ms = int((now - start_time) * 1000)

            display = cv2.flip(raw_frame, 1)
            h, w = display.shape[:2]
            roi_box = get_roi_box(w, h)

            if active_model == "mediapipe_mlp":
                model_bgr = display if flip_model_input else raw_frame
                model_rgb = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2RGB)
                pred = engine.predict_mlp_rgb(model_rgb, timestamp_ms=ts_ms)
                if pred.hand_detected and pred.landmarks_2d is not None:
                    draw_hand_skeleton(display, pred.landmarks_2d, mirror_x=(not flip_model_input))
            else:
                x1, y1, x2, y2 = roi_box
                roi_display = display[y1:y2, x1:x2]
                roi_for_model = roi_display if flip_model_input else cv2.flip(roi_display, 1)
                roi_rgb = cv2.cvtColor(roi_for_model, cv2.COLOR_BGR2RGB)
                pred = engine.predict_mobilenet_rgb(roi_rgb)

            stab_state = stabilizer.update(pred.label, pred.confidence)
            canvas = draw_hud(display, active_model, pred, stab_state, fps_smooth, flip_model_input, roi_box)

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("m"), ord("M")):
                if active_model == "mediapipe_mlp" and engine.has_mobilenet:
                    active_model = "mobilenet"
                elif active_model == "mobilenet" and engine.has_mlp:
                    active_model = "mediapipe_mlp"
                if tau is None:
                    stabilizer.confidence_threshold = engine.recommended_tau(active_model)
            elif key in (ord("f"), ord("F")):
                flip_model_input = not flip_model_input
            elif key in (ord("c"), ord("C")):
                stabilizer.clear_text()
            elif key == 8:  # Backspace
                stabilizer.backspace()
            elif key == 32:  # Space
                stabilizer.add_space()
            elif key in (ord("+"), ord("=")):
                stabilizer.required_frames = min(30, stabilizer.required_frames + 1)
            elif key in (ord("-"), ord("_")):
                stabilizer.required_frames = max(2, stabilizer.required_frames - 1)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time ASL Alphabet Translator (OpenCV)")
    parser.add_argument("--model", choices=["mediapipe_mlp", "mobilenet"], default="mediapipe_mlp")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=8, help="Consecutive frames N to commit a letter")
    parser.add_argument("--tau", type=float, default=None, help="Confidence threshold (default: calibrated from val)")
    parser.add_argument("--image", type=Path, default=None, help="Run single-image inference instead of webcam")
    args = parser.parse_args()

    if args.image is not None:
        run_single_image(args.image)
    else:
        run_webcam(args.camera, args.model, args.frames, args.tau)


if __name__ == "__main__":
    main()
