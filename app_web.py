"""Lightweight Web Application for ASL Alphabet Translator.

Supports:
1. Server-side OpenCV Camera Stream (works natively with e2eSoft iVCam, DroidCam, OBS, USB webcams!)
2. Browser WebRTC Webcam with explicit Camera Selector dropdown
3. Image Upload (side-by-side comparison of MediaPipe+MLP vs MobileNetV3-Small)
4. Evaluation Metrics & Charts Dashboard

Usage:
    python app_web.py
Then open http://localhost:8000 in your browser.
"""

import base64
import json
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from src.config import RESULTS_DIR
from src.inference import ASLTranslatorEngine
from src.landmarks import draw_hand_skeleton
from src.stabilizer import PredictionStabilizer

app = FastAPI(title="ASL Alphabet Translator — MediaPipe+MLP vs MobileNetV3-Small")

_ENGINE: Optional[ASLTranslatorEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_engine() -> ASLTranslatorEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ASLTranslatorEngine(running_mode="IMAGE")
    return _ENGINE


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image data")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def serialize_pred(pred) -> dict:
    return {
        "model": pred.model_name,
        "label": pred.label,
        "confidence": round(float(pred.confidence), 4),
        "top3": [{"label": l, "prob": round(float(p), 4)} for l, p in pred.top3],
        "hand_detected": bool(pred.hand_detected),
        "handedness": pred.handedness,
        "landmarks_2d": pred.landmarks_2d.tolist() if pred.landmarks_2d is not None else None,
        "latency_ms": round(float(pred.latency_ms), 2),
    }


class ServerCameraManager:
    """Reads local/virtual camera (e.g., e2eSoft iVCam) via OpenCV DirectShow and streams MJPEG."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._jpeg: Optional[bytes] = None
        self.camera_index: int = 0
        self.active_model: str = "mediapipe_mlp"
        self.flip_input: bool = True
        self.stabilizer = PredictionStabilizer(required_frames=6, confidence_threshold=0.65)
        self.last_state: dict = {
            "running": False,
            "error": None,
            "label": "—",
            "confidence": 0.0,
            "top3": [],
            "hand_detected": False,
            "latency_ms": 0.0,
            "fps": 0.0,
            "progress": 0.0,
            "streak": 0,
            "required_frames": 6,
            "text": "",
        }

    def start(self, camera_index: int = 0) -> dict:
        with self._lock:
            if self._running:
                return {"ok": True, "camera_index": self.camera_index}
            self.camera_index = int(camera_index)
            self._running = True
            self.last_state["error"] = None
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        # Wait briefly to see if camera opened cleanly
        for _ in range(30):
            if self._jpeg is not None or self.last_state.get("error"):
                break
            time.sleep(0.1)
        if self.last_state.get("error"):
            return {"ok": False, "error": self.last_state["error"]}
        return {"ok": True, "camera_index": self.camera_index}

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            self._jpeg = None
            self.last_state["running"] = False

    def configure(
        self,
        model: Optional[str] = None,
        flip: Optional[bool] = None,
        required_frames: Optional[int] = None,
        tau: Optional[float] = None,
        action: Optional[str] = None,
    ) -> dict:
        with self._lock:
            if model in ("mediapipe_mlp", "mobilenet"):
                self.active_model = model
            if flip is not None:
                self.flip_input = bool(flip)
            if required_frames is not None:
                self.stabilizer.required_frames = max(2, min(25, int(required_frames)))
            if tau is not None:
                self.stabilizer.confidence_threshold = max(0.3, min(0.99, float(tau)))
            if action == "clear":
                self.stabilizer.clear_text()
            elif action == "space":
                self.stabilizer.add_space()
            elif action == "backspace":
                self.stabilizer.backspace()
            self.last_state["text"] = self.stabilizer.text
            self.last_state["required_frames"] = self.stabilizer.required_frames
            return dict(self.last_state)

    def get_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def get_state(self) -> dict:
        with self._lock:
            return dict(self.last_state)

    def _open_cap(self) -> Optional[cv2.VideoCapture]:
        candidates = [self.camera_index] + [i for i in range(4) if i != self.camera_index]
        for idx in candidates:
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                for _ in range(5):
                    ok, f = cap.read()
                    if ok and f is not None and f.size > 0:
                        self.camera_index = idx
                        return cap
                    time.sleep(0.05)
                cap.release()
        return None

    def _loop(self) -> None:
        cap = self._open_cap()
        if cap is None:
            with self._lock:
                self._running = False
                self.last_state["running"] = False
                self.last_state["error"] = (
                    "Tidak ada kamera OpenCV yang bisa dibuka (indeks 0..3). "
                    "Pastikan aplikasi iVCam PC aktif dan terhubung ke HP, lalu coba lagi."
                )
            return

        eng = get_engine()
        fps_smooth = 0.0
        prev_t = time.perf_counter()

        with self._lock:
            self.last_state["running"] = True
            self.last_state["error"] = None

        try:
            while self._running:
                ok, raw = cap.read()
                if not ok or raw is None:
                    time.sleep(0.03)
                    continue

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_t, 1e-6)
                fps_smooth = inst_fps if fps_smooth == 0 else (0.85 * fps_smooth + 0.15 * inst_fps)
                prev_t = now

                display = cv2.flip(raw, 1)
                h, w = display.shape[:2]
                side = int(min(h, w) * 0.62)
                x1 = (w - side) // 2
                y1 = (h - side) // 2
                x2, y2 = x1 + side, y1 + side

                with self._lock:
                    model_name = self.active_model
                    flip_inp = self.flip_input

                with _ENGINE_LOCK:
                    if model_name == "mobilenet" and eng.has_mobilenet:
                        roi_disp = display[y1:y2, x1:x2]
                        roi_for_model = roi_disp if flip_inp else cv2.flip(roi_disp, 1)
                        pred = eng.predict_mobilenet_rgb(cv2.cvtColor(roi_for_model, cv2.COLOR_BGR2RGB))
                        cv2.rectangle(display, (x1, y1), (x2, y2), (16, 185, 129), 3)
                        cv2.putText(
                            display,
                            "Posisikan tangan di kotak ROI",
                            (x1, max(24, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (167, 243, 208),
                            2,
                            cv2.LINE_AA,
                        )
                    else:
                        model_bgr = display if flip_inp else raw
                        pred = eng.predict_mlp_rgb(cv2.cvtColor(model_bgr, cv2.COLOR_BGR2RGB))
                        if pred.hand_detected and pred.landmarks_2d is not None:
                            draw_hand_skeleton(display, pred.landmarks_2d, mirror_x=(not flip_inp))

                with self._lock:
                    stab_st = self.stabilizer.update(pred.label, pred.confidence)
                    ok_enc, buf = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_enc:
                        self._jpeg = buf.tobytes()
                    self.last_state = {
                        "running": True,
                        "error": None,
                        "camera_index": self.camera_index,
                        "model": pred.model_name,
                        "label": pred.label,
                        "confidence": round(float(pred.confidence), 4),
                        "top3": [{"label": l, "prob": round(float(p), 4)} for l, p in pred.top3],
                        "hand_detected": bool(pred.hand_detected),
                        "latency_ms": round(float(pred.latency_ms), 2),
                        "fps": round(fps_smooth, 1),
                        "progress": round(float(stab_st.progress), 3),
                        "streak": stab_st.streak,
                        "required_frames": stab_st.required_frames,
                        "text": stab_st.text,
                    }
        finally:
            cap.release()
            with self._lock:
                self._running = False
                self.last_state["running"] = False


_SERVER_CAM = ServerCameraManager()


@app.on_event("startup")
def _startup() -> None:
    get_engine()


@app.on_event("shutdown")
def _shutdown() -> None:
    global _ENGINE
    _SERVER_CAM.stop()
    if _ENGINE is not None:
        _ENGINE.close()
        _ENGINE = None


@app.get("/api/status")
def api_status():
    eng = get_engine()
    summary_path = RESULTS_DIR / "evaluation_summary.json"
    eval_summary = None
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)
    return {
        "has_mlp": eng.has_mlp,
        "has_mobilenet": eng.has_mobilenet,
        "device": str(eng.device),
        "recommended_tau_mlp": eng.recommended_tau("mediapipe_mlp"),
        "recommended_tau_mobilenet": eng.recommended_tau("mobilenet"),
        "evaluation": eval_summary,
    }


@app.post("/api/server_cam/start")
def api_server_cam_start(payload: dict = None):
    idx = int((payload or {}).get("camera_index", 0))
    return JSONResponse(_SERVER_CAM.start(camera_index=idx))


@app.post("/api/server_cam/stop")
def api_server_cam_stop():
    _SERVER_CAM.stop()
    return JSONResponse({"ok": True})


@app.post("/api/server_cam/config")
def api_server_cam_config(payload: dict):
    st = _SERVER_CAM.configure(
        model=payload.get("model"),
        flip=payload.get("flip"),
        required_frames=payload.get("required_frames"),
        tau=payload.get("tau"),
        action=payload.get("action"),
    )
    return JSONResponse(st)


@app.get("/api/server_cam/state")
def api_server_cam_state():
    return JSONResponse(_SERVER_CAM.get_state())


@app.get("/api/server_cam/stream")
def api_server_cam_stream():
    def gen():
        while _SERVER_CAM.get_state().get("running"):
            jpg = _SERVER_CAM.get_jpeg()
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    model: str = Form("mediapipe_mlp"),
    flip: bool = Form(False),
):
    raw = await file.read()
    try:
        rgb = decode_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if flip:
        rgb = cv2.flip(rgb, 1)

    eng = get_engine()
    with _ENGINE_LOCK:
        if model == "both":
            out = {}
            if eng.has_mlp:
                out["mediapipe_mlp"] = serialize_pred(eng.predict_mlp_rgb(rgb))
            if eng.has_mobilenet:
                out["mobilenet"] = serialize_pred(eng.predict_mobilenet_rgb(rgb))
            return JSONResponse(out)
        elif model == "mobilenet":
            if not eng.has_mobilenet:
                raise HTTPException(status_code=503, detail="MobileNetV3-Small model not loaded")
            return JSONResponse(serialize_pred(eng.predict_mobilenet_rgb(rgb)))
        else:
            if not eng.has_mlp:
                raise HTTPException(status_code=503, detail="MediaPipe + MLP model not loaded")
            return JSONResponse(serialize_pred(eng.predict_mlp_rgb(rgb)))


@app.post("/api/predict_frame")
async def api_predict_frame(payload: dict):
    img_b64 = payload.get("image", "")
    model = payload.get("model", "mediapipe_mlp")
    flip = bool(payload.get("flip", False))

    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(img_b64)
        rgb = decode_image_bytes(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image frame")

    if flip:
        rgb = cv2.flip(rgb, 1)

    eng = get_engine()
    with _ENGINE_LOCK:
        if model == "mobilenet":
            h, w = rgb.shape[:2]
            side = int(min(h, w) * 0.65)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            roi = rgb[y1 : y1 + side, x1 : x1 + side]
            return JSONResponse(serialize_pred(eng.predict_mobilenet_rgb(roi)))
        else:
            return JSONResponse(serialize_pred(eng.predict_mlp_rgb(rgb)))


@app.get("/results/{filename}")
def get_result_file(filename: str):
    safe_path = (RESULTS_DIR / Path(filename).name).resolve()
    if not str(safe_path).startswith(str(RESULTS_DIR.resolve())) or not safe_path.exists():
        raise HTTPException(status_code=404, detail="Result file not found")
    return FileResponse(safe_path)


HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ASL Alphabet Translator — MediaPipe+MLP vs MobileNetV3</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --border: #1f2937;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --blue: #3b82f6;
      --green: #10b981;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); min-height: 100vh; }
    header {
      padding: 16px 24px;
      border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      background: #0f172a;
    }
    header h1 { margin: 0; font-size: 1.2rem; }
    header p { margin: 2px 0 0; font-size: 0.82rem; color: var(--muted); }
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      background: #1e293b; color: var(--text); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.88rem;
    }
    .tab-btn.active { background: var(--blue); border-color: var(--blue); font-weight: 600; }
    main { max-width: 1180px; margin: 20px auto; padding: 0 16px 40px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }
    .video-wrap {
      position: relative; width: 100%; aspect-ratio: 4/3; background: #020617;
      border-radius: 10px; overflow: hidden; border: 1px solid var(--border);
      display: flex; align-items: center; justify-content: center;
    }
    video, canvas.overlay, img.server-stream {
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain;
    }
    video.mirrored { transform: scaleX(-1); }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
    button.btn {
      background: var(--blue); color: white; border: none; padding: 9px 14px;
      border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.86rem;
    }
    button.btn.secondary { background: #1f2937; border: 1px solid #374151; }
    button.btn.danger { background: #dc2626; }
    button.btn.green { background: var(--green); }
    select, input[type="range"] {
      background: #1f2937; color: var(--text); border: 1px solid #374151;
      border-radius: 8px; padding: 7px 10px; font-size: 0.86rem;
    }
    .big-letter {
      font-size: 4.2rem; font-weight: 800; line-height: 1; color: var(--green);
      margin: 6px 0;
    }
    .big-letter.nothing { color: var(--muted); font-size: 2.4rem; padding: 14px 0; }
    .bar-bg { height: 10px; background: #1f2937; border-radius: 99px; overflow: hidden; margin: 6px 0 12px; }
    .bar-fill { height: 100%; background: var(--blue); width: 0%; transition: width 0.08s linear; }
    .text-output {
      margin-top: 14px; padding: 14px; background: #020617; border: 1px solid #334155;
      border-radius: 10px; font-size: 1.55rem; font-weight: 700; letter-spacing: 2px;
      min-height: 60px; word-break: break-all;
    }
    .top3-row { display: flex; justify-content: space-between; font-size: 0.88rem; padding: 4px 0; border-bottom: 1px solid #1f2937; }
    .upload-zone {
      border: 2px dashed #334155; border-radius: 12px; padding: 28px; text-align: center;
      cursor: pointer; background: #0f172a;
    }
    .upload-zone:hover { border-color: var(--blue); }
    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .metric-box { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .metric-box .label { font-size: 0.8rem; color: var(--muted); }
    .metric-box .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
    .chart-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
    @media (max-width: 860px) { .chart-grid { grid-template-columns: 1fr; } }
    .chart-grid img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: white; }
    .muted { color: var(--muted); font-size: 0.84rem; }
  </style>
</head>
<body>
<header>
  <div>
    <h1>Sign Language Alphabet Translator (ASL)</h1>
    <p>Perbandingan MediaPipe Hands + MLP vs MobileNetV3-Small — Proyek Computer Vision USU</p>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('webcam', this)">Webcam Real-Time</button>
    <button class="tab-btn" onclick="switchTab('upload', this)">Uji Gambar (Side-by-Side)</button>
    <button class="tab-btn" onclick="switchTab('results', this)">Hasil Evaluasi & Grafik</button>
  </div>
</header>

<main>
  <!-- TAB 1: WEBCAM -->
  <section id="tab-webcam" class="panel active">
    <div class="grid">
      <div class="card">
        <div class="video-wrap">
          <span id="camPlaceholder" class="muted">Klik "Mulai Kamera iVCam / OpenCV" (rekomendasi) atau "Webcam Browser"</span>
          <img id="serverStream" class="server-stream" style="display:none;" />
          <video id="webcam" class="mirrored" autoplay playsinline muted style="display:none;"></video>
          <canvas id="overlay" class="overlay" style="display:none;"></canvas>
        </div>

        <div class="controls">
          <button id="btnStartServer" class="btn green" onclick="startServerCam()">Mulai Kamera iVCam / OpenCV</button>
          <button id="btnStartBrowser" class="btn secondary" onclick="startBrowserCam()">Webcam Browser</button>
          <button id="btnStop" class="btn danger" onclick="stopAllCams()" style="display:none;">Berhenti</button>
          <select id="browserCamSelect" style="display:none;"></select>
        </div>

        <div class="controls">
          <select id="modelSelect" onchange="syncConfig()">
            <option value="mediapipe_mlp">Model Utama: MediaPipe Hands + MLP</option>
            <option value="mobilenet">Model Pembanding: MobileNetV3-Small (ROI)</option>
          </select>
          <label class="muted"><input type="checkbox" id="flipInput" checked onchange="syncConfig()" /> Mode Selfie / Tangan Kanan (uncheck: Tangan Kiri)</label>
        </div>

        <div class="controls">
          <span class="muted">Frame stabil (N): <b id="nVal">6</b></span>
          <input type="range" id="nRange" min="2" max="15" value="6" oninput="document.getElementById('nVal').textContent=this.value; syncConfig();" />
          <span class="muted">Confidence (τ): <b id="tauVal">0.65</b></span>
          <input type="range" id="tauRange" min="0.4" max="0.95" step="0.05" value="0.65" oninput="document.getElementById('tauVal').textContent=parseFloat(this.value).toFixed(2); syncConfig();" />
        </div>

        <div class="text-output" id="wordOutput"><span class="muted" style="font-size:1rem;font-weight:400;letter-spacing:0;">Hasil penyusunan kata muncul di sini...</span></div>
        <div class="controls">
          <button class="btn secondary" onclick="textAction('space')">+ Spasi</button>
          <button class="btn secondary" onclick="textAction('backspace')">⌫ Hapus 1 Huruf</button>
          <button class="btn secondary" onclick="textAction('clear')">🗑 Bersihkan Teks</button>
        </div>
      </div>

      <div class="card">
        <div class="muted">PREDIKSI SAAT INI</div>
        <div id="predLabel" class="big-letter nothing">—</div>
        <div id="predMeta" class="muted">Menunggu kamera...</div>

        <div style="margin-top:14px;" class="muted">PROGRES STABILISASI</div>
        <div class="bar-bg"><div id="stabBar" class="bar-fill"></div></div>

        <div style="margin-top:14px;" class="muted">TOP-3 PROBABILITAS</div>
        <div id="top3Box" style="margin-top:6px;"></div>

        <div style="margin-top:18px; padding-top:12px; border-top:1px solid var(--border);" class="muted">
          <b>Tips pengguna iVCam / kamera virtual:</b><br/>
          • Gunakan tombol hijau <b>Mulai Kamera iVCam / OpenCV</b> — membaca <code>e2eSoft iVCam</code> langsung lewat DirectShow tanpa terblokir browser.<br/>
          • Pastikan aplikasi iVCam di HP sudah tersambung ke iVCam PC (tidak lagi layar tunggu).<br/>
          • Turunkan tangan (<code>nothing</code>) sejenak untuk mengetik huruf kembar (mis. <b>L-L</b>).
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: IMAGE UPLOAD -->
  <section id="tab-upload" class="panel">
    <div class="grid">
      <div class="card">
        <div class="upload-zone" onclick="document.getElementById('fileInput').click()">
          <p style="margin:0;font-size:1rem;font-weight:600;">Klik atau pilih gambar isyarat tangan (.jpg / .png)</p>
          <p class="muted" style="margin:6px 0 0;">Kedua model (MediaPipe+MLP & MobileNetV3-Small) akan memprediksi sekaligus</p>
          <input type="file" id="fileInput" accept="image/*" style="display:none;" onchange="handleUpload(event)" />
        </div>
        <div style="margin-top:14px; text-align:center;">
          <img id="previewImg" style="max-width:100%; max-height:360px; border-radius:10px; display:none; border:1px solid var(--border);" />
        </div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Perbandingan Prediksi</h3>
        <div id="uploadResult" class="muted">Belum ada gambar yang diuji.</div>
      </div>
    </div>
  </section>

  <!-- TAB 3: EVALUATION RESULTS -->
  <section id="tab-results" class="panel">
    <div id="evalMetrics" class="metrics-grid"></div>
    <div class="chart-grid">
      <img src="/results/model_comparison_summary.png" alt="Ringkasan Perbandingan Model" onerror="this.style.display='none'" />
      <img src="/results/training_curves.png" alt="Kurva Pelatihan" onerror="this.style.display='none'" />
      <img src="/results/f1_per_class_comparison.png" alt="Perbandingan F1 per Kelas" onerror="this.style.display='none'" />
      <img src="/results/confusion_matrix_mlp_detected.png" alt="Confusion Matrix MediaPipe+MLP (Detected Subset)" onerror="this.style.display='none'" />
      <img src="/results/confusion_matrix_mlp_e2e.png" alt="Confusion Matrix MediaPipe+MLP (End-to-End)" onerror="this.style.display='none'" />
      <img src="/results/confusion_matrix_mobilenet_e2e.png" alt="Confusion Matrix MobileNetV3 (End-to-End)" onerror="this.style.display='none'" />
    </div>
  </section>
</main>

<script>
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],[0,17]
];

let mode = null; // 'server' | 'browser' | null
let stream = null;
let serverPollTimer = null;
let busy = false;
let capCanvas = document.createElement('canvas');
let composedText = "";
let candidate = null;
let streak = 0;
let lastCommitted = null;

function switchTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

function renderText(txt) {
  const el = document.getElementById('wordOutput');
  if (!txt) {
    el.innerHTML = '<span class="muted" style="font-size:1rem;font-weight:400;letter-spacing:0;">Hasil penyusunan kata muncul di sini...</span>';
  } else {
    el.textContent = txt + "_";
  }
}

async function textAction(act) {
  if (mode === 'server') {
    const resp = await fetch('/api/server_cam/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: act })
    });
    if (resp.ok) {
      const st = await resp.json();
      renderText(st.text);
    }
  } else {
    if (act === 'space') composedText += " ";
    else if (act === 'backspace') composedText = composedText.slice(0, -1);
    else if (act === 'clear') { composedText = ""; lastCommitted = null; }
    renderText(composedText);
  }
}

async function syncConfig() {
  candidate = null; streak = 0;
  if (mode === 'server') {
    await fetch('/api/server_cam/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: document.getElementById('modelSelect').value,
        flip: document.getElementById('flipInput').checked,
        required_frames: parseInt(document.getElementById('nRange').value, 10),
        tau: parseFloat(document.getElementById('tauRange').value)
      })
    });
  }
}

function updatePredUI(data, progressPct) {
  const lblEl = document.getElementById('predLabel');
  lblEl.textContent = data.label || '—';
  lblEl.className = 'big-letter' + (data.label === 'nothing' || data.label === '—' ? ' nothing' : '');
  const fpsTxt = data.fps ? ` | ${data.fps} FPS` : '';
  document.getElementById('predMeta').textContent =
    `Confidence: ${((data.confidence || 0) * 100).toFixed(1)}% | Latency: ${data.latency_ms || 0} ms${fpsTxt}`;
  document.getElementById('stabBar').style.width = `${Math.min(100, progressPct)}%`;
  if (data.top3) {
    document.getElementById('top3Box').innerHTML = data.top3
      .map((t, i) => `<div class="top3-row"><span>${i+1}. <b>${t.label}</b></span><span>${(t.prob*100).toFixed(1)}%</span></div>`)
      .join('');
  }
}

async function startServerCam() {
  await stopAllCams();
  document.getElementById('predMeta').textContent = 'Menghubungkan ke kamera iVCam / OpenCV...';
  const resp = await fetch('/api/server_cam/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ camera_index: 0 })
  });
  const res = await resp.json();
  if (!res.ok) {
    alert(res.error || 'Gagal membuka kamera OpenCV.');
    document.getElementById('predMeta').textContent = 'Gagal membuka kamera.';
    return;
  }
  mode = 'server';
  await syncConfig();
  document.getElementById('camPlaceholder').style.display = 'none';
  const img = document.getElementById('serverStream');
  img.src = '/api/server_cam/stream?t=' + Date.now();
  img.style.display = 'block';
  document.getElementById('btnStartServer').style.display = 'none';
  document.getElementById('btnStartBrowser').style.display = 'none';
  document.getElementById('btnStop').style.display = 'inline-block';

  serverPollTimer = setInterval(async () => {
    if (mode !== 'server') return;
    try {
      const r = await fetch('/api/server_cam/state');
      if (r.ok) {
        const st = await r.json();
        updatePredUI(st, (st.progress || 0) * 100);
        renderText(st.text);
      }
    } catch (e) {}
  }, 150);
}

async function startBrowserCam() {
  await stopAllCams();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('Browser tidak mendukung webcam API. Gunakan tombol hijau "Mulai Kamera iVCam / OpenCV".');
    return;
  }
  try {
    const sel = document.getElementById('browserCamSelect');
    const devId = sel.value;
    const constraints = devId
      ? { video: { deviceId: { exact: devId } }, audio: false }
      : { video: true, audio: false };
    stream = await navigator.mediaDevices.getUserMedia(constraints);

    // Populate camera list so user can switch to e2eSoft iVCam if multiple cameras exist
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter(d => d.kind === 'videoinput');
    if (cams.length > 0) {
      sel.innerHTML = cams.map((c, idx) => `<option value="${c.deviceId}">${c.label || 'Kamera ' + (idx+1)}</option>`).join('');
      const activeTrack = stream.getVideoTracks()[0];
      if (activeTrack && activeTrack.getSettings().deviceId) {
        sel.value = activeTrack.getSettings().deviceId;
      }
      sel.style.display = 'inline-block';
      sel.onchange = () => startBrowserCam();
    }

    mode = 'browser';
    document.getElementById('camPlaceholder').style.display = 'none';
    const vid = document.getElementById('webcam');
    vid.srcObject = stream;
    vid.style.display = 'block';
    document.getElementById('overlay').style.display = 'block';
    document.getElementById('btnStartServer').style.display = 'none';
    document.getElementById('btnStartBrowser').style.display = 'none';
    document.getElementById('btnStop').style.display = 'inline-block';
    loopBrowserWebcam();
  } catch (err) {
    alert('Webcam browser gagal (' + err.name + ': ' + err.message + ').\\n\\nSilakan klik tombol hijau "Mulai Kamera iVCam / OpenCV" sebagai gantinya!');
  }
}

async function stopAllCams() {
  if (mode === 'server') {
    if (serverPollTimer) { clearInterval(serverPollTimer); serverPollTimer = null; }
    await fetch('/api/server_cam/stop', { method: 'POST' }).catch(() => {});
    const img = document.getElementById('serverStream');
    img.src = '';
    img.style.display = 'none';
  }
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  mode = null;
  document.getElementById('webcam').style.display = 'none';
  document.getElementById('overlay').style.display = 'none';
  document.getElementById('camPlaceholder').style.display = 'inline';
  document.getElementById('btnStartServer').style.display = 'inline-block';
  document.getElementById('btnStartBrowser').style.display = 'inline-block';
  document.getElementById('btnStop').style.display = 'none';
}

function updateBrowserStabilizer(label, conf) {
  const N = parseInt(document.getElementById('nRange').value, 10);
  const tau = parseFloat(document.getElementById('tauRange').value);
  if (conf < tau) { candidate = null; streak = 0; return 0; }
  if (label === candidate) streak++;
  else { candidate = label; streak = 1; }
  const pct = Math.min(100, (streak / N) * 100);
  if (streak >= N) {
    if (label === 'nothing') lastCommitted = null;
    else if (label !== lastCommitted) {
      if (label === 'space') composedText += " ";
      else if (label === 'del') composedText = composedText.slice(0, -1);
      else composedText += label;
      lastCommitted = label;
      renderText(composedText);
    }
  }
  return pct;
}

function drawBrowserOverlay(data) {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('overlay');
  canvas.width = video.clientWidth || 640;
  canvas.height = video.clientHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const model = document.getElementById('modelSelect').value;
  const flipInput = document.getElementById('flipInput').checked;
  if (model === 'mobilenet') {
    const side = Math.min(canvas.width, canvas.height) * 0.65;
    const x1 = (canvas.width - side) / 2;
    const y1 = (canvas.height - side) / 2;
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, side, side);
  } else if (data && data.landmarks_2d) {
    const pts = data.landmarks_2d.map(([x, y]) => [
      (flipInput ? x : (1.0 - x)) * canvas.width,
      y * canvas.height
    ]);
    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth = 2.5;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath(); ctx.moveTo(pts[a][0], pts[a][1]); ctx.lineTo(pts[b][0], pts[b][1]); ctx.stroke();
    }
    pts.forEach(([px, py], i) => {
      ctx.beginPath(); ctx.arc(px, py, i === 0 ? 5.5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#facc15' : '#ffffff'; ctx.fill();
    });
  }
}

async function loopBrowserWebcam() {
  if (mode !== 'browser') return;
  const video = document.getElementById('webcam');
  if (video.readyState >= 2 && !busy) {
    busy = true;
    try {
      capCanvas.width = 480;
      capCanvas.height = Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * 480) || 360;
      capCanvas.getContext('2d').drawImage(video, 0, 0, capCanvas.width, capCanvas.height);
      const b64 = capCanvas.toDataURL('image/jpeg', 0.8);
      const resp = await fetch('/api/predict_frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: b64,
          model: document.getElementById('modelSelect').value,
          flip: document.getElementById('flipInput').checked
        })
      });
      if (resp.ok) {
        const data = await resp.json();
        const pct = updateBrowserStabilizer(data.label, data.confidence);
        updatePredUI(data, pct);
        drawBrowserOverlay(data);
      }
    } catch (e) {} finally { busy = false; }
  }
  setTimeout(loopBrowserWebcam, 110);
}

async function handleUpload(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const prev = document.getElementById('previewImg');
  prev.src = URL.createObjectURL(file);
  prev.style.display = 'inline-block';
  document.getElementById('uploadResult').textContent = 'Memproses gambar...';

  const fd = new FormData();
  fd.append('file', file);
  fd.append('model', 'both');
  const resp = await fetch('/api/predict', { method: 'POST', body: fd });
  const data = await resp.json();

  let html = '';
  if (data.mediapipe_mlp) {
    const r = data.mediapipe_mlp;
    html += `<div class="metric-box" style="margin-bottom:12px;">
      <div class="label">Model Utama: MediaPipe Hands + MLP</div>
      <div class="val" style="color:var(--blue);">${r.label} (${(r.confidence*100).toFixed(2)}%)</div>
      <div class="muted">Hand detected: ${r.hand_detected ? 'Ya' : 'Tidak'} | Latency: ${r.latency_ms} ms</div>
      <div class="muted" style="margin-top:6px;">Top-3: ${r.top3.map(t => `${t.label} ${(t.prob*100).toFixed(1)}%`).join(' • ')}</div>
    </div>`;
  }
  if (data.mobilenet) {
    const r = data.mobilenet;
    html += `<div class="metric-box">
      <div class="label">Model Pembanding: MobileNetV3-Small</div>
      <div class="val" style="color:var(--green);">${r.label} (${(r.confidence*100).toFixed(2)}%)</div>
      <div class="muted">Latency: ${r.latency_ms} ms</div>
      <div class="muted" style="margin-top:6px;">Top-3: ${r.top3.map(t => `${t.label} ${(t.prob*100).toFixed(1)}%`).join(' • ')}</div>
    </div>`;
  }
  document.getElementById('uploadResult').innerHTML = html;
}

async function loadStatus() {
  const resp = await fetch('/api/status');
  if (!resp.ok) return;
  const st = await resp.json();
  if (st.recommended_tau_mlp) {
    document.getElementById('tauRange').value = st.recommended_tau_mlp;
    document.getElementById('tauVal').textContent = st.recommended_tau_mlp.toFixed(2);
  }
  if (st.evaluation) {
    const s1 = st.evaluation.scenario1_end_to_end;
    const s2 = st.evaluation.scenario2_detected_subset;
    const s3 = st.evaluation.scenario3_efficiency;
    document.getElementById('evalMetrics').innerHTML = `
      <div class="metric-box"><div class="label">MediaPipe+MLP Macro F1 (E2E)</div><div class="val" style="color:var(--blue);">${(s1.mlp_best.macro_f1*100).toFixed(2)}%</div><div class="muted">Detected subset: ${(s2.mlp_best.macro_f1*100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="label">MobileNetV3 Macro F1 (E2E)</div><div class="val" style="color:var(--green);">${(s1.mobilenet.macro_f1*100).toFixed(2)}%</div><div class="muted">Detected subset: ${(s2.mobilenet.macro_f1*100).toFixed(2)}%</div></div>
      <div class="metric-box"><div class="label">CPU End-to-End Speed (MLP)</div><div class="val">${s3.mediapipe_mlp.end_to_end.mean_ms.toFixed(1)} ms</div><div class="muted">${s3.mediapipe_mlp.end_to_end.fps_equiv.toFixed(1)} FPS • ${s3.mediapipe_mlp.mlp_params.toLocaleString()} params</div></div>
      <div class="metric-box"><div class="label">CPU End-to-End Speed (MobileNetV3)</div><div class="val">${s3.mobilenetv3_small.end_to_end.mean_ms.toFixed(1)} ms</div><div class="muted">${s3.mobilenetv3_small.end_to_end.fps_equiv.toFixed(1)} FPS • ${(s3.mobilenetv3_small.total_params/1e6).toFixed(2)}M params</div></div>
    `;
  }
}
loadStatus();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=HTML_PAGE)


if __name__ == "__main__":
    print("Starting ASL Alphabet Translator Web App at http://localhost:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
