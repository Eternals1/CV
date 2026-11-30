"""Lightweight Web Application for ASL Alphabet Translator (FastAPI + Browser Webcam + Image Upload + Results Dashboard).

Usage:
    python app_web.py
Then open http://127.0.0.1:8000 in your browser.
"""

import base64
import json
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.config import RESULTS_DIR
from src.inference import ASLTranslatorEngine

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


@app.on_event("startup")
def _startup() -> None:
    get_engine()


@app.on_event("shutdown")
def _shutdown() -> None:
    global _ENGINE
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
            # Crop center-right ROI matching the guide box overlay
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
      position: relative; width: 100%; aspect-ratio: 16/10; background: #020617;
      border-radius: 10px; overflow: hidden; border: 1px solid var(--border);
    }
    video, canvas.overlay {
      position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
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
    <button class="tab-btn active" onclick="switchTab('webcam')">Webcam Real-Time</button>
    <button class="tab-btn" onclick="switchTab('upload')">Uji Gambar (Side-by-Side)</button>
    <button class="tab-btn" onclick="switchTab('results')">Hasil Evaluasi & Grafik</button>
  </div>
</header>

<main>
  <!-- TAB 1: WEBCAM -->
  <section id="tab-webcam" class="panel active">
    <div class="grid">
      <div class="card">
        <div class="video-wrap">
          <video id="webcam" class="mirrored" autoplay playsinline muted></video>
          <canvas id="overlay" class="overlay"></canvas>
        </div>
        <div class="controls">
          <button id="btnStart" class="btn green" onclick="startWebcam()">Mulai Webcam</button>
          <button id="btnStop" class="btn danger" onclick="stopWebcam()" style="display:none;">Berhenti</button>
          <select id="modelSelect" onchange="onModelChange()">
            <option value="mediapipe_mlp">Model Utama: MediaPipe Hands + MLP</option>
            <option value="mobilenet">Model Pembanding: MobileNetV3-Small (ROI)</option>
          </select>
          <label class="muted"><input type="checkbox" id="flipInput" checked /> Mode Selfie / Tangan Kanan (uncheck untuk Tangan Kiri)</label>
        </div>
        <div class="controls">
          <span class="muted">Frame stabil (N): <b id="nVal">6</b></span>
          <input type="range" id="nRange" min="2" max="15" value="6" oninput="document.getElementById('nVal').textContent=this.value" />
          <span class="muted">Confidence (τ): <b id="tauVal">0.70</b></span>
          <input type="range" id="tauRange" min="0.5" max="0.95" step="0.05" value="0.70" oninput="document.getElementById('tauVal').textContent=parseFloat(this.value).toFixed(2)" />
        </div>
        <div class="text-output" id="wordOutput"><span class="muted" style="font-size:1rem;font-weight:400;letter-spacing:0;">Hasil penyusunan kata muncul di sini...</span></div>
        <div class="controls">
          <button class="btn secondary" onclick="addSpace()">+ Spasi</button>
          <button class="btn secondary" onclick="doBackspace()">⌫ Hapus 1 Huruf</button>
          <button class="btn secondary" onclick="clearWord()">🗑 Bersihkan Teks</button>
        </div>
      </div>

      <div class="card">
        <div class="muted">PREDIKSI SAAT INI</div>
        <div id="predLabel" class="big-letter nothing">—</div>
        <div id="predMeta" class="muted">Menunggu webcam...</div>

        <div style="margin-top:14px;" class="muted">PROGRES STABILISASI</div>
        <div class="bar-bg"><div id="stabBar" class="bar-fill"></div></div>

        <div style="margin-top:14px;" class="muted">TOP-3 PROBABILITAS</div>
        <div id="top3Box" style="margin-top:6px;"></div>

        <div style="margin-top:18px; padding-top:12px; border-top:1px solid var(--border);" class="muted">
          <b>Tips penggunaan:</b><br/>
          • Tahan pose huruf stabil hingga bar biru penuh untuk menambahkan huruf.<br/>
          • Turunkan tangan (<code>nothing</code>) sejenak untuk mengetik huruf kembar (mis. <b>L-L</b> pada HELLO).<br/>
          • Jika tangan kiri/kanan terbalik terhadap dataset, centang <b>Flip Input</b>.<br/>
          • Untuk demo desktop super mulus (≥30 FPS), jalankan juga <code>run_webcam.bat</code>.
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

let stream = null;
let running = false;
let busy = false;
let capCanvas = document.createElement('canvas');
let composedText = "";
let candidate = null;
let streak = 0;
let lastCommitted = null;

function switchTab(name) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  event.target.classList.add('active');
}

function renderText() {
  const el = document.getElementById('wordOutput');
  if (!composedText) {
    el.innerHTML = '<span class="muted" style="font-size:1rem;font-weight:400;letter-spacing:0;">Hasil penyusunan kata muncul di sini...</span>';
  } else {
    el.textContent = composedText + "_";
  }
}
function addSpace() { composedText += " "; renderText(); }
function doBackspace() { composedText = composedText.slice(0, -1); renderText(); }
function clearWord() { composedText = ""; lastCommitted = null; renderText(); }
function onModelChange() { candidate = null; streak = 0; }

function updateStabilizer(label, conf) {
  const N = parseInt(document.getElementById('nRange').value, 10);
  const tau = parseFloat(document.getElementById('tauRange').value);

  if (conf < tau) {
    candidate = null; streak = 0;
    document.getElementById('stabBar').style.width = '0%';
    return;
  }
  if (label === candidate) streak++;
  else { candidate = label; streak = 1; }

  const pct = Math.min(100, (streak / N) * 100);
  document.getElementById('stabBar').style.width = pct + '%';

  if (streak >= N) {
    if (label === 'nothing') {
      lastCommitted = null;
    } else if (label !== lastCommitted) {
      if (label === 'space') composedText += " ";
      else if (label === 'del') composedText = composedText.slice(0, -1);
      else composedText += label;
      lastCommitted = label;
      renderText();
    }
  }
}

function drawOverlay(data) {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('overlay');
  canvas.width = video.clientWidth || 640;
  canvas.height = video.clientHeight || 400;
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
    ctx.fillStyle = '#a7f3d0';
    ctx.font = '14px Segoe UI';
    ctx.fillText('Posisikan tangan di dalam kotak ROI', x1, y1 - 8);
  } else if (data && data.landmarks_2d) {
    const pts = data.landmarks_2d.map(([x, y]) => [
      (flipInput ? x : (1.0 - x)) * canvas.width,
      y * canvas.height
    ]);
    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth = 2.5;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }
    pts.forEach(([px, py], i) => {
      ctx.beginPath();
      ctx.arc(px, py, i === 0 ? 5.5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#facc15' : '#ffffff';
      ctx.fill();
    });
  }
}

async function loopWebcam() {
  if (!running) return;
  const video = document.getElementById('webcam');
  if (video.readyState >= 2 && !busy) {
    busy = true;
    try {
      capCanvas.width = 480;
      capCanvas.height = Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * 480) || 300;
      const ctx = capCanvas.getContext('2d');
      ctx.drawImage(video, 0, 0, capCanvas.width, capCanvas.height);
      const b64 = capCanvas.toDataURL('image/jpeg', 0.8);
      const model = document.getElementById('modelSelect').value;
      const flip = document.getElementById('flipInput').checked;

      const resp = await fetch('/api/predict_frame', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: b64, model, flip })
      });
      if (resp.ok) {
        const data = await resp.json();
        const lblEl = document.getElementById('predLabel');
        lblEl.textContent = data.label;
        lblEl.className = 'big-letter' + (data.label === 'nothing' ? ' nothing' : '');
        document.getElementById('predMeta').textContent =
          `Confidence: ${(data.confidence * 100).toFixed(1)}% | Latency: ${data.latency_ms} ms`;
        document.getElementById('top3Box').innerHTML = data.top3
          .map((t, i) => `<div class="top3-row"><span>${i+1}. <b>${t.label}</b></span><span>${(t.prob*100).toFixed(1)}%</span></div>`)
          .join('');
        updateStabilizer(data.label, data.confidence);
        drawOverlay(data);
      }
    } catch (e) {
      console.error(e);
    } finally {
      busy = false;
    }
  }
  setTimeout(loopWebcam, 110);
}

async function startWebcam() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 400 }, audio: false });
    document.getElementById('webcam').srcObject = stream;
    running = true;
    document.getElementById('btnStart').style.display = 'none';
    document.getElementById('btnStop').style.display = 'inline-block';
    loopWebcam();
  } catch (err) {
    alert('Gagal membuka webcam: ' + err.message);
  }
}

function stopWebcam() {
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  document.getElementById('btnStart').style.display = 'inline-block';
  document.getElementById('btnStop').style.display = 'none';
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
    print("Starting ASL Alphabet Translator Web App at http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
