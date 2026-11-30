# Sign Language Alphabet Translator (ASL)

**Pengenalan Alfabet ASL Berbasis Computer Vision melalui Perbandingan MediaPipe Hands + MLP dan MobileNetV3-Small**

Proyek Mata Kuliah Computer Vision — Program Studi S-1 Ilmu Komputer, Universitas Sumatera Utara (2026).

---

## Ringkasan Sistem

Sistem ini menerjemahkan pose tangan alfabet American Sign Language (**29 kelas**: `A–Z`, `del`, `nothing`, `space`) dari citra maupun webcam secara waktu nyata (*real-time*) menjadi huruf dan kata sederhana, sekaligus membandingkan dua pendekatan klasifikasi secara terkontrol pada pembagian data yang identik dan bebas kebocoran data:

1. **Model Utama — MediaPipe Hands + MLP** (`models/mlp_best.pt`)
   - Ekstraksi 21 titik landmark tangan 3D menggunakan Google MediaPipe Hand Landmarker (`assets/hand_landmarker.task`), normalisasi relatif terhadap pergelangan tangan (titik 0) dan skala pergelangan–pangkal jari tengah (titik 9) menjadi 63 fitur.
   - Klasifikasi menggunakan Multilayer Perceptron ringan (`63 → 128 → 64 → 28` + aturan deteksi `nothing`, **18.652 parameter**, ukuran berkas **~81 KB**).
   - Dilatih dengan augmentasi koordinat (rotasi ±15°, skala 0,9–1,1, derau Gaussian 5% std) pada 3 seed (`42, 43, 44`).
2. **Model Pembanding — MobileNetV3-Small** (`models/mobilenetv3_small.pt`)
   - Klasifikasi citra RGB langsung (`224×224`, normalisasi ImageNet, **1.547.581 parameter**, **~6,0 MB**).
   - Fine-tuning dua fase (Fase 1: head-only 5 epoch `lr=1e-3`; Fase 2: seluruh jaringan `lr=1e-4` dengan early stopping patience 5).

---

## Cara Menjalankan di Laptop Lain (Siap Pakai Tanpa Training Ulang)

Model sudah selesai dilatih dan ikut disertakan di folder `models/`. Setelah clone repositori ini di laptop yang memiliki webcam:

```powershell
git clone https://github.com/Eternals1/CV.git
cd CV
```

1. **Instalasi 1 kali**: klik dua kali **`setup.bat`** (atau jalankan `python -m venv .venv && .\.venv\Scripts\pip install -r requirements.txt`).
2. **Jalankan aplikasi** — pilih salah satu opsi di bawah:

### Opsi 1 — Aplikasi Webcam Desktop (OpenCV, Paling Ringan & Cepat)
Klik dua kali **`run_webcam.bat`**, atau jalankan lewat terminal:
```powershell
.\.venv\Scripts\python.exe app_webcam.py
```

**Kontrol Keyboard di Jendela Webcam:**
- `M` — Ganti model langsung (**MediaPipe Hands + MLP** ↔ **MobileNetV3-Small dengan kotak ROI**)
- `F` — Toggle orientasi flip input (default cocok untuk **tangan kanan mode selfie**; tekan `F` bila menggunakan tangan kiri)
- `C` — Bersihkan teks hasil susunan kata
- `Space` / `Backspace` — Tambah spasi / hapus 1 huruf secara manual
- `+` / `-` — Naikkan atau turunkan jumlah frame stabilisasi `N` (default `8`)
- `Q` atau `ESC` — Keluar

**Uji 1 Gambar dari Terminal:**
```powershell
.\.venv\Scripts\python.exe app_webcam.py --image "C:\Users\LENOVO\Downloads\archive\asl_alphabet_test\asl_alphabet_test\A_test.jpg"
```

### Opsi 2 — Aplikasi Web Ringan (Webcam Browser + Upload Gambar + Dashboard Grafik)
Klik dua kali **`run_web.bat`**, atau jalankan:
```powershell
.\.venv\Scripts\python.exe app_web.py
```
Lalu buka **`http://127.0.0.1:8000`** di browser. Tersedia 3 tab:
1. **Webcam Real-Time** — pengenalan langsung di browser + penyusunan kata otomatis.
2. **Uji Gambar (Side-by-Side)** — unggah foto isyarat tangan dan bandingkan prediksi kedua model sekaligus.
3. **Hasil Evaluasi & Grafik** — menampilkan metrik pengujian, kurva pelatihan, dan confusion matrix.

---

## Pembagian Data Bebas Kebocoran (`data/split_manifest.csv`)

Dataset sumber: **ASL Alphabet** (Kaggle — `grassknoted/asl-alphabet`, 87.000 citra, 29 kelas × 3.000 citra RGB `200×200`, 0 berkas rusak, 0 duplikat MD5).

Karena citra berurutan dalam satu kelas hampir identik (median jarak Hamming dHash pada selisih nomor 1 hanya `1.0`, baru mendatar pada selisih 50–100 di angka `20.0–23.0`), pembagian dilakukan secara **blok berurutan per kelas dengan penyangga 100 citra**:

| Subset | Nomor Berkas per Kelas | Jumlah per Kelas | Total Citra | Persentase |
| --- | --- | ---: | ---: | ---: |
| **Train** | `1 – 1.900` | 1.900 | 55.100 | 63,3% |
| *Penyangga 1 (dibuang)* | `1.901 – 2.000` | 100 | 2.900 | 3,3% |
| **Validation** | `2.001 – 2.450` | 450 | 13.050 | 15,0% |
| *Penyangga 2 (dibuang)* | `2.451 – 2.550` | 100 | 2.900 | 3,3% |
| **Test** | `2.551 – 3.000` | 450 | 13.050 | 15,0% |

---

## Ringkasan Hasil Evaluasi (Data Uji Terkunci)

Detail lengkap beserta 95% Block-Bootstrap CI dan analisis pasangan huruf mirip tersedia di [`results/evaluation_report.md`](results/evaluation_report.md) dan [`results/evaluation_summary.json`](results/evaluation_summary.json).

| Metrik | MediaPipe Hands + MLP | MobileNetV3-Small |
| --- | ---: | ---: |
| **Skenario 1 — Full Test Accuracy (N=13.050)** | 34,30% | **75,81%** |
| **Skenario 1 — Full Test Macro F1** | 42,74% (3-seed: 42,42% ± 0,23%) | **75,02%** |
| **Skenario 2 — Detected Subset Accuracy (N=4.443)** | **90,66%** | 77,52% |
| **Skenario 2 — Detected Subset Macro F1** | **84,41%** | 73,70% |
| **Uji Kualitatif Folder Uji Kaggle (28 citra)** | 19/28 (67,9%) | **28/28 (100,0%)** |
| **CPU Latency Model-Only (Mean / P95)** | **0,29 ms** / 0,46 ms | 8,92 ms / 11,44 ms |
| **CPU Latency End-to-End (Mean / P95)** | 22,70 ms / 30,59 ms (**44,1 FPS**) | **10,18 ms** / 13,08 ms (**98,2 FPS**) |
| **Target Real-Time (≥15 FPS / ≤66,7 ms)** | Terpenuhi | Terpenuhi |
| **Parameter Classifier** | **18.652** | 1.547.581 |
| **Ukuran Berkas Model** | 80,8 KB (+7,46 MB MediaPipe) | 6,03 MB |

### Temuan Utama Eksperimen
- **Saat tangan terdeteksi (Skenario 2)**, **MediaPipe Hands + MLP jauh mengungguli MobileNetV3-Small** (+13,14% akurasi, +10,71% Macro F1; berbeda signifikan pada 95% block-bootstrap CI) karena representasi geometri 21 titik tahan terhadap perubahan latar dan warna kulit, serta tidak memerlukan kotak ROI statis di webcam.
- **Pada blok uji penuh `2551–3000` (Skenario 1)**, banyak citra direkam membelakangi jendela terang (*extreme backlighting*) sehingga tangan menjadi siluet gelap pekat; hal ini menyebabkan tingkat kegagalan deteksi MediaPipe mencapai **64,75%**, sedangkan MobileNetV3-Small masih mampu mengenali siluet tangan dengan Macro F1 **75,02%**.
- **Kesimpulan praktis untuk aplikasi webcam**: kedua model sangat ringan dan melampaui target real-time 15 FPS pada CPU biasa (`44 FPS` dan `98 FPS`). Dalam pencahayaan normal, **MediaPipe Hands + MLP** lebih nyaman dan akurat untuk webcam (tangan bebas bergerak di seluruh frame), sedangkan **MobileNetV3-Small** lebih tahan terhadap *backlighting* berat namun mensyaratkan tangan diletakkan di dalam kotak ROI.

---

## Reproduksi Training dari Awal

Jika ingin menjalankan ulang seluruh pipeline dari dataset Kaggle mentah:

```powershell
# 1. Verifikasi 87.000 citra & buat data/split_manifest.csv
.\.venv\Scripts\python.exe -m src.prepare_dataset --dataset-root "C:\Users\LENOVO\Downloads\archive"

# 2. Uji kelayakan MediaPipe & ekstraksi 63 fitur landmark (data/landmarks_cache.npz)
.\.venv\Scripts\python.exe -m src.extract_landmarks --workers 8

# 3. Tuning hyperparameter validasi & latih MLP (3 seed: 42, 43, 44)
.\.venv\Scripts\python.exe -m src.train_mlp

# 4. Fine-tuning dua fase MobileNetV3-Small
.\.venv\Scripts\python.exe -m src.train_mobilenet --phase1-epochs 5 --phase2-epochs 12 --patience 5

# 5. Evaluasi data uji, CPU latency benchmark, block bootstrap, & grafik
.\.venv\Scripts\python.exe -m src.evaluate --bench-images 500
```

---

## Struktur Proyek

```text
PROJEK CV/
├── app_webcam.py            # Aplikasi webcam desktop real-time (OpenCV)
├── app_web.py               # Aplikasi web ringan (FastAPI + webcam + upload + grafik)
├── run_webcam.bat           # Launcher 1-klik aplikasi webcam desktop
├── run_web.bat              # Launcher 1-klik aplikasi web
├── requirements.txt         # Daftar pustaka Python
├── assets/
│   └── hand_landmarker.task # Model Google MediaPipe Hand Landmarker
├── data/
│   ├── split_manifest.csv         # Pembagian train/val/test bebas kebocoran
│   ├── dataset_verification.json  # Audit 87.000 citra, MD5, & dHash
│   ├── mediapipe_feasibility.json # Hasil uji kelayakan & ekstraksi MediaPipe
│   └── landmarks_cache.npz        # Cache fitur landmark 63-dimensi
├── models/
│   ├── mlp_seed42.pt / 43 / 44    # Checkpoint MLP 3 seed
│   ├── mlp_best.pt                # Model utama terbaik (MediaPipe + MLP)
│   └── mobilenetv3_small.pt       # Model pembanding terbaik (MobileNetV3-Small)
├── results/
│   ├── evaluation_report.md       # Laporan evaluasi siap pakai untuk paper
│   ├── evaluation_summary.json    # Data numerik lengkap (Skenario 1, 2, 3, 6)
│   └── *.png                      # Grafik perbandingan, kurva loss, & confusion matrix
└── src/
    ├── config.py                  # Konstanta kelas, path, & batas split
    ├── landmarks.py               # Ekstraktor & normalisasi 21 landmark + skeleton
    ├── models.py                  # Arsitektur LandmarkMLP & MobileNetV3-Small
    ├── stabilizer.py              # Penstabil prediksi N-frame & penyusun kata
    ├── inference.py               # Engine inferensi terpadu untuk webcam & web
    ├── prepare_dataset.py         # Skrip verifikasi & split_manifest.csv
    ├── extract_landmarks.py       # Uji kelayakan & ekstraksi landmark paralel
    ├── train_mlp.py               # Tuning & pelatihan MLP
    ├── train_mobilenet.py         # Fine-tuning dua fase MobileNetV3-Small
    └── evaluate.py                # Evaluasi penuh, bootstrap, benchmark, & plot
```
