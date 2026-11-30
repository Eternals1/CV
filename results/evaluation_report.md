# Laporan Evaluasi Model — Sign Language Alphabet Translator (ASL)

Hasil evaluasi terkontrol pada data uji yang identik (`split_manifest.csv`, bebas kebocoran data dengan pembagian blok + penyangga 100 citra).

## 1. Ringkasan Perbandingan Utama

| Metrik | MediaPipe Hands + MLP | MobileNetV3-Small |
| --- | ---: | ---: |
| **Skenario 1 — Accuracy (Full Test, N=13,050)** | 34.30% | 75.81% |
| **Skenario 1 — Macro F1 (Best Seed)** | 42.74% | 75.02% |
| **Skenario 1 — Macro F1 (3-Seed Mean ± SD)** | 42.42% ± 0.23% | — |
| **Skenario 1 — 95% Block-Bootstrap CI (Macro F1)** | [37.30%, 46.04%] | [72.08%, 77.58%] |
| **Skenario 2 — Accuracy (Detected Subset, N=4,443)** | 90.66% | 77.52% |
| **Skenario 2 — Macro F1 (Detected Subset)** | 84.41% | 73.70% |
| **Kegagalan Deteksi Tangan MediaPipe (Test Non-Nothing)** | 64.75% (8,159/12,600) | N/A |
| **CPU Latency — Model Only (Mean / P95)** | 0.29 ms / 0.46 ms | 8.92 ms / 11.44 ms |
| **CPU Latency — End-to-End (Mean / P95)** | 22.70 ms / 30.59 ms (44.1 FPS) | 10.18 ms / 13.08 ms (98.2 FPS) |
| **Memenuhi Target Waktu Nyata (≥15 FPS / ≤66.7 ms)** | Ya | Ya |
| **Jumlah Parameter Classifier** | 18,652 | 1,547,581 |
| **Ukuran Berkas Model** | 80.8 KB (+ 7.46 MB MediaPipe task) | 6.03 MB |

## 2. Uji Perbedaan Block-Bootstrap (95% CI)

- **Skenario 1 (Full Test, Δ = F1_MLP − F1_MobileNet)**: mean = -33.01%, 95% CI = [-37.74%, -28.23%] → **Berbeda signifikan**.
- **Skenario 2 (Detected Subset, Δ = F1_MLP − F1_MobileNet)**: mean = +8.67%, 95% CI = [+2.12%, +13.86%] → **Berbeda signifikan**.

## 3. Analisis Huruf Mirip (Skenario 6)

| Kelompok Huruf | MediaPipe+MLP (E2E F1) | MediaPipe+MLP (Detected F1) | MobileNetV3-Small (E2E F1) |
| --- | ---: | ---: | ---: |
| `M` (fist_group) | 31.42% | 72.45% | 42.15% |
| `N` (fist_group) | 27.98% | 90.24% | 68.38% |
| `S` (fist_group) | 66.76% | 93.90% | 65.24% |
| `T` (fist_group) | 17.74% | 76.52% | 29.68% |
| `A` (fist_group) | 34.10% | 73.85% | 71.60% |
| `E` (fist_group) | 32.53% | 87.13% | 59.80% |
| `U` (two_finger_group) | 48.04% | 83.91% | 85.98% |
| `V` (two_finger_group) | 65.79% | 94.51% | 63.39% |
| `R` (two_finger_group) | 53.38% | 81.57% | 82.89% |

### Pasangan Huruf Paling Sering Tertukar (Top-8)

**MediaPipe Hands + MLP (Detected Subset — murni kesalahan klasifikasi):**
- `A` → `M`: 45 kali (30.61%)
- `R` → `U`: 44 kali (18.72%)
- `R` → `space`: 17 kali (7.23%)
- `D` → `O`: 15 kali (8.47%)
- `Y` → `A`: 14 kali (8.97%)
- `G` → `space`: 12 kali (4.62%)
- `H` → `G`: 12 kali (14.63%)
- `Z` → `C`: 12 kali (9.09%)

**MobileNetV3-Small (Full Test Set):**
- `K` → `V`: 280 kali (62.22%)
- `M` → `N`: 246 kali (54.67%)
- `T` → `del`: 131 kali (29.11%)
- `Z` → `nothing`: 122 kali (27.11%)
- `E` → `M`: 120 kali (26.67%)
- `S` → `E`: 110 kali (24.44%)
- `T` → `B`: 96 kali (21.33%)
- `Q` → `del`: 94 kali (20.89%)

## 4. Uji Kualitatif pada Folder Uji Bawaan Kaggle (28 Citra)

- **MediaPipe Hands + MLP**: 19/28 benar (67.9%)
- **MobileNetV3-Small**: 28/28 benar (100.0%)

## 5. Lingkungan Perangkat Keras & Perangkat Lunak

- **OS**: Windows 11
- **CPU**: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD
- **GPU**: NVIDIA GeForce RTX 2050
- **Python / PyTorch / MediaPipe / OpenCV**: 3.14.3 / 2.14.1+cu126 / 1.2.3 / 5.1.0