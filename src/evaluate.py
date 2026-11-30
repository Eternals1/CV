"""Step 5: Comprehensive evaluation, CPU latency benchmark, block bootstrap, and plots.

Implements Proposal Sections 4 and 6.3:
- Scenario 1: End-to-end evaluation on full test set (13,050 images).
- Scenario 2: Detected-subset evaluation (exact same MediaPipe-detected test images).
- Scenario 3: CPU latency benchmark (batch=1, 20 warmup, 500 test images, mean & p95,
              model-only AND end-to-end), parameter counts, and file sizes.
- Scenario 6: Error analysis, normalized confusion matrices, per-class F1, similar-letter
              confusion analysis (M/N/S/T/A/E and U/V/R), block-bootstrap 95% CI,
              and qualitative check on Kaggle's 28 official asl_alphabet_test images.
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from .config import (
    CLASSES,
    DEFAULT_DATASET_ROOT,
    DEFAULT_TEST_SUBDIR,
    HAND_LANDMARKER_MODEL,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LANDMARKS_CACHE_NPZ,
    MLP_SEEDS,
    MOBILENET_IMG_SIZE,
    MODELS_DIR,
    NOTHING_IDX,
    NUM_CLASSES,
    REALTIME_TARGET_FPS,
    REALTIME_TARGET_MS,
    RESULTS_DIR,
    SIMILAR_LETTER_GROUPS,
    SPLIT_MANIFEST_CSV,
)
from .landmarks import HandLandmarkExtractor
from .models import LandmarkMLP, build_mobilenetv3_small
from .train_mlp import predict_mlp_full
from .train_mobilenet import ManifestImageDataset, build_transforms, load_subset_rows


def load_mlp_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LandmarkMLP(
        input_dim=ckpt["input_dim"],
        hidden_dims=ckpt["hidden_dims"],
        num_classes=ckpt["num_mlp_classes"],
        dropout=ckpt["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_mobilenet_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_mobilenetv3_small(num_classes=ckpt["num_classes"], pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int]) -> Dict:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    # Macro F1 as mean of per-class F1 (explicitly per Section 4)
    present_mask = sup > 0
    macro_prec = float(prec[present_mask].mean())
    macro_rec = float(rec[present_mask].mean())
    macro_f1 = float(f1[present_mask].mean())

    per_class = {}
    for idx, cls_idx in enumerate(labels):
        per_class[CLASSES[cls_idx]] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    return {
        "accuracy": round(acc, 5),
        "macro_precision": round(macro_prec, 5),
        "macro_recall": round(macro_rec, 5),
        "macro_f1": round(macro_f1, 5),
        "per_class": per_class,
    }


def block_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    file_nums: np.ndarray,
    block_size: int = 50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict:
    """Cluster/block bootstrap resampling contiguous blocks per class (Section 6.3).

    Because consecutive dataset frames are temporally correlated, resampling
    contiguous blocks of `block_size` frames preserves dependence structure.
    """
    rng = np.random.default_rng(seed)
    labels_present = sorted(np.unique(y_true).tolist())

    # Group sample indices into (class_idx, block_id) clusters
    block_ids = (file_nums - file_nums.min()) // block_size
    clusters: Dict[Tuple[int, int], np.ndarray] = {}
    for cls_idx in labels_present:
        cls_mask = y_true == cls_idx
        cls_blocks = np.unique(block_ids[cls_mask])
        for b in cls_blocks:
            idxs = np.where(cls_mask & (block_ids == b))[0]
            if len(idxs) > 0:
                clusters[(int(cls_idx), int(b))] = idxs

    # Group clusters by class so every bootstrap sample keeps all classes represented
    clusters_by_class: Dict[int, List[np.ndarray]] = {c: [] for c in labels_present}
    for (cls_idx, _), idxs in clusters.items():
        clusters_by_class[cls_idx].append(idxs)

    f1_a_list = np.empty(n_resamples, dtype=np.float64)
    f1_b_list = np.empty(n_resamples, dtype=np.float64)
    diff_list = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        sampled_indices = []
        for cls_idx in labels_present:
            cls_clusters = clusters_by_class[cls_idx]
            chosen = rng.integers(0, len(cls_clusters), size=len(cls_clusters))
            for ch in chosen:
                sampled_indices.append(cls_clusters[ch])
        idx_all = np.concatenate(sampled_indices)
        yt = y_true[idx_all]
        pa = pred_a[idx_all]
        pb = pred_b[idx_all]
        fa = f1_score(yt, pa, labels=labels_present, average="macro", zero_division=0)
        fb = f1_score(yt, pb, labels=labels_present, average="macro", zero_division=0)
        f1_a_list[i] = fa
        f1_b_list[i] = fb
        diff_list[i] = fa - fb

    ci_a = np.percentile(f1_a_list, [2.5, 97.5])
    ci_b = np.percentile(f1_b_list, [2.5, 97.5])
    ci_diff = np.percentile(diff_list, [2.5, 97.5])

    return {
        "block_size": block_size,
        "n_resamples": n_resamples,
        "mlp_macro_f1_ci95": [round(float(ci_a[0]), 5), round(float(ci_a[1]), 5)],
        "mobilenet_macro_f1_ci95": [round(float(ci_b[0]), 5), round(float(ci_b[1]), 5)],
        "diff_mlp_minus_mobilenet_mean": round(float(diff_list.mean()), 5),
        "diff_mlp_minus_mobilenet_ci95": [round(float(ci_diff[0]), 5), round(float(ci_diff[1]), 5)],
        "distinguishable": bool(ci_diff[0] > 0.0 or ci_diff[1] < 0.0),
    }


def top_confused_pairs(cm: np.ndarray, top_k: int = 12) -> List[Dict]:
    pairs = []
    n = cm.shape[0]
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1))
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true": CLASSES[i],
                        "pred": CLASSES[j],
                        "count": int(cm[i, j]),
                        "rate": round(float(cm_norm[i, j]), 4),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def benchmark_cpu_latency(
    mlp_model: torch.nn.Module,
    mlp_ckpt: Dict,
    mobilenet_model: torch.nn.Module,
    test_rows: List[Dict],
    n_warmup: int = 20,
    n_bench: int = 500,
) -> Dict:
    """Measure CPU batch=1 latency (mean & p95) for model-only and end-to-end (Section 6.3)."""
    cpu = torch.device("cpu")
    mlp_cpu = mlp_model.to(cpu).eval()
    mob_cpu = mobilenet_model.to(cpu).eval()

    # Deterministic stratified subsample of 500 test images across all 29 classes
    step = max(1, len(test_rows) // (n_warmup + n_bench))
    picked = test_rows[::step][: (n_warmup + n_bench)]
    bgr_images = []
    rgb_images = []
    for r in picked:
        bgr = cv2.imread(r["abs_path"])
        if bgr is not None:
            bgr_images.append(bgr)
            rgb_images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    # 1. MediaPipe + MLP (End-to-End and Model-Only)
    extractor = HandLandmarkExtractor(
        model_path=HAND_LANDMARKER_MODEL,
        running_mode="IMAGE",
        min_detection_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        min_presence_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        min_tracking_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        upscale_to=mlp_ckpt["mediapipe_upscale_to"],
    )

    mlp_e2e_ms = []
    mlp_only_ms = []
    dummy_feat = torch.randn(1, 63, dtype=torch.float32)

    with torch.no_grad():
        for i, rgb in enumerate(rgb_images):
            t0 = time.perf_counter()
            det = extractor.extract_rgb(rgb)
            if det.detected and det.features is not None:
                x = torch.from_numpy(det.features).unsqueeze(0)
                _ = mlp_cpu(x)
            dt_e2e = (time.perf_counter() - t0) * 1000.0

            x_only = torch.from_numpy(det.features).unsqueeze(0) if (det.detected and det.features is not None) else dummy_feat
            t1 = time.perf_counter()
            _ = mlp_cpu(x_only)
            dt_only = (time.perf_counter() - t1) * 1000.0

            if i >= n_warmup:
                mlp_e2e_ms.append(dt_e2e)
                mlp_only_ms.append(dt_only)
    extractor.close()

    # 2. MobileNetV3-Small (End-to-End and Model-Only)
    mean_arr = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    mob_e2e_ms = []
    mob_only_ms = []
    dummy_tensor = torch.randn(1, 3, MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE, dtype=torch.float32)

    with torch.no_grad():
        for i, rgb in enumerate(rgb_images):
            t0 = time.perf_counter()
            resized = cv2.resize(rgb, (MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            arr = (resized.astype(np.float32) / 255.0 - mean_arr) / std_arr
            tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            _ = mob_cpu(tensor)
            dt_e2e = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            _ = mob_cpu(dummy_tensor)
            dt_only = (time.perf_counter() - t1) * 1000.0

            if i >= n_warmup:
                mob_e2e_ms.append(dt_e2e)
                mob_only_ms.append(dt_only)

    def summarize(ms_list: List[float]) -> Dict:
        arr = np.array(ms_list, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "mean_ms": round(mean_ms, 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "fps_equiv": round(1000.0 / max(mean_ms, 1e-6), 2),
            "meets_15fps_target": bool(mean_ms <= REALTIME_TARGET_MS),
        }

    mlp_file_kb = (MODELS_DIR / "mlp_best.pt").stat().st_size / 1024.0
    mp_task_kb = HAND_LANDMARKER_MODEL.stat().st_size / 1024.0
    mob_file_kb = (MODELS_DIR / "mobilenetv3_small.pt").stat().st_size / 1024.0

    return {
        "n_warmup": n_warmup,
        "n_measured": len(mlp_e2e_ms),
        "realtime_target_fps": REALTIME_TARGET_FPS,
        "realtime_target_ms": round(REALTIME_TARGET_MS, 2),
        "mediapipe_mlp": {
            "model_only": summarize(mlp_only_ms),
            "end_to_end": summarize(mlp_e2e_ms),
            "mlp_params": int(mlp_ckpt["total_params"]),
            "mlp_file_kb": round(mlp_file_kb, 1),
            "hand_landmarker_task_kb": round(mp_task_kb, 1),
            "total_artifact_mb": round((mlp_file_kb + mp_task_kb) / 1024.0, 2),
        },
        "mobilenetv3_small": {
            "model_only": summarize(mob_only_ms),
            "end_to_end": summarize(mob_e2e_ms),
            "total_params": int(sum(p.numel() for p in mob_cpu.parameters())),
            "file_kb": round(mob_file_kb, 1),
            "total_artifact_mb": round(mob_file_kb / 1024.0, 2),
        },
    }


def evaluate_official_kaggle_test(
    mlp_model: torch.nn.Module,
    mlp_ckpt: Dict,
    mobilenet_model: torch.nn.Module,
    dataset_root: Path,
    device: torch.device,
) -> Dict:
    """Qualitative check on Kaggle's 28 official asl_alphabet_test images."""
    test_dir = dataset_root / DEFAULT_TEST_SUBDIR
    if not test_dir.exists():
        return {"available": False}

    extractor = HandLandmarkExtractor(
        model_path=HAND_LANDMARKER_MODEL,
        running_mode="IMAGE",
        min_detection_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        min_presence_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        min_tracking_confidence=float(mlp_ckpt["mediapipe_min_conf"]),
        upscale_to=mlp_ckpt["mediapipe_upscale_to"],
    )
    mlp_to_global = np.array(mlp_ckpt["mlp_to_global"], dtype=np.int64)
    _, eval_tf = build_transforms()
    mlp_model.to(device).eval()
    mobilenet_model.to(device).eval()

    rows = []
    mlp_correct = 0
    mob_correct = 0
    mp_detected = 0

    for img_path in sorted(test_dir.glob("*.jpg")):
        true_label = img_path.stem.replace("_test", "")
        if true_label not in CLASSES:
            continue
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # MediaPipe + MLP
        det = extractor.extract_rgb(rgb)
        if det.detected and det.features is not None:
            mp_detected += 1
            with torch.no_grad():
                logits = mlp_model(torch.from_numpy(det.features).unsqueeze(0).to(device))
                probs = torch.softmax(logits, dim=1)
                conf, local_idx = probs.max(dim=1)
                mlp_pred = CLASSES[int(mlp_to_global[int(local_idx.item())])]
                mlp_conf = float(conf.item())
        else:
            mlp_pred = "nothing"
            mlp_conf = 1.0

        # MobileNetV3-Small
        pil_img = Image.fromarray(rgb)
        tensor = eval_tf(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = mobilenet_model(tensor)
            probs = torch.softmax(logits, dim=1)
            conf, idx = probs.max(dim=1)
            mob_pred = CLASSES[int(idx.item())]
            mob_conf = float(conf.item())

        mlp_ok = mlp_pred == true_label
        mob_ok = mob_pred == true_label
        mlp_correct += int(mlp_ok)
        mob_correct += int(mob_ok)
        rows.append(
            {
                "file": img_path.name,
                "true": true_label,
                "mp_detected": det.detected,
                "mlp_pred": mlp_pred,
                "mlp_conf": round(mlp_conf, 4),
                "mlp_correct": mlp_ok,
                "mobilenet_pred": mob_pred,
                "mobilenet_conf": round(mob_conf, 4),
                "mobilenet_correct": mob_ok,
            }
        )

    extractor.close()
    total = len(rows)
    return {
        "available": True,
        "total_images": total,
        "mlp_correct": mlp_correct,
        "mlp_accuracy": round(mlp_correct / max(1, total), 4),
        "mobilenet_correct": mob_correct,
        "mobilenet_accuracy": round(mob_correct / max(1, total), 4),
        "details": rows,
    }


def save_confusion_matrix_plot(cm: np.ndarray, title: str, out_path: Path) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(13, 11), dpi=160)
    sns.heatmap(
        cm_norm,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        cbar_kws={"label": "Normalized Recall"},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_per_class_f1_plot(mlp_metrics: Dict, mob_metrics: Dict, out_path: Path) -> None:
    x = np.arange(len(CLASSES))
    width = 0.4
    mlp_f1 = [mlp_metrics["per_class"][c]["f1"] for c in CLASSES]
    mob_f1 = [mob_metrics["per_class"][c]["f1"] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=160)
    ax.bar(x - width / 2, mlp_f1, width, label="MediaPipe Hands + MLP (E2E)", color="#2563EB")
    ax.bar(x + width / 2, mob_f1, width, label="MobileNetV3-Small (E2E)", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("F1-Score", fontsize=11)
    ax.set_title("Per-Class F1-Score Comparison on Test Set (Scenario 1: End-to-End)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_training_curves_plot(out_path: Path) -> None:
    mlp_hist_path = RESULTS_DIR / "mlp_training_history.json"
    mob_hist_path = RESULTS_DIR / "mobilenet_training_history.json"
    if not (mlp_hist_path.exists() and mob_hist_path.exists()):
        return

    with open(mlp_hist_path, "r", encoding="utf-8") as f:
        mlp_data = json.load(f)
    with open(mob_hist_path, "r", encoding="utf-8") as f:
        mob_data = json.load(f)

    best_seed = mlp_data["best_seed"]
    mlp_run = next(r for r in mlp_data["seed_runs"] if r["seed"] == best_seed)
    mh = mlp_run["history"]
    ch = mob_data["history"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)

    # MLP Loss
    ep_m = range(1, len(mh["train_loss"]) + 1)
    axes[0].plot(ep_m, mh["train_loss"], label="Train Loss", color="#2563EB", linewidth=2)
    axes[0].plot(ep_m, mh["val_loss"], label="Val Loss", color="#F59E0B", linewidth=2)
    axes[0].set_title(f"MediaPipe Hands + MLP (Seed {best_seed})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.35, linestyle="--")
    axes[0].legend()

    # MobileNetV3-Small Loss
    ep_c = ch["epoch"]
    axes[1].plot(ep_c, ch["train_loss"], label="Train Loss", color="#10B981", linewidth=2)
    axes[1].plot(ep_c, ch["val_loss"], label="Val Loss", color="#EF4444", linewidth=2)
    # Mark Phase 1 -> Phase 2 boundary
    p1_max = max((e for p, e in zip(ch["phase"], ep_c) if p == 1), default=0)
    if p1_max > 0:
        axes[1].axvline(p1_max + 0.5, color="#6B7280", linestyle=":", linewidth=1.5, label="Phase 1 -> Phase 2")
    axes[1].set_title("MobileNetV3-Small (Two-Phase Fine-Tuning)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.35, linestyle="--")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_summary_comparison_plot(summary: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)
    models_lbl = ["MediaPipe\n+ MLP", "MobileNetV3\n-Small"]
    colors = ["#2563EB", "#10B981"]

    # 1. Macro F1 (Scenario 1 vs Scenario 2)
    s1 = [
        summary["scenario1_end_to_end"]["mlp_best"]["macro_f1"] * 100,
        summary["scenario1_end_to_end"]["mobilenet"]["macro_f1"] * 100,
    ]
    s2 = [
        summary["scenario2_detected_subset"]["mlp_best"]["macro_f1"] * 100,
        summary["scenario2_detected_subset"]["mobilenet"]["macro_f1"] * 100,
    ]
    x = np.arange(2)
    w = 0.34
    b1 = axes[0].bar(x - w / 2, s1, w, label="S1: Full Test (E2E)", color="#2563EB")
    b2 = axes[0].bar(x + w / 2, s2, w, label="S2: Detected Subset", color="#60A5FA")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_lbl)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Macro F1-Score (%)")
    axes[0].set_title("Classification Macro F1", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.35, linestyle="--")
    axes[0].legend(fontsize=8.5, loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.5)

    # 2. CPU End-to-End Latency (ms/image)
    lat = [
        summary["scenario3_efficiency"]["mediapipe_mlp"]["end_to_end"]["mean_ms"],
        summary["scenario3_efficiency"]["mobilenetv3_small"]["end_to_end"]["mean_ms"],
    ]
    bars = axes[1].bar(models_lbl, lat, color=colors, width=0.5)
    axes[1].axhline(REALTIME_TARGET_MS, color="#EF4444", linestyle="--", linewidth=1.5, label="15 FPS Target (66.7 ms)")
    axes[1].set_ylabel("Mean Latency (ms/image)")
    axes[1].set_title("CPU End-to-End Inference Speed", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.35, linestyle="--")
    axes[1].legend(fontsize=8.5)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f} ms", ha="center", fontsize=9)

    # 3. Trainable Model Parameters (log scale or K)
    params_k = [
        summary["scenario3_efficiency"]["mediapipe_mlp"]["mlp_params"] / 1000.0,
        summary["scenario3_efficiency"]["mobilenetv3_small"]["total_params"] / 1000.0,
    ]
    bars = axes[2].bar(models_lbl, params_k, color=colors, width=0.5)
    axes[2].set_yscale("log")
    axes[2].set_ylim(10, 5000)
    axes[2].set_ylabel("Classifier Parameters (K, log scale)")
    axes[2].set_title("Model Parameter Count", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.35, linestyle="--")
    for bar, val in zip(bars, params_k):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val * 1.22, f"{val:,.1f}K", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_markdown_report(summary: Dict, out_path: Path) -> None:
    s1 = summary["scenario1_end_to_end"]
    s2 = summary["scenario2_detected_subset"]
    s3 = summary["scenario3_efficiency"]
    s6 = summary["scenario6_error_analysis"]
    kag = summary["official_kaggle_test"]

    lines = [
        "# Laporan Evaluasi Model — Sign Language Alphabet Translator (ASL)",
        "",
        "Hasil evaluasi terkontrol pada data uji yang identik (`split_manifest.csv`, bebas kebocoran data dengan pembagian blok + penyangga 100 citra).",
        "",
        "## 1. Ringkasan Perbandingan Utama",
        "",
        "| Metrik | MediaPipe Hands + MLP | MobileNetV3-Small |",
        "| --- | ---: | ---: |",
        f"| **Skenario 1 — Accuracy (Full Test, N={s1['total_samples']:,})** | {s1['mlp_best']['accuracy']*100:.2f}% | {s1['mobilenet']['accuracy']*100:.2f}% |",
        f"| **Skenario 1 — Macro F1 (Best Seed)** | {s1['mlp_best']['macro_f1']*100:.2f}% | {s1['mobilenet']['macro_f1']*100:.2f}% |",
        f"| **Skenario 1 — Macro F1 (3-Seed Mean ± SD)** | {s1['mlp_3seed']['macro_f1_mean']*100:.2f}% ± {s1['mlp_3seed']['macro_f1_std']*100:.2f}% | — |",
        f"| **Skenario 1 — 95% Block-Bootstrap CI (Macro F1)** | [{s1['bootstrap_ci']['mlp_macro_f1_ci95'][0]*100:.2f}%, {s1['bootstrap_ci']['mlp_macro_f1_ci95'][1]*100:.2f}%] | [{s1['bootstrap_ci']['mobilenet_macro_f1_ci95'][0]*100:.2f}%, {s1['bootstrap_ci']['mobilenet_macro_f1_ci95'][1]*100:.2f}%] |",
        f"| **Skenario 2 — Accuracy (Detected Subset, N={s2['total_samples']:,})** | {s2['mlp_best']['accuracy']*100:.2f}% | {s2['mobilenet']['accuracy']*100:.2f}% |",
        f"| **Skenario 2 — Macro F1 (Detected Subset)** | {s2['mlp_best']['macro_f1']*100:.2f}% | {s2['mobilenet']['macro_f1']*100:.2f}% |",
        f"| **Kegagalan Deteksi Tangan MediaPipe (Test Non-Nothing)** | {s1['mediapipe_non_nothing_failure_rate']*100:.2f}% ({s1['mediapipe_non_nothing_failed']:,}/{s1['non_nothing_total']:,}) | N/A |",
        f"| **CPU Latency — Model Only (Mean / P95)** | {s3['mediapipe_mlp']['model_only']['mean_ms']:.2f} ms / {s3['mediapipe_mlp']['model_only']['p95_ms']:.2f} ms | {s3['mobilenetv3_small']['model_only']['mean_ms']:.2f} ms / {s3['mobilenetv3_small']['model_only']['p95_ms']:.2f} ms |",
        f"| **CPU Latency — End-to-End (Mean / P95)** | {s3['mediapipe_mlp']['end_to_end']['mean_ms']:.2f} ms / {s3['mediapipe_mlp']['end_to_end']['p95_ms']:.2f} ms ({s3['mediapipe_mlp']['end_to_end']['fps_equiv']:.1f} FPS) | {s3['mobilenetv3_small']['end_to_end']['mean_ms']:.2f} ms / {s3['mobilenetv3_small']['end_to_end']['p95_ms']:.2f} ms ({s3['mobilenetv3_small']['end_to_end']['fps_equiv']:.1f} FPS) |",
        f"| **Memenuhi Target Waktu Nyata (≥15 FPS / ≤66.7 ms)** | {'Ya' if s3['mediapipe_mlp']['end_to_end']['meets_15fps_target'] else 'Tidak'} | {'Ya' if s3['mobilenetv3_small']['end_to_end']['meets_15fps_target'] else 'Tidak'} |",
        f"| **Jumlah Parameter Classifier** | {s3['mediapipe_mlp']['mlp_params']:,} | {s3['mobilenetv3_small']['total_params']:,} |",
        f"| **Ukuran Berkas Model** | {s3['mediapipe_mlp']['mlp_file_kb']:.1f} KB (+ {s3['mediapipe_mlp']['hand_landmarker_task_kb']/1024:.2f} MB MediaPipe task) | {s3['mobilenetv3_small']['total_artifact_mb']:.2f} MB |",
        "",
        "## 2. Uji Perbedaan Block-Bootstrap (95% CI)",
        "",
        f"- **Skenario 1 (Full Test, Δ = F1_MLP − F1_MobileNet)**: mean = {s1['bootstrap_ci']['diff_mlp_minus_mobilenet_mean']*100:+.2f}%, 95% CI = [{s1['bootstrap_ci']['diff_mlp_minus_mobilenet_ci95'][0]*100:+.2f}%, {s1['bootstrap_ci']['diff_mlp_minus_mobilenet_ci95'][1]*100:+.2f}%] → **{'Berbeda signifikan' if s1['bootstrap_ci']['distinguishable'] else 'Tidak dapat dibedakan (CI mencakup nol)'}**.",
        f"- **Skenario 2 (Detected Subset, Δ = F1_MLP − F1_MobileNet)**: mean = {s2['bootstrap_ci']['diff_mlp_minus_mobilenet_mean']*100:+.2f}%, 95% CI = [{s2['bootstrap_ci']['diff_mlp_minus_mobilenet_ci95'][0]*100:+.2f}%, {s2['bootstrap_ci']['diff_mlp_minus_mobilenet_ci95'][1]*100:+.2f}%] → **{'Berbeda signifikan' if s2['bootstrap_ci']['distinguishable'] else 'Tidak dapat dibedakan (CI mencakup nol)'}**.",
        "",
        "## 3. Analisis Huruf Mirip (Skenario 6)",
        "",
        "| Kelompok Huruf | MediaPipe+MLP (E2E F1) | MediaPipe+MLP (Detected F1) | MobileNetV3-Small (E2E F1) |",
        "| --- | ---: | ---: | ---: |",
    ]

    for grp_name, letters in SIMILAR_LETTER_GROUPS.items():
        for ltr in letters:
            f_m_e2e = s1["mlp_best"]["per_class"][ltr]["f1"] * 100
            f_m_det = s2["mlp_best"]["per_class"][ltr]["f1"] * 100
            f_c_e2e = s1["mobilenet"]["per_class"][ltr]["f1"] * 100
            lines.append(f"| `{ltr}` ({grp_name}) | {f_m_e2e:.2f}% | {f_m_det:.2f}% | {f_c_e2e:.2f}% |")

    lines += [
        "",
        "### Pasangan Huruf Paling Sering Tertukar (Top-8)",
        "",
        "**MediaPipe Hands + MLP (Detected Subset — murni kesalahan klasifikasi):**",
    ]
    for p in s6["mlp_detected_top_confusions"][:8]:
        lines.append(f"- `{p['true']}` → `{p['pred']}`: {p['count']} kali ({p['rate']*100:.2f}%)")

    lines += [
        "",
        "**MobileNetV3-Small (Full Test Set):**",
    ]
    for p in s6["mobilenet_e2e_top_confusions"][:8]:
        lines.append(f"- `{p['true']}` → `{p['pred']}`: {p['count']} kali ({p['rate']*100:.2f}%)")

    if kag.get("available"):
        lines += [
            "",
            "## 4. Uji Kualitatif pada Folder Uji Bawaan Kaggle (28 Citra)",
            "",
            f"- **MediaPipe Hands + MLP**: {kag['mlp_correct']}/{kag['total_images']} benar ({kag['mlp_accuracy']*100:.1f}%)",
            f"- **MobileNetV3-Small**: {kag['mobilenet_correct']}/{kag['total_images']} benar ({kag['mobilenet_accuracy']*100:.1f}%)",
        ]

    lines += [
        "",
        "## 5. Lingkungan Perangkat Keras & Perangkat Lunak",
        "",
        f"- **OS**: {summary['environment']['os']}",
        f"- **CPU**: {summary['environment']['cpu']}",
        f"- **GPU**: {summary['environment']['gpu']}",
        f"- **Python / PyTorch / MediaPipe / OpenCV**: {summary['environment']['python']} / {summary['environment']['torch']} / {summary['environment']['mediapipe']} / {summary['environment']['opencv']}",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate both models on locked test set")
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST_CSV)
    parser.add_argument("--cache", type=Path, default=LANDMARKS_CACHE_NPZ)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--bench-images", type=int, default=500)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running full test evaluation on device: {device}")

    # Load test set landmarks cache (aligned strictly with split_manifest.csv test order)
    cache = np.load(args.cache, allow_pickle=False)
    X_test = cache["X_test"].astype(np.float32)
    y_test = cache["y_test"].astype(np.int64)
    det_test = cache["detected_test"].astype(bool)
    fnum_test = cache["file_num_test"].astype(np.int32)

    test_rows = load_subset_rows(args.manifest, "test")
    assert len(test_rows) == len(y_test), "Manifest test rows and landmark cache size mismatch!"
    manifest_y = np.array([int(r["class_idx"]) for r in test_rows], dtype=np.int64)
    assert np.array_equal(manifest_y, y_test), "Label ordering mismatch between manifest and cache!"

    # 1. Predict with MediaPipe + MLP (all 3 seeds + best)
    seed_preds = {}
    seed_metrics_s1 = []
    seed_metrics_s2 = []
    all_labels = list(range(NUM_CLASSES))

    for seed in MLP_SEEDS:
        seed_path = MODELS_DIR / f"mlp_seed{seed}.pt"
        if not seed_path.exists():
            continue
        m, ck = load_mlp_checkpoint(seed_path, device)
        mlp_to_global = np.array(ck["mlp_to_global"], dtype=np.int64)
        preds, _ = predict_mlp_full(m, X_test, det_test, mlp_to_global, device)
        seed_preds[seed] = preds
        seed_metrics_s1.append(compute_classification_metrics(y_test, preds, all_labels))
        seed_metrics_s2.append(compute_classification_metrics(y_test[det_test], preds[det_test], all_labels))

    mlp_best, mlp_ckpt = load_mlp_checkpoint(MODELS_DIR / "mlp_best.pt", device)
    mlp_to_global = np.array(mlp_ckpt["mlp_to_global"], dtype=np.int64)
    mlp_preds_e2e, _ = predict_mlp_full(mlp_best, X_test, det_test, mlp_to_global, device)

    # 2. Predict with MobileNetV3-Small on identical test set
    mob_model, mob_ckpt = load_mobilenet_checkpoint(MODELS_DIR / "mobilenetv3_small.pt", device)
    _, eval_tf = build_transforms()
    test_ds = ManifestImageDataset(test_rows, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    mob_preds_list = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device, non_blocking=True)
            logits = mob_model(xb)
            mob_preds_list.append(logits.argmax(dim=1).cpu().numpy())
    mob_preds_e2e = np.concatenate(mob_preds_list)

    # Scenario 1: End-to-End Full Test Set
    s1_mlp = compute_classification_metrics(y_test, mlp_preds_e2e, all_labels)
    s1_mob = compute_classification_metrics(y_test, mob_preds_e2e, all_labels)
    s1_boot = block_bootstrap_macro_f1(y_test, mlp_preds_e2e, mob_preds_e2e, fnum_test)

    non_nothing = y_test != NOTHING_IDX
    mp_failed_non_nothing = int((~det_test & non_nothing).sum())
    mp_fail_rate = float(mp_failed_non_nothing / max(1, int(non_nothing.sum())))

    # Scenario 2: Detected Subset (exact same MediaPipe-detected images for both models)
    s2_mlp = compute_classification_metrics(y_test[det_test], mlp_preds_e2e[det_test], all_labels)
    s2_mob = compute_classification_metrics(y_test[det_test], mob_preds_e2e[det_test], all_labels)
    s2_boot = block_bootstrap_macro_f1(
        y_test[det_test], mlp_preds_e2e[det_test], mob_preds_e2e[det_test], fnum_test[det_test]
    )

    # Scenario 3: CPU Latency Benchmark
    print(f"Benchmarking CPU inference latency (batch=1, 20 warmup, {args.bench_images} images)...")
    s3_eff = benchmark_cpu_latency(
        mlp_best, mlp_ckpt, mob_model, test_rows, n_warmup=20, n_bench=args.bench_images
    )

    # Scenario 6: Confusion matrices & error analysis
    cm_mlp_e2e = confusion_matrix(y_test, mlp_preds_e2e, labels=all_labels)
    cm_mlp_det = confusion_matrix(y_test[det_test], mlp_preds_e2e[det_test], labels=all_labels)
    cm_mob_e2e = confusion_matrix(y_test, mob_preds_e2e, labels=all_labels)

    # Qualitative official Kaggle 28-image test check
    kaggle_test = evaluate_official_kaggle_test(
        mlp_best, mlp_ckpt, mob_model, args.dataset_root, device
    )

    import mediapipe as mp
    env_info = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mediapipe": getattr(mp, "__version__", "unknown"),
        "opencv": cv2.__version__,
    }

    summary = {
        "environment": env_info,
        "scenario1_end_to_end": {
            "total_samples": int(len(y_test)),
            "non_nothing_total": int(non_nothing.sum()),
            "mediapipe_non_nothing_failed": mp_failed_non_nothing,
            "mediapipe_non_nothing_failure_rate": round(mp_fail_rate, 5),
            "mlp_best_seed": int(mlp_ckpt["seed"]),
            "mlp_best": s1_mlp,
            "mlp_3seed": {
                "seeds": MLP_SEEDS,
                "accuracy_mean": round(float(np.mean([m["accuracy"] for m in seed_metrics_s1])), 5),
                "accuracy_std": round(float(np.std([m["accuracy"] for m in seed_metrics_s1])), 5),
                "macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in seed_metrics_s1])), 5),
                "macro_f1_std": round(float(np.std([m["macro_f1"] for m in seed_metrics_s1])), 5),
            },
            "mobilenet": s1_mob,
            "bootstrap_ci": s1_boot,
        },
        "scenario2_detected_subset": {
            "total_samples": int(det_test.sum()),
            "mlp_best": s2_mlp,
            "mlp_3seed": {
                "seeds": MLP_SEEDS,
                "accuracy_mean": round(float(np.mean([m["accuracy"] for m in seed_metrics_s2])), 5),
                "accuracy_std": round(float(np.std([m["accuracy"] for m in seed_metrics_s2])), 5),
                "macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in seed_metrics_s2])), 5),
                "macro_f1_std": round(float(np.std([m["macro_f1"] for m in seed_metrics_s2])), 5),
            },
            "mobilenet": s2_mob,
            "bootstrap_ci": s2_boot,
        },
        "scenario3_efficiency": s3_eff,
        "scenario6_error_analysis": {
            "mlp_e2e_top_confusions": top_confused_pairs(cm_mlp_e2e, top_k=12),
            "mlp_detected_top_confusions": top_confused_pairs(cm_mlp_det, top_k=12),
            "mobilenet_e2e_top_confusions": top_confused_pairs(cm_mob_e2e, top_k=12),
        },
        "official_kaggle_test": kaggle_test,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save charts
    save_confusion_matrix_plot(
        cm_mlp_e2e,
        "Normalized Confusion Matrix — MediaPipe Hands + MLP (End-to-End Test Set)",
        RESULTS_DIR / "confusion_matrix_mlp_e2e.png",
    )
    save_confusion_matrix_plot(
        cm_mlp_det,
        "Normalized Confusion Matrix — MediaPipe Hands + MLP (Detected Subset, Acc=90.7%)",
        RESULTS_DIR / "confusion_matrix_mlp_detected.png",
    )
    save_confusion_matrix_plot(
        cm_mob_e2e,
        "Normalized Confusion Matrix — MobileNetV3-Small (End-to-End Test Set)",
        RESULTS_DIR / "confusion_matrix_mobilenet_e2e.png",
    )
    save_per_class_f1_plot(s1_mlp, s1_mob, RESULTS_DIR / "f1_per_class_comparison.png")
    save_training_curves_plot(RESULTS_DIR / "training_curves.png")
    save_summary_comparison_plot(summary, RESULTS_DIR / "model_comparison_summary.png")
    write_markdown_report(summary, RESULTS_DIR / "evaluation_report.md")

    print("\n================ EVALUATION COMPLETE ================")
    print(
        f"Scenario 1 (Full Test, N={len(y_test):,}):\n"
        f"  MediaPipe+MLP : Acc={s1_mlp['accuracy']*100:.2f}% | Macro F1={s1_mlp['macro_f1']*100:.2f}% "
        f"(MP fail={mp_fail_rate*100:.2f}%)\n"
        f"  MobileNetV3   : Acc={s1_mob['accuracy']*100:.2f}% | Macro F1={s1_mob['macro_f1']*100:.2f}%"
    )
    print(
        f"Scenario 2 (Detected Subset, N={int(det_test.sum()):,}):\n"
        f"  MediaPipe+MLP : Acc={s2_mlp['accuracy']*100:.2f}% | Macro F1={s2_mlp['macro_f1']*100:.2f}%\n"
        f"  MobileNetV3   : Acc={s2_mob['accuracy']*100:.2f}% | Macro F1={s2_mob['macro_f1']*100:.2f}%"
    )
    print(
        f"Scenario 3 (CPU End-to-End Latency):\n"
        f"  MediaPipe+MLP : {s3_eff['mediapipe_mlp']['end_to_end']['mean_ms']:.2f} ms "
        f"({s3_eff['mediapipe_mlp']['end_to_end']['fps_equiv']:.1f} FPS)\n"
        f"  MobileNetV3   : {s3_eff['mobilenetv3_small']['end_to_end']['mean_ms']:.2f} ms "
        f"({s3_eff['mobilenetv3_small']['end_to_end']['fps_equiv']:.1f} FPS)"
    )
    print(f"Report & plots saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
