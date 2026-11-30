"""Step 2: MediaPipe feasibility check and full-dataset landmark extraction.

Follows Proposal Section 5.5, 6.1, and 6.3:
1. Feasibility check on a stratified sample of 50 training images per class
   (excluding `nothing`). Tests default config (200x200, conf=0.5); if failure
   rate > 10%, tests upscaling (400x400) and lower confidence thresholds (0.3, 0.2),
   selecting the best configuration and recording the diagnostic results.
2. Checks handedness distribution on the dataset (for webcam orientation consistency).
3. Runs multi-process MediaPipe HandLandmarker extraction across all 81,200 images
   in split_manifest.csv and caches features, labels, detected flags, and metadata
   to data/landmarks_cache.npz.
"""

import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .config import (
    CLASSES,
    DATA_DIR,
    HAND_LANDMARKER_MODEL,
    LANDMARKS_CACHE_NPZ,
    MEDIAPIPE_FEASIBILITY_JSON,
    NOTHING_CLASS,
    SPLIT_MANIFEST_CSV,
)
from .landmarks import HandLandmarkExtractor

# Global worker state for ProcessPoolExecutor
_WORKER_EXTRACTOR: Optional[HandLandmarkExtractor] = None


def _init_worker(model_path: str, min_conf: float, upscale_to: Optional[int]) -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = HandLandmarkExtractor(
        model_path=Path(model_path),
        running_mode="IMAGE",
        min_detection_confidence=min_conf,
        min_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
        upscale_to=upscale_to,
    )


def _process_chunk(paths: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    assert _WORKER_EXTRACTOR is not None
    n = len(paths)
    feats = np.zeros((n, 63), dtype=np.float32)
    detected = np.zeros(n, dtype=bool)
    handedness_list: List[str] = []

    for i, path in enumerate(paths):
        bgr = cv2.imread(path)
        if bgr is None:
            handedness_list.append("")
            continue
        res = _WORKER_EXTRACTOR.extract_bgr(bgr)
        if res.detected and res.features is not None:
            feats[i] = res.features
            detected[i] = True
            handedness_list.append(res.handedness or "")
        else:
            handedness_list.append("")
    return feats, detected, handedness_list


def load_manifest(manifest_path: Path = SPLIT_MANIFEST_CSV) -> List[Dict]:
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["class_idx"] = int(row["class_idx"])
            row["file_num"] = int(row["file_num"])
            rows.append(row)
    return rows


def run_feasibility_check(
    manifest_rows: List[Dict],
    samples_per_class: int = 50,
    workers: int = 8,
) -> Dict:
    """Test MediaPipe detection rates across stratified sample of train images (excl. nothing)."""
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    for r in manifest_rows:
        if r["subset"] == "train" and r["label"] != NOTHING_CLASS:
            by_class[r["label"]].append(r)

    sample_rows: List[Dict] = []
    for label in CLASSES:
        if label == NOTHING_CLASS:
            continue
        cls_rows = by_class[label]
        step = max(1, len(cls_rows) // samples_per_class)
        picked = cls_rows[::step][:samples_per_class]
        sample_rows.extend(picked)

    sample_paths = [r["abs_path"] for r in sample_rows]
    print(f"\nRunning MediaPipe feasibility check on {len(sample_paths)} stratified train images (excl. nothing)...")

    # Progressive fallback configs matching Section 6.3
    candidate_configs = [
        {"name": "default_200px_conf0.5", "upscale_to": None, "min_conf": 0.5},
        {"name": "upscale_400px_conf0.5", "upscale_to": 400, "min_conf": 0.5},
        {"name": "upscale_400px_conf0.3", "upscale_to": 400, "min_conf": 0.3},
        {"name": "upscale_400px_conf0.2", "upscale_to": 400, "min_conf": 0.2},
    ]

    trials = []
    chosen_cfg = candidate_configs[0]
    best_det_rate = -1.0

    chunk_size = max(1, len(sample_paths) // (workers * 2))
    chunks = [sample_paths[i : i + chunk_size] for i in range(0, len(sample_paths), chunk_size)]

    for cfg in candidate_configs:
        t0 = time.perf_counter()
        all_det = []
        all_hand = []
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(HAND_LANDMARKER_MODEL), cfg["min_conf"], cfg["upscale_to"]),
        ) as ex:
            for _, det, hands in ex.map(_process_chunk, chunks):
                all_det.append(det)
                all_hand.extend(hands)
        elapsed = time.perf_counter() - t0
        det_arr = np.concatenate(all_det)
        det_rate = float(det_arr.mean())
        fail_rate = 1.0 - det_rate

        per_class_det = {}
        for label in CLASSES:
            if label == NOTHING_CLASS:
                continue
            idxs = [i for i, r in enumerate(sample_rows) if r["label"] == label]
            per_class_det[label] = float(det_arr[idxs].mean())

        hand_counts = Counter(h for h in all_hand if h)
        trial_info = {
            **cfg,
            "samples": len(sample_paths),
            "detection_rate": round(det_rate, 4),
            "failure_rate": round(fail_rate, 4),
            "elapsed_sec": round(elapsed, 2),
            "handedness_counts": dict(hand_counts),
            "lowest_5_classes": sorted(per_class_det.items(), key=lambda kv: kv[1])[:5],
        }
        trials.append(trial_info)
        print(
            f"  [{cfg['name']}] detection={det_rate*100:.2f}% | failure={fail_rate*100:.2f}% "
            f"| handedness={dict(hand_counts)} | time={elapsed:.1f}s"
        )

        if det_rate > best_det_rate:
            best_det_rate = det_rate
            chosen_cfg = cfg

        # Proposal criterion: stop early if default meets <= 10% failure rate,
        # OR continue through candidates to pick the highest detection rate if default > 10%.
        if fail_rate <= 0.10:
            break

    report = {
        "samples_per_class": samples_per_class,
        "total_sampled_images": len(sample_paths),
        "trials": trials,
        "selected_config": chosen_cfg,
        "selected_detection_rate": round(best_det_rate, 4),
        "selected_failure_rate": round(1.0 - best_det_rate, 4),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(MEDIAPIPE_FEASIBILITY_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Selected MediaPipe config: {chosen_cfg} (detection={best_det_rate*100:.2f}%)")
    return report


def extract_all_landmarks(
    manifest_rows: List[Dict],
    min_conf: float,
    upscale_to: Optional[int],
    workers: int = 8,
    chunk_size: int = 250,
) -> Dict:
    """Extract landmarks for all train, val, and test rows in split_manifest.csv."""
    paths = [r["abs_path"] for r in manifest_rows]
    labels = np.array([r["class_idx"] for r in manifest_rows], dtype=np.int64)
    file_nums = np.array([r["file_num"] for r in manifest_rows], dtype=np.int32)
    subsets = np.array([r["subset"] for r in manifest_rows])

    chunks = [paths[i : i + chunk_size] for i in range(0, len(paths), chunk_size)]
    print(
        f"\nExtracting landmarks for {len(paths):,} images "
        f"(upscale_to={upscale_to}, min_conf={min_conf}, workers={workers})..."
    )

    t0 = time.perf_counter()
    feat_parts = []
    det_parts = []
    hand_counts: Counter = Counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(HAND_LANDMARKER_MODEL), min_conf, upscale_to),
    ) as ex:
        for feats, det, hands in tqdm(
            ex.map(_process_chunk, chunks),
            total=len(chunks),
            unit="chunk",
            desc="MediaPipe extraction",
        ):
            feat_parts.append(feats)
            det_parts.append(det)
            hand_counts.update(h for h in hands if h)

    elapsed = time.perf_counter() - t0
    all_features = np.concatenate(feat_parts, axis=0)
    all_detected = np.concatenate(det_parts, axis=0)

    # Save structured subset arrays into compressed .npz
    save_dict = {
        "classes": np.array(CLASSES),
        "min_conf": np.array(min_conf, dtype=np.float32),
        "upscale_to": np.array(-1 if upscale_to is None else upscale_to, dtype=np.int32),
    }

    stats = {
        "extraction_elapsed_sec": round(elapsed, 2),
        "min_conf": min_conf,
        "upscale_to": upscale_to,
        "handedness_counts": dict(hand_counts),
        "subsets": {},
    }

    for subset_name in ("train", "val", "test"):
        mask = subsets == subset_name
        sub_X = all_features[mask]
        sub_y = labels[mask]
        sub_det = all_detected[mask]
        sub_fnum = file_nums[mask]

        save_dict[f"X_{subset_name}"] = sub_X
        save_dict[f"y_{subset_name}"] = sub_y
        save_dict[f"detected_{subset_name}"] = sub_det
        save_dict[f"file_num_{subset_name}"] = sub_fnum

        non_nothing = sub_y != CLASSES.index(NOTHING_CLASS)
        is_nothing = sub_y == CLASSES.index(NOTHING_CLASS)
        stats["subsets"][subset_name] = {
            "total": int(mask.sum()),
            "non_nothing_total": int(non_nothing.sum()),
            "non_nothing_detected": int((sub_det & non_nothing).sum()),
            "non_nothing_detection_rate": round(float(sub_det[non_nothing].mean()), 4),
            "non_nothing_failure_rate": round(float(1.0 - sub_det[non_nothing].mean()), 4),
            "nothing_total": int(is_nothing.sum()),
            "nothing_false_positives": int((sub_det & is_nothing).sum()),
        }

    np.savez_compressed(LANDMARKS_CACHE_NPZ, **save_dict)

    # Append extraction stats to feasibility JSON for complete provenance
    if MEDIAPIPE_FEASIBILITY_JSON.exists():
        with open(MEDIAPIPE_FEASIBILITY_JSON, "r", encoding="utf-8") as f:
            feas = json.load(f)
    else:
        feas = {}
    feas["full_extraction"] = stats
    with open(MEDIAPIPE_FEASIBILITY_JSON, "w", encoding="utf-8") as f:
        json.dump(feas, f, indent=2)

    print(f"\n=== Landmark Extraction Complete in {elapsed:.1f}s ===")
    for sname, sinfo in stats["subsets"].items():
        print(
            f"  {sname:5s}: non-nothing detected = {sinfo['non_nothing_detected']:,}/"
            f"{sinfo['non_nothing_total']:,} ({sinfo['non_nothing_detection_rate']*100:.2f}%) | "
            f"nothing FP = {sinfo['nothing_false_positives']}/{sinfo['nothing_total']}"
        )
    print(f"Saved cache: {LANDMARKS_CACHE_NPZ}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MediaPipe feasibility check & extract landmarks")
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST_CSV)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--samples-per-class", type=int, default=50)
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    feas = run_feasibility_check(rows, samples_per_class=args.samples_per_class, workers=args.workers)
    cfg = feas["selected_config"]
    extract_all_landmarks(
        rows,
        min_conf=cfg["min_conf"],
        upscale_to=cfg["upscale_to"],
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
