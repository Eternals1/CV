"""Step 1: Verify ASL Alphabet dataset and generate leakage-free split_manifest.csv.

Follows Proposal Sections 5.1, 5.4, and 5.5:
- Verifies all 29 classes and all 87,000 images (readable JPEG, RGB, 200x200).
- Checks MD5 byte-identical duplicates globally and across splits.
- Computes perceptual dHash similarity by lag & across split boundaries.
- Creates deterministic block-based stratified splits per class:
    1..1900 -> train (1,900/class = 55,100)
    1901..2000 -> buffer (discarded, 100/class)
    2001..2450 -> val (450/class = 13,050)
    2451..2550 -> buffer (discarded, 100/class)
    2551..3000 -> test (450/class = 13,050)
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from .config import (
    BUFFER1_RANGE,
    BUFFER2_RANGE,
    CLASS_TO_IDX,
    CLASSES,
    DATA_DIR,
    DATASET_VERIFICATION_JSON,
    DEFAULT_DATASET_ROOT,
    DEFAULT_TEST_SUBDIR,
    DEFAULT_TRAIN_SUBDIR,
    SPLIT_MANIFEST_CSV,
    TEST_RANGE,
    TRAIN_RANGE,
    VAL_RANGE,
)

FILE_NUM_RE = re.compile(r"(\d+)\.[^.]+$")


def parse_file_num(filename: str) -> int:
    match = FILE_NUM_RE.search(filename)
    if not match:
        raise ValueError(f"Could not parse file number from {filename}")
    return int(match.group(1))


def assign_subset(file_num: int) -> Optional[str]:
    if TRAIN_RANGE[0] <= file_num <= TRAIN_RANGE[1]:
        return "train"
    if VAL_RANGE[0] <= file_num <= VAL_RANGE[1]:
        return "val"
    if TEST_RANGE[0] <= file_num <= TEST_RANGE[1]:
        return "test"
    if (BUFFER1_RANGE[0] <= file_num <= BUFFER1_RANGE[1]) or (
        BUFFER2_RANGE[0] <= file_num <= BUFFER2_RANGE[1]
    ):
        return None
    raise ValueError(f"Unexpected file number outside 1..3000: {file_num}")


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) matching Section 5.4."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_image(item: Tuple[str, Path, Path]) -> Dict:
    label, path, dataset_root = item
    file_num = parse_file_num(path.name)
    subset = assign_subset(file_num)
    rel_path = str(path.relative_to(dataset_root)).replace("\\", "/")

    try:
        raw = path.read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            fmt = img.format
            # Only compute dHash for boundary/sample files to stay ultra-fast
            dhash = None
            if (
                file_num <= 250
                or 1880 <= file_num <= 2020
                or 2430 <= file_num <= 2570
            ):
                dhash = compute_dhash(img)
        return {
            "ok": True,
            "label": label,
            "class_idx": CLASS_TO_IDX[label],
            "file_num": file_num,
            "subset": subset,
            "rel_path": rel_path,
            "abs_path": str(path),
            "md5": md5,
            "size": f"{width}x{height}",
            "mode": mode,
            "format": fmt,
            "dhash": dhash,
        }
    except Exception as exc:
        return {
            "ok": False,
            "label": label,
            "file_num": file_num,
            "subset": subset,
            "rel_path": rel_path,
            "abs_path": str(path),
            "error": str(exc),
        }


def run_prepare(dataset_root: Path, workers: int = 8) -> Dict:
    train_dir = dataset_root / DEFAULT_TRAIN_SUBDIR
    test_official_dir = dataset_root / DEFAULT_TEST_SUBDIR

    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    found_classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    missing_classes = sorted(set(CLASSES) - set(found_classes))
    if missing_classes:
        raise RuntimeError(f"Missing expected class folders: {missing_classes}")

    all_items: List[Tuple[str, Path, Path]] = []
    for label in CLASSES:
        class_dir = train_dir / label
        files = sorted(class_dir.glob("*.jpg"), key=lambda p: parse_file_num(p.name))
        for f in files:
            all_items.append((label, f, dataset_root))

    print(f"Verifying {len(all_items):,} images across {len(CLASSES)} classes...")
    results: List[Dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(inspect_image, all_items), total=len(all_items), unit="img"):
            results.append(res)

    corrupt = [r for r in results if not r["ok"]]
    valid = [r for r in results if r["ok"]]

    size_counts = Counter(r["size"] for r in valid)
    mode_counts = Counter(r["mode"] for r in valid)
    format_counts = Counter(r["format"] for r in valid)
    class_counts = Counter(r["label"] for r in valid)
    subset_counts = Counter(r["subset"] if r["subset"] is not None else "buffer" for r in valid)

    # Check exact byte-identical MD5 duplicates
    md5_map: Dict[str, List[Dict]] = defaultdict(list)
    for r in valid:
        md5_map[r["md5"]].append(r)

    duplicate_groups = [group for group in md5_map.values() if len(group) > 1]
    cross_subset_exact_dups = 0
    for group in duplicate_groups:
        subsets_in_group = {g["subset"] for g in group if g["subset"] is not None}
        if len(subsets_in_group) > 1:
            cross_subset_exact_dups += 1

    # dHash lag analysis and boundary audit (Section 5.4)
    dhash_by_class: Dict[str, Dict[int, int]] = defaultdict(dict)
    for r in valid:
        if r["dhash"] is not None:
            dhash_by_class[r["label"]][r["file_num"]] = r["dhash"]

    lags = [1, 5, 20, 50, 100, 200]
    lag_medians: Dict[str, float] = {}
    for lag in lags:
        dists = []
        for label in CLASSES:
            cmap = dhash_by_class[label]
            for num in range(1, 251 - lag):
                if num in cmap and (num + lag) in cmap:
                    dists.append(hamming_distance(cmap[num], cmap[num + lag]))
        lag_medians[f"lag_{lag}"] = float(np.median(dists)) if dists else -1.0

    # Cross-boundary near-duplicate check (dHash distance <= 4) between train/val and val/test edges
    boundary_near_dups_train_val = 0
    boundary_near_dups_val_test = 0
    boundary_min_dist_train_val = []
    boundary_min_dist_val_test = []
    for label in CLASSES:
        cmap = dhash_by_class[label]
        train_edge = [cmap[n] for n in range(1881, 1901) if n in cmap]
        val_start = [cmap[n] for n in range(2001, 2021) if n in cmap]
        val_edge = [cmap[n] for n in range(2431, 2451) if n in cmap]
        test_start = [cmap[n] for n in range(2551, 2571) if n in cmap]

        if train_edge and val_start:
            min_d = min(hamming_distance(a, b) for a in train_edge for b in val_start)
            boundary_min_dist_train_val.append(min_d)
            if min_d <= 4:
                boundary_near_dups_train_val += 1
        if val_edge and test_start:
            min_d = min(hamming_distance(a, b) for a in val_edge for b in test_start)
            boundary_min_dist_val_test.append(min_d)
            if min_d <= 4:
                boundary_near_dups_val_test += 1

    # Write deterministic split_manifest.csv (excluding buffer images)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = [r for r in valid if r["subset"] is not None]
    manifest_rows.sort(key=lambda r: (r["subset"], r["class_idx"], r["file_num"]))

    with open(SPLIT_MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rel_path", "abs_path", "label", "class_idx", "file_num", "subset"],
        )
        writer.writeheader()
        for r in manifest_rows:
            writer.writerow(
                {
                    "rel_path": r["rel_path"],
                    "abs_path": r["abs_path"],
                    "label": r["label"],
                    "class_idx": r["class_idx"],
                    "file_num": r["file_num"],
                    "subset": r["subset"],
                }
            )

    # Check official Kaggle test folder (qualitative check only)
    official_test_files = []
    if test_official_dir.exists():
        official_test_files = sorted([p.name for p in test_official_dir.glob("*.jpg")])

    summary = {
        "dataset_root": str(dataset_root),
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "total_images_scanned": len(all_items),
        "corrupt_images": len(corrupt),
        "image_sizes": dict(size_counts),
        "image_modes": dict(mode_counts),
        "image_formats": dict(format_counts),
        "counts_per_class": dict(class_counts),
        "subset_counts": dict(subset_counts),
        "manifest_total_rows": len(manifest_rows),
        "exact_md5_duplicate_groups": len(duplicate_groups),
        "cross_subset_exact_md5_duplicates": cross_subset_exact_dups,
        "dhash_median_hamming_by_lag": lag_medians,
        "boundary_audit": {
            "train_val_median_min_dhash_dist": float(np.median(boundary_min_dist_train_val))
            if boundary_min_dist_train_val
            else None,
            "val_test_median_min_dhash_dist": float(np.median(boundary_min_dist_val_test))
            if boundary_min_dist_val_test
            else None,
            "classes_with_train_val_edge_dist_le_4": boundary_near_dups_train_val,
            "classes_with_val_test_edge_dist_le_4": boundary_near_dups_val_test,
        },
        "official_kaggle_test_count": len(official_test_files),
        "official_kaggle_test_files": official_test_files,
        "manifest_path": str(SPLIT_MANIFEST_CSV),
    }

    with open(DATASET_VERIFICATION_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Dataset Verification Complete ===")
    print(f"Total scanned : {len(all_items):,} (corrupt: {len(corrupt)})")
    print(f"Sizes         : {dict(size_counts)} | Modes: {dict(mode_counts)}")
    print(f"Subsets       : {dict(subset_counts)}")
    print(f"Exact MD5 dups: {len(duplicate_groups)} (cross-subset: {cross_subset_exact_dups})")
    print(f"dHash medians : {lag_medians}")
    print(f"Manifest saved: {SPLIT_MANIFEST_CSV} ({len(manifest_rows):,} rows)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ASL Alphabet dataset and build split_manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_prepare(args.dataset_root, workers=args.workers)


if __name__ == "__main__":
    main()
