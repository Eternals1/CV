"""Step 4: Two-phase fine-tuning of MobileNetV3-Small (Proposal Section 6.2).

Features:
- Reads the exact same data/split_manifest.csv as MediaPipe + MLP.
- Uses fast OpenCV uint8 image decoding in DataLoader workers + GPU-accelerated
  torchvision.transforms.v2 resize (224x224 bilinear), pixel augmentations, and
  ImageNet normalization (Sections 5.5 and 5.6):
    rotation +-15 deg, translation <=10%, scale 0.9-1.1,
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
    GaussianBlur(kernel=3, p=0.2). No horizontal or vertical flips.
- Phase 1: Freeze backbone, train output linear layer only (Adam lr=1e-3, 5 epochs).
- Phase 2: Unfreeze entire network (Adam lr=1e-4, early stopping patience=5 on val loss).
- Uses mixed precision (AMP) automatically when CUDA GPU is available.
- Calibrates confidence threshold tau in {0.6, 0.7, 0.8, 0.9} on validation set.
"""

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode, v2
from tqdm import tqdm

from .config import (
    CLASSES,
    DEFAULT_SEED,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MOBILENET_IMG_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SPLIT_MANIFEST_CSV,
)
from .models import (
    build_mobilenetv3_small,
    count_parameters,
    freeze_mobilenet_backbone,
    unfreeze_mobilenet_all,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ManifestImageDataset(Dataset):
    """Standard PIL dataset backed by split_manifest.csv (used by evaluation script)."""

    def __init__(self, rows: List[Dict], transform=None) -> None:
        self.paths = [r["abs_path"] for r in rows]
        self.labels = [int(r["class_idx"]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, self.labels[idx]


class FastRawImageDataset(Dataset):
    """Ultra-fast OpenCV uint8 loader (returns CHW uint8 tensor, resized & augmented on GPU)."""

    def __init__(self, rows: List[Dict]) -> None:
        self.paths = [r["abs_path"] for r in rows]
        self.labels = [int(r["class_idx"]) for r in rows]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # CHW uint8 (3, 200, 200) — minimal CPU & PCIe overhead
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        return tensor, self.labels[idx]


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """Standard PIL transforms matching Sections 5.5 and 5.6 (used by evaluation)."""
    train_tf = transforms.Compose(
        [
            transforms.Resize(
                (MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomAffine(
                degrees=15,
                translate=(0.10, 0.10),
                scale=(0.90, 1.10),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.02,
            ),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(
                (MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_gpu_transforms():
    """Vectorized GPU transforms matching Sections 5.5 and 5.6."""
    gpu_resize = v2.Resize(
        (MOBILENET_IMG_SIZE, MOBILENET_IMG_SIZE),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    gpu_aug = v2.Compose(
        [
            v2.RandomAffine(
                degrees=15,
                translate=(0.10, 0.10),
                scale=(0.90, 1.10),
                interpolation=InterpolationMode.BILINEAR,
            ),
            v2.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.02,
            ),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3)], p=0.2),
        ]
    )
    gpu_norm = v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return gpu_resize, gpu_aug, gpu_norm


def apply_gpu_train_batch(
    xb_uint8: torch.Tensor,
    gpu_resize,
    gpu_aug,
    gpu_norm,
    sub_groups: int = 4,
) -> torch.Tensor:
    """Convert uint8 batch to float, resize to 224x224, augment in sub-groups, and normalize."""
    x = xb_uint8.float().div_(255.0)
    x = gpu_resize(x)
    if sub_groups > 1 and x.shape[0] >= sub_groups:
        chunks = torch.chunk(x, sub_groups, dim=0)
        x = torch.cat([gpu_aug(c) for c in chunks], dim=0)
    else:
        x = gpu_aug(x)
    return gpu_norm(x)


def apply_gpu_eval_batch(xb_uint8: torch.Tensor, gpu_resize, gpu_norm) -> torch.Tensor:
    x = xb_uint8.float().div_(255.0)
    x = gpu_resize(x)
    return gpu_norm(x)


def load_subset_rows(manifest_path: Path, subset: str) -> List[Dict]:
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["subset"] == subset:
                rows.append(row)
    return rows


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    gpu_resize,
    gpu_norm,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_targets = []
    all_preds = []
    all_confs = []

    with torch.no_grad():
        for xb_u8, yb in loader:
            xb = apply_gpu_eval_batch(xb_u8.to(device, non_blocking=True), gpu_resize, gpu_norm)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            probs = torch.softmax(logits.float(), dim=1)
            confs, preds = probs.max(dim=1)

            total_loss += float(loss.item()) * len(yb)
            total_n += len(yb)
            all_targets.append(yb.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_confs.append(confs.cpu().numpy())

    return (
        total_loss / max(1, total_n),
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_confs),
    )


def calibrate_tau(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confs: np.ndarray,
    candidates=(0.6, 0.7, 0.8, 0.9),
) -> Tuple[float, List[Dict]]:
    results = []
    best_tau = 0.7
    best_score = -1.0
    for tau in candidates:
        mask = confs >= tau
        cov = float(mask.mean()) if len(mask) else 0.0
        acc = float((y_pred[mask] == y_true[mask]).mean()) if mask.any() else 0.0
        score = (2 * acc * cov / (acc + cov)) if (acc + cov) > 0 else 0.0
        results.append(
            {
                "tau": tau,
                "coverage": round(cov, 4),
                "accepted_accuracy": round(acc, 4),
                "harmonic_score": round(score, 4),
            }
        )
        if score > best_score:
            best_score = score
            best_tau = tau
    return best_tau, results


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    gpu_resize,
    gpu_aug,
    gpu_norm,
    desc: str,
) -> float:
    model.train()
    running_loss = 0.0
    total_n = 0
    for xb_u8, yb in tqdm(loader, desc=desc, leave=False):
        xb = apply_gpu_train_batch(
            xb_u8.to(device, non_blocking=True), gpu_resize, gpu_aug, gpu_norm
        )
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, yb)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item()) * len(yb)
        total_n += len(yb)

    return running_loss / max(1, total_n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-phase fine-tuning of MobileNetV3-Small")
    parser.add_argument("--manifest", type=Path, default=SPLIT_MANIFEST_CSV)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--phase1-epochs", type=int, default=5)
    parser.add_argument("--phase2-epochs", type=int, default=15)
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = (device.type == "cuda")
    print(f"Training MobileNetV3-Small on device: {device} (AMP={use_amp}, GPU-v2 aug)")

    train_rows = load_subset_rows(args.manifest, "train")
    val_rows = load_subset_rows(args.manifest, "val")
    print(f"Loaded manifest: train={len(train_rows):,}, val={len(val_rows):,}")

    train_ds = FastRawImageDataset(train_rows)
    val_ds = FastRawImageDataset(val_rows)

    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": (device.type == "cuda"),
        "persistent_workers": (args.workers > 0),
        "prefetch_factor": 4 if args.workers > 0 else None,
    }
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **loader_kwargs)

    gpu_resize, gpu_aug, gpu_norm = build_gpu_transforms()

    model = build_mobilenetv3_small(num_classes=NUM_CLASSES, pretrained=True).to(device)
    total_params, _ = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {
        "phase": [],
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "epoch_sec": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    t_total = time.perf_counter()

    # ---------------- Phase 1: Train output head only ----------------
    freeze_mobilenet_backbone(model)
    _, phase1_trainable = count_parameters(model)
    print(
        f"\n--- Phase 1: Head-only training ({args.phase1_epochs} epochs, lr={args.phase1_lr}, "
        f"trainable={phase1_trainable:,}/{total_params:,}) ---"
    )
    opt1 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.phase1_lr,
    )

    global_epoch = 0
    for ep in range(1, args.phase1_epochs + 1):
        global_epoch += 1
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(
            model, train_loader, opt1, criterion, scaler, device, use_amp,
            gpu_resize, gpu_aug, gpu_norm,
            desc=f"P1 Ep {ep}/{args.phase1_epochs}",
        )
        val_loss, y_true, y_pred, _ = evaluate_loader(
            model, val_loader, criterion, device, use_amp, gpu_resize, gpu_norm
        )
        val_acc = float(accuracy_score(y_true, y_pred))
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        ep_sec = time.perf_counter() - t0

        history["phase"].append(1)
        history["epoch"].append(global_epoch)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))
        history["epoch_sec"].append(round(ep_sec, 1))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = global_epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  [P1 Ep {ep:2d}/{args.phase1_epochs}] train_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}% | "
            f"val_f1={val_f1*100:.2f}% | {ep_sec:.1f}s",
            flush=True,
        )

    # ---------------- Phase 2: Full-network fine-tuning ----------------
    unfreeze_mobilenet_all(model)
    _, phase2_trainable = count_parameters(model)
    print(
        f"\n--- Phase 2: Full fine-tuning (up to {args.phase2_epochs} epochs, lr={args.phase2_lr}, "
        f"patience={args.patience}, trainable={phase2_trainable:,}/{total_params:,}) ---"
    )
    opt2 = torch.optim.Adam(model.parameters(), lr=args.phase2_lr)
    no_improve = 0

    for ep in range(1, args.phase2_epochs + 1):
        global_epoch += 1
        t0 = time.perf_counter()
        tr_loss = train_one_epoch(
            model, train_loader, opt2, criterion, scaler, device, use_amp,
            gpu_resize, gpu_aug, gpu_norm,
            desc=f"P2 Ep {ep}/{args.phase2_epochs}",
        )
        val_loss, y_true, y_pred, _ = evaluate_loader(
            model, val_loader, criterion, device, use_amp, gpu_resize, gpu_norm
        )
        val_acc = float(accuracy_score(y_true, y_pred))
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        ep_sec = time.perf_counter() - t0

        history["phase"].append(2)
        history["epoch"].append(global_epoch)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))
        history["epoch_sec"].append(round(ep_sec, 1))

        improved = val_loss < best_val_loss - 1e-4
        if improved:
            best_val_loss = val_loss
            best_epoch = global_epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        marker = " *" if improved else ""
        print(
            f"  [P2 Ep {ep:2d}/{args.phase2_epochs}] train_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}% | "
            f"val_f1={val_f1*100:.2f}% | {ep_sec:.1f}s{marker}",
            flush=True,
        )

        if no_improve >= args.patience:
            print(f"  Early stopping triggered at Phase 2 epoch {ep} (patience={args.patience}).", flush=True)
            break

    total_elapsed = time.perf_counter() - t_total
    model.load_state_dict(best_state)

    final_val_loss, y_true, y_pred, confs = evaluate_loader(
        model, val_loader, criterion, device, use_amp, gpu_resize, gpu_norm
    )
    final_val_acc = float(accuracy_score(y_true, y_pred))
    final_val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    best_tau, tau_table = calibrate_tau(y_true, y_pred, confs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = MODELS_DIR / "mobilenetv3_small.pt"
    ckpt = {
        "model_type": "mobilenetv3_small",
        "state_dict": model.cpu().state_dict(),
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
        "img_size": MOBILENET_IMG_SIZE,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "seed": args.seed,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "val_loss": round(final_val_loss, 5),
        "val_acc": round(final_val_acc, 5),
        "val_macro_f1": round(final_val_f1, 5),
        "recommended_tau": best_tau,
        "recommended_frames": 8,
    }
    torch.save(ckpt, ckpt_path)

    out = {
        "device": str(device),
        "use_amp": use_amp,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "phase1_epochs": args.phase1_epochs,
        "phase1_lr": args.phase1_lr,
        "phase2_max_epochs": args.phase2_epochs,
        "phase2_lr": args.phase2_lr,
        "patience": args.patience,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_val_loss": round(final_val_loss, 5),
        "best_val_acc": round(final_val_acc, 5),
        "best_val_macro_f1": round(final_val_f1, 5),
        "recommended_tau": best_tau,
        "tau_calibration": tau_table,
        "total_train_sec": round(total_elapsed, 1),
        "history": history,
    }
    hist_path = RESULTS_DIR / "mobilenet_training_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== MobileNetV3-Small Training Complete in {total_elapsed/60:.1f} min ===")
    print(f"Best checkpoint : {ckpt_path} (epoch {best_epoch})")
    print(f"Val Accuracy    : {final_val_acc*100:.2f}% | Val Macro F1: {final_val_f1*100:.2f}% | tau={best_tau}")
    print(f"History saved   : {hist_path}")


if __name__ == "__main__":
    main()
