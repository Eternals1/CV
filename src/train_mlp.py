"""Step 3: Tune and train MediaPipe Hands + MLP classifier (Proposal Section 6.1).

Features:
- Reads cached landmarks from data/landmarks_cache.npz (exact split_manifest.csv split).
- Excludes undetected training samples and handles `nothing` transparently per Section 6.1.
- Applies on-the-fly coordinate augmentation (2D rotation +-15 deg, scaling 0.9-1.1,
  Gaussian noise proportional to per-feature training std).
- Performs validation-only hyperparameter tuning (hidden sizes, dropout, lr, noise).
- Trains final selected configuration across 3 seeds (42, 43, 44) with Adam,
  ReduceLROnPlateau(factor=0.5, patience=4), and EarlyStopping(patience=10 on val loss).
- Calibrates webcam confidence threshold tau in {0.6, 0.7, 0.8, 0.9} on val set.
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    CLASSES,
    LANDMARKS_CACHE_NPZ,
    MLP_SEEDS,
    MODELS_DIR,
    NOTHING_CLASS,
    NOTHING_IDX,
    RESULTS_DIR,
)
from .models import LandmarkMLP, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_landmarks_batch(
    x: torch.Tensor,
    feature_std: torch.Tensor,
    noise_ratio: float = 0.05,
    max_angle_deg: float = 15.0,
    scale_range: Tuple[float, float] = (0.9, 1.1),
) -> torch.Tensor:
    """Apply on-the-fly 2D rotation, isotropic scaling, and Gaussian noise on (B, 63) landmarks."""
    bsz = x.shape[0]
    pts = x.view(bsz, 21, 3).clone()

    # 1. Random 2D rotation around wrist (0, 0) in x-y plane
    angles = (torch.rand(bsz, device=x.device) * 2.0 - 1.0) * (max_angle_deg * np.pi / 180.0)
    cos_a = torch.cos(angles).unsqueeze(1)
    sin_a = torch.sin(angles).unsqueeze(1)
    px = pts[:, :, 0]
    py = pts[:, :, 1]
    rot_x = px * cos_a - py * sin_a
    rot_y = px * sin_a + py * cos_a
    pts[:, :, 0] = rot_x
    pts[:, :, 1] = rot_y

    # 2. Random scaling (0.9 - 1.1)
    scales = torch.empty(bsz, 1, 1, device=x.device).uniform_(scale_range[0], scale_range[1])
    pts = pts * scales

    flat = pts.view(bsz, 63)

    # 3. Additive Gaussian noise proportional to per-feature training std
    if noise_ratio > 0.0:
        noise = torch.randn_like(flat) * (feature_std * noise_ratio)
        flat = flat + noise
        # Keep wrist anchor at exact origin
        flat[:, 0:3] = 0.0

    return flat


def predict_mlp_full(
    model: nn.Module,
    X: np.ndarray,
    detected: np.ndarray,
    mlp_to_global: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict full subset end-to-end: undetected -> NOTHING_IDX (conf=1.0), detected -> MLP."""
    model.eval()
    n = len(X)
    preds = np.full(n, NOTHING_IDX, dtype=np.int64)
    confs = np.ones(n, dtype=np.float32)

    det_indices = np.where(detected)[0]
    if len(det_indices) == 0:
        return preds, confs

    with torch.no_grad():
        for start in range(0, len(det_indices), batch_size):
            batch_idx = det_indices[start : start + batch_size]
            xb = torch.from_numpy(X[batch_idx]).to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            max_prob, local_pred = probs.max(dim=1)
            preds[batch_idx] = mlp_to_global[local_pred.cpu().numpy()]
            confs[batch_idx] = max_prob.cpu().numpy()

    return preds, confs


def train_single_run(
    X_train: np.ndarray,
    y_train_local: np.ndarray,
    X_val: np.ndarray,
    y_val_global: np.ndarray,
    det_val: np.ndarray,
    y_val_local_det: np.ndarray,
    X_val_det: np.ndarray,
    mlp_to_global: np.ndarray,
    feature_std: np.ndarray,
    hidden_dims: Sequence[int],
    dropout: float,
    lr: float,
    noise_ratio: float,
    seed: int,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    verbose: bool = False,
) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    num_mlp_classes = len(mlp_to_global)
    model = LandmarkMLP(
        input_dim=63,
        hidden_dims=hidden_dims,
        num_classes=num_mlp_classes,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train_local),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_det_t = torch.from_numpy(X_val_det).to(device)
    y_val_det_t = torch.from_numpy(y_val_local_det).to(device)
    feat_std_t = torch.from_numpy(feature_std).to(device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc_det": [],
        "val_macro_f1_det": [],
        "lr": [],
    }

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb = augment_landmarks_batch(xb, feat_std_t, noise_ratio=noise_ratio)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)

        train_loss = running_loss / max(1, n_seen)

        # Evaluate on detected validation subset for clean val loss & early stopping
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_det_t)
            val_loss = float(criterion(val_logits, y_val_det_t).item())
            val_preds_local = val_logits.argmax(dim=1).cpu().numpy()

        val_acc_det = float(accuracy_score(y_val_local_det, val_preds_local))
        val_f1_det = float(f1_score(y_val_local_det, val_preds_local, average="macro", zero_division=0))
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc_det"].append(round(val_acc_det, 5))
        history["val_macro_f1_det"].append(round(val_f1_det, 5))
        history["lr"].append(cur_lr)

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 10 == 0 or no_improve == patience):
            print(
                f"    Epoch {epoch:3d}/{max_epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_f1_det={val_f1_det:.4f} | lr={cur_lr:.2e}"
            )

        if no_improve >= patience:
            break

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)

    # Compute final end-to-end and detected-subset validation metrics
    val_preds_e2e, val_confs_e2e = predict_mlp_full(model, X_val, det_val, mlp_to_global, device)
    val_acc_e2e = float(accuracy_score(y_val_global, val_preds_e2e))
    val_f1_e2e = float(f1_score(y_val_global, val_preds_e2e, average="macro", zero_division=0))

    val_preds_det_global = val_preds_e2e[det_val]
    val_y_det_global = y_val_global[det_val]
    val_acc_det_final = float(accuracy_score(val_y_det_global, val_preds_det_global))
    val_f1_det_final = float(
        f1_score(val_y_det_global, val_preds_det_global, average="macro", zero_division=0)
    )

    total_params, trainable_params = count_parameters(model)
    summary = {
        "seed": seed,
        "hidden_dims": list(hidden_dims),
        "dropout": dropout,
        "lr": lr,
        "noise_ratio": noise_ratio,
        "epochs_trained": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "val_acc_e2e": round(val_acc_e2e, 5),
        "val_macro_f1_e2e": round(val_f1_e2e, 5),
        "val_acc_detected": round(val_acc_det_final, 5),
        "val_macro_f1_detected": round(val_f1_det_final, 5),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_elapsed_sec": round(elapsed, 2),
        "history": history,
    }
    return model, summary


def calibrate_tau(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confs: np.ndarray,
    detected: np.ndarray,
    candidates: Sequence[float] = (0.6, 0.7, 0.8, 0.9),
) -> Tuple[float, List[Dict]]:
    """Evaluate confidence thresholds tau in {0.6, 0.7, 0.8, 0.9} on validation detected samples."""
    det_y = y_true[detected]
    det_p = y_pred[detected]
    det_c = confs[detected]

    results = []
    best_tau = 0.7
    best_score = -1.0

    for tau in candidates:
        mask = det_c >= tau
        coverage = float(mask.mean()) if len(mask) else 0.0
        acc = float((det_p[mask] == det_y[mask]).mean()) if mask.any() else 0.0
        # Harmonic balance of accepted accuracy and coverage (prefers high accuracy with good usability)
        score = (2 * acc * coverage / (acc + coverage)) if (acc + coverage) > 0 else 0.0
        results.append(
            {
                "tau": tau,
                "coverage": round(coverage, 4),
                "accepted_accuracy": round(acc, 4),
                "harmonic_score": round(score, 4),
            }
        )
        if score > best_score:
            best_score = score
            best_tau = tau

    return best_tau, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and train MediaPipe Hands + MLP")
    parser.add_argument("--cache", type=Path, default=LANDMARKS_CACHE_NPZ)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--reuse-tuning",
        action="store_true",
        help="Reuse selected hyperparameters from results/mlp_training_history.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MediaPipe Hands + MLP on device: {device}")

    data = np.load(args.cache, allow_pickle=False)
    X_train_all = data["X_train"].astype(np.float32)
    y_train_all = data["y_train"].astype(np.int64)
    det_train = data["detected_train"].astype(bool)

    X_val_all = data["X_val"].astype(np.float32)
    y_val_all = data["y_val"].astype(np.int64)
    det_val = data["detected_val"].astype(bool)

    min_conf = float(data["min_conf"])
    upscale_val = int(data["upscale_to"])
    upscale_to = None if upscale_val < 0 else upscale_val

    # Inspect `nothing` false positives in training set (Section 6.1 rule:
    # if too few to learn reliably vs ~1,700 samples/class, handle `nothing` strictly by detection rule)
    train_nothing_fp = int((det_train & (y_train_all == NOTHING_IDX)).sum())
    val_nothing_fp = int((det_val & (y_val_all == NOTHING_IDX)).sum())
    train_non_nothing_failed = int((~det_train & (y_train_all != NOTHING_IDX)).sum())

    if train_nothing_fp >= 100:
        nothing_by_rule_only = False
        mlp_classes = list(CLASSES)
        mlp_to_global = np.arange(len(CLASSES), dtype=np.int64)
        global_to_mlp = {g: l for l, g in enumerate(mlp_to_global)}
        train_mask = det_train
        val_det_mask = det_val
    else:
        # Too few false-positive `nothing` detections to learn as a class -> rule-only `nothing` (28 MLP outputs)
        nothing_by_rule_only = True
        mlp_classes = [c for c in CLASSES if c != NOTHING_CLASS]
        mlp_to_global = np.array([CLASSES.index(c) for c in mlp_classes], dtype=np.int64)
        global_to_mlp = {int(g): l for l, g in enumerate(mlp_to_global)}
        train_mask = det_train & (y_train_all != NOTHING_IDX)
        val_det_mask = det_val & (y_val_all != NOTHING_IDX)

    X_train = X_train_all[train_mask]
    y_train_local = np.array([global_to_mlp[int(g)] for g in y_train_all[train_mask]], dtype=np.int64)

    X_val_det = X_val_all[val_det_mask]
    y_val_local_det = np.array([global_to_mlp[int(g)] for g in y_val_all[val_det_mask]], dtype=np.int64)

    feature_std = X_train.std(axis=0).astype(np.float32)

    print(
        f"Training detected samples: {len(X_train):,} | Excluded undetected letter train samples: {train_non_nothing_failed:,}"
    )
    print(
        f"Nothing false positives (train={train_nothing_fp}, val={val_nothing_fp}) -> "
        f"nothing_by_rule_only={nothing_by_rule_only} (MLP output classes={len(mlp_classes)})"
    )

    hist_path = RESULTS_DIR / "mlp_training_history.json"
    if args.reuse_tuning and hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            prev_hist = json.load(f)
        tuning_results = prev_hist["tuning_results"]
        noise_results = prev_hist["noise_tuning_results"]
        sc = prev_hist["selected_config"]
        best_hdims = tuple(sc["hidden_dims"])
        best_drop = float(sc["dropout"])
        best_lr = float(sc["lr"])
        best_noise = float(sc["noise_ratio"])
        print(
            f"\nReusing validated config: hidden_dims={best_hdims}, dropout={best_drop}, "
            f"lr={best_lr}, noise_ratio={best_noise}"
        )
    else:
        # Hyperparameter sweep on validation set (Section 6.1 search space, up to 18 configs)
        tuning_grid = [
            ((64, 32), 0.2, 1e-3),
            ((64, 32), 0.3, 1e-3),
            ((64, 32), 0.3, 3e-4),
            ((128, 64), 0.2, 1e-3),
            ((128, 64), 0.3, 1e-3),   # Proposal baseline
            ((128, 64), 0.5, 1e-3),
            ((128, 64), 0.2, 3e-4),
            ((128, 64), 0.3, 3e-4),
            ((256, 128), 0.2, 1e-3),
            ((256, 128), 0.3, 1e-3),
            ((256, 128), 0.5, 1e-3),
            ((256, 128), 0.3, 3e-4),
        ]

        print(f"\nRunning validation hyperparameter tuning ({len(tuning_grid)} configs, seed=42)...")
        tuning_results = []
        best_cfg = None
        best_val_f1 = -1.0

        for idx, (hdims, drop, lr) in enumerate(tuning_grid, 1):
            _, info = train_single_run(
                X_train=X_train,
                y_train_local=y_train_local,
                X_val=X_val_all,
                y_val_global=y_val_all,
                det_val=det_val,
                y_val_local_det=y_val_local_det,
                X_val_det=X_val_det,
                mlp_to_global=mlp_to_global,
                feature_std=feature_std,
                hidden_dims=hdims,
                dropout=drop,
                lr=lr,
                noise_ratio=0.05,
                seed=42,
                max_epochs=args.max_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                device=device,
                verbose=False,
            )
            compact = {k: v for k, v in info.items() if k != "history"}
            tuning_results.append(compact)
            print(
                f"  [{idx:2d}/{len(tuning_grid)}] h={hdims} drop={drop} lr={lr:.0e} | "
                f"val_f1_e2e={info['val_macro_f1_e2e']:.4f} | val_f1_det={info['val_macro_f1_detected']:.4f} | "
                f"params={info['total_params']:,} | ep={info['epochs_trained']} ({info['train_elapsed_sec']:.1f}s)"
            )
            if info["val_macro_f1_e2e"] > best_val_f1:
                best_val_f1 = info["val_macro_f1_e2e"]
                best_cfg = (hdims, drop, lr)

        # Also tune Gaussian noise ratio in {0.025, 0.05, 0.10} for winning architecture (Section 5.6)
        best_hdims, best_drop, best_lr = best_cfg
        print(f"\nTuning Gaussian noise ratio in {{0.025, 0.05, 0.10}} for h={best_hdims}, drop={best_drop}, lr={best_lr:.0e}...")
        noise_results = []
        best_noise = 0.05
        best_noise_f1 = -1.0
        for nr in (0.025, 0.05, 0.10):
            _, info = train_single_run(
                X_train=X_train,
                y_train_local=y_train_local,
                X_val=X_val_all,
                y_val_global=y_val_all,
                det_val=det_val,
                y_val_local_det=y_val_local_det,
                X_val_det=X_val_det,
                mlp_to_global=mlp_to_global,
                feature_std=feature_std,
                hidden_dims=best_hdims,
                dropout=best_drop,
                lr=best_lr,
                noise_ratio=nr,
                seed=42,
                max_epochs=args.max_epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                device=device,
                verbose=False,
            )
            compact = {k: v for k, v in info.items() if k != "history"}
            noise_results.append(compact)
            print(
                f"  noise_ratio={nr:.3f} -> val_f1_e2e={info['val_macro_f1_e2e']:.4f} | "
                f"val_f1_det={info['val_macro_f1_detected']:.4f}"
            )
            if info["val_macro_f1_e2e"] > best_noise_f1:
                best_noise_f1 = info["val_macro_f1_e2e"]
                best_noise = nr

    print(
        f"\nSelected final MLP config: hidden_dims={best_hdims}, dropout={best_drop}, "
        f"lr={best_lr}, noise_ratio={best_noise}"
    )

    # Train final model across 3 seeds (42, 43, 44) — Section 6.1 & 6.3
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    seed_runs = []
    best_seed_model = None
    best_seed_f1 = -1.0
    best_seed_num = 42

    for seed in MLP_SEEDS:
        print(f"\nTraining final MLP (seed={seed})...")
        model, info = train_single_run(
            X_train=X_train,
            y_train_local=y_train_local,
            X_val=X_val_all,
            y_val_global=y_val_all,
            det_val=det_val,
            y_val_local_det=y_val_local_det,
            X_val_det=X_val_det,
            mlp_to_global=mlp_to_global,
            feature_std=feature_std,
            hidden_dims=best_hdims,
            dropout=best_drop,
            lr=best_lr,
            noise_ratio=best_noise,
            seed=seed,
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            device=device,
            verbose=True,
        )
        val_preds_e2e, val_confs_e2e = predict_mlp_full(model, X_val_all, det_val, mlp_to_global, device)
        best_tau, tau_table = calibrate_tau(y_val_all, val_preds_e2e, val_confs_e2e, det_val)
        info["recommended_tau"] = best_tau
        info["tau_calibration"] = tau_table
        seed_runs.append(info)

        ckpt = {
            "model_type": "mediapipe_mlp",
            "state_dict": model.cpu().state_dict(),
            "input_dim": 63,
            "hidden_dims": list(best_hdims),
            "dropout": best_drop,
            "num_mlp_classes": len(mlp_classes),
            "mlp_classes": mlp_classes,
            "mlp_to_global": mlp_to_global.tolist(),
            "global_classes": CLASSES,
            "nothing_by_rule_only": nothing_by_rule_only,
            "mediapipe_min_conf": min_conf,
            "mediapipe_upscale_to": upscale_to,
            "seed": seed,
            "recommended_tau": best_tau,
            "recommended_frames": 8,
            "val_macro_f1_e2e": info["val_macro_f1_e2e"],
            "val_macro_f1_detected": info["val_macro_f1_detected"],
            "total_params": info["total_params"],
        }
        seed_path = MODELS_DIR / f"mlp_seed{seed}.pt"
        torch.save(ckpt, seed_path)
        print(
            f"  Saved {seed_path.name} | val_acc_e2e={info['val_acc_e2e']*100:.2f}% | "
            f"val_f1_e2e={info['val_macro_f1_e2e']*100:.2f}% | "
            f"val_f1_det={info['val_macro_f1_detected']*100:.2f}% | tau={best_tau}"
        )

        if info["val_macro_f1_e2e"] > best_seed_f1:
            best_seed_f1 = info["val_macro_f1_e2e"]
            best_seed_model = ckpt
            best_seed_num = seed

    best_path = MODELS_DIR / "mlp_best.pt"
    torch.save(best_seed_model, best_path)

    val_f1s = [r["val_macro_f1_e2e"] for r in seed_runs]
    val_det_f1s = [r["val_macro_f1_detected"] for r in seed_runs]

    out = {
        "device": str(device),
        "train_detected_samples": int(len(X_train)),
        "train_excluded_undetected_letter_samples": train_non_nothing_failed,
        "train_nothing_false_positives": train_nothing_fp,
        "val_nothing_false_positives": val_nothing_fp,
        "nothing_by_rule_only": nothing_by_rule_only,
        "num_mlp_classes": len(mlp_classes),
        "tuning_configs_tried": len(tuning_results) + len(noise_results),
        "tuning_results": tuning_results,
        "noise_tuning_results": noise_results,
        "selected_config": {
            "hidden_dims": list(best_hdims),
            "dropout": best_drop,
            "lr": best_lr,
            "noise_ratio": best_noise,
        },
        "best_seed": best_seed_num,
        "multi_seed_val_macro_f1_e2e_mean": round(float(np.mean(val_f1s)), 5),
        "multi_seed_val_macro_f1_e2e_std": round(float(np.std(val_f1s)), 5),
        "multi_seed_val_macro_f1_det_mean": round(float(np.mean(val_det_f1s)), 5),
        "multi_seed_val_macro_f1_det_std": round(float(np.std(val_det_f1s)), 5),
        "seed_runs": seed_runs,
    }

    hist_path = RESULTS_DIR / "mlp_training_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== MLP Training Complete ===")
    print(f"Best model saved to : {best_path} (seed={best_seed_num})")
    print(
        f"Val Macro F1 (E2E)  : {np.mean(val_f1s)*100:.2f}% +/- {np.std(val_f1s)*100:.2f}%"
    )
    print(
        f"Val Macro F1 (Det)  : {np.mean(val_det_f1s)*100:.2f}% +/- {np.std(val_det_f1s)*100:.2f}%"
    )
    print(f"History saved to    : {hist_path}")


if __name__ == "__main__":
    main()
