"""5-fold cross-validation training and held-out test evaluation for Project 7.

Usage (from project root):
  python -m src.train --model nguyen --exp-name nguyen_full_huber
  python -m src.train --model resnet18 --img-size 224 --optimizer adamw --lr 1e-4 --exp-name resnet18_full_huber
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import LordosisDataset, SagittalAugment, load_metadata
from src.gradcam import plot_gradcam_by_class
from src.metrics import (
    DEFAULT_CUTOFFS,
    compute_metrics,
    plot_bland_altman,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_pred_vs_true,
)
from src.models import ResNet18Regressor, build_model


@dataclass
class TrainConfig:
    project_root: str = "."
    labels_csv: str = "labels/labels_final.csv"
    splits_csv: str = "labels/splits.csv"
    dataset_dir: Optional[str] = None
    output_dir: str = "runs"
    exp_name: str = "nguyen_baseline"

    model: str = "nguyen"  # "nguyen" | "resnet18"
    pretrained: bool = True
    img_size: int = 150
    dropout: float = 0.5
    crop_mode: str = "full"  # "full" | "center" | "bbox"
    center_box: Tuple[float, float, float, float] = (0.05, 0.97, 0.20, 0.80)
    target_col: str = "L1_S1"

    loss: str = "huber"  # "mse" | "huber"
    huber_delta: float = 5.0
    optimizer: str = "adadelta"  # "adadelta" | "adamw"
    lr: float = 1.0
    weight_decay: float = 0.0
    epochs: int = 50
    batch_size: int = 32
    freeze_backbone_epochs: int = 0
    max_rotate_deg: float = 12.0
    noise_std: float = 0.05

    class_cutoffs: Tuple[float, float, float] = DEFAULT_CUTOFFS
    num_workers: int = 2
    seed: int = 42
    cache_slices: bool = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_criterion(cfg: TrainConfig) -> nn.Module:
    if cfg.loss == "mse":
        return nn.MSELoss()
    if cfg.loss == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    raise ValueError(f"Unknown loss {cfg.loss!r}. Choose 'mse' or 'huber'.")


def _make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adadelta":
        return torch.optim.Adadelta(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}. Choose 'adadelta' or 'adamw'.")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[List[str], np.ndarray, np.ndarray, float]:
    """Run inference over `loader`, returning `(scans, y_true, y_pred, ms_per_image)`."""
    model.eval()
    scans: List[str] = []
    trues: List[np.ndarray] = []
    preds: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y, batch_scans in loader:
        x = x.to(device, non_blocking=True)
        out = model(x).detach().cpu().numpy()
        preds.append(out)
        trues.append(y.numpy())
        scans.extend(list(batch_scans))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_true = np.concatenate(trues) if trues else np.array([], dtype=np.float32)
    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    ms_per_img = elapsed_ms / max(1, len(scans))
    return scans, y_true, y_pred, ms_per_img


def train_one_fold(
    fold_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: TrainConfig,
    device: torch.device,
    run_dir: Path,
) -> Tuple[nn.Module, Dict[str, List[float]], pd.DataFrame]:
    seed_everything(cfg.seed)
    project_root = Path(cfg.project_root)

    augment = SagittalAugment(
        max_rotate_deg=cfg.max_rotate_deg,
        noise_std=cfg.noise_std,
    )
    train_ds = LordosisDataset(
        train_df,
        project_root=project_root,
        img_size=cfg.img_size,
        target_col=cfg.target_col,
        crop_mode=cfg.crop_mode,
        center_box=cfg.center_box,
        augment=augment,
        cache_slices=cfg.cache_slices,
        dataset_dir=cfg.dataset_dir,
        seed=cfg.seed,
    )
    val_ds = LordosisDataset(
        val_df,
        project_root=project_root,
        img_size=cfg.img_size,
        target_col=cfg.target_col,
        crop_mode=cfg.crop_mode,
        center_box=cfg.center_box,
        augment=None,
        cache_slices=cfg.cache_slices,
        dataset_dir=cfg.dataset_dir,
        seed=cfg.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        cfg.model,
        img_size=cfg.img_size,
        dropout=cfg.dropout,
        pretrained=cfg.pretrained,
    ).to(device)

    if isinstance(model, ResNet18Regressor) and cfg.freeze_backbone_epochs > 0:
        model.set_backbone_trainable(False)

    criterion = _make_criterion(cfg)
    optimizer = _make_optimizer(model, cfg)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        if cfg.optimizer == "adamw"
        else None
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_mae": []}
    best_val_mae = float("inf")
    ckpt_path = run_dir / f"fold_{fold_name}_best.pt"

    for epoch in range(1, cfg.epochs + 1):
        if (
            isinstance(model, ResNet18Regressor)
            and cfg.freeze_backbone_epochs > 0
            and epoch == cfg.freeze_backbone_epochs + 1
        ):
            model.set_backbone_trainable(True)
            optimizer = _make_optimizer(model, cfg)
            if cfg.optimizer == "adamw":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, cfg.epochs - cfg.freeze_backbone_epochs)
                )

        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, n_seen)

        # Validation
        _, y_val_true, y_val_pred, _ = predict_loader(model, val_loader, device)
        val_loss = float(
            criterion(
                torch.from_numpy(y_val_pred),
                torch.from_numpy(y_val_true),
            ).item()
        )
        val_mae = float(np.mean(np.abs(y_val_pred - y_val_true)))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_mae": best_val_mae,
                    "config": asdict(cfg),
                },
                ckpt_path,
            )

    # Restore best checkpoint for OOF predictions
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    val_scans, y_val_true, y_val_pred, _ = predict_loader(model, val_loader, device)

    oof_fold_df = pd.DataFrame(
        {
            "scan": val_scans,
            "fold": fold_name,
            "y_true": y_val_true,
            "y_pred": y_val_pred,
        }
    )
    print(
        f"[Fold {fold_name}] best epoch={state['epoch']:02d} | "
        f"val MAE={best_val_mae:.2f}° | n_train={len(train_df)}, n_val={len(val_df)}"
    )
    return model, history, oof_fold_df


def run_experiment(cfg: TrainConfig) -> Dict[str, Any]:
    """Run full 5-fold CV + held-out test evaluation and save artifacts to `runs/<exp_name>`."""
    seed_everything(cfg.seed)
    project_root = Path(cfg.project_root).resolve()
    run_dir = project_root / cfg.output_dir / cfg.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Experiment: {cfg.exp_name} | Model: {cfg.model}")

    df = load_metadata(
        project_root / cfg.labels_csv,
        project_root / cfg.splits_csv,
        target_col=cfg.target_col,
    )
    test_mask = df["fold"].str.lower() == "test"
    test_df = df.loc[test_mask].reset_index(drop=True)
    cv_df = df.loc[~test_mask].reset_index(drop=True)
    folds = sorted(cv_df["fold"].unique().tolist())

    if len(folds) < 2:
        raise ValueError(f"Expected >= 2 CV folds in splits.csv, found: {folds}")
    print(f"Loaded {len(cv_df)} CV scans across {len(folds)} folds ({folds}) and {len(test_df)} test scans.")

    # Optional test DataLoader
    test_ds: Optional[LordosisDataset] = None
    test_loader: Optional[DataLoader] = None
    if len(test_df) > 0:
        test_ds = LordosisDataset(
            test_df,
            project_root=project_root,
            img_size=cfg.img_size,
            target_col=cfg.target_col,
            crop_mode=cfg.crop_mode,
            center_box=cfg.center_box,
            augment=None,
            cache_slices=cfg.cache_slices,
            dataset_dir=cfg.dataset_dir,
            seed=cfg.seed,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    fold_histories: Dict[str, Dict[str, List[float]]] = {}
    oof_parts: List[pd.DataFrame] = []
    fold_metrics: Dict[str, Dict[str, Any]] = {}
    test_fold_preds: Dict[str, np.ndarray] = {}
    test_scans: List[str] = []
    test_y_true = np.array([], dtype=np.float32)
    test_times_ms: List[float] = []

    best_overall_fold = None
    best_overall_mae = float("inf")
    best_model_ckpt: Optional[Path] = None

    for fold_name in folds:
        val_sub = cv_df.loc[cv_df["fold"] == fold_name].reset_index(drop=True)
        train_sub = cv_df.loc[cv_df["fold"] != fold_name].reset_index(drop=True)
        model, hist, oof_fold_df = train_one_fold(
            fold_name, train_sub, val_sub, cfg, device, run_dir
        )
        fold_histories[fold_name] = hist
        oof_parts.append(oof_fold_df)

        fm = compute_metrics(oof_fold_df["y_true"], oof_fold_df["y_pred"], cutoffs=cfg.class_cutoffs)
        fold_metrics[fold_name] = fm
        if fm["mae_deg"] < best_overall_mae:
            best_overall_mae = fm["mae_deg"]
            best_overall_fold = fold_name
            best_model_ckpt = run_dir / f"fold_{fold_name}_best.pt"

        if test_loader is not None:
            t_scans, t_true, t_pred, ms_img = predict_loader(model, test_loader, device)
            test_scans = t_scans
            test_y_true = t_true
            test_fold_preds[fold_name] = t_pred
            test_times_ms.append(ms_img)

    # Save OOF predictions & plots
    oof_df = pd.concat(oof_parts, ignore_index=True)
    oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)
    oof_metrics = compute_metrics(oof_df["y_true"], oof_df["y_pred"], cutoffs=cfg.class_cutoffs)

    fig = plot_learning_curves(
        fold_histories,
        title=f"{cfg.exp_name} ({cfg.model}) — 5-Fold Learning Curves",
        save_path=run_dir / "learning_curves.png",
    )
    plt.close(fig)

    for suffix, y_t, y_p, label in [("oof", oof_df["y_true"], oof_df["y_pred"], "OOF CV")]:
        plt.close(
            plot_bland_altman(
                y_t, y_p,
                title=f"{cfg.exp_name} — Bland-Altman ({label})",
                save_path=run_dir / f"bland_altman_{suffix}.png",
            )
        )
        plt.close(
            plot_pred_vs_true(
                y_t, y_p,
                title=f"{cfg.exp_name} — Pred vs True ({label})",
                save_path=run_dir / f"pred_vs_true_{suffix}.png",
            )
        )
        plt.close(
            plot_confusion_matrix(
                y_t, y_p,
                cutoffs=cfg.class_cutoffs,
                title=f"{cfg.exp_name} — Confusion Matrix ({label})",
                save_path=run_dir / f"confusion_matrix_{suffix}.png",
            )
        )

    summary: Dict[str, Any] = {
        "exp_name": cfg.exp_name,
        "model": cfg.model,
        "target_col": cfg.target_col,
        "best_fold": best_overall_fold,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
    }

    # Test ensemble evaluation + Grad-CAM
    if test_loader is not None and test_fold_preds:
        ens_pred = np.mean(np.stack(list(test_fold_preds.values()), axis=0), axis=0)
        test_out = pd.DataFrame({"scan": test_scans, "y_true": test_y_true, "y_pred_ensemble": ens_pred})
        for fold_name, preds in test_fold_preds.items():
            test_out[f"y_pred_fold_{fold_name}"] = preds
        test_out.to_csv(run_dir / "test_predictions.csv", index=False)

        test_metrics = compute_metrics(test_y_true, ens_pred, cutoffs=cfg.class_cutoffs)
        test_metrics["inference_ms_per_image_single_fold"] = round(float(np.mean(test_times_ms)), 3)
        test_metrics["inference_ms_per_image_ensemble"] = round(float(np.sum(test_times_ms)), 3)
        summary["test_ensemble_metrics"] = test_metrics

        plt.close(
            plot_bland_altman(
                test_y_true, ens_pred,
                title=f"{cfg.exp_name} — Bland-Altman (Test Ensemble)",
                save_path=run_dir / "bland_altman_test.png",
            )
        )
        plt.close(
            plot_pred_vs_true(
                test_y_true, ens_pred,
                title=f"{cfg.exp_name} — Pred vs True (Test Ensemble)",
                save_path=run_dir / "pred_vs_true_test.png",
            )
        )
        plt.close(
            plot_confusion_matrix(
                test_y_true, ens_pred,
                cutoffs=cfg.class_cutoffs,
                title=f"{cfg.exp_name} — Confusion Matrix (Test Ensemble)",
                save_path=run_dir / "confusion_matrix_test.png",
            )
        )

    # Grad-CAM on held-out test set (or best validation fold if no test split yet)
    if best_model_ckpt is not None:
        gradcam_model = build_model(
            cfg.model, img_size=cfg.img_size, dropout=cfg.dropout, pretrained=False
        ).to(device)
        ckpt = torch.load(best_model_ckpt, map_location=device, weights_only=False)
        gradcam_model.load_state_dict(ckpt["model_state_dict"])
        g_ds = test_ds
        if g_ds is None and best_overall_fold is not None:
            g_df = cv_df.loc[cv_df["fold"] == best_overall_fold].reset_index(drop=True)
            g_ds = LordosisDataset(
                g_df,
                project_root=project_root,
                img_size=cfg.img_size,
                target_col=cfg.target_col,
                crop_mode=cfg.crop_mode,
                center_box=cfg.center_box,
                augment=None,
                cache_slices=False,
                dataset_dir=cfg.dataset_dir,
            )
        if g_ds is not None:
            g_fig = plot_gradcam_by_class(
                gradcam_model,
                g_ds,
                device=device,
                cutoffs=cfg.class_cutoffs,
                max_per_class=2,
                save_path=run_dir / "gradcam_examples.png",
            )
            if g_fig is not None:
                plt.close(g_fig)

    (run_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== OOF CV Summary ===")
    print(json.dumps(oof_metrics, indent=2))
    if "test_ensemble_metrics" in summary:
        print("\n=== Test Ensemble Summary ===")
        print(json.dumps(summary["test_ensemble_metrics"], indent=2))
    print(f"\nSaved all outputs to: {run_dir}")
    return summary


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train Project 7 lumbar lordosis angle regressor.")
    p.add_argument("--project-root", default=".")
    p.add_argument("--labels-csv", default="labels/labels_final.csv")
    p.add_argument("--splits-csv", default="labels/splits.csv")
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--exp-name", default="nguyen_baseline")
    p.add_argument("--model", choices=["nguyen", "resnet18"], default="nguyen")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--img-size", type=int, default=150)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--crop-mode", choices=["full", "center", "bbox"], default="full")
    p.add_argument("--target-col", default="L1_S1")
    p.add_argument("--loss", choices=["mse", "huber"], default="huber")
    p.add_argument("--huber-delta", type=float, default=5.0)
    p.add_argument("--optimizer", choices=["adadelta", "adamw"], default="adadelta")
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--freeze-backbone-epochs", type=int, default=0)
    p.add_argument("--max-rotate-deg", type=float, default=12.0)
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    return TrainConfig(
        project_root=a.project_root,
        labels_csv=a.labels_csv,
        splits_csv=a.splits_csv,
        dataset_dir=a.dataset_dir,
        output_dir=a.output_dir,
        exp_name=a.exp_name,
        model=a.model,
        pretrained=not a.no_pretrained,
        img_size=a.img_size,
        dropout=a.dropout,
        crop_mode=a.crop_mode,
        target_col=a.target_col,
        loss=a.loss,
        huber_delta=a.huber_delta,
        optimizer=a.optimizer,
        lr=a.lr,
        weight_decay=a.weight_decay,
        epochs=a.epochs,
        batch_size=a.batch_size,
        freeze_backbone_epochs=a.freeze_backbone_epochs,
        max_rotate_deg=a.max_rotate_deg,
        noise_std=a.noise_std,
        num_workers=a.num_workers,
        seed=a.seed,
    )


if __name__ == "__main__":
    run_experiment(parse_args())
