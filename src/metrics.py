"""Evaluation metrics and diagnostic plots for lumbar lordosis regression.

Implements every metric required by Project 7 (Slides 11-13):
  - MAE, RMSE
  - Bland-Altman bias and 95% limits of agreement (+/- 1.96 SD)
  - ICC(2,1): two-way random effects, single measures, absolute agreement
  - Share of predictions within 3 deg and 5 deg
  - Clinical lordosis class accuracy and confusion matrix
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CUTOFFS: Tuple[float, float, float] = (0.0, 40.0, 60.0)
CLASS_NAMES: List[str] = ["kyphosis", "hypolordosis", "normal", "hyperlordosis"]
CLASS_LABELS_SHORT: List[str] = ["<0°\nKyphosis", "0–40°\nHypo", "40–60°\nNormal", ">60°\nHyper"]


def angle_to_class(
    angles: Sequence[float],
    cutoffs: Tuple[float, float, float] = DEFAULT_CUTOFFS,
) -> np.ndarray:
    """Map continuous L1-S1 angle (deg) to 4 classes: 0:<c0, 1:[c0,c1), 2:[c1,c2], 3:>c2."""
    arr = np.asarray(angles, dtype=np.float64)
    c0, c1, c2 = cutoffs
    cls = np.zeros(arr.shape, dtype=np.int64)
    cls[(arr >= c0) & (arr < c1)] = 1
    cls[(arr >= c1) & (arr <= c2)] = 2
    cls[arr > c2] = 3
    return cls


def icc_2_1(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Two-way random effects, single-rater, absolute-agreement ICC(2,1) (McGraw & Wong 1996)."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal length.")
    n = a.size
    if n < 2:
        return float("nan")

    y = np.column_stack([a, b])
    k = 2
    grand_mean = y.mean()
    row_means = y.mean(axis=1)
    col_means = y.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = np.sum((y - row_means[:, None] - col_means[None, :] + grand_mean) ** 2)

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_err + (k / n) * (ms_cols - ms_err)
    if denom == 0:
        return float("nan")
    return float((ms_rows - ms_err) / denom)


def confusion_matrix_classes(
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
    n_classes: int = 4,
) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true_cls, y_pred_cls):
        cm[int(t), int(p)] += 1
    return cm


def compute_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    cutoffs: Tuple[float, float, float] = DEFAULT_CUTOFFS,
) -> Dict[str, Any]:
    """Compute full regression + agreement + clinical-class evaluation dictionary."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yp - yt
    abs_err = np.abs(diff)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if yt.size > 1 else 0.0
    loa_lower = float(bias - 1.96 * sd_diff)
    loa_upper = float(bias + 1.96 * sd_diff)
    within_3 = float(np.mean(abs_err <= 3.0) * 100.0)
    within_5 = float(np.mean(abs_err <= 5.0) * 100.0)
    icc = icc_2_1(yt, yp)

    if yt.size > 1 and np.std(yt) > 0 and np.std(yp) > 0:
        pearson_r = float(np.corrcoef(yt, yp)[0, 1])
    else:
        pearson_r = float("nan")

    cls_t = angle_to_class(yt, cutoffs=cutoffs)
    cls_p = angle_to_class(yp, cutoffs=cutoffs)
    cm = confusion_matrix_classes(cls_t, cls_p, n_classes=len(CLASS_NAMES))
    cls_acc = float(np.mean(cls_t == cls_p) * 100.0)

    return {
        "n": int(yt.size),
        "mae_deg": round(mae, 3),
        "rmse_deg": round(rmse, 3),
        "bias_deg": round(bias, 3),
        "sd_diff_deg": round(sd_diff, 3),
        "loa_lower_deg": round(loa_lower, 3),
        "loa_upper_deg": round(loa_upper, 3),
        "within_3deg_pct": round(within_3, 2),
        "within_5deg_pct": round(within_5, 2),
        "icc_2_1": round(icc, 4) if np.isfinite(icc) else None,
        "pearson_r": round(pearson_r, 4) if np.isfinite(pearson_r) else None,
        "class_accuracy_pct": round(cls_acc, 2),
        "class_cutoffs": list(cutoffs),
        "class_names": CLASS_NAMES,
        "confusion_matrix": cm.tolist(),
    }


def plot_bland_altman(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    title: str = "Bland-Altman (Predicted vs True L1-S1)",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mean_vals = 0.5 * (yt + yp)
    diff = yp - yt
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if yt.size > 1 else 0.0
    loa_hi = bias + 1.96 * sd
    loa_lo = bias - 1.96 * sd

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(mean_vals, diff, alpha=0.8, edgecolors="k", linewidths=0.4)
    ax.axhline(bias, color="tab:blue", linestyle="-", label=f"Bias = {bias:+.2f}°")
    ax.axhline(loa_hi, color="tab:red", linestyle="--", label=f"+1.96 SD = {loa_hi:+.2f}°")
    ax.axhline(loa_lo, color="tab:red", linestyle="--", label=f"-1.96 SD = {loa_lo:+.2f}°")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xlabel("Mean of True and Predicted Angle (°)")
    ax.set_ylabel("Predicted − True (°)")
    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_pred_vs_true(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    title: str = "Predicted vs True L1-S1 Angle",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    metrics = compute_metrics(yt, yp)

    lo = min(float(yt.min()), float(yp.min())) - 5.0
    hi = max(float(yt.max()), float(yp.max())) + 5.0

    fig, ax = plt.subplots(figsize=(5.8, 5.5))
    ax.scatter(yt, yp, alpha=0.8, edgecolors="k", linewidths=0.4)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Identity")
    ax.fill_between([lo, hi], [lo - 5, hi - 5], [lo + 5, hi + 5], color="tab:green", alpha=0.12, label="±5° band")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("True L1–S1 Angle (°)")
    ax.set_ylabel("Predicted L1–S1 Angle (°)")
    ax.set_title(
        f"{title}\nMAE={metrics['mae_deg']:.2f}°, RMSE={metrics['rmse_deg']:.2f}°, "
        f"ICC={metrics['icc_2_1']}"
    )
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion_matrix(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    cutoffs: Tuple[float, float, float] = DEFAULT_CUTOFFS,
    title: str = "Lordosis Class Confusion Matrix",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    cls_t = angle_to_class(y_true, cutoffs=cutoffs)
    cls_p = angle_to_class(y_pred, cutoffs=cutoffs)
    cm = confusion_matrix_classes(cls_t, cls_p, n_classes=len(CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_LABELS_SHORT)
    ax.set_yticklabels(CLASS_LABELS_SHORT)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_learning_curves(
    fold_histories: Dict[str, Dict[str, List[float]]],
    title: str = "5-Fold Training & Validation Curves",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for fold_name, hist in fold_histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], alpha=0.5, linestyle="--", label=f"fold {fold_name} train")
        axes[0].plot(epochs, hist["val_loss"], label=f"fold {fold_name} val")
        axes[1].plot(epochs, hist["val_mae"], label=f"fold {fold_name}")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation MAE (°)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (°)")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig
