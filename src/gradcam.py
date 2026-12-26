"""Grad-CAM visual explanations for 2D lumbar lordosis regression models."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics import CLASS_NAMES, DEFAULT_CUTOFFS, angle_to_class


class GradCAM:
    """Grad-CAM for scalar regression CNNs (`NguyenCNN`, `ResNet18Regressor`)."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.gradcam_target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __call__(self, x: torch.Tensor) -> Tuple[np.ndarray, float]:
        """Compute normalized `[0, 1]` Grad-CAM map and scalar prediction for a `(1, 1, H, W)` input."""
        if x.ndim == 3:
            x = x.unsqueeze(0)
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        pred = self.model(x)
        score = pred.sum()
        score.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        if cmax > cmin:
            cam_np = (cam_np - cmin) / (cmax - cmin)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, float(pred.detach().squeeze().cpu().item())


def plot_gradcam_by_class(
    model: nn.Module,
    dataset,
    device: torch.device,
    cutoffs: Tuple[float, float, float] = DEFAULT_CUTOFFS,
    max_per_class: int = 2,
    save_path: Optional[Union[str, Path]] = None,
) -> Optional[plt.Figure]:
    """Render MRI + Grad-CAM overlay examples grouped by true lordosis class."""
    gradcam = GradCAM(model)
    by_class: Dict[int, List[Tuple[str, np.ndarray, np.ndarray, float, float]]] = {
        c: [] for c in range(len(CLASS_NAMES))
    }

    try:
        for idx in range(len(dataset)):
            x, y, scan = dataset[idx]
            cls = int(angle_to_class([float(y.item())], cutoffs=cutoffs)[0])
            if len(by_class[cls]) >= max_per_class:
                continue
            cam, pred = gradcam(x.unsqueeze(0).to(device))
            by_class[cls].append((scan, x.squeeze(0).numpy(), cam, float(y.item()), pred))
            if all(len(v) >= max_per_class for v in by_class.values()):
                break
    finally:
        gradcam.remove()

    examples = [
        (CLASS_NAMES[c], item)
        for c in range(len(CLASS_NAMES))
        for item in by_class[c]
    ]
    if not examples:
        return None

    n = len(examples)
    fig, axes = plt.subplots(n, 2, figsize=(7.0, 3.2 * n), squeeze=False)
    for row_idx, (cls_name, (scan, img, cam, y_true, y_pred)) in enumerate(examples):
        err = y_pred - y_true
        axes[row_idx, 0].imshow(img, cmap="gray")
        axes[row_idx, 0].set_title(f"{scan} [{cls_name}]")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(img, cmap="gray")
        axes[row_idx, 1].imshow(cam, cmap="jet", alpha=0.45)
        axes[row_idx, 1].set_title(f"True {y_true:.1f}° | Pred {y_pred:.1f}° ({err:+.1f}°)")
        axes[row_idx, 1].axis("off")

    fig.suptitle("Grad-CAM Examples by Lordosis Class", y=1.01)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
