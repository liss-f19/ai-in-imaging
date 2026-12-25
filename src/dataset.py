"""Dataset, preprocessing, and augmentations for lumbar lordosis MRI regression.

All 169 sagittal NIfTI volumes in AIMD_dataset_spine share the same voxel layout:
  axis 0 (i): Anterior -> Posterior
  axis 1 (j): Superior -> Inferior
  axis 2 (k): Left -> Right (slice axis, 14-20 slices)

Transposing `vol[:, :, k].T` produces a 2D image `(H, W)` with Superior at top
and Anterior at left, matching 3D Slicer's Yellow sagittal view.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

try:
    import nibabel as nib
except ImportError:  # pragma: no cover - optional local fallback
    nib = None

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - allows non-torch unit tests
    torch = None
    Dataset = object  # type: ignore[assignment,misc]


_NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def _load_nifti_fallback(path: Path) -> np.ndarray:
    """Minimal pure-NumPy NIfTI-1 (.nii / .nii.gz) reader used if nibabel is absent."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        header = f.read(348)
        dims = struct.unpack("<8h", header[40:56])
        shape = dims[1 : 1 + dims[0]]
        datatype = struct.unpack("<h", header[70:72])[0]
        vox_offset = int(struct.unpack("<f", header[108:112])[0])
        scl_slope, scl_inter = struct.unpack("<2f", header[112:120])
        if vox_offset > 348:
            f.read(vox_offset - 348)
        raw = f.read()

    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype} in {path}; install nibabel.")
    arr = np.frombuffer(raw, dtype=np.dtype(_NIFTI_DTYPES[datatype]).newbyteorder("<"))
    arr = arr[: int(np.prod(shape))].reshape(shape, order="F").astype(np.float32)
    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        arr = arr * (scl_slope if scl_slope != 0.0 else 1.0) + scl_inter
    return arr


def load_nifti_slice(path: Union[str, Path], slice_index: Optional[int] = None) -> np.ndarray:
    """Load one 2D sagittal slice oriented Superior-up, Anterior-left as float32."""
    path = Path(path)
    if nib is not None:
        img = nib.load(str(path))
        vol = np.asarray(img.dataobj, dtype=np.float32)
    else:
        vol = _load_nifti_fallback(path)

    if vol.ndim != 3:
        raise ValueError(f"Expected 3D sagittal volume, got shape {vol.shape} for {path}")

    n_slices = vol.shape[2]
    idx = n_slices // 2 if slice_index is None else int(round(slice_index))
    idx = max(0, min(n_slices - 1, idx))
    return np.ascontiguousarray(vol[:, :, idx].T, dtype=np.float32)


def crop_slice(
    img: np.ndarray,
    mode: str = "full",
    center_box: Tuple[float, float, float, float] = (0.05, 0.97, 0.20, 0.80),
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Crop the sagittal slice according to the chosen region strategy.

    Modes:
      - "full":   keep the full slice (no landmark leakage).
      - "center": fixed fractional box `(y0, y1, x0, x1)` in `[0, 1]` around L1-S1.
      - "bbox":   explicit pixel box `(y0, y1, x0, x1)` (e.g. from localizer / Project 6).
    """
    h, w = img.shape
    if mode == "full":
        return img
    if mode == "center":
        y0_f, y1_f, x0_f, x1_f = center_box
        y0, y1 = max(0, int(round(y0_f * h))), min(h, int(round(y1_f * h)))
        x0, x1 = max(0, int(round(x0_f * w))), min(w, int(round(x1_f * w)))
        return img[y0:y1, x0:x1]
    if mode == "bbox":
        if bbox is None:
            raise ValueError("crop_mode='bbox' requires per-scan bbox (y0, y1, x0, x1).")
        y0, y1, x0, x1 = bbox
        y0, y1 = max(0, int(y0)), min(h, int(y1))
        x0, x1 = max(0, int(x0)), min(w, int(x1))
        if y1 <= y0 or x1 <= x0:
            raise ValueError(f"Invalid bbox {bbox} for image shape {(h, w)}")
        return img[y0:y1, x0:x1]
    raise ValueError(f"Unknown crop mode: {mode!r}. Expected 'full', 'center', or 'bbox'.")


def pad_and_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad to a square (preserving aspect ratio) and resize to `(size, size)`."""
    h, w = img.shape
    if h != w:
        side = max(h, w)
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        img = np.pad(
            img,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=0.0,
        )
    if img.shape[0] != size or img.shape[1] != size:
        pil_img = Image.fromarray(img.astype(np.float32), mode="F")
        pil_img = pil_img.resize((size, size), resample=Image.Resampling.BILINEAR)
        img = np.asarray(pil_img, dtype=np.float32)
    return img


def zscore_normalize(img: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-image z-score intensity normalization."""
    mean = float(img.mean())
    std = float(img.std())
    return ((img - mean) / (std + eps)).astype(np.float32)


class SagittalAugment:
    """Label-preserving augmentations for sagittal lumbar MRI (Slide 6).

    Applies only rigid small-angle rotations, intensity/contrast jitter, and Gaussian
    noise. Never stretches, shears, shifts, or flips (which would alter the angle
    or anatomical orientation).

    Note: linear contrast/brightness jitter is applied *after* z-score normalization;
    otherwise z-score would algebraically cancel any affine intensity transform.
    """

    def __init__(
        self,
        max_rotate_deg: float = 12.0,
        contrast_range: Tuple[float, float] = (0.85, 1.15),
        brightness_range: Tuple[float, float] = (-0.15, 0.15),
        noise_std: float = 0.05,
        p_rotate: float = 0.8,
        p_intensity: float = 0.8,
        p_noise: float = 0.5,
    ) -> None:
        self.max_rotate_deg = max_rotate_deg
        self.contrast_range = contrast_range
        self.brightness_range = brightness_range
        self.noise_std = noise_std
        self.p_rotate = p_rotate
        self.p_intensity = p_intensity
        self.p_noise = p_noise

    def apply_spatial(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.max_rotate_deg > 0 and rng.random() < self.p_rotate:
            angle = float(rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            img = ndimage.rotate(
                img,
                angle=angle,
                reshape=False,
                order=1,
                mode="constant",
                cval=0.0,
            ).astype(np.float32)
        return img

    def apply_intensity(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.p_intensity:
            contrast = float(rng.uniform(*self.contrast_range))
            brightness = float(rng.uniform(*self.brightness_range))
            img = img * contrast + brightness
        if self.noise_std > 0 and rng.random() < self.p_noise:
            sigma = float(rng.uniform(0.0, self.noise_std))
            img = img + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        return img.astype(np.float32)


def resolve_image_path(row: pd.Series, project_root: Path, dataset_dir: Optional[Path] = None) -> Path:
    """Resolve NIfTI path, preferring explicit `dataset_dir` (e.g. Colab local SSD)."""
    scan = str(row["scan"])
    if dataset_dir is not None:
        direct = dataset_dir / scan / "SAGITTAL" / "images_nii" / f"{scan}_image.nii.gz"
        if direct.exists():
            return direct
    if "image_path" in row and pd.notna(row["image_path"]) and str(row["image_path"]).strip():
        raw_path = Path(str(row["image_path"]).strip())
        if raw_path.is_absolute() and raw_path.exists():
            return raw_path
        candidate = project_root / raw_path
        if candidate.exists():
            return candidate
    base = dataset_dir if dataset_dir is not None else project_root / "AIMD_dataset_spine"
    return base / scan / "SAGITTAL" / "images_nii" / f"{scan}_image.nii.gz"


def load_metadata(
    labels_csv: Union[str, Path],
    splits_csv: Union[str, Path],
    target_col: str = "L1_S1",
) -> pd.DataFrame:
    """Load and merge `labels_final.csv` and `splits.csv`, filtering excluded scans."""
    labels_df = pd.read_csv(labels_csv)
    splits_df = pd.read_csv(splits_csv)

    if "excluded" in labels_df.columns:
        excl = labels_df["excluded"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        labels_df = labels_df.loc[~excl].copy()

    df = labels_df.merge(splits_df[["scan", "fold"]], on="scan", how="inner")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df["fold"] = df["fold"].astype(str).str.strip()
    return df


class LordosisDataset(Dataset):
    """PyTorch Dataset returning `(image_tensor, angle_deg, scan_id)`."""

    def __init__(
        self,
        df: pd.DataFrame,
        project_root: Union[str, Path],
        img_size: int = 150,
        target_col: str = "L1_S1",
        crop_mode: str = "full",
        center_box: Tuple[float, float, float, float] = (0.05, 0.97, 0.20, 0.80),
        augment: Optional[SagittalAugment] = None,
        cache_slices: bool = True,
        dataset_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        self.img_size = int(img_size)
        self.target_col = target_col
        self.crop_mode = crop_mode
        self.center_box = center_box
        self.augment = augment
        self.cache_slices = cache_slices
        self._cache: Dict[int, np.ndarray] = {}
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _get_raw_slice(self, idx: int) -> np.ndarray:
        if self.cache_slices and idx in self._cache:
            return self._cache[idx].copy()

        row = self.df.iloc[idx]
        img_path = resolve_image_path(row, self.project_root, self.dataset_dir)
        slice_idx = None
        if "slice_index" in row and pd.notna(row["slice_index"]):
            slice_idx = int(round(float(row["slice_index"])))
        sl = load_nifti_slice(img_path, slice_idx)

        bbox = None
        if self.crop_mode == "bbox":
            bbox = (
                int(row["crop_y0"]),
                int(row["crop_y1"]),
                int(row["crop_x0"]),
                int(row["crop_x1"]),
            )
        sl = crop_slice(sl, mode=self.crop_mode, center_box=self.center_box, bbox=bbox)
        sl = pad_and_resize(sl, self.img_size)

        if self.cache_slices:
            self._cache[idx] = sl
            return sl.copy()
        return sl

    def preprocess_array(self, idx: int) -> np.ndarray:
        """Return preprocessed 2D float32 array `(img_size, img_size)`."""
        img = self._get_raw_slice(idx)
        if self.augment is not None:
            img = self.augment.apply_spatial(img, self._rng)
        img = zscore_normalize(img)
        if self.augment is not None:
            img = self.augment.apply_intensity(img, self._rng)
        return img

    def __getitem__(self, idx: int):
        if torch is None:
            raise ImportError("PyTorch is required to index LordosisDataset.")
        row = self.df.iloc[idx]
        img = self.preprocess_array(idx)
        x = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        y = torch.tensor(float(row[self.target_col]), dtype=torch.float32)
        scan = str(row["scan"])
        return x, y, scan
