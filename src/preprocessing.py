"""
3D MRI NIfTI loading, preprocessing, normalization, and 3D augmentation utilities.

Supports NIfTI (.nii, .nii.gz) and Analyze (.img/.hdr) 3D brain MRI volumes via nibabel.
All spatial operations are strictly 3D to preserve volumetric neuroanatomy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import rotate, shift, zoom

from config import (
    DEFAULT_NORMALIZATION,
    DEFAULT_VOLUME_SHAPE,
    INTENSITY_LOWER_PERCENTILE,
    INTENSITY_UPPER_PERCENTILE,
)


def load_nifti_volume(file_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a 3D MRI scan in canonical RAS orientation and return array + header metadata."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"MRI file not found: {path}")

    img = nib.load(str(path))
    canonical_img = nib.as_closest_canonical(img)
    volume = canonical_img.get_fdata(dtype=np.float32)

    if volume.ndim == 4:
        # Some NIfTI exports store a trailing singleton or multi-frame axis (X, Y, Z, T).
        volume = volume[..., 0]
    elif volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D (or 4D singleton) MRI volume, got shape {volume.shape} in {path.name}"
        )

    if volume.size == 0 or any(dim == 0 for dim in volume.shape):
        raise ValueError(f"Loaded MRI volume is empty: {path.name}")

    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if np.all(volume == 0):
        raise ValueError(f"Loaded MRI volume contains only zeros: {path.name}")

    zooms = tuple(float(z) for z in canonical_img.header.get_zooms()[:3])
    orientation = "".join(nib.aff2axcodes(canonical_img.affine))

    metadata = {
        "file_path": str(path),
        "file_name": path.name,
        "original_shape": tuple(int(d) for d in volume.shape),
        "voxel_zooms_mm": zooms,
        "orientation": orientation,
    }
    return volume, metadata


def crop_brain_foreground(volume: np.ndarray, margin: int = 2) -> np.ndarray:
    """Crop empty background air around the brain while keeping a small voxel margin."""
    threshold = max(float(np.max(volume)) * 1e-4, 1e-6)
    mask = volume > threshold
    if not np.any(mask):
        return volume

    coords = np.argwhere(mask)
    mins = np.maximum(coords.min(axis=0) - margin, 0)
    maxs = np.minimum(coords.max(axis=0) + margin + 1, volume.shape)
    return volume[mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]]


def clip_intensity(
    volume: np.ndarray,
    lower_pct: float = INTENSITY_LOWER_PERCENTILE,
    upper_pct: float = INTENSITY_UPPER_PERCENTILE,
) -> np.ndarray:
    """Clip extreme voxel intensities using foreground percentiles to suppress scanner spikes."""
    foreground = volume[volume > 0]
    sample = foreground if foreground.size > 0 else volume.ravel()
    low_val, high_val = np.percentile(sample, [lower_pct, upper_pct])
    if high_val <= low_val:
        return volume
    return np.clip(volume, low_val, high_val).astype(np.float32)


def resize_volume(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    order: int = 1,
) -> np.ndarray:
    """Resize a 3D MRI volume to `target_shape` using 3D spline interpolation."""
    if volume.shape == tuple(target_shape):
        return volume.astype(np.float32)

    zoom_factors = tuple(t / s for t, s in zip(target_shape, volume.shape))
    resized = zoom(volume, zoom_factors, order=order, mode="nearest")

    # Guard against 1-voxel rounding discrepancies from scipy.ndimage.zoom.
    if resized.shape != tuple(target_shape):
        fixed = np.zeros(target_shape, dtype=np.float32)
        copy_slices = tuple(slice(0, min(r, t)) for r, t in zip(resized.shape, target_shape))
        fixed[copy_slices] = resized[copy_slices]
        resized = fixed

    return resized.astype(np.float32)


def normalize_volume(
    volume: np.ndarray,
    method: str = DEFAULT_NORMALIZATION,
) -> np.ndarray:
    """Normalize 3D MRI voxel intensities consistently across train, eval, and inference."""
    vol = volume.astype(np.float32)
    mask = vol > 0
    region = vol[mask] if np.any(mask) else vol.ravel()

    if method == "minmax":
        v_min = float(np.min(vol))
        v_max = float(np.max(vol))
        if v_max - v_min < 1e-8:
            return np.zeros_like(vol, dtype=np.float32)
        return ((vol - v_min) / (v_max - v_min)).astype(np.float32)

    mean = float(np.mean(region))
    std = float(np.std(region))
    if std < 1e-8:
        std = 1.0
    z_vol = (vol - mean) / std

    if method == "zscore":
        return z_vol.astype(np.float32)

    if method == "zscore_minmax":
        z_vol = np.clip(z_vol, -5.0, 5.0)
        z_min = float(np.min(z_vol))
        z_max = float(np.max(z_vol))
        if z_max - z_min < 1e-8:
            return np.zeros_like(vol, dtype=np.float32)
        return ((z_vol - z_min) / (z_max - z_min)).astype(np.float32)

    raise ValueError(f"Unsupported normalization method: {method}")


def preprocess_volume_array(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    normalization: str = DEFAULT_NORMALIZATION,
    crop_foreground: bool = True,
    add_channel_dim: bool = True,
) -> np.ndarray:
    """Apply foreground cropping, intensity clipping, 3D resizing, and normalization."""
    processed = volume.astype(np.float32)
    if crop_foreground:
        processed = crop_brain_foreground(processed)
    processed = clip_intensity(processed)
    processed = resize_volume(processed, target_shape=target_shape, order=1)
    processed = normalize_volume(processed, method=normalization)
    if add_channel_dim:
        processed = np.expand_dims(processed, axis=-1)
    return processed.astype(np.float32)


def preprocess_mri(
    file_path: str | Path,
    target_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    normalization: str = DEFAULT_NORMALIZATION,
    crop_foreground: bool = True,
    add_channel_dim: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and preprocess a 3D MRI NIfTI/Analyze file for 3D CNN training or inference."""
    volume, metadata = load_nifti_volume(file_path)
    processed = preprocess_volume_array(
        volume,
        target_shape=target_shape,
        normalization=normalization,
        crop_foreground=crop_foreground,
        add_channel_dim=add_channel_dim,
    )
    metadata["processed_shape"] = tuple(int(d) for d in processed.shape)
    metadata["normalization"] = normalization
    return processed, metadata


def augment_3d_volume(
    volume: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Apply realistic 3D MRI data augmentation for training samples only.

    Expects shape (D, H, W) or (D, H, W, 1) with values normalized in [0, 1].
    """
    if rng is None:
        rng = np.random.default_rng()

    has_channel = volume.ndim == 4
    vol = volume[..., 0] if has_channel else volume
    vol = vol.astype(np.float32, copy=True)

    # 1. Sagittal left-right flip (axis 0 in RAS orientation)
    if rng.random() < 0.5:
        vol = np.flip(vol, axis=0)

    # 2. Mild 3D axial rotation (-6 to +6 degrees)
    if rng.random() < 0.5:
        angle = float(rng.uniform(-6.0, 6.0))
        vol = rotate(vol, angle=angle, axes=(0, 1), reshape=False, order=1, mode="nearest")

    # 3. Mild 3D spatial shift (-3 to +3 voxels)
    if rng.random() < 0.5:
        shifts = tuple(float(rng.uniform(-3.0, 3.0)) for _ in range(3))
        vol = shift(vol, shift=shifts, order=1, mode="nearest")

    # 4. Mild brightness/contrast scaling
    if rng.random() < 0.5:
        scale = float(rng.uniform(0.92, 1.08))
        bias = float(rng.uniform(-0.04, 0.04))
        vol = np.clip(vol * scale + bias, 0.0, 1.0)

    vol = vol.astype(np.float32)
    return np.expand_dims(vol, axis=-1) if has_channel else vol
