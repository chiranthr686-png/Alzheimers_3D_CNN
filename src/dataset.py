"""
Dataset discovery, patient-level leakage prevention, stratified grouped splitting,
and TensorFlow dataset pipeline for 3D Alzheimer's MRI classification.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import (
    CDR_TO_CLASS,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NORMALIZATION,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    DEFAULT_VOLUME_SHAPE,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SUPPORTED_MRI_EXTENSIONS,
)
from src.preprocessing import augment_3d_volume, preprocess_mri

# Common clinical neuroimaging patient ID patterns (OASIS-1/2/3, BIDS, ADNI)
_PATIENT_PATTERNS = [
    re.compile(r"(OAS\d+_\d+)_MR\d+", re.IGNORECASE),
    re.compile(r"(sub-[A-Za-z0-9]+)_ses-[A-Za-z0-9]+", re.IGNORECASE),
    re.compile(r"(\d{3}_S_\d{4})", re.IGNORECASE),
    re.compile(r"(OAS\d+_\d+)", re.IGNORECASE),
    re.compile(r"([A-Za-z]+_?\d+)_(?:MR|ses|scan|visit|v)\d+", re.IGNORECASE),
]


def is_supported_mri_file(path: Path) -> bool:
    """Return True if path has a supported 3D MRI extension (.nii, .nii.gz, .img)."""
    name_lower = path.name.lower()
    return any(name_lower.endswith(ext) for ext in SUPPORTED_MRI_EXTENSIONS)


def extract_patient_id(file_path: str | Path) -> str:
    """
    Extract a canonical patient/subject identifier from a scan path or filename.

    This ensures multiple MRI scans or sessions from the same subject (e.g.,
    OAS1_0001_MR1 and OAS1_0001_MR2, or BIDS sub-01_ses-01 and sub-01_ses-02)
    are grouped together so they never leak across train/val/test splits.
    """
    path = Path(file_path)
    full_str = str(path)

    for pattern in _PATIENT_PATTERNS:
        match = pattern.search(full_str)
        if match:
            return match.group(1)

    # Strip multi-part extensions like .nii.gz
    stem = path.name
    for ext in SUPPORTED_MRI_EXTENSIONS:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break

    # Fall back to stripping trailing _1 / -2 repeat indicators if present
    stem_cleaned = re.sub(r"(?:_|-)(?:mpr|scan|run|rep|t1w?)[-_]?\d+$", "", stem, flags=re.IGNORECASE)
    return stem_cleaned or stem


def cdr_to_class_name(cdr_value: float | str) -> str:
    """Convert an OASIS Clinical Dementia Rating (CDR) score into one of the 4 class names."""
    try:
        numeric = float(cdr_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid CDR value: {cdr_value!r}") from exc

    if numeric in CDR_TO_CLASS:
        return CDR_TO_CLASS[numeric]

    # Map any intermediate/higher CDR cleanly if encountered (e.g. CDR 3.0 -> Moderate Demented)
    if numeric <= 0.0:
        return "Non-Demented"
    if numeric <= 0.5:
        return "Very Mild Demented"
    if numeric <= 1.0:
        return "Mild Demented"
    return "Moderate Demented"


def discover_dataset_from_folders(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Discover 3D MRI files organized in 4 class subdirectories under `raw_dir`.

    Expected structure:
        data/raw/Non-Demented/*.nii.gz
        data/raw/Very Mild Demented/*.nii.gz
        data/raw/Mild Demented/*.nii.gz
        data/raw/Moderate Demented/*.nii.gz
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_dir}")

    rows: list[dict[str, object]] = []
    for class_name in CLASS_NAMES:
        class_dir = raw_dir / class_name
        if not class_dir.exists():
            continue
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_file() and is_supported_mri_file(file_path):
                rows.append(
                    {
                        "filepath": str(file_path.resolve()),
                        "patient_id": extract_patient_id(file_path),
                        "label_name": class_name,
                        "label": CLASS_TO_INDEX[class_name],
                    }
                )

    if not rows:
        raise FileNotFoundError(
            f"No 3D MRI files ({', '.join(SUPPORTED_MRI_EXTENSIONS)}) found under {raw_dir}.\n"
            "Place scans inside class folders (Non-Demented, Very Mild Demented, "
            "Mild Demented, Moderate Demented) or prepare a manifest CSV with "
            "scripts/prepare_oasis_dataset.py."
        )

    return pd.DataFrame(rows)


def load_dataset_manifest(
    manifest_path: Path | None = None,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Load dataset manifest CSV if provided/present, otherwise discover files from class folders."""
    if manifest_path is not None and manifest_path.exists():
        df = pd.read_csv(manifest_path)
    else:
        df = discover_dataset_from_folders(raw_dir)

    required_cols = {"filepath", "patient_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset manifest missing required columns: {sorted(missing)}")

    if "label" not in df.columns:
        if "label_name" in df.columns:
            df["label"] = df["label_name"].map(CLASS_TO_INDEX)
        elif "CDR" in df.columns:
            df["label_name"] = df["CDR"].map(cdr_to_class_name)
            df["label"] = df["label_name"].map(CLASS_TO_INDEX)
        else:
            raise ValueError("Manifest must contain 'label', 'label_name', or 'CDR'.")

    if "label_name" not in df.columns:
        df["label_name"] = df["label"].map(lambda idx: CLASS_NAMES[int(idx)])

    df = df.dropna(subset=["filepath", "patient_id", "label"]).copy()
    df["label"] = df["label"].astype(int)
    df["patient_id"] = df["patient_id"].astype(str)

    # Verify files exist
    missing_files = [p for p in df["filepath"] if not Path(p).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} MRI files listed in manifest were not found. "
            f"First missing file: {missing_files[0]}"
        )

    return df.reset_index(drop=True)


def verify_no_patient_leakage(df: pd.DataFrame, split_col: str = "split") -> None:
    """Assert that zero patient IDs appear in more than one split."""
    splits = {}
    for split_name in ("train", "val", "test"):
        splits[split_name] = set(df.loc[df[split_col] == split_name, "patient_id"].astype(str))

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        overlap = splits[a] & splits[b]
        if overlap:
            raise AssertionError(
                f"Patient-level data leakage detected between '{a}' and '{b}': {sorted(overlap)[:5]}"
            )


def create_patient_level_splits(
    df: pd.DataFrame,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Split dataset strictly by `patient_id` with per-class stratification.

    Guarantees:
    1. All scans from a given patient belong to exactly one split (no patient leakage).
    2. Works gracefully even when rare classes (e.g. Moderate Demented) have few patients.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = np.random.default_rng(seed)

    # Group by patient; if a longitudinal patient has multiple labels, stratify using worst CDR.
    patient_summary = (
        df.groupby("patient_id", as_index=False)["label"]
        .max()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )

    if len(patient_summary) < 3:
        raise ValueError(
            f"Need at least 3 unique patients to create train/val/test splits, got {len(patient_summary)}."
        )

    patient_to_split: dict[str, str] = {}

    for label_idx in sorted(patient_summary["label"].unique()):
        cls_patients = patient_summary.loc[
            patient_summary["label"] == label_idx, "patient_id"
        ].to_numpy(copy=True)
        rng.shuffle(cls_patients)
        n = len(cls_patients)

        if n == 1:
            assignments = ["train"]
        elif n == 2:
            assignments = ["train", "test"]
        else:
            n_val = max(1, int(round(n * val_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
            assignments = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

        for pid, split_name in zip(cls_patients, assignments):
            patient_to_split[str(pid)] = split_name

    out_df = df.copy()
    out_df["split"] = out_df["patient_id"].astype(str).map(patient_to_split)
    verify_no_patient_leakage(out_df, split_col="split")
    return out_df


def compute_balanced_class_weights(train_labels: Iterable[int]) -> dict[int, float]:
    """Compute balanced class weights from training labels only."""
    y = np.asarray(list(train_labels), dtype=np.int32)
    unique_classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=y)
    return {int(cls): float(w) for cls, w in zip(unique_classes, weights)}


def get_cache_path(
    file_path: str | Path,
    cache_dir: Path,
    volume_shape: tuple[int, int, int],
    normalization: str,
) -> Path:
    """Return deterministic cache .npy path for a preprocessed MRI volume."""
    src = Path(file_path)
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", src.name)
    shape_tag = "x".join(str(d) for d in volume_shape)
    return cache_dir / f"{safe_stem}_{abs(hash(str(src.resolve()))) & 0xFFFFFFFF:08x}_{shape_tag}_{normalization}.npy"


def load_or_preprocess_volume(
    file_path: str | Path,
    volume_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    normalization: str = DEFAULT_NORMALIZATION,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Preprocess an MRI volume once and optionally cache it as float32 .npy on disk."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = get_cache_path(file_path, cache_dir, volume_shape, normalization)
        if cpath.exists():
            arr = np.load(cpath)
            if arr.shape == (*volume_shape, 1):
                return arr.astype(np.float32)

    vol, _ = preprocess_mri(
        file_path,
        target_shape=volume_shape,
        normalization=normalization,
        crop_foreground=True,
        add_channel_dim=True,
    )

    if cache_dir is not None:
        cpath = get_cache_path(file_path, cache_dir, volume_shape, normalization)
        np.save(cpath, vol.astype(np.float32))

    return vol.astype(np.float32)


def build_tf_dataset(
    df_split: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
    volume_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    normalization: str = DEFAULT_NORMALIZATION,
    shuffle: bool = False,
    augment: bool = False,
    cache_dir: Path | None = PROCESSED_DATA_DIR / "cache",
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """
    Build a memory-safe `tf.data.Dataset` yielding `(volume_3d, label)` batches.

    Volumes have shape `(batch, D, H, W, 1)` and dtype `tf.float32`.
    """
    filepaths = df_split["filepath"].astype(str).tolist()
    labels = df_split["label"].astype(np.int32).tolist()
    num_samples = len(filepaths)
    if num_samples == 0:
        raise ValueError("Cannot build tf.data.Dataset from an empty split DataFrame.")

    rng = np.random.default_rng(seed)

    def generator():
        indices = np.arange(num_samples)
        if shuffle:
            rng.shuffle(indices)
        for idx in indices:
            vol = load_or_preprocess_volume(
                filepaths[idx],
                volume_shape=volume_shape,
                normalization=normalization,
                cache_dir=cache_dir,
            )
            if augment:
                vol = augment_3d_volume(vol, rng=rng)
            yield vol, np.int32(labels[idx])

    output_signature = (
        tf.TensorSpec(shape=(*volume_shape, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int32),
    )

    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset
