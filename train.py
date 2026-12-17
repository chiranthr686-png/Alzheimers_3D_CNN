"""
Training script for Alzheimer's Disease Classification Using 3D CNN.

Enforces patient-level train/val/test splitting (zero patient leakage),
trains a 3D CNN on 3D NIfTI MRI volumes, saves the best .keras model,
plots real accuracy/loss curves, and evaluates on the held-out test set.

Usage:
    python train.py
    python train.py --epochs 30 --batch-size 4 --volume-size 96
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_HISTORY_PATH,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_NORMALIZATION,
    DEFAULT_SPLITS_PATH,
    DEFAULT_VOLUME_SHAPE,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
)
from evaluate import evaluate_saved_model
from src.dataset import (
    build_tf_dataset,
    compute_balanced_class_weights,
    create_patient_level_splits,
    load_dataset_manifest,
    verify_no_patient_leakage,
)
from src.evaluation import save_training_curves
from src.model import build_3d_cnn


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for NumPy and TensorFlow."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    manifest_path: Path | None = None,
    splits_out: Path = DEFAULT_SPLITS_PATH,
    model_out: Path = DEFAULT_MODEL_PATH,
    metadata_out: Path = DEFAULT_MODEL_METADATA_PATH,
    results_dir: Path = RESULTS_DIR,
    volume_shape: tuple[int, int, int] = DEFAULT_VOLUME_SHAPE,
    normalization: str = DEFAULT_NORMALIZATION,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    base_filters: int = 32,
    augment_train: bool = True,
    use_cache: bool = True,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Execute full patient-safe training and test evaluation pipeline."""
    set_global_seeds(seed)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("1. Discovering dataset and enforcing patient-level splits...")
    df = load_dataset_manifest(manifest_path=manifest_path, raw_dir=raw_dir)
    splits_df = create_patient_level_splits(df, seed=seed)
    verify_no_patient_leakage(splits_df)
    splits_df.to_csv(splits_out, index=False)

    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    print(
        f"   Total scans: {len(splits_df)} | Unique patients: {splits_df['patient_id'].nunique()}"
    )
    print(
        f"   Train: {len(train_df)} scans ({train_df['patient_id'].nunique()} patients) | "
        f"Val: {len(val_df)} scans ({val_df['patient_id'].nunique()} patients) | "
        f"Test: {len(test_df)} scans ({test_df['patient_id'].nunique()} patients)"
    )

    cache_dir = (PROCESSED_DATA_DIR / "cache") if use_cache else None

    print("2. Building TensorFlow 3D MRI data pipelines...")
    train_ds = build_tf_dataset(
        train_df,
        batch_size=batch_size,
        volume_shape=volume_shape,
        normalization=normalization,
        shuffle=True,
        augment=augment_train,
        cache_dir=cache_dir,
        seed=seed,
    )
    val_ds = (
        build_tf_dataset(
            val_df,
            batch_size=batch_size,
            volume_shape=volume_shape,
            normalization=normalization,
            shuffle=False,
            augment=False,
            cache_dir=cache_dir,
            seed=seed,
        )
        if len(val_df) > 0
        else None
    )

    class_weights = compute_balanced_class_weights(train_df["label"].tolist())
    print(f"   Balanced class weights: {class_weights}")

    print("3. Building 3D CNN architecture...")
    model = build_3d_cnn(
        input_shape=(*volume_shape, 1),
        num_classes=len(CLASS_NAMES),
        base_filters=base_filters,
        learning_rate=learning_rate,
    )
    model.summary()

    monitor_metric = "val_loss" if val_ds is not None else "loss"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_out),
            monitor=monitor_metric,
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor_metric,
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print(f"4. Training 3D CNN for up to {epochs} epochs...")
    history_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        shuffle=False,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure best model exists on disk even if EarlyStopping restored weights without saving last step
    if not model_out.exists():
        model.save(model_out)

    history_dict = {
        k: [float(v) for v in vals] for k, vals in history_obj.history.items()
    }
    history_path = results_dir / DEFAULT_HISTORY_PATH.name
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    save_training_curves(history_dict, results_dir / "accuracy_loss_curves.png")

    metadata = {
        "model_path": str(model_out),
        "volume_shape": list(volume_shape),
        "normalization": normalization,
        "class_names": CLASS_NAMES,
        "base_filters": base_filters,
        "batch_size": batch_size,
        "epochs_completed": len(history_dict.get("loss", [])),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "train_patients": int(train_df["patient_id"].nunique()),
        "val_patients": int(val_df["patient_id"].nunique()),
        "test_patients": int(test_df["patient_id"].nunique()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(metadata_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved to: {model_out}")
    print(f"Metadata saved to: {metadata_out}")

    metrics = None
    if len(test_df) > 0:
        print("\n5. Evaluating best saved 3D CNN on held-out patient test set...")
        metrics = evaluate_saved_model(
            model_path=model_out,
            metadata_path=metadata_out,
            splits_path=splits_out,
            results_dir=results_dir,
            cache_dir=cache_dir,
        )

    return {
        "model_path": str(model_out),
        "metadata": metadata,
        "history": history_dict,
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 3D CNN for Alzheimer's Disease classification from 3D MRI scans."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Raw dataset directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional CSV manifest path (filepath, patient_id, label or CDR)",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate")
    parser.add_argument(
        "--volume-size",
        type=int,
        default=DEFAULT_VOLUME_SHAPE[0],
        help="Cubic 3D input size D=H=W (default: 96 -> 96x96x96)",
    )
    parser.add_argument(
        "--base-filters",
        type=int,
        default=32,
        help="Base Conv3D filter count in stage 1 (default: 32; use 16 for low-RAM PCs)",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default=DEFAULT_NORMALIZATION,
        choices=["zscore_minmax", "zscore", "minmax"],
        help="MRI intensity normalization method",
    )
    parser.add_argument("--no-augment", action="store_true", help="Disable 3D training augmentation")
    parser.add_argument("--no-cache", action="store_true", help="Disable preprocessed .npy disk cache")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output .keras path")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Output results folder")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    v_shape = (args.volume_size, args.volume_size, args.volume_size)
    train_pipeline(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        model_out=args.model_out,
        results_dir=args.results_dir,
        volume_shape=v_shape,
        normalization=args.normalization,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        base_filters=args.base_filters,
        augment_train=not args.no_augment,
        use_cache=not args.no_cache,
    )
