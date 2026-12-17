"""
Standalone evaluation script for the trained 3D CNN Alzheimer's classifier.

Loads the saved .keras model and held-out test split, verifies zero patient leakage,
computes accuracy, precision, recall, F1-score, and generates confusion matrices
and training accuracy/loss graphs.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_HISTORY_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_NORMALIZATION,
    DEFAULT_SPLITS_PATH,
    DEFAULT_VOLUME_SHAPE,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
)
from src.dataset import build_tf_dataset, verify_no_patient_leakage
from src.evaluation import (
    compute_classification_metrics,
    save_confusion_matrix_plots,
    save_metrics_json,
    save_training_curves,
)


def evaluate_saved_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_MODEL_METADATA_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    results_dir: Path = RESULTS_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache_dir: Path | None = PROCESSED_DATA_DIR / "cache",
) -> dict[str, Any]:
    """Evaluate a saved 3D CNN model on the held-out test split and save plots/metrics."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python train.py` first."
        )
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Dataset splits CSV not found at {splits_path}. Run `python train.py` first."
        )

    splits_df = pd.read_csv(splits_path)
    verify_no_patient_leakage(splits_df)

    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Test split is empty; cannot evaluate.")

    volume_shape = DEFAULT_VOLUME_SHAPE
    normalization = DEFAULT_NORMALIZATION
    class_names = CLASS_NAMES
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        volume_shape = tuple(int(d) for d in meta.get("volume_shape", DEFAULT_VOLUME_SHAPE))
        normalization = str(meta.get("normalization", DEFAULT_NORMALIZATION))
        class_names = list(meta.get("class_names", CLASS_NAMES))

    test_ds = build_tf_dataset(
        test_df,
        batch_size=batch_size,
        volume_shape=volume_shape,
        normalization=normalization,
        shuffle=False,
        augment=False,
        cache_dir=cache_dir,
    )

    model = tf.keras.models.load_model(model_path)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_df["label"].to_numpy(dtype=np.int32)

    metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
    metrics["num_test_patients"] = int(test_df["patient_id"].nunique())

    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = results_dir / "evaluation_metrics.json"
    cm_out = results_dir / "confusion_matrix.png"
    cm_norm_out = results_dir / "confusion_matrix_normalized.png"

    save_metrics_json(metrics, metrics_out)
    save_confusion_matrix_plots(
        np.array(metrics["confusion_matrix"], dtype=np.int32),
        output_path=cm_out,
        normalized_output_path=cm_norm_out,
        class_names=class_names,
    )

    history_path = results_dir / DEFAULT_HISTORY_PATH.name
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        if history.get("loss"):
            save_training_curves(history, results_dir / "accuracy_loss_curves.png")

    print("\n=== Test Evaluation Results (Held-Out Patients) ===")
    print(f"Test Scans     : {metrics['num_test_samples']}")
    print(f"Test Patients  : {metrics['num_test_patients']}")
    print(f"Accuracy       : {metrics['accuracy']:.4f}")
    print(f"Precision (W)  : {metrics['precision_weighted']:.4f}")
    print(f"Recall (W)     : {metrics['recall_weighted']:.4f}")
    print(f"F1-Score (W)   : {metrics['f1_weighted']:.4f}")
    print(f"F1-Score (Mac) : {metrics['f1_macro']:.4f}")
    print(f"Saved metrics  : {metrics_out}")
    print(f"Saved CM plot  : {cm_out}")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained 3D CNN model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to .keras model")
    parser.add_argument(
        "--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH, help="Model metadata JSON"
    )
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH, help="Splits CSV path")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Output results folder")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_saved_model(
        model_path=args.model,
        metadata_path=args.metadata,
        splits_path=args.splits,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
    )
