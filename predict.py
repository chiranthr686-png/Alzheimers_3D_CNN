"""
Single-scan inference module and CLI for Alzheimer's Disease 3D MRI classification.

Loads a trained .keras 3D CNN model and its preprocessing metadata, preprocesses
an input NIfTI (.nii / .nii.gz / .img) MRI volume, and returns class predictions.

Usage:
    python predict.py --input path/to/brain_scan.nii.gz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from config import (
    CLASS_NAMES,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_NORMALIZATION,
    DEFAULT_VOLUME_SHAPE,
)
from src.preprocessing import preprocess_mri


def load_trained_model_and_config(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_MODEL_METADATA_PATH,
) -> tuple[tf.keras.Model, dict[str, Any]]:
    """Load the trained Keras 3D CNN model and its preprocessing metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained 3D CNN model found at '{model_path}'. "
            "Please train the model first with `python train.py`."
        )

    model = tf.keras.models.load_model(model_path)

    metadata: dict[str, Any] = {
        "volume_shape": list(DEFAULT_VOLUME_SHAPE),
        "normalization": DEFAULT_NORMALIZATION,
        "class_names": CLASS_NAMES,
    }
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            loaded_meta = json.load(f)
        metadata.update(loaded_meta)

    return model, metadata


def predict_mri_file(
    mri_path: str | Path,
    model: tf.keras.Model | None = None,
    metadata: dict[str, Any] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_MODEL_METADATA_PATH,
) -> dict[str, Any]:
    """Preprocess a 3D NIfTI MRI file and run 3D CNN classification."""
    if model is None or metadata is None:
        model, metadata = load_trained_model_and_config(model_path, metadata_path)

    volume_shape = tuple(int(d) for d in metadata.get("volume_shape", DEFAULT_VOLUME_SHAPE))
    normalization = str(metadata.get("normalization", DEFAULT_NORMALIZATION))
    class_names = list(metadata.get("class_names", CLASS_NAMES))

    volume_4d, scan_info = preprocess_mri(
        mri_path,
        target_shape=volume_shape,
        normalization=normalization,
        crop_foreground=True,
        add_channel_dim=True,
    )

    batch = np.expand_dims(volume_4d, axis=0)  # (1, D, H, W, 1)
    probs = model.predict(batch, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    probabilities = {name: float(prob) for name, prob in zip(class_names, probs)}

    return {
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probabilities": probabilities,
        "scan_info": scan_info,
        "preprocessed_volume": volume_4d[..., 0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Alzheimer's stage from a 3D NIfTI MRI scan.")
    parser.add_argument("--input", type=Path, required=True, help="Path to .nii or .nii.gz MRI file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to saved .keras model")
    parser.add_argument(
        "--metadata", type=Path, default=DEFAULT_MODEL_METADATA_PATH, help="Path to model metadata JSON"
    )
    args = parser.parse_args()

    result = predict_mri_file(args.input, model_path=args.model, metadata_path=args.metadata)
    print(f"\nScan File       : {result['scan_info']['file_name']}")
    print(f"Original Shape  : {result['scan_info']['original_shape']}")
    print(f"Processed Shape : {result['scan_info']['processed_shape']}")
    print(f"Predicted Stage : {result['predicted_class']} ({result['confidence'] * 100:.2f}%)")
    print("\nClass Probabilities:")
    for cls_name, prob in result["probabilities"].items():
        print(f"  - {cls_name:<20}: {prob * 100:6.2f}%")


if __name__ == "__main__":
    main()
