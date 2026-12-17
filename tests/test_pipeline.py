"""
Automated verification tests for the Alzheimer's 3D CNN pipeline.

All tests run inside isolated temporary directories using in-memory/temp NIfTI files
so no synthetic artifacts are ever left in models/ or results/.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from config import CLASS_NAMES
from evaluate import evaluate_saved_model
from predict import predict_mri_file
from scripts.prepare_oasis_dataset import prepare_from_oasis_csv
from src.dataset import (
    create_patient_level_splits,
    extract_patient_id,
    verify_no_patient_leakage,
)
from src.model import build_3d_cnn
from src.preprocessing import preprocess_mri
from train import train_pipeline


def _write_temp_nifti(path: Path, shape: tuple[int, int, int] = (40, 44, 40), seed: int = 0) -> None:
    """Create a valid 3D brain-like NIfTI .nii.gz file inside a temporary directory."""
    rng = np.random.default_rng(seed)
    vol = np.zeros(shape, dtype=np.float32)
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    x, y, z = np.ogrid[: shape[0], : shape[1], : shape[2]]
    ellipsoid = ((x - cx) / (shape[0] * 0.35)) ** 2 + ((y - cy) / (shape[1] * 0.35)) ** 2 + (
        (z - cz) / (shape[2] * 0.35)
    ) ** 2 <= 1.0
    vol[ellipsoid] = rng.uniform(80.0, 220.0, size=int(np.sum(ellipsoid))).astype(np.float32)

    img = nib.Nifti1Image(vol, affine=np.eye(4))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def test_nifti_preprocessing_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        scan_path = Path(tmp_dir) / "sample_scan.nii.gz"
        _write_temp_nifti(scan_path, shape=(48, 52, 44), seed=1)

        processed, meta = preprocess_mri(
            scan_path,
            target_shape=(32, 32, 32),
            normalization="zscore_minmax",
            crop_foreground=True,
            add_channel_dim=True,
        )

        assert processed.shape == (32, 32, 32, 1)
        assert processed.dtype == np.float32
        assert 0.0 <= float(processed.min()) <= float(processed.max()) <= 1.0
        assert meta["original_shape"] == (48, 52, 44)
        assert meta["processed_shape"] == (32, 32, 32, 1)


def test_patient_id_extraction_and_zero_leakage() -> None:
    assert extract_patient_id("OAS1_0001_MR1_mpr-1.nii.gz") == "OAS1_0001"
    assert extract_patient_id("OAS1_0001_MR2_mpr-1.nii.gz") == "OAS1_0001"
    assert extract_patient_id("sub-OAS30012_ses-d0150_T1w.nii.gz") == "sub-OAS30012"
    assert extract_patient_id("002_S_0295_baseline.nii") == "002_S_0295"

    rows = []
    # 4 classes x 4 patients each; patient 0 in each class has 2 scans to test grouping
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for p_idx in range(4):
            pid = f"OAS1_{cls_idx}{p_idx:03d}"
            n_scans = 2 if p_idx == 0 else 1
            for mr in range(1, n_scans + 1):
                rows.append(
                    {
                        "filepath": f"{pid}_MR{mr}.nii.gz",
                        "patient_id": pid,
                        "label_name": cls_name,
                        "label": cls_idx,
                    }
                )

    df = pd.DataFrame(rows)
    splits_df = create_patient_level_splits(df, seed=42)
    verify_no_patient_leakage(splits_df)

    # Every patient's scans must map to a single unique split
    per_patient_splits = splits_df.groupby("patient_id")["split"].nunique()
    assert (per_patient_splits == 1).all()


def test_3d_cnn_architecture_uses_conv3d_only() -> None:
    model = build_3d_cnn(input_shape=(32, 32, 32, 1), num_classes=4, base_filters=8)
    layer_types = [layer.__class__.__name__ for layer in model.layers]

    assert "Conv3D" in layer_types
    assert "MaxPooling3D" in layer_types
    assert "GlobalAveragePooling3D" in layer_types
    assert "Conv2D" not in layer_types
    assert tuple(model.output_shape) == (None, 4)


def test_end_to_end_train_evaluate_predict_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        raw_dir = tmp / "raw"
        results_dir = tmp / "results"
        model_out = tmp / "models" / "test_3d_cnn.keras"
        metadata_out = tmp / "models" / "test_metadata.json"
        splits_out = tmp / "splits.csv"

        # 3 patients per class (12 patients total, with repeat scan on first patient)
        seed_counter = 0
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            for p_idx in range(3):
                pid = f"OAS1_{cls_idx}{p_idx:03d}"
                n_scans = 2 if p_idx == 0 else 1
                for mr in range(1, n_scans + 1):
                    seed_counter += 1
                    scan_path = raw_dir / cls_name / f"{pid}_MR{mr}.nii.gz"
                    _write_temp_nifti(scan_path, shape=(36, 36, 36), seed=seed_counter)

        summary = train_pipeline(
            raw_dir=raw_dir,
            splits_out=splits_out,
            model_out=model_out,
            metadata_out=metadata_out,
            results_dir=results_dir,
            volume_shape=(32, 32, 32),
            batch_size=2,
            epochs=1,
            base_filters=8,
            augment_train=True,
            use_cache=False,
            seed=42,
        )

        assert model_out.exists()
        assert metadata_out.exists()
        assert splits_out.exists()
        assert (results_dir / "training_history.json").exists()
        assert (results_dir / "accuracy_loss_curves.png").exists()
        assert (results_dir / "evaluation_metrics.json").exists()
        assert (results_dir / "confusion_matrix.png").exists()
        assert (results_dir / "confusion_matrix_normalized.png").exists()
        assert summary["metrics"] is not None

        # Standalone evaluate.py check
        eval_metrics = evaluate_saved_model(
            model_path=model_out,
            metadata_path=metadata_out,
            splits_path=splits_out,
            results_dir=results_dir,
            batch_size=2,
            cache_dir=None,
        )
        for key in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted"):
            assert 0.0 <= eval_metrics[key] <= 1.0

        # Standalone predict.py check
        sample_test_scan = next((raw_dir / CLASS_NAMES[0]).glob("*.nii.gz"))
        pred = predict_mri_file(sample_test_scan, model_path=model_out, metadata_path=metadata_out)
        assert pred["predicted_class"] in CLASS_NAMES
        assert np.isclose(sum(pred["probabilities"].values()), 1.0, atol=1e-4)

        with open(metadata_out, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["volume_shape"] == [32, 32, 32]


def test_oasis_csv_preparation_prevents_leakage() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        raw_dir = tmp / "oasis_raw"
        csv_path = tmp / "oasis_cross-sectional.csv"

        scan_ids = [
            ("OAS1_0001_MR1", 0.0),
            ("OAS1_0001_MR2", 0.0),
            ("OAS1_0002_MR1", 0.5),
            ("OAS1_0003_MR1", 1.0),
            ("OAS1_0004_MR1", 2.0),
        ]
        for idx, (sid, _) in enumerate(scan_ids):
            _write_temp_nifti(raw_dir / sid / "FSL_SEG" / f"{sid}_mpr_n4_anon_111_t88_masked_gfc_fseg.nii.gz", seed=idx + 100)
            _write_temp_nifti(raw_dir / sid / "PROCESSED" / f"{sid}_mpr_n4_anon_111_t88_masked_gfc.nii.gz", seed=idx)

        pd.DataFrame({"ID": [s for s, _ in scan_ids], "CDR": [c for _, c in scan_ids]}).to_csv(
            csv_path, index=False
        )

        df = prepare_from_oasis_csv(raw_dir, csv_path)
        assert len(df) == 5
        assert df["patient_id"].nunique() == 4
        assert all("fseg" not in p for p in df["filepath"])
        splits_df = create_patient_level_splits(df, seed=42)
        verify_no_patient_leakage(splits_df)

        # Verify Excel (.xlsx) OASIS metadata also works
        xlsx_path = tmp / "oasis_cross-sectional.xlsx"
        pd.DataFrame({"ID": [s for s, _ in scan_ids], "CDR": [c for _, c in scan_ids]}).to_excel(
            xlsx_path, index=False
        )
        df_xlsx = prepare_from_oasis_csv(raw_dir, xlsx_path)
        assert len(df_xlsx) == 5

