"""
Dataset Preparation & Leakage Audit Script for OASIS / NIfTI 3D MRI Datasets.

Supports:
1. Folder-based datasets under `data/raw/<Class Name>/...`
2. OASIS-1 / OASIS-2 CSV or Excel (.xlsx/.xls) metadata + extracted scan directories

Usage:
    python scripts/prepare_oasis_dataset.py --raw-dir data/raw
    python scripts/prepare_oasis_dataset.py --raw-dir data/raw --oasis-csv data/oasis_cross-sectional.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLITS_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from src.dataset import (
    cdr_to_class_name,
    create_patient_level_splits,
    discover_dataset_from_folders,
    extract_patient_id,
    is_supported_mri_file,
    verify_no_patient_leakage,
)


def _read_metadata_table(meta_path: Path) -> pd.DataFrame:
    """Read OASIS metadata from CSV or Excel (.xlsx / .xls)."""
    suffix = meta_path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(meta_path)
    return pd.read_csv(meta_path)


def _select_preferred_scan(matches: list[Path]) -> Path:
    """
    Pick the cleanest structural T1 MRI scan for an OASIS subject.

    Prioritizes skull-stripped atlas-aligned `t88_masked_gfc`, then `t88_gfc`,
    while explicitly ignoring `fseg` tissue segmentation label volumes.
    """
    non_seg = [p for p in matches if "fseg" not in p.name.lower() and "fsl_seg" not in str(p).lower()]
    candidates = non_seg if non_seg else matches

    priority_tags = ("t88_masked_gfc", "t88_gfc", "sbj_111", "mpr-1", "t1")
    for tag in priority_tags:
        tagged = [p for p in candidates if tag in p.name.lower()]
        if tagged:
            return sorted(tagged)[0]
    return sorted(candidates)[0]


def prepare_from_oasis_csv(
    raw_dir: Path,
    csv_path: Path,
    nifti_export_dir: Path | None = None,
) -> pd.DataFrame:
    """Match OASIS cross-sectional or longitudinal CSV/Excel labels (CDR) to 3D MRI files."""
    meta = _read_metadata_table(csv_path)
    meta.columns = [str(c).strip() for c in meta.columns]

    id_col = None
    for candidate in ("ID", "MRI ID", "Subject ID", "scan_id"):
        if candidate in meta.columns:
            id_col = candidate
            break
    if id_col is None or "CDR" not in meta.columns:
        raise ValueError(
            f"OASIS metadata must contain an ID column ('ID' or 'MRI ID') and 'CDR'. Found: {list(meta.columns)}"
        )

    patient_col = "Subject ID" if "Subject ID" in meta.columns else None

    all_files = [
        p for p in sorted(raw_dir.rglob("*")) if p.is_file() and is_supported_mri_file(p)
    ]
    if not all_files:
        raise FileNotFoundError(f"No 3D MRI files found under {raw_dir}")

    rows: list[dict[str, object]] = []
    meta = meta.dropna(subset=[id_col, "CDR"]).copy()

    if nifti_export_dir is not None:
        nifti_export_dir.mkdir(parents=True, exist_ok=True)

    for _, row in meta.iterrows():
        scan_id = str(row[id_col]).strip()
        matches = [p for p in all_files if scan_id in str(p)]
        if not matches:
            continue

        chosen = _select_preferred_scan(matches)
        class_name = cdr_to_class_name(row["CDR"])
        pid = str(row[patient_col]).strip() if patient_col else extract_patient_id(scan_id)

        final_path = chosen.resolve()
        if nifti_export_dir is not None:
            class_out_dir = nifti_export_dir / class_name
            class_out_dir.mkdir(parents=True, exist_ok=True)
            nii_out = class_out_dir / f"{scan_id}.nii.gz"
            if not nii_out.exists():
                img = nib.as_closest_canonical(nib.load(str(chosen)))
                data = img.get_fdata(dtype="float32")
                if data.ndim == 4:
                    data = data[..., 0]
                nib.save(nib.Nifti1Image(data, img.affine), str(nii_out))
            final_path = nii_out.resolve()

        rows.append(
            {
                "filepath": str(final_path),
                "scan_id": scan_id,
                "patient_id": pid,
                "cdr": float(row["CDR"]),
                "label_name": class_name,
                "label": CLASS_TO_INDEX[class_name],
            }
        )

    if not rows:
        raise RuntimeError(
            f"Could not match any OASIS metadata rows from {csv_path} to MRI files in {raw_dir}."
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare dataset manifest and leakage-free patient-level splits."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Path to raw MRI directory")
    parser.add_argument(
        "--oasis-csv",
        "--oasis-meta",
        dest="oasis_csv",
        type=Path,
        default=None,
        help="Optional OASIS metadata file (.csv or .xlsx, e.g., oasis_cross-sectional.xlsx)",
    )
    parser.add_argument(
        "--convert-to-nifti",
        action="store_true",
        help="Convert matched Analyze (.img/.hdr) scans to compressed .nii.gz under data/processed/nifti/",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output CSV path for full dataset manifest",
    )
    parser.add_argument(
        "--splits-out",
        type=Path,
        default=DEFAULT_SPLITS_PATH,
        help="Output CSV path for patient-level train/val/test splits",
    )
    args = parser.parse_args()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.oasis_csv is not None:
        nifti_dir = (PROCESSED_DATA_DIR / "nifti") if args.convert_to_nifti else None
        df = prepare_from_oasis_csv(args.raw_dir, args.oasis_csv, nifti_export_dir=nifti_dir)
    else:
        df = discover_dataset_from_folders(args.raw_dir)

    df.to_csv(args.manifest_out, index=False)
    splits_df = create_patient_level_splits(df)
    verify_no_patient_leakage(splits_df)
    splits_df.to_csv(args.splits_out, index=False)

    print(f"Manifest saved to: {args.manifest_out}")
    print(f"Splits saved to  : {args.splits_out}")
    print(f"Total scans      : {len(splits_df)}")
    print(f"Unique patients  : {splits_df['patient_id'].nunique()}")
    print("\nClass & Split Distribution (scans):")
    summary = pd.crosstab(splits_df["label_name"], splits_df["split"]).reindex(CLASS_NAMES, fill_value=0)
    print(summary)

    missing_classes = [c for c in CLASS_NAMES if (splits_df["label_name"] == c).sum() == 0]
    if missing_classes:
        print(
            f"\n[NOTE] The following classes have 0 scans in the current files: {missing_classes}. "
            "Download additional OASIS discs (e.g., disc8-disc10 for CDR=2.0) to include all 4 classes."
        )
    print("\nPatient-level leakage check: PASSED (0 overlapping patients across train/val/test)")


if __name__ == "__main__":
    main()
