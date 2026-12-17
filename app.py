"""
Streamlit Web Interface for Alzheimer's Disease Classification Using 3D CNN.

Project Name : Alzheimer's Disease Classification Using 3D CNN
Project ID   : 4PS24CI008
Student Name : CHIRANTH R

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    CLASS_NAMES,
    DEFAULT_CONFUSION_MATRIX_NORM_PATH,
    DEFAULT_CONFUSION_MATRIX_PATH,
    DEFAULT_CURVES_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_NORMALIZATION,
    DEFAULT_SPLITS_PATH,
    DEFAULT_VOLUME_SHAPE,
    PROJECT_ID,
    PROJECT_NAME,
    RAW_DATA_DIR,
    STUDENT_NAME,
)
from predict import load_trained_model_and_config, predict_mri_file
from src.dataset import is_supported_mri_file, verify_no_patient_leakage
from src.preprocessing import preprocess_mri

CLASS_DESCRIPTIONS = {
    "Non-Demented": "CDR 0.0 — Normal cognitive function with no clinical signs of dementia.",
    "Very Mild Demented": "CDR 0.5 — Questionable or very mild memory impairment / early MCI stage.",
    "Mild Demented": "CDR 1.0 — Mild cognitive decline affecting daily memory and problem solving.",
    "Moderate Demented": "CDR 2.0 — Moderate cognitive impairment requiring assistance with daily activities.",
}

st.set_page_config(
    page_title=f"{PROJECT_NAME} | {PROJECT_ID}",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained 3D CNN model...")
def cached_load_model(model_mtime: float) -> tuple[Any, dict[str, Any]]:
    """Cache loaded Keras model keyed by file modification timestamp."""
    _ = model_mtime
    return load_trained_model_and_config(DEFAULT_MODEL_PATH, DEFAULT_MODEL_METADATA_PATH)


def render_slice_viewer(volume_3d: np.ndarray) -> None:
    """Render interactive Axial, Coronal, and Sagittal slice views of a 3D MRI volume."""
    st.subheader("3D Brain MRI Orthogonal Slice Viewer")
    d, h, w = volume_3d.shape

    col1, col2, col3 = st.columns(3)
    with col1:
        sag_idx = st.slider("Sagittal Slice (X)", 0, d - 1, d // 2, key="sag_slider")
        sag_slice = np.rot90(volume_3d[sag_idx, :, :])
        st.image(sag_slice, caption=f"Sagittal X={sag_idx}", clamp=True, use_container_width=True)

    with col2:
        cor_idx = st.slider("Coronal Slice (Y)", 0, h - 1, h // 2, key="cor_slider")
        cor_slice = np.rot90(volume_3d[:, cor_idx, :])
        st.image(cor_slice, caption=f"Coronal Y={cor_idx}", clamp=True, use_container_width=True)

    with col3:
        ax_idx = st.slider("Axial Slice (Z)", 0, w - 1, w // 2, key="ax_slider")
        ax_slice = np.rot90(volume_3d[:, :, ax_idx])
        st.image(ax_slice, caption=f"Axial Z={ax_idx}", clamp=True, use_container_width=True)


def render_sidebar(model_exists: bool, metadata: dict[str, Any] | None) -> None:
    """Render project metadata and real model/training status in the sidebar."""
    with st.sidebar:
        st.markdown(f"### 🧠 {PROJECT_NAME}")
        st.markdown(f"**Project ID:** `{PROJECT_ID}`")
        st.markdown(f"**Student Name:** `{STUDENT_NAME}`")
        st.divider()

        st.markdown("#### Model Status")
        if model_exists:
            st.success("Trained 3D CNN Model Ready")
            if metadata:
                st.caption(f"Input Shape: `{tuple(metadata.get('volume_shape', DEFAULT_VOLUME_SHAPE)) + (1,)}`")
                st.caption(f"Normalization: `{metadata.get('normalization', DEFAULT_NORMALIZATION)}`")
                st.caption(f"Epochs Completed: `{metadata.get('epochs_completed', 'N/A')}`")
                st.caption(
                    f"Patients (Tr/Va/Te): "
                    f"`{metadata.get('train_patients', '?')}/"
                    f"{metadata.get('val_patients', '?')}/"
                    f"{metadata.get('test_patients', '?')}`"
                )
        else:
            st.warning("Model Not Trained Yet")
            st.info(
                "No trained `.keras` file found at `models/alzheimers_3d_cnn.keras`. "
                "Prepare a real NIfTI MRI dataset and run `python train.py` first."
            )

        st.divider()
        st.caption("Built with TensorFlow/Keras 3D CNN, NiBabel, SciPy, Scikit-Learn & Streamlit.")


def render_prediction_tab(model_exists: bool, model: Any, metadata: dict[str, Any] | None) -> None:
    """Tab 1: Upload a 3D NIfTI MRI file, inspect slices, and run 3D CNN prediction."""
    st.header("Upload 3D MRI Scan for Classification")
    st.write(
        "Upload a 3D structural brain MRI in **NIfTI** format (`.nii` or `.nii.gz`). "
        "The scan is reoriented to canonical RAS coordinates, foreground-cropped, intensity-clipped, "
        "resized in 3D, normalized, and classified by the 3D CNN."
    )

    uploaded_file = st.file_uploader(
        "Choose a 3D NIfTI MRI file (.nii or .nii.gz)",
        type=["nii", "gz"],
        help="Supported formats: .nii and .nii.gz. Single-file upload is processed locally.",
    )

    if uploaded_file is None:
        st.info("Upload a `.nii` or `.nii.gz` brain MRI volume above to visualize slices and classify.")
        return

    file_name_lower = uploaded_file.name.lower()
    if not (file_name_lower.endswith(".nii") or file_name_lower.endswith(".nii.gz")):
        st.error("Unsupported file extension. Please upload a valid `.nii` or `.nii.gz` MRI file.")
        return

    suffix = ".nii.gz" if file_name_lower.endswith(".nii.gz") else ".nii"

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / f"uploaded_scan{suffix}"
            tmp_path.write_bytes(uploaded_file.getbuffer())

            if model_exists and model is not None and metadata is not None:
                with st.spinner("Preprocessing 3D volume and running 3D CNN inference..."):
                    result = predict_mri_file(tmp_path, model=model, metadata=metadata)
                scan_info = result["scan_info"]
                volume_3d = result["preprocessed_volume"]

                st.success(f"Prediction Complete: **{result['predicted_class']}**")

                mcol1, mcol2, mcol3 = st.columns(3)
                mcol1.metric("Predicted Stage", result["predicted_class"])
                mcol2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                mcol3.metric("Original Volume Shape", str(scan_info["original_shape"]))

                st.info(CLASS_DESCRIPTIONS.get(result["predicted_class"], ""))

                prob_df = pd.DataFrame(
                    [
                        {"Class": cls_name, "Probability (%)": prob * 100.0}
                        for cls_name, prob in result["probabilities"].items()
                    ]
                )
                fig = px.bar(
                    prob_df,
                    x="Class",
                    y="Probability (%)",
                    color="Class",
                    text=prob_df["Probability (%)"].map(lambda v: f"{v:.2f}%"),
                    range_y=[0, 105],
                    title="3D CNN Class Probability Distribution",
                )
                fig.update_layout(showlegend=False, height=360)
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("MRI Preprocessing & Header Metadata"):
                    st.json(scan_info)

                render_slice_viewer(volume_3d)
                st.caption(
                    "Note: This tool is an academic AIML project and is not intended for clinical diagnosis."
                )
            else:
                with st.spinner("Preprocessing 3D MRI volume for slice inspection..."):
                    volume_4d, scan_info = preprocess_mri(
                        tmp_path,
                        target_shape=DEFAULT_VOLUME_SHAPE,
                        normalization=DEFAULT_NORMALIZATION,
                        crop_foreground=True,
                        add_channel_dim=True,
                    )
                st.warning(
                    "MRI volume loaded and preprocessed successfully, **but no trained model exists yet**. "
                    "Predictions are disabled until you run `python train.py` on a real MRI dataset."
                )
                with st.expander("MRI Preprocessing & Header Metadata"):
                    st.json(scan_info)
                render_slice_viewer(volume_4d[..., 0])

    except Exception as exc:
        st.error(f"Failed to read or process the uploaded MRI file: {exc}")


def render_performance_tab() -> None:
    """Tab 2: Display real evaluation metrics, confusion matrix, and training curves."""
    st.header("Model Performance & Evaluation Metrics")

    if not DEFAULT_METRICS_PATH.exists():
        st.warning(
            "No real evaluation results found yet (`results/evaluation_metrics.json` does not exist). "
            "Train and evaluate the model first by running `python train.py`."
        )
        return

    with open(DEFAULT_METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Precision (Weighted)", f"{metrics['precision_weighted'] * 100:.2f}%")
    c3.metric("Recall (Weighted)", f"{metrics['recall_weighted'] * 100:.2f}%")
    c4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted'] * 100:.2f}%")
    c5.metric(
        "Test Scans / Patients",
        f"{metrics.get('num_test_samples', '?')} / {metrics.get('num_test_patients', '?')}",
    )

    st.subheader("Per-Class Classification Report")
    per_class = metrics.get("per_class_report", {})
    rows = []
    for cls_name in metrics.get("class_names", CLASS_NAMES):
        if cls_name in per_class:
            entry = per_class[cls_name]
            rows.append(
                {
                    "Class": cls_name,
                    "Precision": round(entry["precision"], 4),
                    "Recall": round(entry["recall"], 4),
                    "F1-Score": round(entry["f1-score"], 4),
                    "Support": int(entry["support"]),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Confusion Matrix & Training History Graphs")
    gcol1, gcol2 = st.columns(2)
    with gcol1:
        if DEFAULT_CONFUSION_MATRIX_PATH.exists():
            st.image(
                str(DEFAULT_CONFUSION_MATRIX_PATH),
                caption="Confusion Matrix (Test Counts)",
                use_container_width=True,
            )
        if DEFAULT_CONFUSION_MATRIX_NORM_PATH.exists():
            st.image(
                str(DEFAULT_CONFUSION_MATRIX_NORM_PATH),
                caption="Normalized Confusion Matrix (Recall %)",
                use_container_width=True,
            )
    with gcol2:
        if DEFAULT_CURVES_PATH.exists():
            st.image(
                str(DEFAULT_CURVES_PATH),
                caption="Training & Validation Accuracy / Loss Curves",
                use_container_width=True,
            )


def render_dataset_and_architecture_tab() -> None:
    """Tab 3: Dataset inspection, patient-leakage status, and 3D CNN overview."""
    st.header("Dataset Preparation, Patient-Leakage Prevention & 3D CNN")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Local Dataset Status (`data/raw/`)")
        counts = {}
        for cls_name in CLASS_NAMES:
            cls_dir = RAW_DATA_DIR / cls_name
            if cls_dir.exists():
                counts[cls_name] = sum(
                    1 for p in cls_dir.rglob("*") if p.is_file() and is_supported_mri_file(p)
                )
            else:
                counts[cls_name] = 0
        st.dataframe(
            pd.DataFrame([{"Class": k, "MRI Files Found": v} for k, v in counts.items()]),
            use_container_width=True,
            hide_index=True,
        )

    with col2:
        st.subheader("2. Patient-Level Split Audit")
        if DEFAULT_SPLITS_PATH.exists():
            splits_df = pd.read_csv(DEFAULT_SPLITS_PATH)
            try:
                verify_no_patient_leakage(splits_df)
                st.success("Zero patient overlap verified across Train / Val / Test splits.")
            except AssertionError as err:
                st.error(str(err))
            summary = (
                pd.crosstab(splits_df["label_name"], splits_df["split"])
                .reindex(CLASS_NAMES, fill_value=0)
                .reset_index()
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)
        else:
            st.info("No split manifest generated yet. Run `python scripts/prepare_oasis_dataset.py` or `python train.py`.")

    st.divider()
    st.subheader("3. How to Download & Prepare Real 3D MRI Datasets")
    st.markdown(
        """
1. **OASIS-1 / OASIS-2 (Recommended Official Clinical 3D MRI Datasets):**
   - Register free for research use at [oasis-brains.org](https://www.oasis-brains.org/) and download OASIS-1 Cross-Sectional discs + `oasis_cross-sectional.csv` (or OASIS-2 Longitudinal).
   - Extract the files into `data/raw/` and run:
     ```bash
     python scripts/prepare_oasis_dataset.py --raw-dir data/raw --oasis-csv path/to/oasis_cross-sectional.csv
     ```
2. **Kaggle OASIS 3D NIfTI Mirrors:**
   - Download an OASIS 3D NIfTI dataset (`.nii` / `.nii.gz`) and place scans in the four folders inside `data/raw/`:
     `Non-Demented/`, `Very Mild Demented/`, `Mild Demented/`, `Moderate Demented/`.
3. **Train & Evaluate (Strictly Patient-Split):**
   ```bash
   python train.py --epochs 40 --batch-size 4
   ```
        """
    )

    st.subheader("4. 3D CNN Architecture Overview")
    st.markdown(
        """
- **Input Tensor:** `(96, 96, 96, 1)` normalized 3D T1-weighted MRI volume (canonical RAS orientation).
- **Stage 1:** `2 × Conv3D(32, 3×3×3)` + `BatchNormalization` + `ReLU` + `MaxPooling3D(2×2×2)` + `SpatialDropout3D(0.10)`
- **Stage 2:** `2 × Conv3D(64, 3×3×3)` + `BatchNormalization` + `ReLU` + `MaxPooling3D(2×2×2)` + `SpatialDropout3D(0.15)`
- **Stage 3:** `Conv3D(128, 3×3×3)` + `BatchNormalization` + `ReLU` + `MaxPooling3D(2×2×2)` + `SpatialDropout3D(0.20)`
- **Stage 4:** `Conv3D(256, 3×3×3)` + `BatchNormalization` + `ReLU` + `MaxPooling3D(2×2×2)`
- **Classifier Head:** `GlobalAveragePooling3D` → `Dense(128, ReLU)` → `Dropout(0.40)` → `Dense(4, Softmax)`
        """
    )


def main() -> None:
    model_exists = DEFAULT_MODEL_PATH.exists()
    model = None
    metadata = None

    if model_exists:
        try:
            model, metadata = cached_load_model(DEFAULT_MODEL_PATH.stat().st_mtime)
        except Exception as exc:
            st.error(f"Error loading saved model `{DEFAULT_MODEL_PATH}`: {exc}")
            model_exists = False

    render_sidebar(model_exists, metadata)

    st.title(f"🧠 {PROJECT_NAME}")
    st.caption(f"Project ID: {PROJECT_ID} | Student Name: {STUDENT_NAME} | Volumetric 3D MRI Classification")

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 MRI Prediction & 3D Viewer",
            "📊 Model Performance & Graphs",
            "📁 Dataset & 3D CNN Architecture",
        ]
    )

    with tab1:
        render_prediction_tab(model_exists, model, metadata)
    with tab2:
        render_performance_tab()
    with tab3:
        render_dataset_and_architecture_tab()


if __name__ == "__main__":
    main()
