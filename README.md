# Alzheimer's Disease Classification Using 3D CNN

- **Project Name:** Alzheimer's Disease Classification Using 3D CNN
- **Project ID:** `4PS24CI008`
- **Student Name:** `CHIRANTH R`

A complete end-to-end Deep Learning system built with **Python**, **TensorFlow/Keras**, **NiBabel**, **SciPy**, **Scikit-Learn**, and **Streamlit** to classify 3D structural brain MRI scans (`.nii` / `.nii.gz` / `.img`) into four Alzheimer's severity stages using a **true 3D Convolutional Neural Network (3D CNN)**.

---

## Target Classification Categories (CDR Scale)

| Class Index | Category Name | OASIS CDR Score | Clinical Meaning |
| :--- | :--- | :---: | :--- |
| `0` | **Non-Demented** | `0.0` | Cognitively normal |
| `1` | **Very Mild Demented** | `0.5` | Very mild cognitive decline / early MCI |
| `2` | **Mild Demented** | `1.0` | Mild Alzheimer's dementia |
| `3` | **Moderate Demented** | `2.0` | Moderate Alzheimer's dementia |

---

## Project Folder Structure

```text
Alzheimers_3D_CNN/
├── app.py                          # Streamlit web interface (upload MRI, 3D viewer, metrics)
├── config.py                       # Paths, 4-class mapping, preprocessing & training hyperparameters
├── train.py                        # Patient-safe 3D CNN training + automatic test evaluation
├── evaluate.py                     # Standalone evaluation, confusion matrix & training curves
├── predict.py                      # Single NIfTI MRI inference CLI & helper
├── requirements.txt                # Python dependencies
├── setup_env.bat                   # Beginner-friendly Windows virtual environment setup
├── run_app.bat                     # Double-click Windows launcher for Streamlit
├── scripts/
│   └── prepare_oasis_dataset.py    # Organizes OASIS CSV + MRI files & audits patient leakage
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # NIfTI loading, RAS canonicalization, crop, 3D resize, normalize
│   ├── dataset.py                  # Patient ID extraction, leakage-free grouped splits, tf.data
│   ├── model.py                    # True 3D CNN architecture (Conv3D, BatchNorm, MaxPool3D, GAP3D)
│   └── evaluation.py               # Accuracy, Precision, Recall, F1, Confusion Matrix & Loss/Acc plots
├── data/
│   ├── raw/                        # Place raw MRI files under the 4 class folders (or OASIS discs)
│   └── processed/                  # Generated dataset_manifest.csv, dataset_splits.csv & cache
├── models/                         # Saved trained model (alzheimers_3d_cnn.keras) & metadata
├── results/                        # Generated confusion_matrix.png, curves & evaluation_metrics.json
└── tests/
    └── test_pipeline.py            # Automated tests (temporary synthetic NIfTI volumes only)
```

---

## Step-by-Step Guide to Download & Prepare Real 3D MRI Datasets

### Option A: Official OASIS-1 / OASIS-2 Dataset (Recommended)
1. Visit the **Open Access Series of Imaging Studies (OASIS)** portal: [https://www.oasis-brains.org/](https://www.oasis-brains.org/)
2. Complete the free data usage agreement and download:
   - **OASIS-1 Cross-Sectional** MRI discs (`disc1.tar.gz` ... `disc12.tar.gz`) and `oasis_cross-sectional.csv`
   - *(Or)* **OASIS-2 Longitudinal** MRI discs and `oasis_longitudinal.csv`
3. Extract the downloaded archives into `data/raw/`.
4. Generate a patient-safe manifest and train/validation/test split:
   ```powershell
   .\.venv\Scripts\python.exe scripts\prepare_oasis_dataset.py --raw-dir data\raw --oasis-csv path\to\oasis_cross-sectional.csv
   ```

### Option B: NIfTI 3D MRI Dataset Organized by Class Folders
If you download a 3D NIfTI (`.nii` / `.nii.gz`) dataset (for example from Kaggle, OpenNeuro, or ADNI exports), place the MRI files into the four subfolders inside `data\raw\`:

```text
data/raw/
├── Non-Demented/
├── Very Mild Demented/
├── Mild Demented/
└── Moderate Demented/
```

Then run:
```powershell
.\.venv\Scripts\python.exe scripts\prepare_oasis_dataset.py --raw-dir data\raw
```

> **Note on 2D Slice Datasets:** Some Kaggle datasets contain `.jpg`/`.png` 2D slices instead of 3D NIfTI volumes. This project strictly requires **3D MRI volumes** (`.nii`, `.nii.gz`, or `.img`/`.hdr`) for its 3D CNN.

---

## Patient-Level Data Leakage Prevention

In medical imaging, a single patient often has multiple MRI sessions (`OAS1_0001_MR1`, `OAS1_0001_MR2`, or longitudinal visits). Splitting randomly by scan file leaks the same patient's brain anatomy into both training and test sets, causing artificially inflated accuracy.

This project prevents patient-level leakage in [`src/dataset.py`](src/dataset.py):
1. `extract_patient_id()` extracts the canonical patient ID from OASIS (`OAS1_0001`), BIDS (`sub-01`), ADNI (`002_S_0295`), or manifest CSV `patient_id`.
2. `create_patient_level_splits()` groups all scans by `patient_id` and assigns each patient to **exactly one** split (`train` 70%, `val` 15%, `test` 15%) stratified by CDR stage.
3. `verify_no_patient_leakage()` asserts zero patient ID overlap between `train`, `val`, and `test` before training and evaluation.

---

## How to Run on Windows (Beginner Friendly)

### 1. Install Dependencies (One-Time Setup)
Double-click **`setup_env.bat`**, or run in PowerShell from the project folder:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Prepare Dataset & Train the 3D CNN
After placing real 3D NIfTI MRI scans in `data\raw\`:
```powershell
.\.venv\Scripts\python.exe train.py --epochs 40 --batch-size 4 --volume-size 96
```
> **Low-RAM Windows Laptop Tip:** If you have 8 GB RAM or no GPU, reduce volume size and base filters:
> ```powershell
> .\.venv\Scripts\python.exe train.py --epochs 30 --batch-size 2 --volume-size 64 --base-filters 16
> ```

Training automatically:
- Saves the best model to `models/alzheimers_3d_cnn.keras` and preprocessing config to `models/model_metadata.json`
- Saves `results/training_history.json` and `results/accuracy_loss_curves.png`
- Evaluates the held-out patient test set and saves `results/evaluation_metrics.json`, `results/confusion_matrix.png`, and `results/confusion_matrix_normalized.png`

### 3. Re-Run Evaluation Anytime
```powershell
.\.venv\Scripts\python.exe evaluate.py
```

### 4. Predict a Single NIfTI MRI Scan (CLI)
```powershell
.\.venv\Scripts\python.exe predict.py --input path\to\patient_scan.nii.gz
```

### 5. Launch the Streamlit Web Application
Double-click **`run_app.bat`**, or run:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## Automated Verification Tests

Run the automated test suite (uses isolated temporary synthetic NIfTI volumes only—never writes fake results to `models/` or `results/`):
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
