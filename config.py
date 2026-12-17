"""
Centralized configuration for Alzheimer's Disease Classification Using 3D CNN.

Project Name : Alzheimer's Disease Classification Using 3D CNN
Project ID   : 4PS24CI008
Student Name : CHIRANTH R
"""

from pathlib import Path

# Project metadata
PROJECT_NAME = "Alzheimer's Disease Classification Using 3D CNN"
PROJECT_ID = "4PS24CI008"
STUDENT_NAME = "CHIRANTH R"

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Default artifact paths
DEFAULT_MANIFEST_PATH = PROCESSED_DATA_DIR / "dataset_manifest.csv"
DEFAULT_SPLITS_PATH = PROCESSED_DATA_DIR / "dataset_splits.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "alzheimers_3d_cnn.keras"
DEFAULT_MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_HISTORY_PATH = RESULTS_DIR / "training_history.json"
DEFAULT_METRICS_PATH = RESULTS_DIR / "evaluation_metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
DEFAULT_CONFUSION_MATRIX_NORM_PATH = RESULTS_DIR / "confusion_matrix_normalized.png"
DEFAULT_CURVES_PATH = RESULTS_DIR / "accuracy_loss_curves.png"

# Four target classes ordered by Clinical Dementia Rating (CDR) severity
CLASS_NAMES = [
    "Non-Demented",
    "Very Mild Demented",
    "Mild Demented",
    "Moderate Demented",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Mapping from OASIS CDR numeric scores to 4 project classes
CDR_TO_CLASS = {
    0.0: "Non-Demented",
    0.5: "Very Mild Demented",
    1.0: "Mild Demented",
    2.0: "Moderate Demented",
}

# Supported 3D MRI extensions
SUPPORTED_MRI_EXTENSIONS = (".nii.gz", ".nii", ".img")

# 3D MRI preprocessing parameters
# (96, 96, 96) preserves 3D brain anatomy while fitting standard Windows CPU/RAM budgets.
DEFAULT_VOLUME_SHAPE = (96, 96, 96)
DEFAULT_NORMALIZATION = "zscore_minmax"  # Options: "zscore_minmax", "zscore", "minmax"
INTENSITY_LOWER_PERCENTILE = 1.0
INTENSITY_UPPER_PERCENTILE = 99.0

# Dataset split ratios (enforced strictly at the patient/subject level)
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
RANDOM_SEED = 42

# 3D CNN Training hyperparameters
DEFAULT_BATCH_SIZE = 4
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT_RATE = 0.4
