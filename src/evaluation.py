"""
Model evaluation metrics, confusion matrix plotting, and training curve visualization.

Calculates accuracy, precision, recall, F1-score (weighted, macro, and per-class),
and saves publication-ready figures and JSON summaries from real model predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute overall and per-class accuracy, precision, recall, F1-score, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    labels = list(range(len(class_names)))

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_weighted = float(
        precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    recall_weighted = float(
        recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )

    precision_macro = float(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "num_test_samples": int(len(y_true)),
        "accuracy": accuracy,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class_report": report,
    }


def save_confusion_matrix_plots(
    cm: np.ndarray,
    output_path: Path,
    normalized_output_path: Path | None = None,
    class_names: list[str] = CLASS_NAMES,
) -> None:
    """Plot and save raw-count and optional row-normalized confusion matrices."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Confusion Matrix - 3D CNN Alzheimer's Classification", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    if normalized_output_path is not None:
        normalized_output_path.parent.mkdir(parents=True, exist_ok=True)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)

        fig_n, ax_n = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2%",
            cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu",
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Recall Proportion"},
            ax=ax_n,
        )
        ax_n.set_title("Normalized Confusion Matrix - 3D CNN", fontsize=13, pad=12)
        ax_n.set_xlabel("Predicted Label", fontsize=11)
        ax_n.set_ylabel("True Label", fontsize=11)
        plt.xticks(rotation=20, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig_n.savefig(normalized_output_path, dpi=200)
        plt.close(fig_n)


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    """Plot and save training/validation accuracy and loss curves from actual history."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history.get("loss", [])) + 1))
    if not epochs:
        raise ValueError("Training history contains no epochs to plot.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Accuracy curve
    axes[0].plot(epochs, history.get("accuracy", []), marker="o", markersize=3, label="Train Accuracy")
    if "val_accuracy" in history:
        axes[0].plot(
            epochs, history["val_accuracy"], marker="s", markersize=3, label="Validation Accuracy"
        )
    axes[0].set_title("3D CNN Accuracy over Epochs", fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Loss curve
    axes[1].plot(epochs, history.get("loss", []), marker="o", markersize=3, label="Train Loss")
    if "val_loss" in history:
        axes[1].plot(epochs, history["val_loss"], marker="s", markersize=3, label="Validation Loss")
    axes[1].set_title("3D CNN Loss over Epochs", fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_metrics_json(metrics: dict[str, Any], output_path: Path) -> None:
    """Persist computed evaluation metrics dictionary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
