"""Evaluation metrics for classification models (accuracy and confusion matrix)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _to_numpy(values: Any) -> np.ndarray:
    """Convert a tensor, array, or sequence to a NumPy array without requiring torch."""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        return np.asarray(values.numpy())
    return np.asarray(values)


def _prepare_labels(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize ground-truth labels and predictions to 1D int64 arrays.

    ``y_pred`` may be either 1D class indices ``(N,)`` or 2D logits/probabilities
    ``(N, C)``, in which case ``argmax(axis=1)`` is taken.
    """
    true_arr = _to_numpy(y_true)
    pred_arr = _to_numpy(y_pred)

    if true_arr.ndim != 1:
        raise ValueError(f"y_true must be 1D, got shape {true_arr.shape}")

    if pred_arr.ndim == 2:
        if pred_arr.shape[1] == 0:
            raise ValueError("y_pred 2D logits/probabilities must have at least 1 class")
        pred_arr = np.argmax(pred_arr, axis=1)
    elif pred_arr.ndim != 1:
        raise ValueError(f"y_pred must be 1D or 2D, got shape {pred_arr.shape}")

    if true_arr.shape[0] == 0:
        raise ValueError("y_true and y_pred must be non-empty")
    if true_arr.shape[0] != pred_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {true_arr.shape[0]} samples, "
            f"y_pred has {pred_arr.shape[0]}"
        )

    if not np.issubdtype(true_arr.dtype, np.integer) or not np.issubdtype(pred_arr.dtype, np.integer):
        raise ValueError("Class labels must be integers")

    return true_arr.astype(np.int64, copy=False), pred_arr.astype(np.int64, copy=False)


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Compute classification accuracy in ``[0.0, 1.0]``."""
    true_arr, pred_arr = _prepare_labels(y_true, y_pred)
    return float(np.mean(true_arr == pred_arr))


def confusion_matrix(
    y_true: Any,
    y_pred: Any,
    num_classes: int | None = None,
) -> np.ndarray:
    """Compute a ``(C, C)`` confusion matrix where ``cm[true, pred]`` is the count."""
    true_arr, pred_arr = _prepare_labels(y_true, y_pred)

    min_label = int(min(true_arr.min(), pred_arr.min()))
    if min_label < 0:
        raise ValueError(f"Class labels must be non-negative, got {min_label}")

    max_label = int(max(true_arr.max(), pred_arr.max()))
    if num_classes is None:
        num_classes = max_label + 1
    elif num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    elif max_label >= num_classes:
        raise ValueError(
            f"Label {max_label} is out of bounds for num_classes={num_classes}"
        )

    flat_indices = true_arr * num_classes + pred_arr
    counts = np.bincount(flat_indices, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).astype(np.int64, copy=False)


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """Compute per-class recall/accuracy from a confusion matrix (0.0 for empty classes)."""
    cm_arr = np.asarray(cm)
    if cm_arr.ndim != 2 or cm_arr.shape[0] != cm_arr.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D, got shape {cm_arr.shape}")
    row_sums = cm_arr.sum(axis=1)
    correct = np.diag(cm_arr)
    return np.where(row_sums > 0, correct / np.where(row_sums > 0, row_sums, 1), 0.0)


def format_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str] | None = None,
) -> str:
    """Render a confusion matrix as an aligned text table (rows=true, cols=pred)."""
    cm_arr = np.asarray(cm)
    if cm_arr.ndim != 2 or cm_arr.shape[0] != cm_arr.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D, got shape {cm_arr.shape}")

    n = cm_arr.shape[0]
    labels = [str(i) for i in range(n)] if class_names is None else [str(c) for c in class_names]
    if len(labels) != n:
        raise ValueError(f"Expected {n} class_names, got {len(labels)}")

    val_width = max(len(str(int(cm_arr.max()))) if cm_arr.size else 1, *(len(lbl) for lbl in labels))
    row_lbl_width = max(len("true\\pred"), *(len(lbl) for lbl in labels))

    header = f"{'true\\pred':>{row_lbl_width}}  " + "  ".join(f"{lbl:>{val_width}}" for lbl in labels)
    lines = [header]
    for lbl, row in zip(labels, cm_arr):
        row_str = "  ".join(f"{int(v):>{val_width}}" for v in row)
        lines.append(f"{lbl:>{row_lbl_width}}  {row_str}")
    return "\n".join(lines)


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute accuracy, confusion matrix, and per-class accuracy in one pass."""
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    total = int(cm.sum())
    return {
        "accuracy": float(np.trace(cm) / total),
        "confusion_matrix": cm,
        "per_class_accuracy": per_class_accuracy(cm),
        "num_samples": total,
    }
