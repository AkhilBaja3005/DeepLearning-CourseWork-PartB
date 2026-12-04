"""Unit tests for src/metrics.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    accuracy,
    confusion_matrix,
    evaluate_predictions,
    format_confusion_matrix,
    per_class_accuracy,
)


class _FakeTensor:
    """Minimal tensor-like object mimicking torch.Tensor.detach().cpu().numpy()."""

    def __init__(self, data: list[int] | list[list[float]]) -> None:
        self._arr = np.asarray(data)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def test_accuracy_basic_and_logits() -> None:
    y_true = [0, 1, 2, 1]
    y_pred = [0, 2, 2, 1]
    assert accuracy(y_true, y_pred) == pytest.approx(0.75)

    logits = _FakeTensor(
        [
            [5.0, 1.0, 0.0],
            [0.1, 0.2, 3.0],
            [0.0, 0.5, 2.5],
            [0.2, 4.0, 0.1],
        ]
    )
    assert accuracy(_FakeTensor(y_true), logits) == pytest.approx(0.75)


def test_confusion_matrix_counts_and_num_classes() -> None:
    y_true = np.array([0, 0, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 2, 0, 2])
    cm = confusion_matrix(y_true, y_pred, num_classes=4)

    expected = np.array(
        [
            [1, 1, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 2, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    np.testing.assert_array_equal(cm, expected)
    assert cm.dtype == np.int64


def test_per_class_accuracy_handles_empty_class() -> None:
    cm = np.array([[2, 1, 0], [0, 3, 0], [0, 0, 0]])
    pca = per_class_accuracy(cm)
    np.testing.assert_allclose(pca, [2 / 3, 1.0, 0.0])


def test_evaluate_predictions_summary() -> None:
    res = evaluate_predictions([0, 1, 1, 0], [0, 1, 0, 0], num_classes=2)
    assert res["accuracy"] == pytest.approx(0.75)
    assert res["num_samples"] == 4
    np.testing.assert_array_equal(res["confusion_matrix"], np.array([[2, 0], [1, 1]]))
    np.testing.assert_allclose(res["per_class_accuracy"], [1.0, 0.5])


def test_format_confusion_matrix() -> None:
    cm = np.array([[3, 1], [0, 2]])
    table = format_confusion_matrix(cm, class_names=["cat", "dog"])
    lines = table.splitlines()
    assert len(lines) == 3
    assert "cat" in lines[0] and "dog" in lines[0]
    assert "3" in lines[1] and "1" in lines[1]


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([], []),
        ([0, 1], [0]),
        ([[0, 1]], [0]),
        ([0.5, 1.0], [0, 1]),
        ([-1, 0], [0, 0]),
    ],
)
def test_invalid_inputs_raise_value_error(y_true: object, y_pred: object) -> None:
    with pytest.raises(ValueError):
        confusion_matrix(y_true, y_pred)


def test_out_of_bounds_num_classes_raises() -> None:
    with pytest.raises(ValueError):
        confusion_matrix([0, 3], [0, 1], num_classes=3)
