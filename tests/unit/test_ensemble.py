import numpy as np
import pytest

from Preprocessing.Model_Training.ensemble_models import (
    align_predictions,
    binary_metrics,
    predict_ensemble,
)


class StubModel:
    """Minimal stand-in for a Keras model."""

    def __init__(self, value, length):
        self.value = value
        self.length = length

    def predict(self, X, verbose=0):
        return np.full((self.length, 1), self.value)


def test_align_truncates_to_shortest():
    aligned = align_predictions([np.ones((12, 1)), np.zeros((3, 1)), np.full((3, 1), 0.5)])
    assert [len(array) for array in aligned] == [3, 3, 3]


def test_align_rejects_empty():
    with pytest.raises(ValueError):
        align_predictions([np.ones((0, 1))])


def test_ensemble_of_mismatched_models_does_not_crash():
    scores = predict_ensemble(
        StubModel(1.0, 12), StubModel(0.0, 3), StubModel(0.5, 3),
        np.zeros((12, 4)), np.zeros((3, 10, 4)), np.zeros((3, 10, 4)),
    )
    assert scores.shape == (3,)
    assert np.allclose(scores, 0.5)


def test_binary_metrics_values():
    metrics = binary_metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.2, 0.8]), threshold=0.5)
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["n"] == 4


def test_binary_metrics_handles_no_positives():
    metrics = binary_metrics(np.zeros(4), np.zeros(4))
    assert metrics["precision"] == 0.0
