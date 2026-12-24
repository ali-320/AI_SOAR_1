"""Measure the three models on their test split.

Accuracy alone hid the real problem (labels are almost all negative); precision,
recall and F1 are reported alongside it. Importable, so the baseline script and
the integration tests share one implementation.
"""
import os

import numpy as np

from ensemble_models import DEFAULT_MODEL_PATHS, binary_metrics, load_models

DL_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DL_Data")


def _load(split_dir, name):
    return np.load(os.path.join(DL_DATA_DIR, split_dir, name))


def evaluate_models(model_paths=None, data_dir=DL_DATA_DIR, threshold=0.5):
    """Return metrics for each model and the aligned ensemble."""
    from tensorflow.keras.models import load_model

    paths = {**DEFAULT_MODEL_PATHS, **(model_paths or {})}
    models = load_models(paths["fnn"], paths["cnn"], paths["lstm"])

    X_fnn, y_fnn = _load("FNN", "fnn_test_X.npy"), _load("FNN", "fnn_test_y.npy")
    X_cnn, y_cnn = _load("CNN", "cnn_test_X.npy"), _load("CNN", "cnn_test_y.npy")
    X_lstm, y_lstm = _load("LSTM", "lstm_test_X.npy"), _load("LSTM", "lstm_test_y.npy")

    results = {
        "fnn": binary_metrics(y_fnn, models["fnn"].predict(X_fnn, verbose=0), threshold),
        "cnn": binary_metrics(y_cnn, models["cnn"].predict(X_cnn, verbose=0), threshold),
        "lstm": binary_metrics(y_lstm, models["lstm"].predict(X_lstm, verbose=0), threshold),
    }

    pred_fnn = models["fnn"].predict(X_fnn, verbose=0).reshape(-1)
    pred_cnn = models["cnn"].predict(X_cnn, verbose=0).reshape(-1)
    pred_lstm = models["lstm"].predict(X_lstm, verbose=0).reshape(-1)
    length = min(len(pred_fnn), len(pred_cnn), len(pred_lstm))
    ensemble = (pred_fnn[:length] + pred_cnn[:length] + pred_lstm[:length]) / 3
    results["ensemble"] = binary_metrics(y_fnn[-length:], ensemble, threshold)
    return results


if __name__ == "__main__":
    for name, metrics in evaluate_models().items():
        print(f"{name:9s} {metrics}")
