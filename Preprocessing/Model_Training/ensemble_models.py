"""Average the FNN, CNN and LSTM verdicts.

The three models see different batches: FNN scores every event, CNN/LSTM score
10-event windows, so the FNN array is 9 rows longer. Averaging them raised
``ValueError: operands could not be broadcast`` (or silently compared the wrong
rows). Predictions are now truncated to the shortest array, which is the set of
windows all three models actually scored.
"""
import os

import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DL_Models")
DEFAULT_MODEL_PATHS = {
    "fnn": os.path.join(MODELS_DIR, "fnn_model.h5"),
    "cnn": os.path.join(MODELS_DIR, "cnn_model.h5"),
    "lstm": os.path.join(MODELS_DIR, "lstm_model.h5"),
}
ENSEMBLE_MEMBERS = ("fnn", "cnn", "lstm")


def load_models(fnn_path=None, cnn_path=None, lstm_path=None):
    """Load the three trained models. TensorFlow is imported lazily."""
    from tensorflow.keras.models import load_model

    paths = {
        "fnn": fnn_path or DEFAULT_MODEL_PATHS["fnn"],
        "cnn": cnn_path or DEFAULT_MODEL_PATHS["cnn"],
        "lstm": lstm_path or DEFAULT_MODEL_PATHS["lstm"],
    }
    return {name: load_model(path, compile=False) for name, path in paths.items()}


def _flat(predictions):
    return np.asarray(predictions, dtype="float64").reshape(-1)


def align_predictions(predictions):
    """Truncate every prediction array to the length shared by all members."""
    arrays = [_flat(p) for p in predictions]
    if not arrays:
        raise ValueError("No predictions to align")
    length = min(len(a) for a in arrays)
    if length == 0:
        raise ValueError("At least one prediction array is empty")
    return [a[:length] for a in arrays]


def predict_ensemble(fnn, cnn, lstm, X_fnn, X_cnn, X_lstm):
    pred_fnn = fnn.predict(X_fnn, verbose=0)
    pred_cnn = cnn.predict(X_cnn, verbose=0)
    pred_lstm = lstm.predict(X_lstm, verbose=0)
    aligned = align_predictions([pred_fnn, pred_cnn, pred_lstm])
    return np.mean(aligned, axis=0)


def predict_with_models(models, X_fnn, X_cnn, X_lstm):
    return predict_ensemble(models["fnn"], models["cnn"], models["lstm"], X_fnn, X_cnn, X_lstm)


def binary_metrics(y_true, scores, threshold=0.5):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = (np.asarray(scores).reshape(-1) >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load = lambda name: np.load(os.path.join(base, "DL_Data", name))  # noqa: E731
    models = load_models()
    scores = predict_with_models(
        models,
        load("FNN/fnn_test_X.npy"),
        load("CNN/cnn_test_X.npy"),
        load("LSTM/lstm_test_X.npy"),
    )
    y_true = load("FNN/fnn_test_y.npy")
    print(binary_metrics(y_true[: len(scores)], scores, threshold=0.5))
