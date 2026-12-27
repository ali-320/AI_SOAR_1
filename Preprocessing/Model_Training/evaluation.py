import argparse
import os

import numpy as np
import tensorflow as tf

from ml_utils import (
    compute_classification_metrics,
    load_thresholds,
    make_binary_focal_loss,
    print_metrics,
)


def _predict_batched(model, X_mmap, batch_size=512):
    preds = []
    for start in range(0, len(X_mmap), batch_size):
        xb = np.asarray(X_mmap[start : start + batch_size], dtype=np.float32)
        preds.append(model.predict(xb, verbose=0).ravel())
    return np.concatenate(preds).astype(np.float32)


def _resolve_model(models_dir, name):
    for ext in (".keras", ".h5"):
        candidate = os.path.join(models_dir, f"{name}_model{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate all saved DL models with full security metrics.")
    parser.add_argument("--dl-dir", default="./Preprocessing/DL_Data")
    parser.add_argument("--models-dir", default="./Preprocessing/DL_Models")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    reports_dir = os.path.join(args.models_dir, "reports")
    thresholds = load_thresholds(reports_dir)
    custom = {"focal_loss": make_binary_focal_loss()}

    specs = [
        ("fnn", os.path.join(args.dl_dir, "FNN", "fnn_test_X.npy"), os.path.join(args.dl_dir, "FNN", "fnn_test_y.npy")),
        ("cnn", os.path.join(args.dl_dir, "CNN", "cnn_test_X.npy"), os.path.join(args.dl_dir, "CNN", "cnn_test_y.npy")),
        ("lstm", os.path.join(args.dl_dir, "LSTM", "lstm_test_X.npy"), os.path.join(args.dl_dir, "LSTM", "lstm_test_y.npy")),
    ]

    for name, x_path, y_path in specs:
        model_path = _resolve_model(args.models_dir, name)
        if not model_path or not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f"[!] Skipping {name} (missing model or test arrays)")
            continue
        model = tf.keras.models.load_model(model_path, custom_objects=custom)
        X_test = np.load(x_path, mmap_mode="r")
        y_test = np.load(y_path)
        probs = _predict_batched(model, X_test, batch_size=args.batch_size)
        thresh = thresholds.get(name, 0.5)
        metrics = compute_classification_metrics(y_test, probs, threshold=thresh)
        print_metrics(f"{name.upper()} Test ({os.path.basename(model_path)})", metrics)


if __name__ == "__main__":
    main()
