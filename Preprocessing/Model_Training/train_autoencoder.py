import argparse
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Model

from ml_utils import (
    compute_classification_metrics,
    find_best_threshold,
    print_metrics,
    save_report,
    update_thresholds,
)


def build_autoencoder(input_dim, latent_dim=24, lr=1e-3):
    """Benign-only Autoencoder: flags unseen OOD attacks (crucial for BETH official split)."""
    inp = Input(shape=(input_dim,))
    x = Dense(128, activation="relu")(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation="relu")(x)
    z = Dense(latent_dim, activation="relu", name="bottleneck")(x)
    x = Dense(64, activation="relu")(z)
    x = BatchNormalization()(x)
    x = Dense(128, activation="relu")(x)
    out = Dense(input_dim, activation="linear")(x)

    model = Model(inputs=inp, outputs=out, name="beth_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def compute_reconstruction_errors(model, X, batch_size=1024):
    errors = np.zeros(len(X), dtype=np.float32)
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        xb = np.asarray(X[start:end], dtype=np.float32)
        recon = model.predict(xb, verbose=0)
        errors[start:end] = np.mean((xb - recon) ** 2, axis=1)
    return errors


def errors_to_anomaly_score(errors, scale_ref):
    """Map MSE errors smoothly to [0, 1] using benign 95th percentile as reference."""
    denom = max(float(scale_ref), 1e-6)
    return 1.0 - np.exp(-errors / denom)


def train(args):
    data_dir = os.path.join(args.dl_dir, "FNN")
    os.makedirs(args.models_dir, exist_ok=True)
    model_path = os.path.join(args.models_dir, "autoencoder_model.keras")
    reports_dir = os.path.join(args.models_dir, "reports")

    X_train = np.load(os.path.join(data_dir, "fnn_train_X.npy"), mmap_mode="r")
    y_train = np.load(os.path.join(data_dir, "fnn_train_y.npy"))
    X_val = np.load(os.path.join(data_dir, "fnn_val_X.npy"), mmap_mode="r")
    y_val = np.load(os.path.join(data_dir, "fnn_val_y.npy"))
    X_test = np.load(os.path.join(data_dir, "fnn_test_X.npy"), mmap_mode="r")
    y_test = np.load(os.path.join(data_dir, "fnn_test_y.npy"))

    # Train strictly on benign samples so attacks yield high reconstruction error
    benign_idx = np.where(y_train == 0)[0]
    val_benign_idx = np.where(y_val == 0)[0]
    X_train_b = np.asarray(X_train[benign_idx], dtype=np.float32)
    X_val_b = np.asarray(X_val[val_benign_idx], dtype=np.float32) if len(val_benign_idx) > 0 else X_train_b[: min(10000, len(X_train_b))]

    print(f"[*] Training benign-only Autoencoder on {len(X_train_b)} benign events (dim={X_train.shape[1]})")
    model = build_autoencoder(X_train.shape[1], latent_dim=args.latent_dim, lr=args.lr)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        X_train_b,
        X_train_b,
        validation_data=(X_val_b, X_val_b),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
    )

    val_benign_err = compute_reconstruction_errors(model, X_val_b, batch_size=args.batch_size)
    scale_ref = float(np.percentile(val_benign_err, 95))

    val_err = compute_reconstruction_errors(model, X_val, batch_size=args.batch_size)
    val_scores = errors_to_anomaly_score(val_err, scale_ref)
    if len(np.unique(y_val)) == 2:
        best_thresh, _ = find_best_threshold(y_val, val_scores, beta=args.f_beta)
    else:
        # Unsupervised default: flag above 99th percentile benign reconstruction error
        best_thresh = float(errors_to_anomaly_score(np.percentile(val_benign_err, 99), scale_ref))

    val_metrics = compute_classification_metrics(y_val, val_scores, threshold=best_thresh)
    print_metrics("Autoencoder Validation", val_metrics)

    test_err = compute_reconstruction_errors(model, X_test, batch_size=args.batch_size)
    test_scores = errors_to_anomaly_score(test_err, scale_ref)
    test_metrics = compute_classification_metrics(y_test, test_scores, threshold=best_thresh)
    print_metrics("Autoencoder Test (target)", test_metrics)

    report = {
        "model": "autoencoder",
        "scale_ref_p95": scale_ref,
        "val": val_metrics,
        "test": test_metrics,
    }
    evil_test_path = os.path.join(data_dir, "fnn_test_evil.npy")
    if os.path.exists(evil_test_path):
        y_test_evil = np.load(evil_test_path)
        evil_metrics = compute_classification_metrics(y_test_evil, test_scores, threshold=best_thresh)
        print_metrics("Autoencoder Test (evil ground truth)", evil_metrics)
        report["test_evil"] = evil_metrics

    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "autoencoder_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"scale_ref_p95": scale_ref, "threshold": best_thresh}, f, indent=2)

    update_thresholds("autoencoder", best_thresh, reports_dir)
    save_report("autoencoder", report, reports_dir)
    model.save(model_path)
    print(f"[+] Autoencoder saved -> {model_path} (scale_ref_p95={scale_ref:.6f})")


def main():
    parser = argparse.ArgumentParser(description="Train benign-only Autoencoder anomaly detector for BETH.")
    parser.add_argument("--dl-dir", default="./Preprocessing/DL_Data")
    parser.add_argument("--models-dir", default="./Preprocessing/DL_Models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--f-beta", type=float, default=1.0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
