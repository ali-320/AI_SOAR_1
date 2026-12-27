import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from ml_utils import (
    compute_balanced_class_weights,
    compute_classification_metrics,
    find_best_threshold,
    make_binary_focal_loss,
    make_memmap_dataset,
    print_metrics,
    save_report,
    update_thresholds,
)


def build_fnn(input_dim, loss_type="focal", lr=1e-3):
    """Upgraded FNN with BatchNorm, deeper representation, and imbalance-aware loss."""
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(128, activation="relu"),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    loss_fn = make_binary_focal_loss(gamma=2.0, alpha=0.75) if loss_type == "focal" else "binary_crossentropy"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model


def train(args):
    data_dir = os.path.join(args.dl_dir, "FNN")
    os.makedirs(args.models_dir, exist_ok=True)
    model_path = os.path.join(args.models_dir, "fnn_model.keras")

    X_train = np.load(os.path.join(data_dir, "fnn_train_X.npy"), mmap_mode="r")
    y_train = np.load(os.path.join(data_dir, "fnn_train_y.npy"), mmap_mode="r")
    X_val = np.load(os.path.join(data_dir, "fnn_val_X.npy"), mmap_mode="r")
    y_val = np.load(os.path.join(data_dir, "fnn_val_y.npy"), mmap_mode="r")
    X_test = np.load(os.path.join(data_dir, "fnn_test_X.npy"), mmap_mode="r")
    y_test = np.load(os.path.join(data_dir, "fnn_test_y.npy"), mmap_mode="r")

    train_ds = make_memmap_dataset(X_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_ds = make_memmap_dataset(X_val, y_val, batch_size=args.batch_size, shuffle=False)
    test_ds = make_memmap_dataset(X_test, y_test, batch_size=args.batch_size, shuffle=False)

    class_weight = None if args.loss == "focal" else compute_balanced_class_weights(y_train)
    model = build_fnn(X_train.shape[1], loss_type=args.loss, lr=args.lr)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    val_probs = model.predict(val_ds, verbose=0).ravel()
    best_thresh, _ = find_best_threshold(y_val, val_probs, beta=args.f_beta)
    val_metrics = compute_classification_metrics(y_val, val_probs, threshold=best_thresh)
    print_metrics("FNN Validation", val_metrics)

    test_probs = model.predict(test_ds, verbose=0).ravel()
    test_metrics = compute_classification_metrics(y_test, test_probs, threshold=best_thresh)
    print_metrics("FNN Test (target)", test_metrics)

    report = {"model": "fnn", "loss": args.loss, "val": val_metrics, "test": test_metrics}
    evil_test_path = os.path.join(data_dir, "fnn_test_evil.npy")
    if os.path.exists(evil_test_path):
        y_test_evil = np.load(evil_test_path)
        evil_metrics = compute_classification_metrics(y_test_evil, test_probs, threshold=best_thresh)
        print_metrics("FNN Test (evil ground truth)", evil_metrics)
        report["test_evil"] = evil_metrics

    update_thresholds("fnn", best_thresh, os.path.join(args.models_dir, "reports"))
    save_report("fnn", report, os.path.join(args.models_dir, "reports"))
    model.save(model_path)
    print(f"[+] FNN model saved -> {model_path}")


def main():
    parser = argparse.ArgumentParser(description="Train upgraded FNN model for BETH threat detection.")
    parser.add_argument("--dl-dir", default="./Preprocessing/DL_Data")
    parser.add_argument("--models-dir", default="./Preprocessing/DL_Models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=["focal", "bce"], default="focal")
    parser.add_argument("--f-beta", type=float, default=1.0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
