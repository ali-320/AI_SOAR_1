import argparse
import json
import os

import numpy as np
import tensorflow as tf

from ml_utils import (
    compute_classification_metrics,
    find_best_ensemble_weights,
    find_best_threshold,
    make_binary_focal_loss,
    print_metrics,
    save_report,
)


def _load_keras(path):
    custom = {"focal_loss": make_binary_focal_loss()}
    return tf.keras.models.load_model(path, custom_objects=custom)


def _predict_batched(model, X_mmap, batch_size=512):
    preds = []
    for start in range(0, len(X_mmap), batch_size):
        xb = np.asarray(X_mmap[start : start + batch_size], dtype=np.float32)
        preds.append(model.predict(xb, verbose=0).ravel())
    return np.concatenate(preds).astype(np.float32)


def _predict_autoencoder(model, X_mmap, scale_ref, batch_size=1024):
    scores = []
    denom = max(float(scale_ref), 1e-6)
    for start in range(0, len(X_mmap), batch_size):
        xb = np.asarray(X_mmap[start : start + batch_size], dtype=np.float32)
        recon = model.predict(xb, verbose=0)
        mse = np.mean((xb - recon) ** 2, axis=1)
        scores.append(1.0 - np.exp(-mse / denom))
    return np.concatenate(scores).astype(np.float32)


def run_ensemble(args):
    meta_path = os.path.join(args.dl_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        offset = int(meta.get("align_offset", 9))
    else:
        offset = args.align_offset

    models_dir = args.models_dir
    reports_dir = os.path.join(models_dir, "reports")

    # Resolve available trained models
    def _pick(name):
        keras_path = os.path.join(models_dir, f"{name}_model.keras")
        h5_path = os.path.join(models_dir, f"{name}_model.h5")
        return keras_path if os.path.exists(keras_path) else (h5_path if os.path.exists(h5_path) else None)

    paths = {n: _pick(n) for n in ("fnn", "cnn", "lstm")}
    ae_path = os.path.join(models_dir, "autoencoder_model.keras")
    ae_meta_path = os.path.join(reports_dir, "autoencoder_meta.json")

    available = {k: v for k, v in paths.items() if v is not None}
    if not available:
        raise FileNotFoundError(f"No trained FNN/CNN/LSTM models found in {models_dir}")

    print(f"[*] Loading models: {available} | align_offset={offset}")
    loaded = {k: _load_keras(v) for k, v in available.items()}

    use_ae = os.path.exists(ae_path) and os.path.exists(ae_meta_path)
    if use_ae:
        with open(ae_meta_path, "r", encoding="utf-8") as f:
            ae_meta = json.load(f)
        ae_model = _load_keras(ae_path)
        print(f"[*] Including Autoencoder anomaly score (scale_ref={ae_meta['scale_ref_p95']:.6f})")

    def collect_preds(split):
        preds = {}
        y_seq = np.load(os.path.join(args.dl_dir, "LSTM", f"lstm_{split}_y.npy"))
        if "fnn" in loaded:
            X_fnn = np.load(os.path.join(args.dl_dir, "FNN", f"fnn_{split}_X.npy"), mmap_mode="r")
            # Align FNN predictions to the exact END event of each CNN/LSTM window!
            preds["fnn"] = _predict_batched(loaded["fnn"], X_fnn[offset:], batch_size=args.batch_size)
        if "cnn" in loaded:
            X_cnn = np.load(os.path.join(args.dl_dir, "CNN", f"cnn_{split}_X.npy"), mmap_mode="r")
            preds["cnn"] = _predict_batched(loaded["cnn"], X_cnn, batch_size=args.batch_size)
        if "lstm" in loaded:
            X_lstm = np.load(os.path.join(args.dl_dir, "LSTM", f"lstm_{split}_X.npy"), mmap_mode="r")
            preds["lstm"] = _predict_batched(loaded["lstm"], X_lstm, batch_size=args.batch_size)
        if use_ae:
            X_fnn = np.load(os.path.join(args.dl_dir, "FNN", f"fnn_{split}_X.npy"), mmap_mode="r")
            preds["autoencoder"] = _predict_autoencoder(
                ae_model, X_fnn[offset:], ae_meta["scale_ref_p95"], batch_size=args.batch_size
            )

        # Sanity check: every model must output identical length
        lengths = {k: len(v) for k, v in preds.items()}
        assert len(set(lengths.values())) == 1 and next(iter(lengths.values())) == len(y_seq), (
            f"Alignment mismatch on '{split}': preds={lengths}, y_seq={len(y_seq)}"
        )
        return preds, y_seq

    val_preds, y_val = collect_preds("val")
    weights = find_best_ensemble_weights(y_val, val_preds)
    val_blend = sum(weights[k] * val_preds[k] for k in val_preds)
    best_thresh, _ = find_best_threshold(y_val, val_blend, beta=args.f_beta)
    val_metrics = compute_classification_metrics(y_val, val_blend, threshold=best_thresh)
    print(f"\n[+] Optimized ensemble weights (on val PR-AUC): {weights}")
    print_metrics("Ensemble Validation", val_metrics)

    test_preds, y_test = collect_preds("test")
    test_blend = sum(weights[k] * test_preds[k] for k in test_preds)
    test_metrics = compute_classification_metrics(y_test, test_blend, threshold=best_thresh)
    print_metrics("Ensemble Test (target)", test_metrics)

    report = {
        "model": "ensemble",
        "align_offset": offset,
        "weights": weights,
        "val": val_metrics,
        "test": test_metrics,
    }
    evil_test_path = os.path.join(args.dl_dir, "LSTM", "lstm_test_evil.npy")
    if os.path.exists(evil_test_path):
        y_test_evil = np.load(evil_test_path)
        evil_metrics = compute_classification_metrics(y_test_evil, test_blend, threshold=best_thresh)
        print_metrics("Ensemble Test (evil ground truth)", evil_metrics)
        report["test_evil"] = evil_metrics

    save_report("ensemble", report, reports_dir)


def main():
    parser = argparse.ArgumentParser(description="Aligned, weighted soft-voting ensemble evaluation.")
    parser.add_argument("--dl-dir", default="./Preprocessing/DL_Data")
    parser.add_argument("--models-dir", default="./Preprocessing/DL_Models")
    parser.add_argument("--align-offset", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--f-beta", type=float, default=1.0)
    args = parser.parse_args()
    run_ensemble(args)


if __name__ == "__main__":
    main()
