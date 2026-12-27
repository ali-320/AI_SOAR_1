import json
import os

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_balanced_class_weights(y, max_pos_weight=50.0):
    """Compute clipped balanced class weights safe for extreme imbalance or single-class splits."""
    y_bin = np.asarray(y).astype(np.uint8).ravel()
    total = len(y_bin)
    pos = int(y_bin.sum())
    neg = total - pos
    if pos == 0 or neg == 0:
        print(
            f"[!] WARNING: Training split has only one class (pos={pos}, neg={neg}). "
            "Supervised BCE cannot separate classes on this target alone. "
            "Consider --target sus_or_evil or train_autoencoder.py for BETH OOD detection."
        )
        return None
    w0 = total / (2.0 * neg)
    w1 = min(max_pos_weight, total / (2.0 * pos))
    return {0: float(w0), 1: float(w1)}


def make_binary_focal_loss(gamma=2.0, alpha=0.75):
    """Binary focal loss to focus gradient on rare hard-to-classify malicious events."""
    import tensorflow as tf

    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        loss = -alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt)
        return tf.reduce_mean(loss)

    focal_loss.__name__ = "focal_loss"
    return focal_loss


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    """Compute security-relevant classification metrics (not just raw accuracy)."""
    y_true = np.asarray(y_true).astype(np.uint8).ravel()
    y_prob = np.asarray(y_prob).astype(np.float64).ravel()
    y_pred = (y_prob >= threshold).astype(np.uint8)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": fpr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_count": int(y_true.sum()),
        "negative_count": int(len(y_true) - y_true.sum()),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def find_best_threshold(y_true, y_prob, beta=1.0):
    """Find probability threshold maximizing F-beta score on validation data."""
    y_true = np.asarray(y_true).astype(np.uint8).ravel()
    y_prob = np.asarray(y_prob).astype(np.float64).ravel()

    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0

    best_thresh = 0.5
    best_score = -1.0
    beta_sq = beta * beta

    # Quantile + uniform grid handles poorly calibrated or skewed probabilities
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 99),
                np.quantile(y_prob, np.linspace(0.05, 0.995, 50)),
            ]
        )
    )
    for t in grid:
        y_pred = (y_prob >= t).astype(np.uint8)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        denom = beta_sq * prec + rec
        score = (1.0 + beta_sq) * prec * rec / denom if denom > 0 else 0.0
        if score > best_score:
            best_score = score
            best_thresh = float(t)

    return best_thresh, float(best_score)


def find_best_ensemble_weights(y_true, pred_dict, steps=11):
    """Grid-search soft-voting weights on validation predictions to maximize PR-AUC / F1."""
    names = list(pred_dict.keys())
    if len(names) == 1:
        return {names[0]: 1.0}

    y_true = np.asarray(y_true).astype(np.uint8).ravel()
    probs = [np.asarray(pred_dict[k], dtype=np.float64).ravel() for k in names]

    if len(np.unique(y_true)) < 2:
        eq = round(1.0 / len(names), 4)
        return {k: eq for k in names}

    rng = np.random.default_rng(42)
    candidates = [np.ones(len(names)) / len(names)]
    # Add pure single-model baselines + simplex samples
    for i in range(len(names)):
        e = np.zeros(len(names))
        e[i] = 1.0
        candidates.append(e)
    candidates.extend(rng.dirichlet(np.ones(len(names)), size=max(100, steps * 25)))

    best_w = candidates[0]
    best_score = -1.0
    for w in candidates:
        blended = sum(wi * pi for wi, pi in zip(w, probs))
        score = average_precision_score(y_true, blended)
        if score > best_score:
            best_score = score
            best_w = w

    return {name: round(float(wi), 4) for name, wi in zip(names, best_w)}


def print_metrics(label, metrics):
    cm = metrics["confusion_matrix"]
    roc = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A (single class)"
    pr = f"{metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "N/A (single class)"
    print(f"\n=== {label} ===")
    print(
        f"Threshold: {metrics['threshold']:.4f} | Accuracy: {metrics['accuracy']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )
    print(f"ROC-AUC:   {roc} | PR-AUC: {pr} | FPR: {metrics['false_positive_rate']:.4f}")
    print(f"Confusion Matrix -> TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")


def save_report(model_name, report, reports_dir="./Preprocessing/DL_Models/reports"):
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, f"{model_name}_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved report -> {path}")


def update_thresholds(model_name, threshold, reports_dir="./Preprocessing/DL_Models/reports"):
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, "thresholds.json")
    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[model_name] = float(threshold)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_thresholds(reports_dir="./Preprocessing/DL_Models/reports"):
    path = os.path.join(reports_dir, "thresholds.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def make_memmap_dataset(X_mmap, y_mmap, batch_size=256, shuffle=False, seed=42):
    """Stream batches directly from NumPy memmap without copying full dataset into RAM."""
    import tensorflow as tf

    n = len(X_mmap)

    def gen():
        indices = np.arange(n)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = np.asarray(X_mmap[batch_idx], dtype=np.float32)
            yb = np.asarray(y_mmap[batch_idx], dtype=np.float32)
            yield xb, yb

    output_signature = (
        tf.TensorSpec(shape=(None,) + X_mmap.shape[1:], dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    return ds.prefetch(tf.data.AUTOTUNE)
