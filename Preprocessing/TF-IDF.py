import argparse
import json
import os
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import RobustScaler

# Default Linux root mount namespace observed in BETH cloud hosts
DEFAULT_MOUNT_NAMESPACE = 4026531840

HIGH_RISK_THREAT_TYPES = {
    "Privilege Operation",
    "Command Execution",
    "Network Connection",
    "File Deletion",
    "File Permission Change",
    "Process Creation",
    "Process Control",
    "Filesystem Operation",
}

SENSITIVE_PATH_KEYWORDS = (
    "/etc/passwd",
    "/etc/shadow",
    "/etc/sudoers",
    "/root",
    ".ssh",
    "/tmp/",
    "/var/tmp",
    "/dev/shm",
    "cron",
    "/proc/self",
    "ld.so",
    "authorized_keys",
    "id_rsa",
    "iptables",
    "/bin/sh",
    "/bin/bash",
    "python",
    "curl",
    "wget",
    "nc ",
    "netcat",
)

# Regex patterns to remove high-cardinality noise (hex pointers, UUIDs, hashes, bare integers)
_RE_HEX_ADDR = re.compile(r"\b0x[0-9a-fA-F]+\b")
_RE_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_RE_HEX_HASH = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_RE_PURE_NUM = re.compile(r"\b\d+\b")
_RE_NON_TOKEN = re.compile(r"[^a-zA-Z0-9_/\-. ]+")

NUMERICAL_FEATURE_NAMES = [
    "args_num",
    "return_value_signed_log",
    "is_error_return",
    "is_root_uid",
    "is_system_uid",
    "is_non_default_mnt_ns",
    "is_low_pid",
    "pid_parent_gap_log",
    "stack_depth",
    "args_count_parsed",
    "has_sensitive_arg",
    "is_high_risk_event",
    "event_id",
    "log_delta_t",
]


def load_standardized_data(file_path):
    """Load the standardized JSON data from file and sort chronologically by timestamp."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.sort(key=lambda x: _safe_float(x.get("timestamp", 0.0)))
    return data


def _safe_int(value, default=0):
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return default


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def clean_text_for_tfidf(raw_text):
    """Strip memory addresses, hashes, UUIDs, and raw numbers so TF-IDF learns semantic tokens."""
    text = str(raw_text or "").lower()
    text = _RE_HEX_ADDR.sub(" hex_addr ", text)
    text = _RE_UUID.sub(" uuid_tok ", text)
    text = _RE_HEX_HASH.sub(" hash_tok ", text)
    text = _RE_PURE_NUM.sub(" ", text)
    text = _RE_NON_TOKEN.sub(" ", text)
    return " ".join(text.split())


def _iter_args(details):
    args = details.get("args", [])
    if isinstance(args, list):
        return [a for a in args if isinstance(a, dict)]
    if isinstance(args, dict):
        return [args]
    return []


def extract_textual_features(data):
    """Extract cleaned textual documents from standardized BETH events."""
    documents = []
    for entry in data:
        details = entry.get("details", {})
        parts = [
            str(entry.get("threat_type", "")),
            str(details.get("eventName", "")),
            str(details.get("processName", "")),
        ]
        for arg in _iter_args(details):
            parts.append(str(arg.get("name", "")))
            parts.append(str(arg.get("value", "")))
        documents.append(clean_text_for_tfidf(" ".join(parts)))
    return documents


def _compute_log_deltas(data):
    deltas = np.zeros(len(data), dtype=np.float32)
    prev_ts = None
    for i, entry in enumerate(data):
        ts = _safe_float(entry.get("timestamp", 0.0))
        if prev_ts is not None:
            dt = max(0.0, ts - prev_ts)
            deltas[i] = np.log1p(dt)
        prev_ts = ts
    return deltas


def extract_numerical_features(data):
    """Extract domain-engineered numerical features (preserving negative syscall return values)."""
    n = len(data)
    feats = np.zeros((n, len(NUMERICAL_FEATURE_NAMES)), dtype=np.float32)
    log_deltas = _compute_log_deltas(data)

    for i, entry in enumerate(data):
        details = entry.get("details", {})
        args_list = _iter_args(details)
        args_num = _safe_int(details.get("argsNum", len(args_list)))
        ret_val = _safe_int(details.get("returnValue", 0))
        uid = _safe_int(details.get("userId", -1), default=-1)
        mnt_ns = _safe_int(details.get("mountNamespace", DEFAULT_MOUNT_NAMESPACE))
        pid = _safe_int(details.get("processId", 0))
        ppid = _safe_int(details.get("parentProcessId", 0))
        event_id = _safe_int(details.get("eventId", 0))
        stack_depth = _safe_int(details.get("stackDepth", len(details.get("stackAddresses", []))))

        # Signed log transform preserves sign of negative Linux errno returns (-1, -2, -13...)
        ret_signed_log = float(np.sign(ret_val) * np.log1p(abs(ret_val)))
        is_error_return = 1.0 if ret_val < 0 else 0.0
        is_root_uid = 1.0 if uid == 0 else 0.0
        is_system_uid = 1.0 if 0 < uid < 1000 else 0.0
        is_non_default_mnt_ns = 1.0 if (mnt_ns != 0 and mnt_ns != DEFAULT_MOUNT_NAMESPACE) else 0.0
        is_low_pid = 1.0 if 0 < pid < 100 else 0.0
        pid_parent_gap_log = float(np.log1p(abs(pid - ppid)))

        args_joined = " ".join(
            f"{a.get('name', '')} {a.get('value', '')}" for a in args_list
        ).lower()
        proc_name = str(details.get("processName", "")).lower()
        combined_check = f"{proc_name} {args_joined}"
        has_sensitive_arg = 1.0 if any(kw in combined_check for kw in SENSITIVE_PATH_KEYWORDS) else 0.0
        is_high_risk = 1.0 if entry.get("threat_type", "") in HIGH_RISK_THREAT_TYPES else 0.0

        feats[i, 0] = args_num
        feats[i, 1] = ret_signed_log
        feats[i, 2] = is_error_return
        feats[i, 3] = is_root_uid
        feats[i, 4] = is_system_uid
        feats[i, 5] = is_non_default_mnt_ns
        feats[i, 6] = is_low_pid
        feats[i, 7] = pid_parent_gap_log
        feats[i, 8] = stack_depth
        feats[i, 9] = len(args_list)
        feats[i, 10] = has_sensitive_arg
        feats[i, 11] = is_high_risk
        feats[i, 12] = event_id
        feats[i, 13] = log_deltas[i]

    return feats


class EventFeaturePipeline:
    """Reusable, persistable TF-IDF + domain numerical feature extractor for training & live SOAR."""

    def __init__(self, max_features=300, min_df=2):
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer = None
        self.scaler = None

    def fit_transform(self, data):
        documents = extract_textual_features(data)
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            stop_words="english",
            lowercase=True,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z_]{2,}\b",
            dtype=np.float32,
        )
        tfidf_matrix = self.vectorizer.fit_transform(documents).toarray().astype(np.float32)

        num_feats = extract_numerical_features(data)
        self.scaler = RobustScaler()
        num_scaled = self.scaler.fit_transform(num_feats).astype(np.float32)
        # Clip extreme outliers after RobustScaler for stable neural network gradients
        num_scaled = np.clip(num_scaled, -10.0, 10.0)

        return np.hstack((tfidf_matrix, num_scaled)).astype(np.float32)

    def transform(self, data):
        if self.vectorizer is None or self.scaler is None:
            raise RuntimeError("EventFeaturePipeline must be fitted or loaded before transform().")
        documents = extract_textual_features(data)
        tfidf_matrix = self.vectorizer.transform(documents).toarray().astype(np.float32)

        num_feats = extract_numerical_features(data)
        num_scaled = self.scaler.transform(num_feats).astype(np.float32)
        num_scaled = np.clip(num_scaled, -10.0, 10.0)

        return np.hstack((tfidf_matrix, num_scaled)).astype(np.float32)

    def save(self, artifacts_dir):
        os.makedirs(artifacts_dir, exist_ok=True)
        joblib.dump(self.vectorizer, os.path.join(artifacts_dir, "tfidf_vectorizer.joblib"))
        joblib.dump(self.scaler, os.path.join(artifacts_dir, "numerical_scaler.joblib"))
        feature_names = list(self.vectorizer.get_feature_names_out())
        with open(os.path.join(artifacts_dir, "tfidf_feature_names.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(feature_names))
        meta = {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "tfidf_dim": len(feature_names),
            "numerical_features": NUMERICAL_FEATURE_NAMES,
            "total_dim": len(feature_names) + len(NUMERICAL_FEATURE_NAMES),
        }
        with open(os.path.join(artifacts_dir, "feature_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, artifacts_dir):
        with open(os.path.join(artifacts_dir, "feature_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        pipe = cls(max_features=meta["max_features"], min_df=meta["min_df"])
        pipe.vectorizer = joblib.load(os.path.join(artifacts_dir, "tfidf_vectorizer.joblib"))
        pipe.scaler = joblib.load(os.path.join(artifacts_dir, "numerical_scaler.joblib"))
        return pipe


def process_splits(
    train_json,
    val_json,
    test_json,
    out_dir="./Preprocessing/Vectorized_tfidf",
    max_features=300,
    min_df=2,
):
    os.makedirs(out_dir, exist_ok=True)
    artifacts_dir = os.path.join(out_dir, "artifacts")

    pipeline = EventFeaturePipeline(max_features=max_features, min_df=min_df)

    print(f"[*] Loading & fitting on training data: {train_json}")
    train_data = load_standardized_data(train_json)
    X_train = pipeline.fit_transform(train_data)
    np.save(os.path.join(out_dir, "event_vectors_train.npy"), X_train)
    # Also save sorted standardized JSON so downstream data_prepare stays 100% aligned
    with open(os.path.join(out_dir, "sorted_train.json"), "w", encoding="utf-8") as f:
        json.dump(train_data, f)
    pipeline.save(artifacts_dir)
    # Keep legacy feature names file location updated as well
    with open(os.path.join(out_dir, "tfidf_feature_names.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(pipeline.vectorizer.get_feature_names_out()))
    print(f"[+] Saved train vectors {X_train.shape} and artifacts -> {artifacts_dir}")

    for split_name, path in [("val", val_json), ("test", test_json)]:
        if not path or not os.path.exists(path):
            print(f"[!] Skipping missing {split_name} file: {path}")
            continue
        print(f"[*] Transforming {split_name} data: {path}")
        split_data = load_standardized_data(path)
        X_split = pipeline.transform(split_data)
        np.save(os.path.join(out_dir, f"event_vectors_{split_name}.npy"), X_split)
        with open(os.path.join(out_dir, f"sorted_{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump(split_data, f)
        print(f"[+] Saved {split_name} vectors {X_split.shape}")


def main():
    parser = argparse.ArgumentParser(description="Build leak-free, persisted TF-IDF + domain event vectors.")
    parser.add_argument("--train", default="./Preprocessing/standardized_training_data.json")
    parser.add_argument("--val", default="./Preprocessing/standardized_validation_data.json")
    parser.add_argument("--test", default="./Preprocessing/standardized_testing_data.json")
    parser.add_argument("--out-dir", default="./Preprocessing/Vectorized_tfidf")
    parser.add_argument("--max-features", type=int, default=300)
    parser.add_argument("--min-df", type=int, default=2)
    args = parser.parse_args()

    process_splits(
        train_json=args.train,
        val_json=args.val,
        test_json=args.test,
        out_dir=args.out_dir,
        max_features=args.max_features,
        min_df=args.min_df,
    )


if __name__ == "__main__":
    main()
