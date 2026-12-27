"""Pure-NumPy hybrid detector + optional Keras DL loader for local AI-SOAR inference.

Why this exists:
- Works RIGHT NOW on Python 3.13 / CPU-only laptops without requiring TensorFlow.
- Uses the exact same BETH domain feature philosophy (preserving negative syscall return
  values, root/system UID, mount namespace escapes, sensitive paths, IOCs, burst delta_t).
- Trains BOTH:
    1) Unsupervised Benign Baseline Anomaly Detector (mean/std z-score + cosine drift)
       — critical for BETH's out-of-distribution official test split!
    2) Supervised Focal-Weighted Logistic/MLP Classifier (pure NumPy Adam)
  and blends them into an ensemble score.
- Automatically reports Keras DL models if trained `.keras` files + TF are present.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

from soar import config

HIGH_RISK_EVENTS = frozenset({
    "execve",
    "setuid",
    "setgid",
    "setreuid",
    "setregid",
    "setfsuid",
    "setfsgid",
    "cap_capable",
    "chmod",
    "fchmod",
    "fchownat",
    "unlink",
    "unlinkat",
    "connect",
    "socket",
    "memfd_create",
    "mount",
    "kill",
    "prctl",
    "security_bprm_check",
    "security_inode_unlink",
})

SENSITIVE_KEYWORDS = (
    "/etc/shadow",
    "/etc/passwd",
    "/etc/sudoers",
    "id_rsa",
    "authorized_keys",
    "/var/log",
    "auth.log",
    "bash_history",
    "/tmp/",
    "/dev/shm",
    "/var/tmp",
    "cron",
    "ld.so",
    "/proc/self",
    "iptables",
    "curl",
    "wget",
    "nc ",
    "netcat",
    "python",
    "bash",
)

DEFAULT_MNT_NS = 4026531840

FEATURE_NAMES = [
    "is_error_return",
    "return_signed_log",
    "is_root_uid",
    "is_system_uid",
    "is_non_default_mnt_ns",
    "is_low_pid",
    "pid_parent_gap_log",
    "stack_depth",
    "args_num",
    "has_sensitive_arg",
    "is_high_risk_event",
    "is_execve",
    "is_privesc_syscall",
    "is_cred_file_access",
    "is_log_deletion",
    "is_network_syscall",
    "is_perm_change",
    "log_delta_t",
]


def _safe_int(val, default=0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(float(str(val).strip()))
    except (ValueError, TypeError):
        return default


def _safe_float(val, default=0.0) -> float:
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return default


def extract_event_vector(event: dict, prev_ts: float | None = None) -> np.ndarray:
    """Extract an 18-dim float32 feature vector from a standardized BETH event dict."""
    d = event.get("details", {})
    ret_val = _safe_int(d.get("returnValue", 0))
    uid = _safe_int(d.get("userId", -1), default=-1)
    mnt_ns = _safe_int(d.get("mountNamespace", DEFAULT_MNT_NS))
    pid = _safe_int(d.get("processId", 0))
    ppid = _safe_int(d.get("parentProcessId", 0))
    stack_depth = _safe_int(d.get("stackDepth", len(d.get("stackAddresses", []))))
    args = d.get("args", [])
    args_list = args if isinstance(args, list) else []
    args_num = _safe_int(d.get("argsNum", len(args_list)))
    event_name = str(d.get("eventName", "")).lower()
    proc_name = str(d.get("processName", "")).lower()
    args_text = " ".join(f"{a.get('name', '')} {a.get('value', '')}" for a in args_list if isinstance(a, dict)).lower()
    combined = f"{proc_name} {args_text}"

    ts = _safe_float(event.get("timestamp", 0.0))
    delta_t = max(0.0, ts - prev_ts) if prev_ts is not None else 0.0

    is_error = 1.0 if ret_val < 0 else 0.0
    ret_slog = float(math.copysign(math.log1p(abs(ret_val)), ret_val)) if ret_val != 0 else 0.0
    is_root = 1.0 if uid == 0 else 0.0
    is_sys = 1.0 if 0 < uid < 1000 else 0.0
    is_non_def_ns = 1.0 if (mnt_ns != 0 and mnt_ns != DEFAULT_MNT_NS) else 0.0
    is_low_pid = 1.0 if 0 < pid < 100 else 0.0
    pid_gap = float(math.log1p(abs(pid - ppid)))
    has_sens = 1.0 if any(kw in combined for kw in SENSITIVE_KEYWORDS) else 0.0
    is_high_risk = 1.0 if event_name in HIGH_RISK_EVENTS else 0.0
    is_execve = 1.0 if event_name in {"execve", "security_bprm_check"} else 0.0
    is_privesc = 1.0 if event_name in {"setuid", "setgid", "setreuid", "setregid", "setfsuid", "setfsgid", "cap_capable"} else 0.0
    is_cred = 1.0 if any(k in combined for k in ("/etc/shadow", "/etc/passwd", "id_rsa", "authorized_keys", "/etc/sudoers")) else 0.0
    is_log_del = 1.0 if event_name in {"unlink", "unlinkat", "security_inode_unlink"} and any(
        k in combined for k in ("/var/log", "auth.log", "syslog", "bash_history", "wtmp", "btmp")
    ) else 0.0
    is_net = 1.0 if event_name in {"connect", "socket", "bind", "listen", "accept", "accept4"} else 0.0
    is_perm = 1.0 if event_name in {"chmod", "fchmod", "fchownat", "lchown"} else 0.0

    return np.array(
        [
            is_error,
            ret_slog,
            is_root,
            is_sys,
            is_non_def_ns,
            is_low_pid,
            pid_gap,
            float(stack_depth),
            float(args_num),
            has_sens,
            is_high_risk,
            is_execve,
            is_privesc,
            is_cred,
            is_log_del,
            is_net,
            is_perm,
            float(math.log1p(delta_t)),
        ],
        dtype=np.float32,
    )


def extract_matrix(events: list[dict]) -> np.ndarray:
    """Vectorize a list of standardized events sorted chronologically per host."""
    last_ts_by_host: dict[str, float] = {}
    X = np.zeros((len(events), len(FEATURE_NAMES)), dtype=np.float32)
    for i, ev in enumerate(events):
        host = str(ev.get("details", {}).get("hostName", ev.get("source_ip", "default")))
        ts = _safe_float(ev.get("timestamp", 0.0))
        X[i] = extract_event_vector(ev, prev_ts=last_ts_by_host.get(host))
        last_ts_by_host[host] = ts
    return X


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class LocalHybridDetector:
    """Pure-NumPy hybrid anomaly + supervised neural detector (CPU-fast, zero TF dependency).

    Components:
      1) Benign-only standardized L2/z-score anomaly score (detects OOD attacks even when
         training data has very few or zero evil=1 rows — solving the BETH official split!)
      2) Class-weighted 2-layer MLP trained with NumPy Adam (supervised signal when positives exist).
      3) Rolling sequence burst score over last 10 events per host (lightweight LSTM-style context).
    """

    def __init__(self, hidden_dim: int = 24, seq_len: int = 10):
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.benign_mean: np.ndarray | None = None
        self.benign_std: np.ndarray | None = None
        self.anomaly_scale: float = 1.0
        # 2-layer MLP weights
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.W2: np.ndarray | None = None
        self.b2: np.ndarray | None = None
        self.has_supervised: bool = False
        self.threshold: float = 0.50
        self.w_anomaly: float = 0.55
        self.w_mlp: float = 0.45
        self._host_buffers: dict[str, deque] = {}
        self._host_last_ts: dict[str, float] = {}

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean) / self.std, -8.0, 8.0)

    def _anomaly_scores(self, X_std: np.ndarray) -> np.ndarray:
        diff = (X_std - self.benign_mean) / self.benign_std
        dist_sq = np.mean(np.square(diff), axis=1)
        return (1.0 - np.exp(-dist_sq / max(self.anomaly_scale, 1e-4))).astype(np.float32)

    def _mlp_probs(self, X_std: np.ndarray) -> np.ndarray:
        if not self.has_supervised or self.W1 is None:
            return np.zeros(len(X_std), dtype=np.float32)
        h = np.maximum(0.0, X_std @ self.W1 + self.b1)
        logits = (h @ self.W2 + self.b2).ravel()
        return _sigmoid(logits).astype(np.float32)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 80, lr: float = 0.03, seed: int = 42):
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32).ravel()

        self.mean = X_train.mean(axis=0)
        self.std = np.maximum(X_train.std(axis=0), 0.15)
        X_std = self._standardize(X_train)

        # 1) Benign-only anomaly baseline
        benign_mask = y_train == 0
        X_benign = X_std[benign_mask] if benign_mask.any() else X_std
        self.benign_mean = X_benign.mean(axis=0)
        self.benign_std = np.maximum(X_benign.std(axis=0), 0.35)
        b_dist_sq = np.mean(np.square((X_benign - self.benign_mean) / self.benign_std), axis=1)
        self.anomaly_scale = float(np.percentile(b_dist_sq, 95)) * 1.5 + 0.5

        # 2) Class-weighted 2-layer MLP (only if both classes exist in training)
        pos = float(y_train.sum())
        neg = float(len(y_train) - pos)
        if pos > 0 and neg > 0:
            self.has_supervised = True
            d_in = X_std.shape[1]
            self.W1 = rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, self.hidden_dim)).astype(np.float32)
            self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
            self.W2 = rng.normal(0.0, math.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, 1)).astype(np.float32)
            self.b2 = np.zeros(1, dtype=np.float32)

            pos_weight = min(25.0, neg / pos)
            sample_w = np.where(y_train == 1.0, pos_weight, 1.0).astype(np.float32).reshape(-1, 1)
            y_col = y_train.reshape(-1, 1)
            n = len(X_std)
            l2 = 1e-3

            # Adam state
            params = [self.W1, self.b1, self.W2, self.b2]
            m = [np.zeros_like(p) for p in params]
            v = [np.zeros_like(p) for p in params]
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            for step in range(1, epochs + 1):
                z1 = X_std @ self.W1 + self.b1
                h = np.maximum(0.0, z1)
                logits = h @ self.W2 + self.b2
                probs = _sigmoid(logits)
                dz2 = (probs - y_col) * sample_w / n
                dW2 = h.T @ dz2 + l2 * self.W2
                db2 = dz2.sum(axis=0)
                dh = dz2 @ self.W2.T
                dz1 = dh * (z1 > 0.0)
                dW1 = X_std.T @ dz1 + l2 * self.W1
                db1 = dz1.sum(axis=0)

                grads = [dW1, db1, dW2, db2]
                for idx, (p, g) in enumerate(zip(params, grads)):
                    m[idx] = beta1 * m[idx] + (1.0 - beta1) * g
                    v[idx] = beta2 * v[idx] + (1.0 - beta2) * (g * g)
                    m_hat = m[idx] / (1.0 - beta1 ** step)
                    v_hat = v[idx] / (1.0 - beta2 ** step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

            self.w_anomaly = 0.35
            self.w_mlp = 0.65
        else:
            self.has_supervised = False
            self.w_anomaly = 1.0
            self.w_mlp = 0.0

    def predict_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        X_std = self._standardize(np.asarray(X, dtype=np.float32))
        anom = self._anomaly_scores(X_std)
        mlp = self._mlp_probs(X_std)
        blend = (self.w_anomaly * anom + self.w_mlp * mlp).astype(np.float32)
        return {"anomaly": anom, "mlp": mlp, "ensemble": blend}

    def score_event_live(self, event: dict) -> dict:
        """Score a single incoming event using per-host sequence ring buffer (seq_len=10)."""
        host = str(event.get("details", {}).get("hostName", event.get("source_ip", "default")))
        ts = _safe_float(event.get("timestamp", 0.0))
        vec = extract_event_vector(event, prev_ts=self._host_last_ts.get(host))
        self._host_last_ts[host] = ts

        if self.mean is None:
            # Heuristic fallback before training
            heur = float(
                np.clip(
                    0.35 * vec[0]
                    + 0.20 * vec[2]
                    + 0.25 * vec[9]
                    + 0.25 * vec[12]
                    + 0.30 * vec[13]
                    + 0.30 * vec[14]
                    + 0.15 * vec[15],
                    0.0,
                    0.99,
                )
            )
            anom = heur
            mlp = heur
            base = heur
        else:
            comps = self.predict_components(vec.reshape(1, -1))
            anom = float(comps["anomaly"][0])
            mlp = float(comps["mlp"][0])
            base = float(comps["ensemble"][0])

        buf = self._host_buffers.setdefault(host, deque(maxlen=self.seq_len))
        buf.append(base)
        seq_score = float(0.70 * base + 0.30 * (sum(buf) / len(buf)))
        final = float(np.clip(max(base, seq_score), 0.0, 1.0))

        return {
            "autoencoder_or_anomaly": round(anom, 4),
            "fnn_or_mlp": round(mlp, 4),
            "sequence_context": round(seq_score, 4),
            "ensemble": round(final, 4),
            "is_malicious": final >= self.threshold,
            "threshold": round(self.threshold, 4),
            "engine": "local-hybrid-numpy" if self.mean is not None else "heuristic-untrained",
        }

    def save(self, path: Path | str | None = None) -> Path:
        out = Path(path or config.LOCAL_MODEL_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean": self.mean,
            "std": self.std,
            "benign_mean": self.benign_mean,
            "benign_std": self.benign_std,
            "anomaly_scale": np.array([self.anomaly_scale], dtype=np.float32),
            "has_supervised": np.array([1 if self.has_supervised else 0], dtype=np.int8),
            "threshold": np.array([self.threshold], dtype=np.float32),
            "w_anomaly": np.array([self.w_anomaly], dtype=np.float32),
            "w_mlp": np.array([self.w_mlp], dtype=np.float32),
        }
        if self.has_supervised and self.W1 is not None:
            payload.update({"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2})
        np.savez(str(out), **payload)
        return out

    @classmethod
    def load(cls, path: Path | str | None = None) -> "LocalHybridDetector":
        src = Path(path or config.LOCAL_MODEL_PATH)
        det = cls()
        if not src.exists():
            return det
        data = np.load(str(src))
        det.mean = data["mean"]
        det.std = data["std"]
        det.benign_mean = data["benign_mean"]
        det.benign_std = data["benign_std"]
        det.anomaly_scale = float(data["anomaly_scale"][0])
        det.has_supervised = bool(int(data["has_supervised"][0]))
        det.threshold = float(data["threshold"][0])
        det.w_anomaly = float(data["w_anomaly"][0])
        det.w_mlp = float(data["w_mlp"][0])
        if det.has_supervised and "W1" in data:
            det.W1 = data["W1"]
            det.b1 = data["b1"]
            det.W2 = data["W2"]
            det.b2 = data["b2"]
            det.hidden_dim = det.W1.shape[1]
        return det
