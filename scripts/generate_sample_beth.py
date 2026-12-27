"""Generate realistic BETH-schema CSVs mirroring the real dataset's class-shift & syscall traits.

Use this for instant local testing, model evaluation, and live SOAR demos before downloading
the full ~8M-row Kaggle BETH dataset into Preprocessing/archive/.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import numpy as np

BENIGN_PROFILES = [
    ("systemd", 1, 0, 4026531840, "fstat", 5, 0, "[{'name': 'fd', 'value': '4'}]"),
    ("sshd", 820, 1, 4026531840, "openat", 257, 0, "[{'name': 'pathname', 'value': '/lib/x86_64-linux-gnu/libc.so.6'}]"),
    ("cron", 900, 1, 4026531840, "close", 3, 0, "[{'name': 'fd', 'value': '3'}]"),
    ("journald", 410, 1, 4026531840, "stat", 4, 0, "[{'name': 'pathname', 'value': '/var/run/systemd/journal'}]"),
    ("apt-get", 1500, 1000, 4026531840, "access", 21, 0, "[{'name': 'pathname', 'value': '/etc/apt/sources.list'}]"),
    ("nginx", 1100, 1, 4026531840, "accept4", 288, 0, "[{'name': 'addrlen', 'value': '16'}]"),
    ("worker", 1800, 1000, 4026531840, "getdents64", 217, 0, "[{'name': 'fd', 'value': '5'}]"),
]

ATTACK_PROFILES = [
    # Privilege escalation
    ("bash", 2400, 1200, 4026532200, "setuid", 105, 0, 0, "[{'name': 'uid', 'value': '0'}]"),
    ("python3", 2510, 2400, 4026532200, "cap_capable", 4000, 0, -1, "[{'name': 'cap', 'value': 'CAP_SYS_ADMIN'}]"),
    # Credential access (note negative errno -13 EACCES!)
    ("cat", 2415, 2400, 4026532200, "openat", 257, 0, -13, "[{'name': 'pathname', 'value': '/etc/shadow'}]"),
    ("scp", 2422, 2400, 4026532200, "openat", 257, 1000, -13, "[{'name': 'pathname', 'value': '/root/.ssh/id_rsa'}]"),
    # Execution / downloader
    ("wget", 2430, 2400, 4026532200, "execve", 59, 0, 0, "[{'name': 'pathname', 'value': '/tmp/payload.sh'}, {'name': 'argv', 'value': 'http://185.100.87.84/p'}]"),
    ("bash", 2435, 2430, 4026532200, "chmod", 90, 0, 0, "[{'name': 'pathname', 'value': '/tmp/payload.sh'}, {'name': 'mode', 'value': '0755'}]"),
    # Defense evasion / log deletion
    ("sh", 2440, 2400, 4026532200, "unlinkat", 263, 0, -2, "[{'name': 'pathname', 'value': '/var/log/auth.log'}]"),
    # C2 network connection matching local MISP STIX bundle IOC
    ("curl", 2450, 2400, 4026531840, "connect", 42, 0, -111, "[{'name': 'addr', 'value': '185.100.87.84'}, {'name': 'port', 'value': '4444'}]"),
]


def generate_split(rng: np.random.Generator, n_rows: int, evil_rate: float, sus_rate: float, start_ts: float, hosts: list[str]) -> pd.DataFrame:
    rows = []
    ts = start_ts
    extra_sus_prob = max(0.0, sus_rate - evil_rate) / max(1e-6, 1.0 - evil_rate)
    for i in range(n_rows):
        is_evil = rng.random() < evil_rate
        is_sus = is_evil or (rng.random() < extra_sus_prob)
        host = hosts[int(rng.integers(0, len(hosts)))]

        if is_evil:
            proc, pid_base, ppid, mnt_ns, ev_name, ev_id, uid, ret_val, args = ATTACK_PROFILES[int(rng.integers(0, len(ATTACK_PROFILES)))]
            pid = int(pid_base + rng.integers(-50, 50))
            stack = f"[{140000 + i}, {140010 + i}, {140020 + i}]"
            ts += float(rng.uniform(0.05, 0.4))
            args_num = 2 if "argv" in args or "port" in args or "mode" in args else 1
        elif is_sus:
            proc, pid_base, ppid, mnt_ns, ev_name, ev_id, uid, ret_val, args = ATTACK_PROFILES[int(rng.integers(0, len(ATTACK_PROFILES)))]
            pid = int(pid_base + rng.integers(100, 500))
            stack = f"[{140000 + i}]"
            ret_val = -1 if rng.random() < 0.5 else 0
            ts += float(rng.uniform(0.3, 1.5))
            args_num = 1
        else:
            proc, pid_base, uid, mnt_ns, ev_name, ev_id, ret_val, args = BENIGN_PROFILES[int(rng.integers(0, len(BENIGN_PROFILES)))]
            ppid = 1
            pid = int(pid_base + rng.integers(0, 400))
            stack = "[]"
            ts += float(rng.uniform(0.5, 4.0))
            args_num = 1

        rows.append({
            "timestamp": round(ts, 4),
            "processId": pid,
            "threadId": pid,
            "parentProcessId": ppid,
            "userId": uid,
            "mountNamespace": mnt_ns,
            "processName": proc,
            "hostName": host,
            "eventId": ev_id,
            "eventName": ev_name,
            "stackAddresses": stack,
            "argsNum": args_num,
            "returnValue": ret_val,
            "args": args,
            "sus": 1 if is_sus else 0,
            "evil": 1 if is_evil else 0,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate local BETH-schema CSVs mirroring official class shift.")
    parser.add_argument("--out-dir", default="./Preprocessing/archive_sample")
    parser.add_argument("--train-rows", type=int, default=1500)
    parser.add_argument("--val-rows", type=int, default=500)
    parser.add_argument("--test-rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Mirror real BETH benchmark shift: mostly benign train/val, attack-heavy OOD test!
    train_df = generate_split(rng, args.train_rows, evil_rate=0.015, sus_rate=0.04, start_ts=100.0, hosts=["ip-10-100-1-10", "ip-10-100-1-11"])
    val_df = generate_split(rng, args.val_rows, evil_rate=0.08, sus_rate=0.12, start_ts=5000.0, hosts=["ip-10-100-1-20"])
    test_df = generate_split(rng, args.test_rows, evil_rate=0.84, sus_rate=0.86, start_ts=9000.0, hosts=["ip-10-100-1-26", "ip-10-100-1-42"])

    for name, df in [
        ("labelled_training_data.csv", train_df),
        ("labelled_validation_data.csv", val_df),
        ("labelled_testing_data.csv", test_df),
    ]:
        p = Path(args.out_dir) / name
        df.to_csv(p, index=False)
        print(f"[+] Wrote {p} ({len(df)} rows | sus={df['sus'].mean()*100:.1f}% | evil={df['evil'].mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
