"""Standardize BETH CSV rows into the JSON shape used by the rest of the project.

The output shape is fixed by ``docs/event-contract.md``; keep it in sync.
"""
import argparse
import ast
import json
import os
import warnings
from datetime import datetime, timedelta, timezone

import pandas as pd

THREAT_TYPE_MAPPING = {
    "accept": "Network Activity",
    "accept4": "Network Activity",
    "access": "File Access",
    "bind": "Network Activity",
    "bpf": "Network Activity",
    "cap_capable": "Privilege Operation",
    "chmod": "File Permission Change",
    "clone": "Process Creation",
    "close": "File Operation",
    "connect": "Network Connection",
    "dup": "File Descriptor Operation",
    "dup2": "File Descriptor Operation",
    "dup3": "File Descriptor Operation",
    "execve": "Command Execution",
    "faccessat": "File Access",
    "fchmod": "File Permission Change",
    "fchownat": "File Permission Change",
    "fstat": "File Metadata Access",
    "getdents64": "Directory Listing",
    "getsockname": "Network Activity",
    "kill": "Process Termination",
    "lchown": "File Permission Change",
    "listen": "Network Activity",
    "lstat": "File Metadata Access",
    "memfd_create": "File Operation",
    "mknod": "File Operation",
    "mount": "Filesystem Operation",
    "open": "File Access",
    "openat": "File Access",
    "prctl": "Process Control",
    "sched_process_exit": "Process Termination",
    "security_bprm_check": "Security Check",
    "security_file_open": "File Access",
    "security_inode_unlink": "File Deletion",
    "setfsgid": "Privilege Operation",
    "setfsuid": "Privilege Operation",
    "setgid": "Privilege Operation",
    "setregid": "Privilege Operation",
    "setreuid": "Privilege Operation",
    "setuid": "Privilege Operation",
    "socket": "Network Activity",
    "stat": "File Metadata Access",
    "symlink": "File Operation",
    "umount": "Filesystem Operation",
    "unlink": "File Deletion",
    "unlinkat": "File Deletion",
}

TRUE_LABELS = {"1", "1.0", "true", "t", "yes", "y"}
FALSE_LABELS = {"0", "0.0", "false", "f", "no", "n", "", "nan", "none", "null"}


def parse_label(value):
    """Parse a BETH flag column into a bool.

    BETH stores ``sus``/``evil`` as ``0``/``1``, but pandas may hand us ``1.0``
    (float) or ``"1"`` (string) depending on the column's dtype. Comparing the
    raw value to ``"1"`` silently turned every label into ``False``; treat all
    representations explicitly and refuse anything unknown instead of guessing.
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        raise ValueError(f"Unsupported label value: {value!r}")

    text = str(value).strip().lower()
    if text in TRUE_LABELS:
        return True
    if text in FALSE_LABELS:
        return False
    raise ValueError(f"Unsupported label value: {value!r}")


def _literal_or_default(raw, default, field_name):
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return ast.literal_eval(str(raw))
    except (ValueError, SyntaxError, TypeError):
        warnings.warn(f"Malformed {field_name} literal, using {default!r}: {raw!r}")
        return default


def parse_beth_csv_row(row):
    """Parse a single BETH CSV row into the standardized JSON format."""
    args_data = _literal_or_default(row.get("args", "[]"), [], "args")
    stack_addresses_data = _literal_or_default(row.get("stackAddresses", "[]"), [], "stackAddresses")
    if not isinstance(stack_addresses_data, list):
        stack_addresses_data = []

    host_name = str(row.get("hostName", "unknown"))
    if "ip-" in host_name:
        # 'ip-10-100-1-26' -> '10.100.1.26'
        source_ip = host_name.split("ip-")[-1].replace("-", ".")
    else:
        source_ip = "unknown"
        warnings.warn(f"Non-IP hostName detected: {host_name}, setting source_ip to 'unknown'")

    raw_timestamp = row.get("timestamp", None)
    time_offset_seconds = None
    if raw_timestamp is None or (isinstance(raw_timestamp, float) and pd.isna(raw_timestamp)):
        timestamp = datetime.now(timezone.utc).isoformat()
    else:
        try:
            # BETH's `timestamp` is seconds since the capture started, not a date.
            # Rebase it onto the Unix epoch so the event contract can require ISO-8601
            # and Kibana can still sort events chronologically.
            time_offset_seconds = float(raw_timestamp)
            timestamp = (datetime(1970, 1, 1, tzinfo=timezone.utc) +
                         timedelta(seconds=time_offset_seconds)).isoformat()
        except (TypeError, ValueError):
            timestamp = str(raw_timestamp)

    event_name = str(row.get("eventName", "unknown"))
    return {
        "timestamp": timestamp,
        "source_ip": source_ip,
        "threat_type": THREAT_TYPE_MAPPING.get(event_name, "Unknown"),
        "details": {
            "processId": str(row.get("processId", "")),
            "parentProcessId": str(row.get("parentProcessId", "")),
            "userId": str(row.get("userId", "")),
            "mountNamespace": str(row.get("mountNamespace", "")),
            "processName": str(row.get("processName", "")),
            "hostName": host_name,
            "eventId": str(row.get("eventId", "")),
            "eventName": event_name,
            "stackAddresses": stack_addresses_data,
            "argsNum": str(row.get("argsNum", "")),
            "returnValue": str(row.get("returnValue", "")),
            "args": args_data,
            "time_offset_seconds": time_offset_seconds,
            "sus": parse_label(row.get("sus", 0)),
            "evil": parse_label(row.get("evil", 0)),
        },
    }


def _iter_csv_chunks(input_file, chunksize):
    read_kwargs = {"compression": "gzip"} if input_file.endswith(".gz") else {}
    if chunksize:
        yield from pd.read_csv(input_file, chunksize=chunksize, **read_kwargs)
    else:
        yield pd.read_csv(input_file, **read_kwargs)


def preprocess_beth_csv(input_file, output_file, chunksize=None):
    """Process BETH CSV logs and save standardized JSON."""
    standardized_data = []
    for chunk in _iter_csv_chunks(input_file, chunksize):
        chunk = chunk.astype(str)
        for _, row in chunk.iterrows():
            standardized_data.append(parse_beth_csv_row(row.to_dict()))

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(standardized_data, f, indent=2)

    return standardized_data


def main():
    parser = argparse.ArgumentParser(description="Convert a BETH CSV file into standardized JSON.")
    parser.add_argument("--input", default="./Preprocessing/archive/labelled_training_data.csv")
    parser.add_argument("--output", default="./Preprocessing/standardized_training_data.json")
    parser.add_argument("--chunksize", type=int, default=10000)
    args = parser.parse_args()

    data = preprocess_beth_csv(args.input, args.output, chunksize=args.chunksize)
    print(f"Processed {len(data)} log entries into {args.output}")


if __name__ == "__main__":
    main()
