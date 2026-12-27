import argparse
import ast
import json
import os
import warnings
from datetime import datetime

import pandas as pd

# Comprehensive mapping for all distinct BETH eventName values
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


def parse_bool_flag(value):
    """Safely parse binary/boolean labels ('1', 1, '1.0', True, 'true')."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "1.0", "true", "yes"}


def parse_signed_int(value, default=0):
    """Safely parse a signed integer string (including negative syscall returns like -1, -13)."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return default


def parse_float(value, default=0.0):
    """Safely parse a float value."""
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return default


def parse_args_field(args_raw):
    """Parse BETH args literal safely into a list of dicts (never returns a bare dict)."""
    if isinstance(args_raw, list):
        return [a for a in args_raw if isinstance(a, dict)]
    if not args_raw or str(args_raw).strip() in {"", "nan", "None"}:
        return []
    try:
        parsed = ast.literal_eval(str(args_raw))
        if isinstance(parsed, list):
            return [a for a in parsed if isinstance(a, dict)]
        if isinstance(parsed, dict):
            return [parsed]
        return []
    except (ValueError, SyntaxError):
        warnings.warn(f"Malformed args literal in row: {str(args_raw)[:120]}")
        return []


def parse_stack_addresses(stack_raw):
    """Parse stackAddresses stringified list into a list of integers."""
    if isinstance(stack_raw, list):
        return stack_raw
    if not stack_raw or str(stack_raw).strip() in {"", "nan", "None"}:
        return []
    try:
        parsed = ast.literal_eval(str(stack_raw))
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        warnings.warn(f"Malformed stackAddresses literal in row: {str(stack_raw)[:120]}")
        return []


def extract_source_ip(host_name):
    """Infer source_ip from BETH hostName (e.g. 'ip-10-100-1-26' -> '10.100.1.26')."""
    host_str = str(host_name or "unknown")
    if "ip-" in host_str:
        return host_str.split("ip-")[-1].replace("-", ".")
    return "unknown"


def parse_beth_csv_row(row):
    """Parse a single BETH CSV row into standardized JSON format."""
    event_name = str(row.get("eventName", "unknown"))
    args_details = parse_args_field(row.get("args", "[]"))
    stack_addresses = parse_stack_addresses(row.get("stackAddresses", "[]"))
    host_name = str(row.get("hostName", "unknown"))

    return {
        "timestamp": parse_float(row.get("timestamp"), default=datetime.now().timestamp()),
        "source_ip": extract_source_ip(host_name),
        "threat_type": THREAT_TYPE_MAPPING.get(event_name, "Unknown"),
        "details": {
            "processId": parse_signed_int(row.get("processId", 0)),
            "parentProcessId": parse_signed_int(row.get("parentProcessId", 0)),
            "userId": parse_signed_int(row.get("userId", -1), default=-1),
            "mountNamespace": parse_signed_int(row.get("mountNamespace", 0)),
            "processName": str(row.get("processName", "")),
            "hostName": host_name,
            "eventId": parse_signed_int(row.get("eventId", 0)),
            "eventName": event_name,
            "stackAddresses": stack_addresses,
            "stackDepth": len(stack_addresses),
            "argsNum": parse_signed_int(row.get("argsNum", len(args_details))),
            "returnValue": parse_signed_int(row.get("returnValue", 0)),
            "args": args_details,
            "sus": parse_bool_flag(row.get("sus", "0")),
            "evil": parse_bool_flag(row.get("evil", "0")),
        },
    }


def preprocess_beth_csv(input_file, output_file, chunksize=50000, return_data=False):
    """Stream-process BETH CSV (or .csv.gz) logs into a valid standardized JSON array."""
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    compression = "gzip" if input_file.endswith(".gz") else None

    total_rows = 0
    collected = [] if return_data else None
    first_item = True

    with open(output_file, "w", encoding="utf-8") as out_f:
        out_f.write("[\n")
        reader = pd.read_csv(
            input_file,
            compression=compression,
            chunksize=chunksize if chunksize else None,
            low_memory=False,
        )
        chunks = [reader] if chunksize is None else reader

        for chunk in chunks:
            chunk = chunk.fillna("")
            records = chunk.to_dict(orient="records")
            for raw_row in records:
                entry = parse_beth_csv_row(raw_row)
                if not first_item:
                    out_f.write(",\n")
                out_f.write(json.dumps(entry))
                first_item = False
                total_rows += 1
                if collected is not None:
                    collected.append(entry)
        out_f.write("\n]\n")

    print(f"[+] Processed {total_rows} log entries from {input_file} -> {output_file}")
    return collected if return_data else total_rows


def main():
    parser = argparse.ArgumentParser(description="Preprocess BETH CSV dataset into standardized JSON.")
    parser.add_argument(
        "--input",
        default="./Preprocessing/archive/labelled_training_data.csv",
        help="Input BETH CSV or CSV.GZ file path.",
    )
    parser.add_argument(
        "--output",
        default="./Preprocessing/standardized_training_data.json",
        help="Output standardized JSON file path.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50000,
        help="CSV chunk size for low-memory streaming.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Preprocess training, validation, and testing CSVs from --archive-dir.",
    )
    parser.add_argument(
        "--archive-dir",
        default="./Preprocessing/archive",
        help="Directory containing labelled_{training,validation,testing}_data.csv.",
    )
    parser.add_argument(
        "--out-dir",
        default="./Preprocessing",
        help="Output directory when using --all.",
    )
    args = parser.parse_args()

    if args.all:
        splits = [
            ("labelled_training_data.csv", "standardized_training_data.json"),
            ("labelled_validation_data.csv", "standardized_validation_data.json"),
            ("labelled_testing_data.csv", "standardized_testing_data.json"),
        ]
        for csv_name, json_name in splits:
            in_path = os.path.join(args.archive_dir, csv_name)
            out_path = os.path.join(args.out_dir, json_name)
            if not os.path.exists(in_path):
                print(f"[!] Skipping missing file: {in_path}")
                continue
            preprocess_beth_csv(in_path, out_path, chunksize=args.chunksize)
    else:
        preprocess_beth_csv(args.input, args.output, chunksize=args.chunksize)


if __name__ == "__main__":
    main()
