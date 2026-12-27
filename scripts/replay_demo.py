"""Replay BETH CSV events through the local AI-SOAR pipeline (in-process or via HTTP API)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Preprocessing.preprocessor import parse_beth_csv_row
from soar.pipeline import AISOARPipeline


def main():
    parser = argparse.ArgumentParser(description="Replay BETH events into the local AI-SOAR system.")
    parser.add_argument("--csv", default="./Preprocessing/archive_sample/labelled_testing_data.csv")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--api-url", default=None, help="If set (e.g. http://127.0.0.1:5000), POST to API.")
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    df = pd.read_csv(args.csv).fillna("").head(args.limit)
    pipe = None if args.api_url else AISOARPipeline()

    alerted = 0
    for i, row in enumerate(df.to_dict(orient="records"), start=1):
        event = parse_beth_csv_row(row)
        if args.api_url:
            res = requests.post(f"{args.api_url.rstrip('/')}/api/v1/events", json=event, timeout=10).json()
        else:
            res = pipe.process_event(event)
        if res.get("alerted"):
            alerted += 1
            a = res["alert"]
            print(
                f"[{i:03d}] ALERT {a['severity']:8s} risk={a['risk_score']:5.1f} "
                f"{a['primary_technique']:9s} {a['event_name']:10s} pb={a['playbook'].get('state')}"
            )
        else:
            print(f"[{i:03d}] ok    ({event['details']['eventName']} on {event['details']['hostName']})")
        if args.delay > 0:
            time.sleep(args.delay)

    print(f"\n[+] Replayed {len(df)} events | Alerts raised: {alerted}")


if __name__ == "__main__":
    main()
