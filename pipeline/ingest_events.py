"""Load events from a CSV/JSON file, validate the contract, index them.

The loader is source-agnostic: today it reads BETH-shaped CSV dumps, later a
Suricata/honeypot collector can post the same JSON to the same index.
"""
import argparse
import gzip
import json

from Preprocessing.preprocessor import parse_beth_csv_row

from . import config, es as es_helpers
from .contract import ContractError, normalize_event, validate_all


def load_events(path):
    """Read a JSON array of events or a BETH CSV (optionally .gz)."""
    if path.endswith(".json"):
        with open(path) as f:
            raw = json.load(f)
        entries = raw if isinstance(raw, list) else [raw]
    else:
        import pandas as pd

        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            frame = pd.read_csv(f)
        entries = [parse_beth_csv_row(row) for row in frame.astype(str).to_dict("records")]

    events = []
    for entry in entries:
        try:
            events.append(normalize_event(entry))
        except ContractError as exc:
            raise ContractError(f"event rejected at ingestion boundary: {exc}") from exc
    return events


def ingest(events, es=None, index=None):
    es = es or es_helpers.get_client()
    index = index or config.EVENTS_INDEX
    validated = validate_all(events)
    success, errors = es_helpers.bulk_index(es, index, validated, id_field="event_id")
    es.indices.refresh(index=index)
    if errors:
        raise RuntimeError(f"{len(errors)} events failed to index, first: {errors[0]}")
    return {"indexed": success, "errors": 0, "index": index}


def ingest_file(path, es=None, index=None):
    return ingest(load_events(path), es=es, index=index)


def main():
    parser = argparse.ArgumentParser(description="Index events into Elasticsearch.")
    parser.add_argument("--input", required=True, help="JSON array or BETH CSV (.csv/.csv.gz)")
    parser.add_argument("--index", default=config.EVENTS_INDEX)
    parser.add_argument("--es-url", default=config.ES_URL)
    parser.add_argument("--no-template", action="store_true", help="skip index template setup")
    args = parser.parse_args()

    client = es_helpers.get_client(args.es_url)
    if not args.no_template:
        es_helpers.ensure_templates(client)
    result = ingest_file(args.input, es=client, index=args.index)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
