"""One command for the whole flow: fetch -> ingest -> analyze -> enrich -> dashboard.

Writes a manifest under ``pipeline/runs/`` with input counts, artifact source,
threshold and git SHA so a run can be reproduced instead of remembered.

The steps are ordered the way the stack actually behaves, not the way it reads:

1. Elasticsearch must answer before anything else, and the index templates must
   exist *before* the first STIX document arrives. Logstash creates
   ``stix_objects`` on its first write, so a template installed afterwards only
   applies to future indices.
2. Logstash accepts a chunk and indexes it later. Enrichment has to wait for the
   documents to land, otherwise the first run of the pipeline attaches no STIX
   context even though the bundle was sent successfully.
"""
import argparse
import json
import os
import socket
import subprocess
import time
import urllib.parse
from datetime import datetime, timezone

from . import config, es as es_helpers
from .analyze import Analyzer, analyze, fetch_events
from .enrich import enrich_alerts
from .ingest_events import ingest_file

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

PREFLIGHT_ATTEMPTS = 30
PREFLIGHT_DELAY = 2
STIX_SETTLE_TIMEOUT = 300
STIX_SETTLE_POLL = 3


def git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def wait_for_elasticsearch(es, attempts=PREFLIGHT_ATTEMPTS, delay=PREFLIGHT_DELAY):
    """Block until Elasticsearch answers, instead of raising a raw connection error."""
    last_error = None
    for _ in range(attempts):
        try:
            if es.ping():
                return True
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last_error = exc
        time.sleep(delay)
    raise RuntimeError(
        f"Elasticsearch at {config.ES_URL} is not reachable ({last_error}). "
        "Start the stack first: cd nai_stix && docker compose up -d"
    )


def wait_for_logstash(url, attempts=PREFLIGHT_ATTEMPTS, delay=PREFLIGHT_DELAY):
    """The HTTP input only accepts connections once the pipeline has loaded."""
    parsed = urllib.parse.urlparse(url)
    host, port = parsed.hostname or "localhost", parsed.port or 5044
    last_error = None
    for _ in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=3):
                return True
        except OSError as exc:
            last_error = exc
        time.sleep(delay)
    raise RuntimeError(
        f"Logstash at {url} is not accepting connections ({last_error}). "
        "Check `docker compose ps` and `docker logs logstash` in nai_stix/."
    )


def fetch_threat_intel(url=None):
    """Push the MITRE bundle through Logstash into ``stix_objects``."""
    from nai_stix.fetch_and_send_stix import LOGSTASH_URL, send_bundle

    wait_for_logstash(url or LOGSTASH_URL)
    stats = send_bundle(url=url) if url else send_bundle()
    if stats["failed"]:
        raise RuntimeError(
            f"{stats['failed']} of {stats['objects']} STIX objects could not be sent to Logstash"
        )
    return stats


def wait_for_stix(es, sent, timeout=STIX_SETTLE_TIMEOUT, poll=STIX_SETTLE_POLL):
    """Wait until Logstash has indexed the chunks it accepted.

    Logstash is asynchronous: a 202 from the HTTP input means "queued", not
    "indexed". The bundle is also idempotent (``_id`` is the STIX id), so the
    target is the live document count: when it reaches ``sent`` the run is done,
    and when it stops moving for three polls it is done as far as it will get.
    """
    deadline = time.time() + timeout
    count, previous, stable = 0, -1, 0
    while time.time() < deadline:
        count = es_helpers.count(es, config.STIX_INDEX)
        if count >= sent:
            return count
        if count == previous:
            stable += 1
        else:
            stable, previous = 0, count
        if count and stable >= 3:
            return count
        time.sleep(poll)
    return count


def ensure_artifacts():
    """A fresh checkout has no fitted features, and ``Analyzer.load`` would crash.

    Building the vocabulary fallback keeps the one command self-contained; the
    manifest still records ``scores_trustworthy: false`` so the numbers are not
    mistaken for evidence.
    """
    path = os.path.join(config.FEATURE_ARTIFACT_DIR, "feature_pipeline.joblib")
    if os.path.exists(path):
        return None
    from .artifacts import build_from_vocabulary

    print("[!] No fitted feature artifacts: building the vocabulary fallback "
          "(the pipeline runs, but the scores are placeholders)")
    _, meta = build_from_vocabulary()
    return meta


def setup_kibana(kibana_url="http://localhost:5601"):
    """(Re)create the data views, charts and the overview dashboard."""
    from .kibana_setup import setup as kibana_setup

    return kibana_setup(kibana_url)


def run(events_input=None, es=None, limit=10000, fetch_stix=False, kibana=False,
        kibana_url="http://localhost:5601", stix_url=None):
    es = es or es_helpers.get_client()
    started = datetime.now(timezone.utc)

    wait_for_elasticsearch(es)
    # Before any STIX document can create the index with a dynamic mapping.
    templates = es_helpers.ensure_templates(es)

    steps = {"stix_fetched": False, "kibana_setup": False}
    stix = {"sent": 0, "failed": 0, "indexed": 0}
    if fetch_stix:
        print("[*] Fetching the MITRE ATT&CK bundle through Logstash")
        stats = fetch_threat_intel(stix_url)
        steps["stix_fetched"] = True
        stix.update(sent=stats["sent"], failed=stats["failed"])
        print(f"[*] Waiting for Logstash to index {stix['sent']} objects")
        stix["indexed"] = wait_for_stix(es, stix["sent"])
        es.indices.refresh(index=config.STIX_INDEX)
        print(f"[+] stix_objects holds {stix['indexed']} documents")

    before_events = es_helpers.count(es, config.EVENTS_INDEX)

    ingested = {"indexed": 0}
    if events_input:
        ingested = ingest_file(events_input, es=es)

    bootstrapped = ensure_artifacts()
    analyzer = Analyzer.load()
    events = fetch_events(es, limit=limit)
    analysis, alerts = analyze(events, analyzer=analyzer, es=es)
    enrichment = enrich_alerts(alerts, es=es)

    kibana_result = None
    if kibana:
        kibana_result = setup_kibana(kibana_url)
        steps["kibana_setup"] = True

    manifest = {
        "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "input": events_input,
        "steps": steps,
        "templates": templates,
        "events_index": config.EVENTS_INDEX,
        "alerts_index": config.ALERTS_INDEX,
        "stix_index": config.STIX_INDEX,
        "events_before": before_events,
        "events_ingested": ingested.get("indexed", 0),
        "events_scored": analysis.get("written", 0),
        "alerts_written": analysis.get("written", 0),
        "alerts_enriched": enrichment.get("enriched", 0),
        "alerts_with_stix_context": enrichment.get("matched", 0),
        "stix_sent": stix["sent"],
        "stix_failed": stix["failed"],
        "stix_ingested": stix["indexed"],
        "threshold": config.ALERT_THRESHOLD,
        "artifact_source": getattr(analyzer, "artifacts_meta", {}).get("source", "unknown"),
        "artifacts_bootstrapped": bootstrapped is not None,
        "scores_trustworthy": getattr(analyzer, "artifacts_meta", {}).get("scores_trustworthy", False),
        "events_indexed_total": es_helpers.count(es, config.EVENTS_INDEX),
        "alerts_indexed_total": es_helpers.count(es, config.ALERTS_INDEX),
        "stix_indexed_total": es_helpers.count(es, config.STIX_INDEX),
        "dashboard": (kibana_result or {}).get("dashboard"),
    }

    os.makedirs(RUNS_DIR, exist_ok=True)
    manifest_path = os.path.join(RUNS_DIR, started.strftime("%Y%m%dT%H%M%SZ") + ".json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    manifest["manifest_path"] = manifest_path
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Run the full AI-SOAR pipeline.")
    parser.add_argument("--input", help="events JSON/CSV to ingest before analysis")
    parser.add_argument("--limit", type=int, default=10000, help="max events to score per run")
    parser.add_argument("--es-url", default=config.ES_URL)
    parser.add_argument("--fetch-stix", action="store_true",
                        help="also pull the MITRE bundle through Logstash into stix_objects")
    parser.add_argument("--setup-kibana", action="store_true",
                        help="also (re)create the Kibana data views, charts and dashboard")
    parser.add_argument("--kibana-url", default="http://localhost:5601")
    parser.add_argument("--logstash-url", default=None, help="Logstash http input for --fetch-stix")
    args = parser.parse_args()

    result = run(
        args.input,
        es=es_helpers.get_client(args.es_url),
        limit=args.limit,
        fetch_stix=args.fetch_stix,
        kibana=args.setup_kibana,
        kibana_url=args.kibana_url,
        stix_url=args.logstash_url,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
