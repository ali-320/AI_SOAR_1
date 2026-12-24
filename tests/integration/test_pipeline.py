import os
import time
import uuid

import pytest

from pipeline import config
from pipeline import es as es_helpers
from pipeline.analyze import Analyzer, analyze, fetch_events
from pipeline.contract import normalize_event
from pipeline.enrich import enrich_alerts, find_context
from pipeline.ingest_events import ingest_file, load_events

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def fixture_events(fixture_csv):
    return [normalize_event(entry) for entry in load_events(str(fixture_csv))]


@pytest.fixture(scope="module")
def event_ids(fixture_events):
    return [event["event_id"] for event in fixture_events]


@pytest.fixture
def clean_indices(es, event_ids):
    def purge():
        es_helpers.delete_by_query(es, config.EVENTS_INDEX, {"terms": {"event_id": event_ids}})
        es_helpers.delete_by_query(es, config.ALERTS_INDEX, {"terms": {"event_id": event_ids}})
        for index in (config.EVENTS_INDEX, config.ALERTS_INDEX):
            if es.indices.exists(index=index):
                es.indices.refresh(index=index)

    purge()
    yield
    purge()


@pytest.fixture
def analyzer():
    if not os.path.exists(os.path.join(config.FEATURE_ARTIFACT_DIR, "feature_pipeline.joblib")):
        pytest.skip("run `python -m pipeline.artifacts --from-vocabulary` first")
    return Analyzer.load()


def test_end_to_end(es, clean_indices, analyzer, fixture_csv, event_ids):
    es_helpers.ensure_templates(es)

    ingesting = ingest_file(str(fixture_csv), es=es)
    assert ingesting["indexed"] == len(event_ids)

    events = [event for event in fetch_events(es, limit=10000) if event["event_id"] in set(event_ids)]
    assert len(events) == len(event_ids), "events did not come back from the index"

    summary, alerts = analyze(events, analyzer=analyzer, es=es)
    assert summary["written"] == len(event_ids)
    assert len(alerts) == len(event_ids)
    assert all(0.0 <= alert["score"] <= 1.0 for alert in alerts)
    assert all(alert["verdict"] in (config.ALERT_VERDICT_POSITIVE, config.ALERT_VERDICT_NEGATIVE) for alert in alerts)
    assert all(isinstance(alert["profile"], int) for alert in alerts)

    enriched = enrich_alerts(alerts, es=es, limit=len(alerts))
    assert enriched["enriched"] == len(event_ids)

    es.indices.refresh(index=config.ALERTS_INDEX)
    stored = es.search(index=config.ALERTS_INDEX, query={"terms": {"event_id": event_ids}}, size=100)
    assert len(stored["hits"]["hits"]) == len(event_ids)
    for hit in stored["hits"]["hits"]:
        source = hit["_source"]
        assert source["verdict"] in (config.ALERT_VERDICT_POSITIVE, config.ALERT_VERDICT_NEGATIVE)
        assert "stix_context" in source and isinstance(source["stix_context"], list)
        assert 0.0 <= source["score"] <= 1.0
        # The dashboard shows attack_ids, so enrichment has to persist them.
        assert "attack_ids" in source and isinstance(source["attack_ids"], list)
        assert "stix_matched" in source


def test_rerunning_does_not_duplicate(es, clean_indices, analyzer, fixture_csv, event_ids):
    es_helpers.ensure_templates(es)
    ingest_file(str(fixture_csv), es=es)
    events = [event for event in fetch_events(es, limit=10000) if event["event_id"] in set(event_ids)]
    analyze(events, analyzer=analyzer, es=es)
    analyze(events, analyzer=analyzer, es=es)

    es.indices.refresh(index=config.ALERTS_INDEX)
    response = es.count(index=config.ALERTS_INDEX, query={"terms": {"event_id": event_ids}})
    assert response["count"] == len(event_ids)


def test_enrichment_attaches_matching_stix(es, event_ids):
    stix_id = f"attack-pattern--test-{uuid.uuid4()}"
    es_helpers.ensure_templates(es)
    es.index(index=config.STIX_INDEX, id=stix_id, document={
        "type": "attack-pattern",
        "id": stix_id,
        "name": "openat file access",
        "description": "cat reads files through openat during collection",
        "external_references": [{
            "source_name": "mitre-attack",
            "external_id": "T9999",
            "url": "https://attack.mitre.org/techniques/T9999",
        }],
    })
    es.indices.refresh(index=config.STIX_INDEX)
    try:
        # threat_type Unknown -> no mapped ATT&CK id, so this exercises the
        # keyword path rather than the id lookup.
        alert = {"event_id": "test", "process_name": "cat", "event_name": "openat", "threat_type": "Unknown"}
        context = find_context(es, alert)
        assert context, "matching STIX object was not found"
        assert any(item["stix_id"] == stix_id for item in context)
        assert context[0]["attack_id"] == "T9999"
    finally:
        try:
            es.delete(index=config.STIX_INDEX, id=stix_id)
        except Exception:
            pass
        es.indices.refresh(index=config.STIX_INDEX)


def test_unknown_event_degrades_gracefully(es):
    alert = {"event_id": "test", "process_name": "zzz_unknown_process", "event_name": "zzz", "threat_type": "Unknown"}
    assert find_context(es, alert) == []
