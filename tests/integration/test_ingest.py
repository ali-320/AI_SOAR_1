import time
import uuid

import pytest
import requests

from pipeline import config
from pipeline import es as es_helpers

pytestmark = [pytest.mark.integration]

LOGSTASH_URL = "http://localhost:5044"


def _bundle(object_id):
    return {
        "type": "bundle",
        "id": f"bundle--test-{uuid.uuid4()}",
        "objects": [
            {
                "type": "indicator",
                "id": object_id,
                "name": f"AI-SOAR test object {object_id}",
                "description": "ingested by the pytest suite",
                "pattern": "[ipv4-addr:value = '203.0.113.9']",
                "labels": ["malicious-activity"],
                "created": "2024-01-01T00:00:00.000Z",
            }
        ],
    }


def _wait_for_docs(es, object_ids, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        es.indices.refresh(index=config.STIX_INDEX)
        response = es.search(index=config.STIX_INDEX, query={"terms": {"id": object_ids}}, size=10)
        if len(response["hits"]["hits"]) == len(object_ids):
            return response["hits"]["hits"]
        time.sleep(1)
    return []


@pytest.fixture
def object_ids(es):
    ids = [f"indicator--test-{uuid.uuid4()}" for _ in range(2)]
    yield ids
    es_helpers.delete_by_query(es, config.STIX_INDEX, {"terms": {"id": ids}})
    es.indices.refresh(index=config.STIX_INDEX)


def test_ingest_single_bundle(es, object_ids):
    bundle = _bundle(object_ids[0])
    bundle["objects"].append({**_bundle(object_ids[1])["objects"][0], "id": object_ids[1]})

    response = requests.post(LOGSTASH_URL, json=bundle, timeout=60)
    assert response.status_code in (200, 202), response.text

    hits = _wait_for_docs(es, object_ids)
    assert len(hits) == 2, "bundle objects did not reach Elasticsearch"

    source = hits[0]["_source"]
    assert source["name"].startswith("AI-SOAR test object"), "STIX fields were not flattened"
    assert source["type"] == "indicator"
    assert "objects" not in source, "the split field was not removed"
    assert "event" not in source, "raw bundle body was duplicated into event.original"
    assert "ingested_at" in source


def test_ingest_is_idempotent(es, object_ids):
    bundle = _bundle(object_ids[0])
    bundle["objects"].append({**_bundle(object_ids[1])["objects"][0], "id": object_ids[1]})

    for _ in range(2):
        response = requests.post(LOGSTASH_URL, json=bundle, timeout=60)
        assert response.status_code in (200, 202)

    assert len(_wait_for_docs(es, object_ids)) == 2
    es.indices.refresh(index=config.STIX_INDEX)
    count = es.count(index=config.STIX_INDEX, query={"terms": {"id": object_ids}})["count"]
    assert count == 2, f"re-posting the bundle duplicated documents: {count}"


def test_index_holds_whole_bundle(es):
    if not es.indices.exists(index=config.STIX_INDEX):
        pytest.skip("stix index does not exist yet")
    es.indices.refresh(index=config.STIX_INDEX)
    total = es.count(index=config.STIX_INDEX)["count"]
    assert total > 0
    # A full MITRE enterprise-attack pull is ~26k objects; a partial run is a bug.
    assert total >= 20000, f"only {total} STIX objects indexed — ingestion stopped early"
