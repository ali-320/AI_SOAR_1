"""Elasticsearch helpers: one client, explicit mappings, bulk indexing."""
from elasticsearch import Elasticsearch, helpers

from . import config

STIX_TEMPLATE = "ai_soar_stix"
EVENTS_TEMPLATE = "ai_soar_events"
ALERTS_TEMPLATE = "ai_soar_alerts"

EVENTS_MAPPING = {
    "properties": {
        "schema_version": {"type": "integer"},
        "event_id": {"type": "keyword"},
        "timestamp": {"type": "date"},
        "source_ip": {"type": "keyword"},
        "threat_type": {"type": "keyword"},
        "details": {
            "properties": {
                "eventName": {"type": "keyword"},
                "processName": {"type": "keyword"},
                "hostName": {"type": "keyword"},
                "processId": {"type": "keyword"},
                "parentProcessId": {"type": "keyword"},
                "userId": {"type": "keyword"},
                "eventId": {"type": "keyword"},
                "argsNum": {"type": "keyword"},
                "returnValue": {"type": "keyword"},
                "sus": {"type": "boolean"},
                "evil": {"type": "boolean"},
                "time_offset_seconds": {"type": "double"},
                "args": {"type": "object", "enabled": False},
                "stackAddresses": {"type": "object", "enabled": False},
            }
        },
    }
}

ALERTS_MAPPING = {
    "properties": {
        "schema_version": {"type": "integer"},
        "event_id": {"type": "keyword"},
        "timestamp": {"type": "date"},
        "analyzed_at": {"type": "date"},
        "source_ip": {"type": "keyword"},
        "threat_type": {"type": "keyword"},
        "event_name": {"type": "keyword"},
        "process_name": {"type": "keyword"},
        "score": {"type": "float"},
        "threshold": {"type": "float"},
        "verdict": {"type": "keyword"},
        "profile": {"type": "integer"},
        "scores": {
            "properties": {
                "fnn": {"type": "float"},
                "cnn": {"type": "float"},
                "lstm": {"type": "float"},
                "ensemble": {"type": "float"},
            }
        },
        "attack_ids": {"type": "keyword"},
        "stix_context": {"type": "object", "enabled": False},
        "stix_matched": {"type": "boolean"},
        "ground_truth_evil": {"type": "boolean"},
        "ground_truth_sus": {"type": "boolean"},
    }
}

STIX_MAPPING = {
    "properties": {
        "id": {"type": "keyword"},
        "type": {"type": "keyword"},
        "name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 512}}},
        "description": {"type": "text"},
        "pattern": {"type": "text"},
        "labels": {"type": "keyword"},
        "external_references": {
            "properties": {
                "source_name": {"type": "keyword"},
                "external_id": {"type": "keyword"},
                "url": {"type": "keyword", "index": False},
            }
        },
    },
    "dynamic": True,
}

TEMPLATES = (
    (STIX_TEMPLATE, config.STIX_INDEX, STIX_MAPPING),
    (EVENTS_TEMPLATE, config.EVENTS_INDEX, EVENTS_MAPPING),
    (ALERTS_TEMPLATE, config.ALERTS_INDEX, ALERTS_MAPPING),
)


def get_client(url=None, timeout=30):
    return Elasticsearch(url or config.ES_URL, request_timeout=timeout)


def ping(es=None):
    es = es or get_client()
    return bool(es.ping())


def template_body(index_pattern, mapping, replicas=0):
    return {
        "index_patterns": [f"{index_pattern}*"],
        "template": {
            "settings": {"number_of_shards": 1, "number_of_replicas": replicas},
            "mappings": mapping,
        },
    }


def ensure_templates(es=None):
    """Create/refresh mappings and the concrete indices (single node -> 0 replicas)."""
    es = es or get_client()
    for name, pattern, mapping in TEMPLATES:
        es.indices.put_index_template(name=name, **template_body(pattern, mapping))
    for index, mapping in ((config.EVENTS_INDEX, EVENTS_MAPPING), (config.ALERTS_INDEX, ALERTS_MAPPING)):
        if not es.indices.exists(index=index):
            es.indices.create(
                index=index,
                mappings=mapping,
                settings={"number_of_shards": 1, "number_of_replicas": 0},
            )
    return [name for name, _, _ in TEMPLATES]


def bulk_index(es, index, documents, id_field=None, chunk_size=500):
    """Index documents with explicit or derived ids; returns (success, errors)."""

    def actions():
        for document in documents:
            action = {"_index": index, "_source": document}
            if id_field and document.get(id_field):
                action["_id"] = str(document[id_field])
            yield action

    success, errors = helpers.bulk(es, actions(), chunk_size=chunk_size, raise_on_error=False, stats_only=False)
    return success, errors


def count(es, index):
    if not es.indices.exists(index=index):
        return 0
    return int(es.count(index=index)["count"])


def delete_by_query(es, index, query):
    if not es.indices.exists(index=index):
        return 0
    result = es.delete_by_query(index=index, query=query, refresh=True, conflicts="proceed")
    return int(result.get("deleted", 0))
