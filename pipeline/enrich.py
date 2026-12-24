"""Attach STIX context to alerts.

Enrichment happens *after* scoring, on the alert, not on the features: the
models stay unchanged, and an alert gets technique/actor context from
``stix_objects``. Matching is by ATT&CK id when the event carries one, and by
keyword otherwise. No match is a normal outcome, not an error.
"""
import argparse
import json
import re

from . import config, es as es_helpers

ATTACK_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
CONTEXT_TYPES = ("attack-pattern", "intrusion-set", "malware", "tool", "indicator", "campaign")

# BETH events carry a syscall and a coarse threat_type, not an ATT&CK id. This
# mapping is the cheapest honest bridge: well-known syscall categories to the
# enterprise techniques that describe the same behaviour. It is a heuristic,
# not a classifier — the alert still says where the id came from.
THREAT_TYPE_TECHNIQUES = {
    "File Access": ["T1005"],
    "File Deletion": ["T1070.004"],
    "File Permission Change": ["T1222"],
    "Directory Listing": ["T1083"],
    "Command Execution": ["T1059"],
    "Process Creation": ["T1059"],
    "Network Connection": ["T1071"],
    "Network Activity": ["T1071"],
    "Privilege Operation": ["T1068"],
}


def extract_attack_ids(alert):
    """Find ATT&CK technique ids in the alert, explicit ids first, mapped type second."""
    parts = [alert.get("event_name", ""), alert.get("process_name", "")]
    ids = set()
    for part in parts:
        ids.update(ATTACK_ID_RE.findall(str(part)))
    ids.update(THREAT_TYPE_TECHNIQUES.get(str(alert.get("threat_type", "")), []))
    return sorted(ids)


def _context_from_hit(source, attack_id=None):
    external = source.get("external_references") or []
    references = [ref for ref in external if isinstance(ref, dict)]
    mitre = next((ref for ref in references if ref.get("source_name") == "mitre-attack"), None)
    return {
        "stix_id": source.get("id"),
        "type": source.get("type"),
        "name": source.get("name", ""),
        "attack_id": attack_id or (mitre or {}).get("external_id"),
        "url": (mitre or {}).get("url") or (references[0].get("url") if references else None),
        "description": (source.get("description") or "")[:300],
    }


def find_context(es, alert, index=None, size=3):
    index = index or config.STIX_INDEX
    if not es.indices.exists(index=index):
        return []

    attack_ids = extract_attack_ids(alert)
    if attack_ids:
        # ``match`` rather than ``term``: the field is dynamic, so it may be
        # mapped as text (lowercased) in an index created before the template.
        query = {
            "bool": {
                "should": [
                    {"match": {"external_references.external_id": attack_id}} for attack_id in attack_ids
                ] + [
                    {"term": {"external_references.external_id.keyword": attack_id}} for attack_id in attack_ids
                ],
                "minimum_should_match": 1,
            }
        }
    else:
        keywords = " ".join(
            str(part) for part in (alert.get("process_name"), alert.get("event_name")) if part
        ).strip()
        if not keywords:
            return []
        query = {
            "bool": {
                "should": [
                    {"match_phrase": {"name": {"query": keywords, "boost": 3}}},
                    {"match": {"description": {"query": keywords, "operator": "and"}}},
                    {"match": {"pattern": {"query": keywords, "operator": "and"}}},
                ],
                "minimum_should_match": 1,
                "filter": [{"terms": {"type": list(CONTEXT_TYPES)}}],
            }
        }

    try:
        response = es.search(index=index, query=query, size=size, _source=[
            "id", "type", "name", "description", "external_references"
        ])
    except Exception:  # a missing field mapping must not stop the pipeline
        return []

    return [_context_from_hit(hit["_source"]) for hit in response["hits"]["hits"]]


def context_cache_key(alert):
    """Alerts that resolve to the same STIX lookup share one search.

    A run scores thousands of events per threat type, and the query is derived
    from the threat type / event name alone, so looking it up per alert turned
    one pipeline run into thousands of identical searches.
    """
    ids = tuple(extract_attack_ids(alert))
    if ids:
        return ("attack_ids", ids)
    return ("keywords", str(alert.get("process_name") or ""), str(alert.get("event_name") or ""))


def enrich_alerts(alerts, es=None, index=None, stix_index=None, limit=None):
    es = es or es_helpers.get_client()
    index = index or config.ALERTS_INDEX
    stix_index = stix_index or config.STIX_INDEX

    updates = []
    matched = 0
    cache = {}
    for alert in alerts[:limit] if limit else alerts:
        key = context_cache_key(alert)
        if key not in cache:
            cache[key] = find_context(es, alert, index=stix_index)
        context = cache[key]
        matched += 1 if context else 0
        updates.append({
            "_op_type": "update",
            "_index": index,
            "_id": str(alert["event_id"]),
            # attack_ids is written here, not in analyze.py: the ids are derived
            # from the threat type / event name, which is enrichment's job. The
            # Kibana dashboard has a column for it, so it has to be persisted.
            "_source": {"doc": {
                "stix_context": context,
                "stix_matched": bool(context),
                "attack_ids": extract_attack_ids(alert),
            }},
        })

    if not updates:
        return {"enriched": 0, "matched": 0, "index": index}

    from elasticsearch import helpers

    success, errors = helpers.bulk(es, updates, raise_on_error=False, stats_only=False)
    es.indices.refresh(index=index)
    if errors:
        raise RuntimeError(f"{len(errors)} alerts failed to enrich, first: {errors[0]}")
    return {"enriched": success, "matched": matched, "index": index}


def main():
    parser = argparse.ArgumentParser(description="Attach STIX context to alerts.")
    parser.add_argument("--alerts-index", default=config.ALERTS_INDEX)
    parser.add_argument("--stix-index", default=config.STIX_INDEX)
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()

    client = es_helpers.get_client()
    alerts = [
        hit["_source"]
        for hit in client.search(index=args.alerts_index, query={"match_all": {}}, size=args.limit)["hits"]["hits"]
    ]
    print(json.dumps(enrich_alerts(alerts, es=client, index=args.alerts_index, stix_index=args.stix_index)))


if __name__ == "__main__":
    main()
