"""Unit tests for STIX enrichment (no Elasticsearch required)."""
import pytest

from pipeline import enrich


class _FakeIndices:
    def __init__(self, exists=True):
        self._exists = exists
        self.refreshed = []

    def exists(self, index=None):
        return self._exists

    def refresh(self, index=None):
        self.refreshed.append(index)


class _FakeES:
    def __init__(self, exists=True):
        self.indices = _FakeIndices(exists=exists)
        self.searches = []


@pytest.fixture
def captured_bulk(monkeypatch):
    """Capture what enrich_alerts would send to Elasticsearch."""
    import elasticsearch.helpers as es_helpers

    captured = []

    def fake_bulk(client, actions, **kwargs):
        actions = list(actions)
        captured.extend(actions)
        return len(actions), []

    monkeypatch.setattr(es_helpers, "bulk", fake_bulk)
    return captured


def test_extract_attack_ids_from_explicit_id():
    alert = {"event_name": "run T1059.003 payload", "process_name": "bash", "threat_type": "Unknown"}
    assert enrich.extract_attack_ids(alert) == ["T1059.003"]


def test_extract_attack_ids_from_threat_type_mapping():
    alert = {"event_name": "openat", "process_name": "cat", "threat_type": "File Access"}
    assert enrich.extract_attack_ids(alert) == ["T1005"]


def test_extract_attack_ids_empty_for_unknown_type():
    alert = {"event_name": "openat", "process_name": "cat", "threat_type": "Unknown"}
    assert enrich.extract_attack_ids(alert) == []


def test_enrich_persists_attack_ids(captured_bulk):
    """The Kibana dashboard has an ``attack_ids`` column, so it must be stored."""
    alerts = [{
        "event_id": "abc123",
        "event_name": "openat",
        "process_name": "cat",
        "threat_type": "File Access",
    }]
    result = enrich.enrich_alerts(alerts, es=_FakeES(exists=False))

    assert result["enriched"] == 1
    assert len(captured_bulk) == 1
    doc = captured_bulk[0]["_source"]["doc"]
    assert doc["attack_ids"] == ["T1005"]
    assert doc["stix_matched"] is False
    assert doc["stix_context"] == []
    assert captured_bulk[0]["_id"] == "abc123"


def test_enrich_without_alerts_is_a_noop(captured_bulk):
    result = enrich.enrich_alerts([], es=_FakeES())
    assert result == {"enriched": 0, "matched": 0, "index": "alerts"}
    assert captured_bulk == []
