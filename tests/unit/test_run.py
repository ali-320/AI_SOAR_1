"""Unit tests for the one-command runner (no Docker, no TensorFlow)."""
import json
import socket

import pytest

from pipeline import run as runner


class _FakeIndices:
    def refresh(self, index=None):
        return None

    def exists(self, index=None):
        return True


class _FakeES:
    def __init__(self, ping=True):
        self._ping = ping
        self.indices = _FakeIndices()

    def ping(self):
        return self._ping


def _listening_socket():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    return server


def test_wait_for_elasticsearch_reports_how_to_start_the_stack():
    with pytest.raises(RuntimeError, match="docker compose up -d"):
        runner.wait_for_elasticsearch(_FakeES(ping=False), attempts=1, delay=0)


def test_wait_for_logstash_accepts_a_listening_port():
    server = _listening_socket()
    try:
        port = server.getsockname()[1]
        assert runner.wait_for_logstash(f"http://127.0.0.1:{port}", attempts=1, delay=0)
    finally:
        server.close()


def test_wait_for_logstash_fails_when_nothing_is_listening():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    with pytest.raises(RuntimeError, match="docker logs logstash"):
        runner.wait_for_logstash(f"http://127.0.0.1:{port}", attempts=1, delay=0)


def test_wait_for_stix_returns_once_every_object_is_indexed(monkeypatch):
    counts = iter([100, 400, 800])
    monkeypatch.setattr(runner.es_helpers, "count", lambda es, index: next(counts))
    assert runner.wait_for_stix(_FakeES(), sent=800, poll=0) == 800


def test_wait_for_stix_gives_up_when_the_count_stops_moving(monkeypatch):
    # Logstash drops documents it cannot parse; the run must not hang on them.
    monkeypatch.setattr(runner.es_helpers, "count", lambda es, index: 750)
    assert runner.wait_for_stix(_FakeES(), sent=800, poll=0) == 750


def test_wait_for_stix_never_counts_an_empty_index_as_settled(monkeypatch):
    # 0 documents means Logstash has not started yet, not that it is finished.
    monkeypatch.setattr(runner.es_helpers, "count", lambda es, index: 0)
    assert runner.wait_for_stix(_FakeES(), sent=800, timeout=0.01, poll=0) == 0


def test_ensure_artifacts_does_nothing_when_they_exist(monkeypatch, tmp_path):
    (tmp_path / "feature_pipeline.joblib").write_bytes(b"")
    monkeypatch.setattr(runner.config, "FEATURE_ARTIFACT_DIR", str(tmp_path))
    called = []
    monkeypatch.setattr("pipeline.artifacts.build_from_vocabulary", lambda: called.append(1))
    assert runner.ensure_artifacts() is None
    assert called == []


def test_ensure_artifacts_builds_the_fallback_on_a_fresh_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.config, "FEATURE_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(
        "pipeline.artifacts.build_from_vocabulary",
        lambda: (tmp_path / "feature_pipeline.joblib", {"source": "vocabulary_fallback"}),
    )
    assert runner.ensure_artifacts() == {"source": "vocabulary_fallback"}


def test_run_installs_templates_before_fetching_stix(monkeypatch, tmp_path):
    """Logstash creates stix_objects on first write, so the template must be there first."""
    order = []

    class _Analyzer:
        artifacts_meta = {"source": "vocabulary_fallback", "scores_trustworthy": False}

    monkeypatch.setattr(runner, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "wait_for_elasticsearch", lambda es: True)
    monkeypatch.setattr(
        runner.es_helpers, "ensure_templates",
        lambda es: order.append("templates") or ["ai_soar_stix"],
    )
    monkeypatch.setattr(
        runner, "fetch_threat_intel",
        lambda url=None: order.append("fetch") or {"objects": 10, "sent": 10, "failed": 0},
    )
    monkeypatch.setattr(runner, "wait_for_stix", lambda es, sent: order.append("wait") or sent)
    monkeypatch.setattr(runner.es_helpers, "count", lambda es, index: 10)
    monkeypatch.setattr(runner.Analyzer, "load", classmethod(lambda cls, *a, **k: _Analyzer()))
    monkeypatch.setattr(runner, "ensure_artifacts", lambda: None)
    monkeypatch.setattr(runner, "fetch_events", lambda es, limit=10000: [{"event_id": "a"}])
    monkeypatch.setattr(runner, "analyze", lambda events, analyzer, es: ({"written": 1}, [{"event_id": "a"}]))
    monkeypatch.setattr(runner, "enrich_alerts", lambda alerts, es: {"enriched": 1, "matched": 1})

    manifest = runner.run(fetch_stix=True, es=_FakeES())

    assert order == ["templates", "fetch", "wait"]
    assert manifest["artifacts_bootstrapped"] is False
    assert manifest["stix_sent"] == 10
    assert manifest["stix_ingested"] == 10
    assert manifest["alerts_with_stix_context"] == 1
    written = json.loads(open(manifest["manifest_path"]).read())
    assert written["steps"]["stix_fetched"] is True
