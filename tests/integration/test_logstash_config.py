import subprocess

import pytest

from pipeline import config

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _container_running(name):
    result = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", name],
        capture_output=True, text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def test_logstash_config_is_valid():
    if not _container_running("logstash"):
        pytest.skip("logstash container is not running")
    result = subprocess.run(
        ["docker", "exec", "logstash", "bin/logstash", "-t"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "Config Validation Result: OK" in output or "No config problems found" in output


def test_all_containers_are_healthy():
    for name in ("elasticsearch", "logstash", "kibana"):
        if not _container_running(name):
            pytest.skip(f"{name} container is not running")
    result = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Health.Status}}", "elasticsearch", "logstash", "kibana"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    statuses = result.stdout.split()
    assert statuses == ["healthy"] * 3, statuses


def test_es_cluster_has_zero_replicas(config_client=None):
    from pipeline import es as es_helpers

    client = es_helpers.get_client()
    if not client.ping():
        pytest.skip("Elasticsearch not reachable")
    template = client.indices.get_index_template(name=es_helpers.EVENTS_TEMPLATE)
    settings = template["index_templates"][0]["index_template"]["template"]["settings"]
    assert settings["index"]["number_of_replicas"] == "0"


def test_stix_index_has_no_duplicated_body():
    from pipeline import es as es_helpers

    client = es_helpers.get_client()
    if not client.indices.exists(index=config.STIX_INDEX):
        pytest.skip("stix index does not exist yet")
    response = client.count(index=config.STIX_INDEX, query={"exists": {"field": "event.original"}})
    assert response["count"] == 0, "raw bundle bodies are still being stored"
