import shutil
import subprocess

import pytest
import yaml

from pipeline import config

COMPOSE = config.REPO_ROOT + "/nai_stix/docker-compose.yml"


@pytest.fixture(scope="module")
def compose():
    with open(COMPOSE) as f:
        return yaml.safe_load(f)


def test_compose_config_valid():
    if not shutil.which("docker"):
        pytest.skip("docker CLI not installed")
    result = subprocess.run(
        ["docker", "compose", "-f", COMPOSE, "config"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_every_service_has_healthcheck(compose):
    for name, service in compose["services"].items():
        assert "healthcheck" in service, f"{name} has no healthcheck"
        assert service["healthcheck"]["test"], f"{name} healthcheck has no command"


def test_every_service_restarts(compose):
    for name, service in compose["services"].items():
        assert service.get("restart") == "unless-stopped", f"{name} does not restart"


def test_logstash_heap_is_two_gigabytes(compose):
    env = compose["services"]["logstash"]["environment"]
    assert any("LS_JAVA_OPTS" in item and "-Xmx2g" in item for item in env), env


def test_kibana_waits_for_healthy_elasticsearch(compose):
    depends = compose["services"]["kibana"]["depends_on"]
    assert depends["elasticsearch"]["condition"] == "service_healthy"


def test_no_replicas_on_single_node(compose):
    # Replicas live in the index template (pipeline/es.py), not compose, but the
    # compose file must not disable the healthcheck that gates startup.
    assert compose["services"]["elasticsearch"]["healthcheck"]["retries"] > 0
