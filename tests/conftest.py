"""Shared test fixtures.

Integration tests (anything needing Docker/Elasticsearch/Kibana/TensorFlow
artifacts) are skipped unless ``--run-integration`` is passed.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURE_CSV = ROOT / "tests" / "fixtures" / "beth_sample.csv"


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="run tests that need the Docker ELK stack and/or TensorFlow models",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-integration"):
        return
    skip = pytest.mark.skip(reason="needs --run-integration (Docker ELK stack / TF models)")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root():
    return ROOT


@pytest.fixture(scope="session")
def fixture_csv():
    return FIXTURE_CSV


@pytest.fixture(scope="session")
def beth_entries():
    """Fixture rows run through the real preprocessor."""
    import pandas as pd
    from Preprocessing.preprocessor import parse_beth_csv_row

    frame = pd.read_csv(FIXTURE_CSV).astype(str)
    return [parse_beth_csv_row(row) for row in frame.to_dict("records")]


@pytest.fixture(scope="session")
def feature_pipeline(beth_entries):
    """A pipeline fitted on the fixture (small vocabulary, real code path)."""
    from Preprocessing.tfidf_features import FeaturePipeline

    return FeaturePipeline(max_features=500).fit(beth_entries)


@pytest.fixture
def es():
    """Elasticsearch client, or skip when the stack is not reachable."""
    from elasticsearch import Elasticsearch

    url = os.environ.get("ES_URL", "http://localhost:9200")
    client = Elasticsearch(url, request_timeout=30)
    if not client.ping():
        pytest.skip(f"Elasticsearch not reachable at {url}")
    return client
