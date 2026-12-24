import re
from pathlib import Path

from pipeline import config


def test_logstash_writes_configured_stix_index():
    conf = (Path(config.REPO_ROOT) / "nai_stix/logstash/pipeline/logstash.conf").read_text()
    match = re.search(r'index\s*=>\s*"([^"]+)"', conf)
    assert match, "logstash.conf has no elasticsearch index"
    assert match.group(1) == config.STIX_INDEX


def test_logstash_sets_document_id():
    conf = (Path(config.REPO_ROOT) / "nai_stix/logstash/pipeline/logstash.conf").read_text()
    assert "document_id" in conf, "re-running the fetch would duplicate documents"


def test_stix_tfidf_uses_same_index():
    path = Path(config.REPO_ROOT) / "nai_stix/TF-IDF.py"
    if not path.exists():
        return
    assert f'index="{config.STIX_INDEX}"' in path.read_text()


def test_readme_data_view_matches_index():
    readme = (Path(config.REPO_ROOT) / "README.md").read_text()
    pattern = re.search(r"stix_object\w*\*", readme)
    assert pattern, "README no longer documents the data view pattern"
    assert pattern.group(0).rstrip("*") in config.STIX_INDEX


def test_contract_version_is_shared():
    from pipeline.contract import SUPPORTED_VERSIONS

    assert config.SCHEMA_VERSION in SUPPORTED_VERSIONS
