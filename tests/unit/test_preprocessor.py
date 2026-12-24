import warnings

import pandas as pd
import pytest

from Preprocessing.preprocessor import parse_beth_csv_row, preprocess_beth_csv


def _row(**overrides):
    base = {
        "timestamp": "129.07", "processId": "1001", "parentProcessId": "900", "userId": "1000",
        "mountNamespace": "4026531840", "processName": "cat", "hostName": "ip-10-100-1-26",
        "eventId": "7", "eventName": "openat", "stackAddresses": "[0, 1]", "argsNum": "1",
        "returnValue": "3", "sus": "0", "evil": "0",
        "args": "[{'name': 'filename', 'value': '/etc/passwd'}]",
    }
    base.update(overrides)
    return base


def test_output_schema():
    parsed = parse_beth_csv_row(_row())
    assert set(parsed) >= {"timestamp", "source_ip", "threat_type", "details"}
    for field in ("processId", "processName", "eventName", "args", "sus", "evil"):
        assert field in parsed["details"]


def test_source_ip_is_derived_from_hostname():
    assert parse_beth_csv_row(_row())["source_ip"] == "10.100.1.26"


def test_non_ip_hostname_is_unknown():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = parse_beth_csv_row(_row(hostName="ubuntu"))
    assert parsed["source_ip"] == "unknown"
    assert parsed["details"]["hostName"] == "ubuntu"


def test_event_name_maps_to_threat_type():
    assert parse_beth_csv_row(_row())["threat_type"] == "File Access"


def test_unmapped_event_name_is_unknown_not_dropped():
    parsed = parse_beth_csv_row(_row(eventName="made_up_syscall"))
    assert parsed["threat_type"] == "Unknown"
    assert parsed["details"]["eventName"] == "made_up_syscall"


def test_malformed_args_become_empty_and_warn():
    with pytest.warns(UserWarning):
        parsed = parse_beth_csv_row(_row(args="not-a-literal"))
    assert parsed["details"]["args"] == []


def test_args_are_parsed_into_structures():
    parsed = parse_beth_csv_row(_row())
    assert parsed["details"]["args"] == [{"name": "filename", "value": "/etc/passwd"}]


def test_stack_addresses_are_parsed():
    parsed = parse_beth_csv_row(_row(stackAddresses="[0, 1, 2]"))
    assert parsed["details"]["stackAddresses"] == [0, 1, 2]


def test_timestamp_is_iso_and_keeps_offset():
    parsed = parse_beth_csv_row(_row())
    assert parsed["timestamp"].startswith("1970-01-01T00:02:09")
    assert parsed["details"]["time_offset_seconds"] == pytest.approx(129.07)


def test_preprocess_beth_csv_round_trip(tmp_path, fixture_csv):
    output = tmp_path / "out.json"
    data = preprocess_beth_csv(str(fixture_csv), str(output))
    assert len(data) == 20
    assert output.exists()


def test_fixture_rows_survive_pandas(tmp_path, fixture_csv):
    frame = pd.read_csv(fixture_csv).astype(str)
    parsed = [parse_beth_csv_row(row) for row in frame.to_dict("records")]
    assert len(parsed) == 20
    assert parsed[0]["details"]["eventName"] == "openat"
