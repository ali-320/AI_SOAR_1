import pytest

from pipeline.contract import ContractError, make_event_id, normalize_event, validate_all, validate_event


def test_normalize_adds_version_and_stable_id(beth_entries):
    first = normalize_event(beth_entries[0])
    second = normalize_event(beth_entries[0])
    assert first["schema_version"] == 1
    assert first["event_id"] == second["event_id"]
    validate_event(first)


def test_different_events_get_different_ids(beth_entries):
    assert make_event_id(beth_entries[0]) != make_event_id(beth_entries[1])


def test_missing_details_is_rejected(beth_entries):
    event = normalize_event(beth_entries[0])
    del event["details"]
    with pytest.raises(ContractError, match="details"):
        validate_event(event)


def test_unsupported_version_is_rejected(beth_entries):
    event = normalize_event(beth_entries[0])
    event["schema_version"] = 99
    with pytest.raises(ContractError, match="schema_version"):
        validate_event(event)


def test_non_iso_timestamp_is_rejected(beth_entries):
    event = normalize_event(beth_entries[0])
    event["timestamp"] = "129.07"
    with pytest.raises(ContractError, match="ISO-8601"):
        validate_event(event)


def test_label_must_be_boolean(beth_entries):
    event = normalize_event(beth_entries[0])
    event["details"]["evil"] = "0"
    with pytest.raises(ContractError, match="evil"):
        validate_event(event)


def test_all_fixture_events_validate(beth_entries):
    events = validate_all([normalize_event(entry) for entry in beth_entries])
    assert len(events) == len(beth_entries)
