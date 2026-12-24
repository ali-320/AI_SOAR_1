"""The event contract (``schema_version: 1``) shared by every producer and consumer.

A producer that drifts from this shape must fail at the boundary, not deep
inside the model. See ``docs/event-contract.md``.
"""
import copy
import hashlib
import json
from datetime import datetime

REQUIRED_FIELDS = ("schema_version", "event_id", "timestamp", "source_ip", "threat_type", "details")
REQUIRED_DETAIL_FIELDS = ("eventName", "processName")
SUPPORTED_VERSIONS = (1,)


class ContractError(ValueError):
    """Raised when an event does not match schema_version 1."""


def make_event_id(entry):
    """Stable id so re-ingesting the same event updates instead of duplicating."""
    details = entry.get("details", {})
    raw = "|".join(
        str(part)
        for part in (
            details.get("hostName", ""),
            details.get("processId", ""),
            entry.get("timestamp", ""),
            details.get("eventName", ""),
            details.get("argsNum", ""),
            details.get("returnValue", ""),
        )
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def normalize_event(entry):
    """Attach schema_version/event_id to a preprocessor-shaped entry."""
    if not isinstance(entry, dict):
        raise ContractError(f"event must be an object, got {type(entry).__name__}")
    # Deep copy: a shallow copy shares ``details`` with the caller (and with the
    # test fixture), so mutating one event silently mutated its source.
    event = copy.deepcopy(entry)
    event.setdefault("schema_version", 1)
    if not event.get("event_id"):
        event["event_id"] = make_event_id(event)
    return event


def validate_event(event):
    """Validate an event, returning it unchanged or raising ContractError."""
    errors = [f"missing field {field!r}" for field in REQUIRED_FIELDS if field not in event]
    if errors:
        raise ContractError("; ".join(errors))

    if event["schema_version"] not in SUPPORTED_VERSIONS:
        raise ContractError(f"unsupported schema_version {event['schema_version']!r}")

    if not isinstance(event["event_id"], str) or not event["event_id"]:
        raise ContractError("event_id must be a non-empty string")
    if not isinstance(event["source_ip"], str):
        raise ContractError("source_ip must be a string")
    if not isinstance(event["threat_type"], str):
        raise ContractError("threat_type must be a string")

    details = event["details"]
    if not isinstance(details, dict):
        raise ContractError("details must be an object")
    missing = [field for field in REQUIRED_DETAIL_FIELDS if not isinstance(details.get(field), str)]
    if missing:
        raise ContractError(f"details missing string fields: {missing}")
    if not isinstance(details.get("args", []), (list, dict)):
        raise ContractError("details.args must be a list or object")
    for flag in ("sus", "evil"):
        if flag in details and not isinstance(details[flag], bool):
            raise ContractError(f"details.{flag} must be a boolean")

    try:
        datetime.fromisoformat(str(event["timestamp"]))
    except ValueError as exc:
        raise ContractError(f"timestamp is not ISO-8601: {event['timestamp']!r}") from exc
    return event


def validate_all(events):
    return [validate_event(event) for event in events]


def dumps(event):
    return json.dumps(event, sort_keys=True, default=str)
