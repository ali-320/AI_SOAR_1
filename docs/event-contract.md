# Event contract — `schema_version: 1`

Every producer (BETH CSV loader today; Suricata, honeypot, any future sensor) emits this shape.
Every consumer (`pipeline/analyze.py`, `pipeline/enrich.py`) may assume it. Validation lives in
`pipeline/contract.py` and runs at the ingestion boundary, so a drifting producer fails there
instead of deep inside a model.

```json
{
  "schema_version": 1,
  "event_id": "d93cfb097f4121b1137fe1fc15a59426491cef62",
  "timestamp": "1970-01-01T00:02:09.070000+00:00",
  "source_ip": "10.100.1.26",
  "threat_type": "File Access",
  "details": {
    "processId": "1001",
    "parentProcessId": "900",
    "userId": "1000",
    "mountNamespace": "4026531840",
    "processName": "cat",
    "hostName": "ip-10-100-1-26",
    "eventId": "7",
    "eventName": "openat",
    "stackAddresses": [0, 1],
    "argsNum": "1",
    "returnValue": "3",
    "args": [{"name": "filename", "value": "/etc/passwd"}],
    "time_offset_seconds": 129.07,
    "sus": true,
    "evil": false
  }
}
```

## Rules

| Field | Rule |
|---|---|
| `schema_version` | must be `1` |
| `event_id` | non-empty string; `sha1(host|processId|timestamp|eventName|argsNum|returnValue)`; used as the Elasticsearch `_id`, so re-ingesting is idempotent |
| `timestamp` | ISO-8601. BETH only stores "seconds since capture start", so it is rebased onto the Unix epoch and the original value is kept in `details.time_offset_seconds` |
| `source_ip` | string. Derived from `ip-10-100-1-26` hostnames; `"unknown"` for non-IP hostnames (a missing `ip` mapping would reject the document) |
| `threat_type` | string; `"Unknown"` when the syscall is not in the mapping (never dropped) |
| `details.eventName`, `details.processName` | required strings |
| `details.args` | list or object; malformed literals become `[]` with a warning |
| `details.sus`, `details.evil` | real booleans. `"1"`, `1`, `1.0`, `"1.0"`, `"true"` are all `true`; anything unrecognised raises |

## Adding a source

If a new source cannot fill these fields, it must map into them — not extend the schema.
Extending the schema means bumping `schema_version` and updating `SUPPORTED_VERSIONS` plus the
validation test in `tests/unit/test_contract.py`.
