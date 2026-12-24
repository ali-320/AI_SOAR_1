# Stage 2 — Integrate ✅

**Status: complete (2026-10-19).** One command runs fetch → normalize → score → enrich, and the result is
visible in Kibana. The two islands (`nai_stix/` and `Preprocessing/`) now share an index contract.

```
source ─► normalize ─► events ─► ensemble ─► alerts ─► STIX context ─► Kibana
```

## What exists now

| Module | Purpose |
|---|---|
| `pipeline/contract.py` | `schema_version: 1` validation + stable `event_id` (see `docs/event-contract.md`) |
| `pipeline/ingest_events.py` | BETH CSV / JSON → `events`, `_id = event_id` |
| `pipeline/analyze.py` | loads persisted features + profiles + models, scores per event, writes `alerts` |
| `pipeline/enrich.py` | attaches matching `stix_objects` (ATT&CK id first, keyword second) and persists `attack_ids` |
| `pipeline/run.py` | one command in dependency order (templates → fetch → wait → ingest → score → enrich → dashboard), writes a manifest to `pipeline/runs/` |
| `pipeline/kibana_setup.py` | data views, saved searches, charts, `AI-SOAR Overview` dashboard |
| `pipeline/visualizations.py` | the dashboard's chart definitions (metric / pie / bar) |
| `pipeline/artifacts.py` | fits/persists the vectorizer + scaler + KMeans |
| `pipeline/es.py` | index templates (0 replicas), bulk indexing, counts |

## Interface: the event contract

Frozen in `docs/event-contract.md`. `event_id = sha1(host | processId | timestamp | eventName | argsNum |
returnValue)` is the Elasticsearch `_id`, which is what makes every stage idempotent. BETH timestamps are
seconds-since-capture, so they are rebased onto the Unix epoch and the original value is kept in
`details.time_offset_seconds`.

## Blocker cleared

`Preprocessing/TF-IDF.py` held the fitted vectorizer/scaler in module globals, so scoring a new batch
refitted them. It is now `Preprocessing/tfidf_features.py` with a `FeaturePipeline` that is fitted once,
persisted with joblib to `Preprocessing/artifacts/features/`, and loaded — never refitted — by the
analyzer. `test_artifact_round_trip` and `test_transform_does_not_refit` lock this in.

## Alerts

```json
{
  "event_id": "d93cfb09…", "timestamp": "1970-01-01T00:00:01+00:00", "analyzed_at": "2026-10-19T11:52:05Z",
  "event_name": "openat", "process_name": "cat", "threat_type": "File Access",
  "score": 2.1e-08, "threshold": 0.5, "verdict": "benign", "profile": 4,
  "scores": {"fnn": …, "cnn": …, "lstm": …, "ensemble": …},
  "stix_context": [{"stix_id": "attack-pattern--…", "type": "attack-pattern", "name": "Data from Local System",
                    "attack_id": "T1005", "url": "https://attack.mitre.org/techniques/T1005", "description": "…"}],
  "stix_matched": true,
  "ground_truth_evil": false, "ground_truth_sus": true
}
```

Threshold, index names, verdict strings and sequence length come from `pipeline/config.py` /
environment variables — no literal `0.5` in a model call.

## Kibana

`python -m pipeline.kibana_setup` creates (idempotently, explicit ids):

| Object | Detail |
|---|---|
| Data view `alerts*` | time field `analyzed_at` (so "last 15 min" shows the latest run) |
| Data view `events*` | time field `timestamp` |
| Data view `stix_objects*` | time field `created` |
| Saved searches | `AI-SOAR Alerts`, `AI-SOAR Events`, `STIX Objects` |
| Charts | 3 metrics (alerts / events / STIX), alerts by verdict, top threat types, top ATT&CK techniques, top processes |
| Dashboard `AI-SOAR Overview` | 10 panels, time range 1970 → now |

Every panel reference resolves, every chart field is aggregatable in the index mapping, and duplicate data
views (left behind by an older run) are deleted on setup. All of this is asserted in
`tests/integration/test_kibana.py`.

## One command, in the order the stack needs

`python -m pipeline.run --input … --fetch-stix --setup-kibana` is the whole stage. Three ordering rules are
load-bearing, and each one was a real failure mode:

| Rule | Why |
|---|---|
| Elasticsearch is pinged before anything else | otherwise the first call fails with a raw `ConnectionError` instead of "start the stack" |
| Templates are installed **before** the STIX fetch | Logstash creates `stix_objects` on its first write; a template installed afterwards only applies to future indices |
| Enrichment waits for Logstash to finish indexing | a `202` from the HTTP input means *queued*; without the wait the first run attaches no STIX context even though the bundle was sent |

The wait targets the live document count (the idempotent `_id` makes it the number of distinct objects) and
stops when the count reaches what was sent or stops moving, so dropped documents cannot hang the run.

A fresh checkout has no fitted artifacts, so the runner builds the vocabulary fallback instead of crashing;
the manifest still says `scores_trustworthy: false`.

Enrichment also caches one STIX lookup per `(attack_ids)` / `(process, event)` key: a run of thousands of
events used to issue thousands of identical searches.

## Verified

| Check | Result |
|---|---|
| One command from an empty cluster (`stix_objects`, `events`, `alerts` deleted) | 40 s: 26,689 STIX objects sent and indexed, 20 events, 20 alerts, 17 with STIX context, dashboard rebuilt |
| Fixture → events → alerts → enrichment | 20 events, 20 alerts, 20 enriched, 17 with STIX context |
| Re-running the pipeline | still 20 alerts (upsert by `event_id`) |
| Enrichment with a known ATT&CK id | T1005 objects attached |
| Enrichment with no match | `stix_context: []`, `stix_matched: false`, no error |
| `attack_ids` persisted | 17 of 20 alerts carry the mapped technique (the other 3 have an unmapped threat type) |
| STIX mapping came from the template | `created` is `date`, `external_references.external_id` is `keyword`, `name` is `text` + `keyword` |
| Kibana objects | 3 data views, 3 searches, 7 charts, 1 dashboard; all references resolve |
| Chart data | alerts by verdict → 20 benign; top threat types → File Access 9, Command Execution 8, File Metadata Access 2; top ATT&CK techniques → T1005 9, T1059 8; top processes → cat 12, bash 8 |
| Panels render | all 10 panels answered through Kibana's own `/internal/search/es` (the route a panel uses): 3 counters, 4 charts, 3 tables |
| Full pipeline tests | `pytest --run-integration` → 119 passed (96 unit, 23 integration) |

## Known limits

- **Scores are placeholders** (`scores_trustworthy: false`) until artifacts are fitted on the real BETH
  training split; the current ones come from the shipped 500-token vocabulary with placeholder idf and
  scaler. The plumbing is correct; the numbers are not evidence.
- CNN/LSTM windows for processes shorter than 10 events are left-padded with the first event. The models
  were trained on real windows, so those scores carry an extra caveat.
- Enrichment's `threat_type → technique` map is a heuristic (`enrich.py: THREAT_TYPE_TECHNIQUES`), used
  only when the event has no explicit ATT&CK id.
- Kibana was verified through its saved-object/data-view APIs and by running the charts' aggregations
  directly against Elasticsearch, not by clicking the dashboard in a browser (no browser in this
  environment).

## Run it

```bash
cd nai_stix && docker compose up -d && cd ..
python -m pipeline.artifacts --from-vocabulary          # placeholder artifacts (see limits)

# one command for the whole thing:
python -m pipeline.run --input tests/fixtures/beth_sample.csv --fetch-stix --setup-kibana
# dashboard: http://localhost:5601/app/dashboards#/view/ai-soar-overview
```

`--fetch-stix` pulls the MITRE bundle through Logstash (26,689 objects) and `--setup-kibana` creates the
data views, charts and dashboard. Both are optional; the same steps can be run on their own:

```bash
python nai_stix/fetch_and_send_stix.py                  # 26,689 STIX objects
python -m pipeline.kibana_setup                         # data views + charts + dashboard
```
