# AI_SOAR_1
AI based Security Orchestration, Automation and Response: STIX threat-intel ingestion, an ML ensemble
that scores host events, and an analyst view in Kibana.

```
nai_stix (fetch) ─► Logstash ─► stix_objects ─┐
                                              ├─► alerts ─► Kibana
events (BETH CSV) ─► analyzer ─► alerts ──────┘
```

## 1. Start the stack

```bash
cd nai_stix
docker compose up -d            # Elasticsearch + Logstash + Kibana
docker compose ps               # all three should be "healthy"
cd ..
```

On Ubuntu without Docker, see `install_docker_ubuntu.md`.

## 2. Fetch threat intelligence

```bash
python nai_stix/fetch_and_send_stix.py
```

Downloads the MITRE ATT&CK bundle (~49 MB), sends it in chunks of 200 to Logstash, prints
`sent=26689 failed=0`, and exits non-zero if anything failed. Re-running is safe: documents are keyed by
their STIX `id`.

## 3. Run the pipeline

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

# optional — pipeline.run builds these itself when they are missing
python -m pipeline.artifacts --from-vocabulary      # placeholder features (see caveat below)

# one command: fetch threat intel -> ingest events -> score -> enrich -> build the dashboard
python -m pipeline.run --input tests/fixtures/beth_sample.csv --fetch-stix --setup-kibana
```

`pipeline.run` waits for Elasticsearch, installs the index templates, ingests the events, scores them with
the ensemble, attaches matching STIX context and writes `alerts`. With `--fetch-stix` it also waits until
Logstash has finished indexing the bundle before enrichment runs, so the first run already has context to
attach. It prints a summary and stores a manifest in `pipeline/runs/`.

A full run from an empty cluster takes about 40 seconds: 26,689 STIX objects, 20 events, 20 alerts, 17 with
STIX context.

The two optional flags are separate steps you can also run alone:

```bash
python nai_stix/fetch_and_send_stix.py               # MITRE bundle -> stix_objects
python -m pipeline.kibana_setup                      # data views + charts + dashboard
```

## 4. Look at it

| What | Where |
|---|---|
| Dashboard | http://localhost:5601/app/dashboards#/view/ai-soar-overview |
| Alerts | Discover → data view `alerts*` (time field `analyzed_at`) |
| Events | Discover → data view `events*` (time field `timestamp`) |
| STIX objects | Discover → data view `stix_objects*` |

The `AI-SOAR Overview` dashboard has ten panels: three counters (alerts / events / STIX objects), four
charts (alerts by verdict, top threat types, top ATT&CK techniques, top processes) and three tables
(alerts, events, STIX objects).

If Discover looks empty, widen the time range: BETH timestamps are offsets rebased onto 1970. The
dashboard is already pinned to 1970 → now.

## Tests

```bash
python -m pytest                    # 96 unit tests, no Docker needed
python -m pytest --run-integration  # 119 in total, against the running stack and the models
```

## Caveat on scores

`--from-vocabulary` builds feature artifacts from the shipped 500-token vocabulary because the BETH
training CSVs (`Preprocessing/archive/*.csv`) are not in the repo. The pipeline runs end to end with them,
but the scores are placeholders until artifacts are fitted on the real training data:

```bash
python -m pipeline.artifacts --from-standardized Preprocessing/standardized_training_data.json
```

Run manifests record `"scores_trustworthy": false` while the fallback is in use. See
`Preprocessing/Model_Training/baseline.md` and `docs/` for the full plan and status.

## Troubleshooting

- **The stack looks empty after a reboot.** Containers keep the host path they were created with. If the
  project drive mounts somewhere else, re-create them so the bind mounts follow:
  `cd nai_stix && docker compose up -d --force-recreate`. Create the venv on the same path you run from;
  a venv moved to a different mount path has a stale `VIRTUAL_ENV` and broken script shebangs.
- **A run stops with "Elasticsearch ... not reachable" / "Logstash ... not accepting connections"** — the
  message names the service; check `docker compose ps` in `nai_stix/`.

## Notes

- Deleting Elasticsearch data removes it from Kibana too: `curl -X DELETE "http://localhost:9200/stix_objects"`.
- Ports can be changed in `nai_stix/docker-compose.yml`. Leave Elasticsearch and Logstash alone unless you
  also update `pipeline/config.py`.
