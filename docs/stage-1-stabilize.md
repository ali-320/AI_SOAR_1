# Stage 1 — Stabilize ✅

**Status: complete (2026-10-19).** `pytest --run-integration` → **98 passed**.
Every existing component is now proven to work on its own by a test that fails when it breaks.

## What was broken, and what fixed it

| Symptom | Cause | Fix |
|---|---|---|
| Only 7,148 of ~26,700 STIX objects indexed; `Exited (127)` | `split` copied the 200 KB raw chunk body into every child event (`event.original`); 1 GB heap | `event.original` removed in the filter, heap raised to 2 GB, `document_id` from the STIX `id` → **26,689/26,689 indexed** |
| Index 1.1 GB for 7k docs | Same duplicated body | **56.3 MB for 26,689 docs** |
| Index yellow | `number_of_replicas: 1` on one node | index template sets 0 → **green** |
| Compose reports success while Logstash is dead | no healthchecks, no restart policy | healthchecks + `restart: unless-stopped`; Logstash probes its input port (the 9600 API flaps under load) |
| Fetch exits 0 on failure | no timeout, no retry, swallowed errors | timeouts, 3 retries with backoff, non-zero exit, sent/failed summary |
| Labels all `False` | `row["evil"] == "1"` fails for `"1.0"` | explicit `parse_label`, unknown values raise |
| `Profiled/` writes fail on clean clone | directory absent | directories created in code |
| `ensemble_models.py` crashes / misaligns | FNN has N rows, CNN/LSTM N−9 | `align_predictions` truncates to the shortest array |
| Two LSTM artifacts | `evaluation.py` and `ensemble_models.py` load different names | `lstm_model.h5` is canonical |
| `profile` written but unused | no consumer | assigned to every alert as cluster metadata (not a model feature) |
| `TF-IDF.py` unimportable, refits per batch | hyphen in module name, fitted objects in globals | renamed `tfidf_features.py`, `FeaturePipeline` persists via joblib |
| Sequences cut across processes | flat 10-event windows over a timestamp sort | `group_indices` by `(hostName, processId)`; CNN and LSTM share `build_sequences` |

## What is now tested

`tests/unit` (82 tests, no Docker) and `tests/integration` (16 tests, `--run-integration`).

| Requirement | Test |
|---|---|
| Compose config valid, healthchecks, restart, heap | `test_compose_config.py` |
| Logstash pipeline validates; all three containers healthy | `test_logstash_config.py` |
| One index name everywhere (Logstash, config, README) | `test_index_names.py` |
| Standardized schema, IP extraction, unmapped events, malformed args | `test_preprocessor.py` |
| `"1"`/`"1.0"`/`""`/`1.0` label handling, fixture has real positives | `test_label_parsing.py` |
| 500 text + 2 numeric features, no refit, artifact round-trip | `test_tfidf.py` |
| Profile labels are ints, deterministic, model round-trip, shrink for small n | `test_profiler.py` |
| 3-D sequences, len(X)==len(y), CNN/LSTM agree, no cross-process window | `test_data_prepare.py` |
| Ensemble alignment + metrics | `test_ensemble.py` |
| Contract accepts/rejects the right events | `test_contract.py` |
| Artifacts are 502 wide and match the models | `test_artifacts.py` |
| Bundle → both objects in ES, flattened, no `event.original`, idempotent, full bundle | `test_ingest.py` |
| Every `.h5` loads and predicts on a fresh batch | `test_model_artifacts.py` |

## How to run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest                     # unit only (Docker not needed)
.venv/bin/python -m pytest --run-integration   # needs the stack below
```

```bash
cd nai_stix && docker compose up -d            # 3 healthy containers
cd .. && python nai_stix/fetch_and_send_stix.py # 26,689 objects, exit 0
```

## Baseline

`Preprocessing/Model_Training/baseline.md` records model shapes/parameter counts, the fixture run
counts, ingestion numbers and the exact commands. Real-data accuracy is **blocked**: the BETH CSVs and
derived `.npy` files are gitignored and absent, so scores from the current `vocabulary_fallback`
artifacts are placeholders (`scores_trustworthy: false` in every run manifest).
