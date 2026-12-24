# Stage 1 baseline

Recorded 2026-10-19 on the Stage 1 checkout. Stage 3 must beat these numbers, not a remembered claim.
Regenerate with the commands listed under each table.

## Environment

| Item | Value |
|---|---|
| Python | 3.12.14 (`.venv`, managed with `uv`) |
| TensorFlow | 2.21.0 (CPU) |
| scikit-learn | 1.9.1 |
| NumPy / pandas | 2.5.4 / 3.0.6 |
| Elasticsearch | 8.13.0 (single node), elasticsearch-py 8.19.3 |

## Model artifacts

Command: `python -c "from tensorflow.keras.models import load_model; ..."` (see
`tests/integration/test_model_artifacts.py`, which asserts the same shapes).

| Model | File | Input shape | Parameters | Loads + predicts |
|---|---|---|---|---|
| FNN | `Preprocessing/DL_Models/fnn_model.h5` | `(None, 502)` | 72,705 | yes |
| CNN | `Preprocessing/DL_Models/cnn_model.h5` | `(None, 10, 502)` | 56,545 | yes |
| LSTM | `Preprocessing/DL_Models/lstm_model.h5` | `(None, 10, 502)` | 147,265 | yes |
| LSTM (duplicate) | `Preprocessing/DL_Models/lstm_model_final.h5` | `(None, 10, 502)` | 147,265 | yes |

`lstm_model.h5` is canonical (`ensemble_models.DEFAULT_MODEL_PATHS`). `lstm_model_final.h5` is the
same architecture saved by `train_lstm.py` after training; it is kept because deleting an artifact is
not a test, but nothing loads it.

Feature width 502 = 500 TF-IDF columns + `argsNum` + `returnValue`.

## End-to-end pipeline (fixture run)

Command:

```bash
.venv/bin/python -m pipeline.artifacts --from-vocabulary
.venv/bin/python -m pipeline.kibana_setup
.venv/bin/python -m pipeline.run --input tests/fixtures/beth_sample.csv
```

| Metric | Value |
|---|---|
| Events ingested / scored | 20 / 20 |
| Alerts written / enriched | 20 / 20 |
| Alerts with STIX context | 17 (3 `Unknown` threat types have no technique) |
| Wall clock, ingest → enrich | ~2.4 s for 20 events |
| Ensemble score min / median / max | 2.3e-11 / 7.1e-11 / 2.1e-08 |
| Verdicts | 0 malicious, 20 benign |
| Profiles observed | 1 (`4`) |

**These scores are not trustworthy.** They were produced with `vocabulary_fallback` artifacts: the
gitignored BETH CSVs are absent from this checkout, so the idf weights and scaler bounds are
placeholders. The run manifest records `"scores_trustworthy": false` for exactly this reason.

## STIX ingestion

Command: `python nai_stix/fetch_and_send_stix.py` (twice).

| Metric | Before Stage 1 | After Stage 1 |
|---|---|---|
| Objects indexed | 7,148 of ~26,700 (OOM at ~10:27) | **26,689 of 26,689** |
| Re-sending the same bundle | would duplicate / fail | still **26,689** (idempotent) |
| Index size | 1.1 GB for 7,148 docs | **56.3 MB for 26,689 docs** |
| `event.original` present | yes, full 200 KB chunk body per doc | **0 documents** |
| Cluster health | yellow (1 unassigned replica) | **green** |
| Container health | `Exited (127)` | all three `healthy` |

## Blocked: real-data accuracy baseline

`Preprocessing/archive/*.csv`, `Preprocessing/Vectorized_tfidf/*.npy` and `Preprocessing/Profiled/*.json`
are gitignored and not present, so precision/recall/F1 on BETH cannot be measured here. When the data
is restored:

```bash
python Preprocessing/preprocessor.py --input Preprocessing/archive/labelled_training_data.csv --output Preprocessing/standardized_training_data.json
python Preprocessing/tfidf_features.py
python Preprocessing/event_profiler.py
python Preprocessing/data_prepare.py
python -m Preprocessing.Model_Training.evaluation      # prints per-model metrics
python -m pipeline.artifacts --from-standardized Preprocessing/standardized_training_data.json
```

Then append the per-model accuracy / precision / recall / F1 here. The claim from `Preprocessing/Logs.txt`
Test #14 ("accuracy is very low") stays a claim until that table exists.
