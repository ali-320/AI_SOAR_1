# Stage 3 — Improve

**Goal:** raise the quality of each module, one at a time, against the baselines recorded in Stage 1.
One module per change. A merged change must beat its baseline on held-out data — measured, not asserted.

Rule: if an improvement requires weakening a test, the improvement is wrong. Change the test only with a stated
reason and re-verify the behaviour it protects.

## Module by module

| Module | Current limitation | Improvement | Gate |
|---|---|---|---|
| **Ingestion** | Whole raw chunk duplicated per document; 1.1 GB for 7k docs | Emit only the flattened object; per-STIX-type index or `type` routing; enable DLQ | Docs = bundle objects; bytes/doc within 2× the object JSON |
| **Standardization** | 48-entry hand-written map; `ast.literal_eval` on untrusted CSV; one hardcoded input path | Strict schema validation, counter for unmapped `eventName`, CLI args for input/output | Unmapped-event rate reported; zero silently dropped rows |
| **Features** | Vocabulary is polluted by stack addresses and bare integers (`0x7ffc97f9a8a0`, `1679793835`); English stop-words applied to syscalls; 500-feature cap arbitrary | Syscall-aware tokenizer, drop addresses/IDs, hash categorical `processName`/`eventName`, choose `max_features` on validation | PR-AUC of the model improves with features held constant otherwise |
| **Profiling** | KMeans fit separately per split, so "profile 3" means three different things; output unused | Fit on train only, persist, reuse for val/test; feed `profile` to the models as a feature or sequence token | Same profile ID ↔ same cluster across splits; profile feature changes metric measurably |
| **Sequences** | 10-event windows cut across hosts and processes; LSTM only sorts by timestamp | Group by `hostName` + `processId`, build per-process sequences, mask padding | 100% of sequences stay inside one process (asserted in a test) |
| **Models** | Trained to predict `evil`, which is effectively absent from BETH's training split; accuracy reported | Reframe the task: benign-vs-`sus` detection, or TP/FP on alerts once Stage 2 exists. Class weights, threshold tuning, calibration | PR-AUC and recall at fixed precision beat baseline; accuracy alone is not accepted |
| **Evaluation** | Accuracy only; ensemble blends mismatched arrays; different LSTM artifact in two files | Confusion matrix, precision/recall/F1, PR-AUC, stratified split, one canonical model path | `baseline.md` extended with the new numbers and the command used |
| **Ops** | Every stage is a hand-run script | Single runner (`pipeline/run.py` + Makefile), structured logging, run manifest with input counts and git SHA | One command reproduces a full run; manifest written |

## Order

1. Features and sequences — they constrain everything downstream and are cheap to measure.
2. Task reformulation and metrics — the largest single gain, but only meaningful after 1.
3. Profiling, then ingestion/storage tuning.
4. Ops last, once the flow is stable.

## Paper components still unbuilt

These are new modules, not improvements, and each depends on the Stage 2 event contract:

| Component | Cheapest useful version |
|---|---|
| Honeypot (TPOT) | Deploy TPOT, ship logs to the existing Logstash input; no model change |
| Suricata | Suricata + EVE JSON → same input; alert events enter `events` |
| Threat Intelligence Repository | Already have `stix_objects`; add the lookup-by-indicator service used in enrichment |
| SpiderFoot OSINT | On-demand enrichment for alerts with no STIX match |
| Multilingual translation | Defer; only matters once non-English TI is ingested |
| STIX output / IoC report | Serialize an alert into an `indicator` + `report` object; write back to `stix_objects` |
| Playbooks / response | Out of scope until verdicts are trustworthy |

## Done when

Each module has a baseline, a measured improvement, and a test that locks the improvement in. The paper's Fig. 3
chain is complete for the components listed above, and anything still missing is written down here rather than assumed.
