# AI-SOAR — Progress Plan

Plan for turning the current prototype into the system described in `AI_SOAR.pdf` (Fig. 3).
Each stage is a hard gate: **do not start the next stage until the current one has passing tests.**

## Where we are

| Area | State |
|---|---|
| ELK stack | Running (ES 8.13 / Kibana 8.13 / Logstash 8.13), all three containers **healthy**, cluster **green** |
| STIX ingestion | **26,689 of 26,689** MITRE objects indexed, ~28 MB on disk, idempotent, no `event.original` |
| Preprocessing → models | All four `.h5` artifacts load and predict on their documented input shapes; feature artifacts persisted |
| Integration | **Live.** One command (`pipeline/run.py`) does STIX fetch → events → alerts → STIX context → Kibana; `AI-SOAR Overview` dashboard (10 panels), all rendering data |
| Test suite | **119 passing** (`pytest --run-integration`), 96 of them without Docker |
| Reproducibility | Wiped cluster rebuilt by the one command in 40 s: 26,689 STIX objects, 20 events, 20 alerts, 17 enriched |

Of the paper's 13 workflow components, 4 are built, 2 partial, 7 absent.

## The three stages

| Stage | Goal | Exit criteria | State |
|---|---|---|---|
| [1. Stabilize](stage-1-stabilize.md) | Every existing component provably works on its own | Test suite green; full bundle indexed; each model loads and predicts on its documented input shape | ✅ done |
| [2. Integrate](stage-2-integrate.md) | One pipeline: fetch → normalize → analyze → verdict in Kibana | One event posted at the ingestion boundary appears in `alerts` with a score, verdict and matched STIX context | ✅ done |
| [3. Improve](stage-3-improve.md) | Upgrade each module against a measured baseline | Each module beats its recorded baseline metric without weakening a test | next |

## Backlog (after stage 3)

Paper components not covered by the three stages: honeypot (TPOT), Suricata feeds, SpiderFoot OSINT,
multilingual translation, STIX *output* generation, IoC report generation, playbooks. See
`stage-3-improve.md` for where each fits.

## Ground rules

- A passing build is not evidence. Verify through the interface the user touches (Kibana, the CLI, the HTTP endpoint).
- No stage is "done" on a happy-path run only; failure cases get a test too.
- Never lower a test threshold or skip a test to make a stage pass. If a check is wrong, say why and change it deliberately.
- Any claim about model quality is false until `Preprocessing/Model_Training/baseline.md` has the number.
  Today the analyzer runs with placeholder feature artifacts (`scores_trustworthy: false`) because the
  BETH training CSVs are not in the repo.
