import importlib.util
import json
import sqlite3
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Preprocessing.preprocessor import parse_beth_csv_row, preprocess_beth_csv
from soar.app import create_app
from soar.audit import AuditLogger
from soar.connectors import ResponseConnectors
from soar.detector import LocalHybridDetector, extract_matrix
from soar.enricher import ThreatIntelEnricher
from soar.pipeline import AISOARPipeline
from soar.risk import compute_risk_score


def _load_module(name: str, path: Path, stubs: dict | None = None):
    if stubs:
        for k, v in stubs.items():
            sys.modules.setdefault(k, v)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preprocessor_handles_negative_returns_and_malformed_args():
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "in.csv"
        out_path = Path(td) / "out.json"
        pd.DataFrame([
            {
                "timestamp": 12.0,
                "processId": 2400,
                "parentProcessId": 1,
                "userId": 0,
                "mountNamespace": 4026532200,
                "processName": "cat",
                "hostName": "ip-10-100-1-26",
                "eventId": 257,
                "eventName": "openat",
                "stackAddresses": "[100, 200]",
                "argsNum": 1,
                "returnValue": -13,
                "args": "[{'name': 'pathname', 'value': '/etc/shadow'}]",
                "sus": "1.0",
                "evil": 1,
            },
            {
                "timestamp": 10.0,
                "processId": 50,
                "parentProcessId": 1,
                "userId": 1000,
                "mountNamespace": 4026531840,
                "processName": "systemd",
                "hostName": "ubuntu",
                "eventId": 3,
                "eventName": "close",
                "stackAddresses": "INVALID",
                "argsNum": 0,
                "returnValue": 0,
                "args": "BROKEN{JSON",
                "sus": "0",
                "evil": "0",
            },
        ]).to_csv(csv_path, index=False)

        assert preprocess_beth_csv(str(csv_path), str(out_path), chunksize=1) == 2
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        assert rows[0]["details"]["returnValue"] == -13
        assert rows[0]["details"]["sus"] is True
        assert rows[0]["details"]["evil"] is True
        assert rows[0]["source_ip"] == "10.100.1.26"
        assert rows[1]["details"]["args"] == []
        assert rows[1]["source_ip"] == "unknown"


def test_tfidf_helpers_clean_noise_and_preserve_sign():
    fake_sk_text = types.ModuleType("sklearn.feature_extraction.text")
    fake_sk_text.TfidfVectorizer = object
    fake_sk_prep = types.ModuleType("sklearn.preprocessing")
    fake_sk_prep.RobustScaler = object
    mod = _load_module(
        "tfidf_test_mod",
        REPO_ROOT / "Preprocessing" / "TF-IDF.py",
        stubs={
            "joblib": types.ModuleType("joblib"),
            "sklearn": types.ModuleType("sklearn"),
            "sklearn.feature_extraction": types.ModuleType("sklearn.feature_extraction"),
            "sklearn.feature_extraction.text": fake_sk_text,
            "sklearn.preprocessing": fake_sk_prep,
        },
    )
    cleaned = mod.clean_text_for_tfidf("0x7ffc97f9a8a0 1215512235 cap_setuid /etc/passwd")
    assert "0x7ffc97f9a8a0" not in cleaned
    assert "1215512235" not in cleaned
    assert "cap_setuid" in cleaned and "passwd" in cleaned

    ev = parse_beth_csv_row({
        "timestamp": 5.0, "processId": 50, "parentProcessId": 1, "userId": 0,
        "mountNamespace": 4026532200, "processName": "bash", "hostName": "ip-10-0-0-5",
        "eventId": 59, "eventName": "execve", "stackAddresses": "[1, 2]",
        "argsNum": 1, "returnValue": -13,
        "args": "[{'name': 'pathname', 'value': '/etc/shadow'}]",
    })
    feats = mod.extract_numerical_features([ev])
    assert feats.dtype == np.float32
    assert feats[0, 1] < 0  # signed log returnValue
    assert feats[0, 2] == 1.0  # is_error_return
    assert feats[0, 3] == 1.0  # is_root_uid


def test_data_prepare_alignment_float32():
    mod = _load_module("dp_test_mod", REPO_ROOT / "Preprocessing" / "data_prepare.py")
    with tempfile.TemporaryDirectory() as td:
        vec_dir = Path(td) / "vec"
        dl_dir = Path(td) / "dl"
        vec_dir.mkdir()
        ts_list = [5.0, 1.0, 4.0, 2.0, 3.0]
        data = [{"timestamp": t, "details": {"sus": t >= 3.0, "evil": t == 5.0}} for t in ts_list]
        vecs = np.array([[t, t * 2] for t in ts_list], dtype=np.float64)
        for s in ("train", "val", "test"):
            np.save(vec_dir / f"event_vectors_{s}.npy", vecs)
            (vec_dir / f"sorted_{s}.json").write_text(json.dumps(data), encoding="utf-8")
        mod.prepare_all_splits(vec_dir=str(vec_dir), profile_dir=str(vec_dir), dl_dir=str(dl_dir), sequence_length=3, target="sus_or_evil")
        fnn_X = np.load(dl_dir / "FNN" / "fnn_test_X.npy")
        lstm_X = np.load(dl_dir / "LSTM" / "lstm_test_X.npy")
        cnn_X = np.load(dl_dir / "CNN" / "cnn_test_X.npy")
        assert fnn_X.dtype == np.float32 and lstm_X.dtype == np.float32
        assert np.array_equal(cnn_X, lstm_X)
        assert np.array_equal(fnn_X[2:], lstm_X[:, -1, :])


def test_enricher_and_risk_scoring():
    enricher = ThreatIntelEnricher()
    ev = {
        "timestamp": 100.0,
        "source_ip": "185.100.87.84",
        "details": {
            "hostName": "ip-10-100-1-26",
            "processName": "cat",
            "eventName": "openat",
            "userId": 0,
            "returnValue": -13,
            "args": [{"name": "pathname", "value": "/etc/shadow"}],
        },
    }
    enr = enricher.enrich(ev)
    assert enr["primary_technique"] == "T1552"
    assert enr["ioc_hit"] is True
    risk = compute_risk_score(ev, ml_probability=0.95, enrichment=enr, repeat_count=3)
    assert risk["severity"] == "CRITICAL" and risk["risk_score"] >= 85.0


def test_connectors_safeguards_and_idempotency():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "c.db"
        audit = AuditLogger(db_path=db)
        conn = ResponseConnectors(audit=audit, db_path=db, dry_run=True)
        alert = {"alert_id": "ALT-TEST0001", "host": "h1", "source_ip": "127.0.0.1", "pid": 1, "process_name": "systemd", "severity": "HIGH"}
        assert conn.execute("block_source_ip", alert, {})["status"] == "skipped_protected"
        assert conn.execute("terminate_process", alert, {})["status"] == "skipped_protected"
        alert["source_ip"] = "203.0.113.55"
        assert conn.execute("block_source_ip", alert, {})["status"] == "succeeded"
        assert conn.execute("block_source_ip", alert, {})["status"] == "already_applied"


def test_audit_chain_detects_tampering():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "a.db"
        audit = AuditLogger(db_path=db)
        audit.log("system", "EVT_1", "E1", {"k": 1})
        audit.log("system", "EVT_2", "E2", {"k": 2})
        assert audit.verify_integrity()["valid"] is True
        c = sqlite3.connect(str(db))
        c.execute("UPDATE audit_log SET payload_json = '{\"k\":999}' WHERE id = 1")
        c.commit()
        c.close()
        res = audit.verify_integrity()
        assert res["valid"] is False and res["broken_at_id"] == 1


def test_local_detector_train_and_predict():
    benign = [
        {"timestamp": float(i), "details": {"hostName": "h1", "eventName": "fstat", "processName": "systemd", "userId": 1000, "returnValue": 0, "mountNamespace": 4026531840, "processId": 500, "parentProcessId": 1, "argsNum": 1, "args": []}}
        for i in range(40)
    ]
    evil = [
        {"timestamp": float(100 + i), "details": {"hostName": "h1", "eventName": "openat", "processName": "cat", "userId": 0, "returnValue": -13, "mountNamespace": 4026532200, "processId": 2400, "parentProcessId": 1200, "argsNum": 2, "args": [{"name": "pathname", "value": "/etc/shadow"}]}}
        for i in range(10)
    ]
    X = extract_matrix(benign + evil)
    y = np.array([0] * 40 + [1] * 10, dtype=np.float32)
    det = LocalHybridDetector()
    det.fit(X, y, epochs=60, lr=0.05)
    probs = det.predict_components(X)["ensemble"]
    assert probs[40:].mean() > probs[:40].mean() + 0.3


def test_flask_api_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "api.db"
        pipe = AISOARPipeline(db_path=db, dry_run=True, allow_llm_network=False)
        client = create_app(pipeline=pipe).test_client()

        assert client.get("/").status_code == 200
        assert client.get("/api/v1/health").get_json()["status"] == "ok"
        assert len(client.get("/api/v1/playbooks").get_json()) == 3
        assert client.get("/api/v1/llm-benchmark").status_code == 200

        sim = client.post("/api/v1/simulate").get_json()
        assert sim["simulated"] == 3 and all(r["alerted"] for r in sim["results"])

        pending = client.get("/api/v1/approvals?status=PENDING").get_json()
        assert len(pending) >= 1
        aid = pending[0]["approval_id"]
        assert client.post(f"/api/v1/approvals/{aid}/decide", json={"approve": True, "actor": "analyst"}).get_json()["status"] == "APPROVED"
        assert client.post(f"/api/v1/approvals/{aid}/decide", json={"approve": False}).status_code == 404
        assert client.get("/api/v1/audit/verify").get_json()["valid"] is True

        # Verify reset clears operational tables while preserving audit trail
        assert client.post("/api/v1/reset").get_json()["ok"] is True
        assert client.get("/api/v1/metrics").get_json()["total_alerts"] == 0
        assert client.get("/api/v1/audit/verify").get_json()["valid"] is True
