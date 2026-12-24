"""Score events with the frozen FNN/CNN/LSTM ensemble and write `alerts`.

The feature pipeline is loaded from disk — never refitted here. Sequences are
built per (host, process) with left edge-padding so every event gets a verdict
even when its process has fewer than 10 events; the CNN/LSTM were trained on
real windows, so short processes carry that caveat.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np

from Preprocessing.data_prepare import group_indices
from Preprocessing.event_profiler import load_profile_model

from . import config, es as es_helpers
from .artifacts import load_artifacts


class Analyzer:
    def __init__(self, feature_pipeline, profile_model, models, threshold=None,
                 sequence_length=None, verdict_positive=None, verdict_negative=None):
        self.feature_pipeline = feature_pipeline
        self.profile_model = profile_model
        self.models = models
        self.threshold = config.ALERT_THRESHOLD if threshold is None else threshold
        self.sequence_length = sequence_length or config.SEQUENCE_LENGTH
        self.verdict_positive = verdict_positive or config.ALERT_VERDICT_POSITIVE
        self.verdict_negative = verdict_negative or config.ALERT_VERDICT_NEGATIVE

    @classmethod
    def load(cls, artifacts_dir=config.FEATURE_ARTIFACT_DIR, models_dir=config.MODELS_DIR, **kwargs):
        from tensorflow.keras.models import load_model

        feature_pipeline, meta = load_artifacts(artifacts_dir)
        profile_model = load_profile_model(config.PROFILE_MODEL_PATH)
        models = {
            name: load_model(os.path.join(models_dir, f"{name}_model.h5"), compile=False)
            for name in ("fnn", "cnn", "lstm")
        }
        analyzer = cls(feature_pipeline, profile_model, models, **kwargs)
        analyzer.artifacts_meta = meta
        return analyzer

    def windows_for(self, events, vectors):
        """Return an (n_events, sequence_length, features) array of edge-padded windows."""
        X = np.zeros((len(events), self.sequence_length, vectors.shape[1]), dtype="float64")
        for indices in group_indices(events, self.sequence_length).values():
            ordered = np.asarray(indices)
            padded = np.concatenate([np.repeat(ordered[:1], self.sequence_length - 1), ordered])
            for position, event_index in enumerate(ordered):
                window = padded[position:position + self.sequence_length]
                X[event_index] = vectors[window]
        return X

    def score(self, events):
        if not events:
            return []
        vectors = self.feature_pipeline.transform(events)
        X_windows = self.windows_for(events, vectors)

        pred_fnn = np.asarray(self.models["fnn"].predict(vectors, verbose=0)).reshape(-1)
        pred_cnn = np.asarray(self.models["cnn"].predict(X_windows, verbose=0)).reshape(-1)
        pred_lstm = np.asarray(self.models["lstm"].predict(X_windows, verbose=0)).reshape(-1)
        ensemble = (pred_fnn + pred_cnn + pred_lstm) / 3.0
        profiles = self.profile_model.predict(vectors)

        now = datetime.now(timezone.utc).isoformat()
        alerts = []
        for index, event in enumerate(events):
            details = event.get("details", {})
            score = float(ensemble[index])
            alerts.append({
                "schema_version": config.SCHEMA_VERSION,
                "event_id": event["event_id"],
                "timestamp": event["timestamp"],
                "analyzed_at": now,
                "source_ip": event["source_ip"],
                "threat_type": event["threat_type"],
                "event_name": details.get("eventName", ""),
                "process_name": details.get("processName", ""),
                "score": score,
                "threshold": float(self.threshold),
                "verdict": self.verdict_positive if score >= self.threshold else self.verdict_negative,
                "profile": int(profiles[index]),
                "scores": {
                    "fnn": float(pred_fnn[index]),
                    "cnn": float(pred_cnn[index]),
                    "lstm": float(pred_lstm[index]),
                    "ensemble": score,
                },
                "ground_truth_evil": bool(details.get("evil", False)),
                "ground_truth_sus": bool(details.get("sus", False)),
            })
        return alerts


def fetch_events(es, index=None, limit=10000, batch=1000):
    """Read events with search_after (stable, no scroll context to expire)."""
    index = index or config.EVENTS_INDEX
    if not es.indices.exists(index=index):
        return []
    events, search_after = [], None
    while len(events) < limit:
        body = {
            "size": min(batch, limit - len(events)),
            "query": {"match_all": {}},
            "sort": [{"timestamp": "asc"}, {"event_id": "asc"}],
        }
        if search_after:
            body["search_after"] = search_after
        response = es.search(index=index, **body)
        hits = response["hits"]["hits"]
        if not hits:
            break
        events.extend(hit["_source"] for hit in hits)
        search_after = hits[-1]["sort"]
        if len(hits) < body["size"]:
            break
    return events


def write_alerts(alerts, es=None, index=None):
    es = es or es_helpers.get_client()
    index = index or config.ALERTS_INDEX
    success, errors = es_helpers.bulk_index(es, index, alerts, id_field="event_id")
    es.indices.refresh(index=index)
    if errors:
        raise RuntimeError(f"{len(errors)} alerts failed to index, first: {errors[0]}")
    return {"written": success, "errors": 0, "index": index}


def analyze(events=None, analyzer=None, es=None, index=None):
    analyzer = analyzer or Analyzer.load()
    if events is None:
        events = fetch_events(es or es_helpers.get_client())
    alerts = analyzer.score(events)
    return write_alerts(alerts, es=es, index=index), alerts


def main():
    parser = argparse.ArgumentParser(description="Score events into alerts.")
    parser.add_argument("--artifacts-dir", default=config.FEATURE_ARTIFACT_DIR)
    parser.add_argument("--events-index", default=config.EVENTS_INDEX)
    parser.add_argument("--alerts-index", default=config.ALERTS_INDEX)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()

    client = es_helpers.get_client()
    analyzer = Analyzer.load(args.artifacts_dir)
    events = fetch_events(client, args.events_index, limit=args.limit)
    summary, _ = analyze(events, analyzer=analyzer, es=client, index=args.alerts_index)
    print(json.dumps({**summary, "events": len(events)}))


if __name__ == "__main__":
    main()
