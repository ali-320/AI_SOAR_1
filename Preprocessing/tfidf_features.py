"""TF-IDF + numeric feature extraction.

Renamed from ``TF-IDF.py``: a module name with a hyphen cannot be imported, and
the fitted ``TfidfVectorizer``/``MinMaxScaler`` used to live in module globals,
so scoring a new batch silently refitted them. The fitted objects are now owned
by :class:`FeaturePipeline` and persisted with joblib.
"""
import json
import os
from typing import Iterable, Mapping, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

DEFAULT_MAX_FEATURES = 500
DEFAULT_ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
ARTIFACT_FILENAME = "feature_pipeline.joblib"


def load_standardized_data(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def _arg_pairs(args):
    """Normalize BETH ``args`` into (name, value) pairs.

    BETH stores either a list of ``{"name": .., "value": ..}`` dicts or a single
    dict whose values are lists. The old code assumed the first form and crashed
    or produced empty strings on the second.
    """
    if isinstance(args, Mapping):
        values = {k: v for k, v in args.items()}
        lengths = [len(v) for v in values.values() if isinstance(v, list)]
        if lengths:
            return [
                (name, values[name][i] if isinstance(values[name], list) and i < len(values[name]) else values[name])
                for name in values
                for i in range(max(lengths))
            ]
        return list(values.items())
    if isinstance(args, (list, tuple)):
        pairs = []
        for item in args:
            if isinstance(item, Mapping):
                pairs.append((item.get("name", ""), item.get("value", "")))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((item[0], item[1]))
            else:
                pairs.append((str(item), ""))
        return pairs
    return []


def entry_text(entry):
    details = entry.get("details", {})
    text = f"{entry.get('threat_type', '')} {details.get('eventName', '')} {details.get('processName', '')}"
    args_text = " ".join(f"{name} {value}" for name, value in _arg_pairs(details.get("args")))
    return f"{text} {args_text}".strip()


def extract_textual_features(data: Iterable[Mapping]) -> list:
    return [entry_text(entry) for entry in data]


def _as_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def extract_numerical_features(data: Iterable[Mapping]) -> np.ndarray:
    features = []
    for entry in data:
        details = entry.get("details", {})
        features.append([_as_int(details.get("argsNum")), _as_int(details.get("returnValue"))])
    return np.array(features, dtype="float64").reshape(-1, 2)


class FeaturePipeline:
    """Fitted TF-IDF + scaler pair that can be saved, loaded and reused."""

    def __init__(self, max_features=DEFAULT_MAX_FEATURES, vectorizer=None, scaler=None):
        self.max_features = max_features
        self.vectorizer = vectorizer
        self.scaler = scaler

    @property
    def is_fitted(self):
        return self.vectorizer is not None and self.scaler is not None

    @property
    def text_width(self):
        if not self.is_fitted:
            raise RuntimeError("FeaturePipeline is not fitted")
        return len(self.vectorizer.get_feature_names_out())

    @property
    def feature_width(self):
        return self.text_width + 2

    def fit(self, data: Sequence[Mapping], vocabulary=None):
        documents = extract_textual_features(data)
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words="english",
            lowercase=True,
            vocabulary=vocabulary,
        )
        self.vectorizer.fit(documents)
        self.scaler = MinMaxScaler()
        self.scaler.fit(extract_numerical_features(data))
        return self

    def transform(self, data: Sequence[Mapping]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(
                "FeaturePipeline is not fitted. Load the training artifacts with "
                "FeaturePipeline.load(<dir>) instead of transforming a new batch."
            )
        tfidf = self.vectorizer.transform(extract_textual_features(data)).toarray()
        numeric = self.scaler.transform(extract_numerical_features(data))
        return np.hstack((tfidf, numeric))

    def fit_transform(self, data, vocabulary=None):
        return self.fit(data, vocabulary=vocabulary).transform(data)

    def save(self, directory=DEFAULT_ARTIFACT_DIR):
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted FeaturePipeline")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, ARTIFACT_FILENAME)
        joblib.dump(self, path)
        feature_names_path = os.path.join(os.path.dirname(directory) or ".", "Vectorized_tfidf", "tfidf_feature_names.txt")
        os.makedirs(os.path.dirname(feature_names_path), exist_ok=True)
        with open(feature_names_path, "w") as f:
            f.write("\n".join(self.vectorizer.get_feature_names_out()))
        return path

    @classmethod
    def load(cls, directory=DEFAULT_ARTIFACT_DIR):
        path = os.path.join(directory, ARTIFACT_FILENAME)
        pipeline = joblib.load(path)
        if not isinstance(pipeline, cls):
            raise TypeError(f"{path} does not contain a FeaturePipeline")
        return pipeline


def apply_tfidf(documents, vectorizer=None, fit_vectorizer=False, max_features=DEFAULT_MAX_FEATURES):
    """Compatibility helper: fit (when asked) or transform, never silently refit."""
    if fit_vectorizer:
        if vectorizer is not None:
            raise RuntimeError("Refusing to fit a vectorizer that is already fitted")
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", lowercase=True)
        return vectorizer.fit_transform(documents).toarray(), vectorizer
    if vectorizer is None:
        raise RuntimeError("No fitted vectorizer supplied; train or load one first")
    return vectorizer.transform(documents).toarray(), vectorizer


def normalize_numerical_features(numerical_features, scaler=None, fit_scaler=False):
    if fit_scaler:
        if scaler is not None:
            raise RuntimeError("Refusing to fit a scaler that is already fitted")
        scaler = MinMaxScaler()
        return scaler.fit_transform(numerical_features), scaler
    if scaler is None:
        raise RuntimeError("No fitted scaler supplied; train or load one first")
    return scaler.transform(numerical_features), scaler


def combine_features(tfidf_array, normalized_numerical_features):
    return np.hstack((tfidf_array, normalized_numerical_features))


def process_data(input_file, output_file, is_training=False, artifacts_dir=DEFAULT_ARTIFACT_DIR):
    """Batch driver used by the old CLI. Fits on training data, loads otherwise."""
    data = load_standardized_data(input_file)
    if is_training:
        pipeline = FeaturePipeline().fit(data)
        pipeline.save(artifacts_dir)
    else:
        pipeline = FeaturePipeline.load(artifacts_dir)
    event_vectors = pipeline.transform(data)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    np.save(output_file, event_vectors)
    print(f"Event vectors {event_vectors.shape} saved to {output_file}")
    return event_vectors


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Preprocessing")
    process_data(os.path.join(base, "standardized_training_data.json"),
                 os.path.join(base, "Vectorized_tfidf", "event_vectors_train.npy"), is_training=True)
    process_data(os.path.join(base, "standardized_testing_data.json"),
                 os.path.join(base, "Vectorized_tfidf", "event_vectors_test.npy"))
    process_data(os.path.join(base, "standardized_validation_data.json"),
                 os.path.join(base, "Vectorized_tfidf", "event_vectors_val.npy"))
