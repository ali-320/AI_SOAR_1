"""Fit and persist the feature pipeline used by the analyzer.

Two modes:

``--from-standardized <json>``
    The real thing: fit TF-IDF + MinMaxScaler on the standardized BETH training
    data. Use this whenever ``Preprocessing/archive/`` is populated.

``--from-vocabulary``
    Fallback for a checkout without the (gitignored) BETH CSVs. It rebuilds a
    vectorizer over exactly the 500 tokens the shipped models were trained on
    (``Preprocessing/Vectorized_tfidf/tfidf_feature_names.txt``) and a scaler
    over plausible numeric ranges, so the analyzer can produce 502-wide vectors
    and run end to end. Scores produced with fallback artifacts are *not*
    meaningful — the idf weights and scaler bounds are placeholders. The run
    manifest records which mode was used.
"""
import argparse
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from Preprocessing.event_profiler import fit_profile_model, save_profile_model
from Preprocessing.tfidf_features import FeaturePipeline

from . import config

VOCABULARY_PATH = os.path.join(config.VECTORIZED_DIR, "tfidf_feature_names.txt")
EXPECTED_FEATURE_WIDTH = 502


def load_vocabulary(path=VOCABULARY_PATH):
    with open(path) as f:
        tokens = [line.strip() for line in f if line.strip()]
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"{path} contains duplicate tokens")
    return tokens


def model_feature_width(models_dir=config.MODELS_DIR):
    """Read the FNN input width from the .h5 file without importing TensorFlow."""
    import h5py

    path = os.path.join(models_dir, "fnn_model.h5")
    with h5py.File(path, "r") as f:
        model_config = json.loads(f.attrs["model_config"])
    layers = model_config["config"]["layers"]
    batch_shape = layers[0]["config"].get("batch_shape") or layers[0]["config"].get("batch_input_shape")
    return int(batch_shape[-1]) if batch_shape else None


def build_from_standardized(standardized_path, artifact_dir=config.FEATURE_ARTIFACT_DIR,
                            max_features=500, profile_model_path=None):
    with open(standardized_path) as f:
        data = json.load(f)
    if not data:
        raise ValueError(f"{standardized_path} is empty")
    pipeline = FeaturePipeline(max_features=max_features).fit(data)
    return _save(pipeline, artifact_dir, "standardized", pipeline.transform(data),
                 profile_model_path=profile_model_path)


def build_from_vocabulary(vocabulary=None, artifact_dir=config.FEATURE_ARTIFACT_DIR,
                          profile_model_path=None):
    vocabulary = vocabulary or load_vocabulary()
    # Documents that contain every token, so the fitted idf is defined for all of
    # them and the column order matches the trained models.
    corpus = [" ".join(vocabulary[i:i + 25]) for i in range(0, len(vocabulary), 25)]
    vectorizer = TfidfVectorizer(vocabulary=vocabulary, lowercase=True)
    vectorizer.fit(corpus)
    scaler = MinMaxScaler().fit(np.array([[0.0, 0.0], [10.0, 255.0]]))
    pipeline = FeaturePipeline(max_features=len(vocabulary), vectorizer=vectorizer, scaler=scaler)

    text_vectors = vectorizer.transform(corpus).toarray()
    numeric_vectors = scaler.transform(np.zeros((len(corpus), 2)))
    training_vectors = np.hstack((text_vectors, numeric_vectors))
    return _save(pipeline, artifact_dir, "vocabulary_fallback", training_vectors,
                 profile_model_path=profile_model_path)


def _save(pipeline, artifact_dir, source, training_vectors, profile_model_path=None):
    width = pipeline.feature_width
    expected = model_feature_width()
    if expected is not None and width != expected:
        raise ValueError(
            f"Feature width {width} does not match the trained models' expected {expected}. "
            "Refit artifacts on the training data the models were trained with."
        )
    path = pipeline.save(artifact_dir)

    model = fit_profile_model(training_vectors)
    save_profile_model(model, profile_model_path or config.PROFILE_MODEL_PATH)

    meta = {
        "source": source,
        "feature_width": width,
        "text_features": pipeline.text_width,
        "max_features": pipeline.max_features,
        "n_training_vectors": int(len(training_vectors)),
        "n_profiles": int(model.n_clusters),
        "scores_trustworthy": source == "standardized",
    }
    with open(os.path.join(artifact_dir, "artifacts.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return path, meta


def load_artifacts(artifact_dir=config.FEATURE_ARTIFACT_DIR):
    pipeline = FeaturePipeline.load(artifact_dir)
    meta_path = os.path.join(artifact_dir, "artifacts.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return pipeline, meta


def main():
    parser = argparse.ArgumentParser(description="Build persisted feature/profile artifacts.")
    parser.add_argument("--from-standardized", help="Path to standardized_training_data.json")
    parser.add_argument("--from-vocabulary", action="store_true",
                        help="Rebuild from the shipped 500-token vocabulary (placeholder idf/scaler)")
    args = parser.parse_args()

    if args.from_standardized:
        path, meta = build_from_standardized(args.from_standardized)
    elif args.from_vocabulary:
        path, meta = build_from_vocabulary()
    else:
        parser.error("choose --from-standardized or --from-vocabulary")
    print(f"Artifacts written to {config.FEATURE_ARTIFACT_DIR}: {meta}")


if __name__ == "__main__":
    main()
