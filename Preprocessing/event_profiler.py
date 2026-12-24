"""KMeans event profiling.

Two things were wrong in the first version: KMeans was refit separately for
train/val/test (so "profile 3" meant three different clusters), and the fitted
model was thrown away, so new events could never be assigned a profile.

The profile is now written into each entry as ``profile`` (an integer cluster
label) and the fitted model is persisted. It is *metadata* for grouping alerts,
not a model input: the trained .h5 files expect 502 features and adding a 503rd
would require retraining.
"""
import json
import os
import warnings

import joblib
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_N_CLUSTERS = 5
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "artifacts", "kmeans_profiles.joblib")


def load_event_vectors(file_path):
    return np.load(file_path)


def load_standardized_data(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def fit_profile_model(event_vectors, n_clusters=DEFAULT_N_CLUSTERS, random_state=42):
    """Fit KMeans on training vectors, shrinking the cluster count when needed."""
    n_samples = len(event_vectors)
    if n_samples == 0:
        raise ValueError("Cannot fit profiles on an empty vector set")
    if n_clusters > n_samples:
        warnings.warn(
            f"n_clusters={n_clusters} > n_samples={n_samples}; using {n_samples} clusters"
        )
        n_clusters = n_samples
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(event_vectors)


def assign_profiles(event_vectors, model):
    return model.predict(event_vectors)


def save_profile_model(model, model_path=DEFAULT_MODEL_PATH):
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump(model, model_path)
    return model_path


def load_profile_model(model_path=DEFAULT_MODEL_PATH):
    return joblib.load(model_path)


def add_profile_labels(data, clusters):
    if len(data) != len(clusters):
        raise ValueError(f"{len(data)} entries but {len(clusters)} cluster labels")
    for entry, cluster in zip(data, clusters):
        entry["profile"] = int(cluster)
    return data


def save_event_profiles(data, clusters, output_file):
    add_profile_labels(data, clusters)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)
    return data


def profile_events(vector_file, standardized_file, output_file, model_path=DEFAULT_MODEL_PATH):
    """Assign profiles to one split using the persisted (training-fitted) model."""
    event_vectors = load_event_vectors(vector_file)
    standardized_data = load_standardized_data(standardized_file)
    if len(standardized_data) != len(event_vectors):
        raise ValueError(
            f"{standardized_file} has {len(standardized_data)} entries but "
            f"{vector_file} has {len(event_vectors)} vectors"
        )
    model = load_profile_model(model_path)
    clusters = assign_profiles(event_vectors, model)
    save_event_profiles(standardized_data, clusters, output_file)
    print(f"Event profiles saved to {output_file}")


if __name__ == "__main__":
    train_vectors = load_event_vectors("./Preprocessing/Vectorized_tfidf/event_vectors_train.npy")
    model = fit_profile_model(train_vectors)
    save_profile_model(model)
    for split in ("train", "test", "val"):
        profile_events(
            f"./Preprocessing/Vectorized_tfidf/event_vectors_{split}.npy",
            f"./Preprocessing/standardized_{'training' if split == 'train' else 'testing' if split == 'test' else 'validation'}_data.json",
            f"./Preprocessing/Profiled/event_profiles_{split}.json",
        )
