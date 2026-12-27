import argparse
import json
import os

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans


def load_event_vectors(file_path):
    """Load event vectors from a NumPy file."""
    return np.load(file_path)


def load_standardized_data(file_path):
    """Load the standardized JSON data."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def fit_kmeans(event_vectors, n_clusters=5, random_state=42, batch_size=4096):
    """Fit MiniBatchKMeans on TRAINING event vectors only (prevents data leakage)."""
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        batch_size=min(batch_size, max(1, len(event_vectors))),
        n_init=10,
    )
    kmeans.fit(event_vectors)
    return kmeans


def save_event_profiles(standardized_data, clusters, output_file):
    """Attach cluster profile IDs to standardized JSON records and save."""
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    for i, entry in enumerate(standardized_data):
        entry["profile"] = int(clusters[i])
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(standardized_data, f)


def profile_splits(
    vec_dir="./Preprocessing/Vectorized_tfidf",
    out_dir="./Preprocessing/Profiled",
    n_clusters=5,
    random_state=42,
):
    os.makedirs(out_dir, exist_ok=True)
    artifacts_dir = os.path.join(vec_dir, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    train_vec = load_event_vectors(os.path.join(vec_dir, "event_vectors_train.npy"))
    train_json = os.path.join(vec_dir, "sorted_train.json")
    if not os.path.exists(train_json):
        train_json = "./Preprocessing/standardized_training_data.json"
    train_data = load_standardized_data(train_json)

    print(f"[*] Fitting MiniBatchKMeans (k={n_clusters}) on training vectors {train_vec.shape}...")
    kmeans = fit_kmeans(train_vec, n_clusters=n_clusters, random_state=random_state)
    joblib.dump(kmeans, os.path.join(artifacts_dir, "kmeans_profiler.joblib"))

    train_clusters = kmeans.predict(train_vec)
    np.save(os.path.join(out_dir, "profiles_train.npy"), train_clusters.astype(np.int32))
    save_event_profiles(train_data, train_clusters, os.path.join(out_dir, "event_profiles_train.json"))
    print(f"[+] Saved train profiles & model -> {artifacts_dir}/kmeans_profiler.joblib")

    # Apply the SAME train-fitted model to validation and test splits (no refitting!)
    for split_name, fallback_name in [
        ("val", "standardized_validation_data.json"),
        ("test", "standardized_testing_data.json"),
    ]:
        vec_path = os.path.join(vec_dir, f"event_vectors_{split_name}.npy")
        json_path = os.path.join(vec_dir, f"sorted_{split_name}.json")
        if not os.path.exists(json_path):
            json_path = os.path.join("./Preprocessing", fallback_name)
        if not os.path.exists(vec_path) or not os.path.exists(json_path):
            print(f"[!] Skipping missing {split_name} split.")
            continue
        vec = load_event_vectors(vec_path)
        data = load_standardized_data(json_path)
        clusters = kmeans.predict(vec)
        np.save(os.path.join(out_dir, f"profiles_{split_name}.npy"), clusters.astype(np.int32))
        save_event_profiles(data, clusters, os.path.join(out_dir, f"event_profiles_{split_name}.json"))
        print(f"[+] Predicted {split_name} profiles using train-fitted KMeans ({len(clusters)} events)")


def main():
    parser = argparse.ArgumentParser(description="Leak-free event profiling with train-fitted KMeans.")
    parser.add_argument("--vec-dir", default="./Preprocessing/Vectorized_tfidf")
    parser.add_argument("--out-dir", default="./Preprocessing/Profiled")
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    profile_splits(
        vec_dir=args.vec_dir,
        out_dir=args.out_dir,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
