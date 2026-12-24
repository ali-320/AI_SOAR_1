"""Turn profiled + vectorized events into model input batches.

Defects fixed here:
* CNN and LSTM used different slicing, so their row counts differed by 9 and the
  ensemble could not average them.
* Windows were cut across unrelated hosts/processes, so a "sequence" could jump
  from one program to another.
* ``float(timestamp)`` raised on any non-numeric timestamp.
* Output directories were assumed to exist.
"""
import json
import os
from datetime import datetime

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

SEQUENCE_LENGTH = 10
DL_DATA_DIR = os.path.join(os.path.dirname(__file__), "DL_Data")


def load_event_profiles(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def load_event_vectors(file_path):
    return np.load(file_path)


def _timestamp_key(value):
    """Sort key that works for BETH's seconds-since-start and ISO timestamps."""
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        return (1, datetime.fromisoformat(str(value)).timestamp())
    except (TypeError, ValueError):
        return (2, 0.0)


def group_indices(data, sequence_length=SEQUENCE_LENGTH):
    """Indices grouped by (hostName, processId), ordered by timestamp.

    Sequences must never span two processes: a window that mixes ``bash`` and
    ``sshd`` describes nothing real.
    """
    groups = {}
    for index, entry in enumerate(data):
        details = entry.get("details", {})
        key = (details.get("hostName", "unknown"), details.get("processId", "unknown"))
        groups.setdefault(key, []).append(index)

    for indices in groups.values():
        indices.sort(key=lambda i: (_timestamp_key(data[i].get("timestamp", 0)), i))

    return groups


def build_sequences(data, event_vectors, sequence_length=SEQUENCE_LENGTH):
    """Return (X, y) windows that stay inside one host/process pair."""
    if len(data) != len(event_vectors):
        raise ValueError(f"{len(data)} entries but {len(event_vectors)} vectors")

    sequences, labels = [], []
    for indices in group_indices(data, sequence_length).values():
        for start in range(0, len(indices) - sequence_length + 1):
            window = indices[start:start + sequence_length]
            sequences.append(event_vectors[window])
            labels.append(bool(data[window[-1]].get("details", {}).get("evil", False)))

    if sequences:
        return np.asarray(sequences, dtype="float64"), np.asarray(labels, dtype="bool")
    feature_dim = event_vectors.shape[1] if len(event_vectors) else 0
    return np.empty((0, sequence_length, feature_dim)), np.empty((0,), dtype="bool")


def prepare_fnn_data(data, vector_file):
    event_vectors = load_event_vectors(vector_file)
    if len(data) != len(event_vectors):
        raise ValueError(f"{len(data)} entries but {len(event_vectors)} vectors in {vector_file}")
    labels = np.array([bool(entry.get("details", {}).get("evil", False)) for entry in data], dtype="bool")
    return event_vectors, labels


def prepare_cnn_data(data, vector_file, sequence_length=SEQUENCE_LENGTH):
    return build_sequences(data, load_event_vectors(vector_file), sequence_length)


def prepare_lstm_data_mmap(data, vector_file, output_prefix, sequence_length=SEQUENCE_LENGTH, chunk_mb=2):
    """Write LSTM-sized sequences to memory-mapped .npy files.

    The training array was 28.5 GB in one allocation and could not be returned;
    writing straight into a memmap keeps peak memory flat.
    """
    X, y = build_sequences(data, load_event_vectors(vector_file), sequence_length)
    if len(X) == 0:
        raise ValueError(f"Not enough data in {vector_file} to form one {sequence_length}-event sequence")

    os.makedirs(os.path.dirname(os.path.abspath(output_prefix)), exist_ok=True)
    X_mmap = open_memmap(f"{output_prefix}_X.npy", mode="w+", dtype="float64", shape=X.shape)
    y_mmap = open_memmap(f"{output_prefix}_y.npy", mode="w+", dtype="bool", shape=y.shape)

    bytes_per_sequence = int(np.prod(X.shape[1:])) * 8
    sequences_per_chunk = max(1, (chunk_mb * 1024 * 1024) // bytes_per_sequence)
    for start in tqdm(range(0, len(X), sequences_per_chunk), desc=f"Writing {os.path.basename(output_prefix)}"):
        stop = min(start + sequences_per_chunk, len(X))
        X_mmap[start:stop] = X[start:stop]
        y_mmap[start:stop] = y[start:stop]

    X_mmap.flush()
    y_mmap.flush()
    print(f"Saved: {output_prefix}_X.npy {X.shape} and {output_prefix}_y.npy {y.shape}")
    return X_mmap, y_mmap


def save_data(X, y, prefix):
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    np.save(f"{prefix}_X.npy", X)
    np.save(f"{prefix}_y.npy", y)


def prepare_all(profiled_dir="./Preprocessing/Profiled",
                vector_dir="./Preprocessing/Vectorized_tfidf",
                output_dir=DL_DATA_DIR):
    splits = {"train": "training", "test": "testing", "val": "validation"}
    prepared = {}
    for split, split_name in splits.items():
        data = load_event_profiles(os.path.join(profiled_dir, f"event_profiles_{split}.json"))
        vector_file = os.path.join(vector_dir, f"event_vectors_{split}.npy")

        X_fnn, y_fnn = prepare_fnn_data(data, vector_file)
        save_data(X_fnn, y_fnn, os.path.join(output_dir, "FNN", f"fnn_{split}"))

        X_cnn, y_cnn = prepare_cnn_data(data, vector_file)
        save_data(X_cnn, y_cnn, os.path.join(output_dir, "CNN", f"cnn_{split}"))

        X_lstm, y_lstm = prepare_lstm_data_mmap(
            data, vector_file, os.path.join(output_dir, "LSTM", f"lstm_{split}")
        )
        assert len(X_cnn) == len(X_lstm) == len(y_lstm) == len(y_cnn)
        prepared[split] = (len(X_fnn), len(X_cnn))
        print(f"{split_name}: FNN {X_fnn.shape}, CNN/LSTM {X_cnn.shape}")
    return prepared


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prepare_all(
        profiled_dir=os.path.join(base, "Preprocessing", "Profiled"),
        vector_dir=os.path.join(base, "Preprocessing", "Vectorized_tfidf"),
        output_dir=os.path.join(base, "Preprocessing", "DL_Data"),
    )
    print("Data prepared for FNN, CNN, and LSTM for all datasets.")
