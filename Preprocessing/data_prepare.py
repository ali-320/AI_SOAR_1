import argparse
import json
import os

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm


def load_json_data(file_path):
    """Load standardized or profiled JSON data."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_labels(data, target="evil"):
    """Extract binary labels according to target mode: 'evil', 'sus', or 'sus_or_evil'."""
    labels = np.zeros(len(data), dtype=np.uint8)
    for i, entry in enumerate(data):
        details = entry.get("details", {})
        is_evil = bool(details.get("evil", False))
        is_sus = bool(details.get("sus", False))
        if target == "evil":
            labels[i] = 1 if is_evil else 0
        elif target == "sus":
            labels[i] = 1 if is_sus else 0
        elif target == "sus_or_evil":
            labels[i] = 1 if (is_sus or is_evil) else 0
        else:
            raise ValueError(f"Unsupported target mode: {target}")
    return labels


def sort_aligned(data, vectors):
    """Sort events and corresponding feature vectors once by timestamp (stable)."""
    timestamps = np.array([float(entry.get("timestamp", 0.0)) for entry in data], dtype=np.float64)
    order = np.argsort(timestamps, kind="mergesort")
    if np.all(order == np.arange(len(data))):
        return data, vectors.astype(np.float32, copy=False)
    sorted_data = [data[idx] for idx in order]
    sorted_vectors = vectors[order].astype(np.float32, copy=False)
    return sorted_data, sorted_vectors


def append_profile_onehot(vectors, data, n_clusters):
    """Optionally concatenate one-hot K-Means cluster profile features (fit on train only)."""
    profiles = np.array([int(entry.get("profile", 0)) for entry in data], dtype=np.int32)
    profiles = np.clip(profiles, 0, n_clusters - 1)
    onehot = np.zeros((len(data), n_clusters), dtype=np.float32)
    onehot[np.arange(len(data)), profiles] = 1.0
    return np.hstack((vectors.astype(np.float32, copy=False), onehot))


def write_sequence_memmap(vectors, labels, output_prefix, sequence_length=10, chunk_mb=16):
    """Vectorized chunked writer creating float32 (N-seq+1, seq, F) windows aligned to window end."""
    os.makedirs(os.path.dirname(os.path.abspath(output_prefix)), exist_ok=True)
    n_events, feat_dim = vectors.shape
    total_sequences = n_events - sequence_length + 1
    if total_sequences <= 0:
        raise ValueError(
            f"Not enough events ({n_events}) to build sequences of length {sequence_length}."
        )

    bytes_per_seq = sequence_length * feat_dim * 4  # float32
    seqs_per_chunk = max(1, (chunk_mb * 1024 * 1024) // max(1, bytes_per_seq))

    X_mmap = open_memmap(
        f"{output_prefix}_X.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_sequences, sequence_length, feat_dim),
    )
    y_out = labels[sequence_length - 1 :].astype(np.uint8)
    np.save(f"{output_prefix}_y.npy", y_out)

    # Zero-copy sliding window view over source array, copied in bounded chunks
    windows = np.lib.stride_tricks.sliding_window_view(vectors, window_shape=sequence_length, axis=0)
    # sliding_window_view yields (total_sequences, feat_dim, sequence_length) -> transpose to (N, seq, F)
    windows = np.transpose(windows, (0, 2, 1))

    for start in tqdm(range(0, total_sequences, seqs_per_chunk), desc=f"Writing {output_prefix}"):
        end = min(start + seqs_per_chunk, total_sequences)
        X_mmap[start:end] = windows[start:end]

    X_mmap.flush()
    del X_mmap
    return total_sequences, int(y_out.sum())


def prepare_all_splits(
    vec_dir="./Preprocessing/Vectorized_tfidf",
    profile_dir="./Preprocessing/Profiled",
    dl_dir="./Preprocessing/DL_Data",
    sequence_length=10,
    target="evil",
    include_profile=False,
    n_clusters=5,
    chunk_mb=16,
):
    splits = [
        ("train", "standardized_training_data.json"),
        ("val", "standardized_validation_data.json"),
        ("test", "standardized_testing_data.json"),
    ]

    meta = {
        "sequence_length": sequence_length,
        "align_offset": sequence_length - 1,
        "target": target,
        "include_profile": include_profile,
        "dtype": "float32",
        "splits": {},
    }

    for sub in ("FNN", "CNN", "LSTM"):
        os.makedirs(os.path.join(dl_dir, sub), exist_ok=True)

    for split_name, fallback_json in splits:
        vec_path = os.path.join(vec_dir, f"event_vectors_{split_name}.npy")
        if not os.path.exists(vec_path):
            print(f"[!] Missing vectors for {split_name}: {vec_path}, skipping.")
            continue

        # Prefer profiled JSON (if requested), then sorted JSON from TF-IDF.py, then standardized JSON
        candidates = []
        if include_profile:
            candidates.append(os.path.join(profile_dir, f"event_profiles_{split_name}.json"))
        candidates.append(os.path.join(vec_dir, f"sorted_{split_name}.json"))
        candidates.append(os.path.join("./Preprocessing", fallback_json))
        json_path = next((p for p in candidates if os.path.exists(p)), None)
        if json_path is None:
            print(f"[!] Missing JSON metadata for {split_name}, skipping.")
            continue

        print(f"\n[*] Preparing split '{split_name}' from {json_path} + {vec_path}")
        raw_data = load_json_data(json_path)
        raw_vecs = np.load(vec_path)
        if len(raw_data) != len(raw_vecs):
            raise ValueError(
                f"Length mismatch in {split_name}: JSON={len(raw_data)} vs vectors={len(raw_vecs)}"
            )

        data, vectors = sort_aligned(raw_data, raw_vecs)
        if include_profile and "profile" in data[0]:
            vectors = append_profile_onehot(vectors, data, n_clusters=n_clusters)

        labels = extract_labels(data, target=target)
        # Also save 'evil' ground-truth separately so models trained on 'sus'/'sus_or_evil'
        # can still be evaluated directly against 'evil'!
        evil_labels = extract_labels(data, target="evil")

        # 1) FNN (sorted identically to CNN & LSTM!)
        fnn_prefix = os.path.join(dl_dir, "FNN", f"fnn_{split_name}")
        np.save(f"{fnn_prefix}_X.npy", vectors.astype(np.float32, copy=False))
        np.save(f"{fnn_prefix}_y.npy", labels)
        np.save(f"{fnn_prefix}_evil.npy", evil_labels)

        # 2) CNN & 3) LSTM share the EXACT SAME chronological window format
        #    Save once to LSTM/ and create matching CNN/ files (or symlink/copy via hardlink if possible)
        lstm_prefix = os.path.join(dl_dir, "LSTM", f"lstm_{split_name}")
        n_seq, pos_seq = write_sequence_memmap(
            vectors, labels, lstm_prefix, sequence_length=sequence_length, chunk_mb=chunk_mb
        )
        np.save(f"{lstm_prefix}_evil.npy", evil_labels[sequence_length - 1 :])

        # Reuse the exact same sequence file for CNN without duplicating gigabytes on disk
        cnn_prefix = os.path.join(dl_dir, "CNN", f"cnn_{split_name}")
        for suffix in ("_X.npy", "_y.npy", "_evil.npy"):
            src = os.path.abspath(f"{lstm_prefix}{suffix}")
            dst = os.path.abspath(f"{cnn_prefix}{suffix}")
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)
            except OSError:
                # Fallback if filesystem does not support hardlinks
                with open(src, "rb") as sf, open(dst, "wb") as df:
                    while True:
                        buf = sf.read(16 * 1024 * 1024)
                        if not buf:
                            break
                        df.write(buf)

        pos_count = int(labels.sum())
        evil_count = int(evil_labels.sum())
        meta["feature_dim"] = int(vectors.shape[1])
        meta["splits"][split_name] = {
            "num_events": int(len(labels)),
            "num_sequences": int(n_seq),
            "target_positive": pos_count,
            "target_positive_rate": round(pos_count / max(1, len(labels)), 6),
            "evil_positive": evil_count,
            "evil_positive_rate": round(evil_count / max(1, len(evil_labels)), 6),
            "seq_target_positive": pos_seq,
        }
        print(
            f"[+] {split_name}: events={len(labels)}, seqs={n_seq}, dim={vectors.shape[1]}, "
            f"{target}_pos={pos_count} ({100*pos_count/max(1, len(labels)):.2f}%), "
            f"evil_pos={evil_count} ({100*evil_count/max(1, len(evil_labels)):.2f}%)"
        )

    meta_path = os.path.join(dl_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[+] Data preparation complete. Metadata saved to {meta_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare aligned, float32, timestamp-ordered datasets for FNN, CNN, LSTM, and Autoencoder."
    )
    parser.add_argument("--vec-dir", default="./Preprocessing/Vectorized_tfidf")
    parser.add_argument("--profile-dir", default="./Preprocessing/Profiled")
    parser.add_argument("--dl-dir", default="./Preprocessing/DL_Data")
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--target", choices=["evil", "sus", "sus_or_evil"], default="evil")
    parser.add_argument("--include-profile", action="store_true")
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument("--chunk-mb", type=int, default=16)
    args = parser.parse_args()

    prepare_all_splits(
        vec_dir=args.vec_dir,
        profile_dir=args.profile_dir,
        dl_dir=args.dl_dir,
        sequence_length=args.seq_len,
        target=args.target,
        include_profile=args.include_profile,
        n_clusters=args.n_clusters,
        chunk_mb=args.chunk_mb,
    )


if __name__ == "__main__":
    main()
