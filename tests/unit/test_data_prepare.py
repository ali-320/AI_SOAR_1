import numpy as np
import pytest

from Preprocessing.data_prepare import (
    build_sequences,
    group_indices,
    prepare_cnn_data,
    prepare_fnn_data,
    prepare_lstm_data_mmap,
)


def test_groups_are_per_host_and_process(beth_entries):
    groups = group_indices(beth_entries)
    assert set(groups) == {("ip-10-100-1-26", "1001"), ("ip-10-100-1-27", "1002")}
    assert len(groups[("ip-10-100-1-26", "1001")]) == 12


def test_sequence_count_matches_group_sizes(beth_entries, feature_pipeline):
    vectors = feature_pipeline.transform(beth_entries)
    X, y = build_sequences(beth_entries, vectors, sequence_length=10)
    # 12 events in process 1001 -> 3 windows; 8 in process 1002 -> 0 windows.
    assert len(X) == 3
    assert len(y) == 3
    assert X.shape[1:] == (10, feature_pipeline.feature_width)
    assert X.ndim == 3


def test_sequences_never_span_processes(beth_entries):
    # One-hot vectors let each row of a window be traced back to its event index.
    vectors = np.eye(len(beth_entries))
    groups = group_indices(beth_entries)
    host_process = {index: key for key, indices in groups.items() for index in indices}

    X, _ = build_sequences(beth_entries, vectors, sequence_length=10)
    assert len(X) == 3
    for window in X:
        indices = [int(np.argmax(row)) for row in window]
        keys = {host_process[index] for index in indices}
        assert len(keys) == 1, f"window spans processes: {keys}"
        assert keys == {("ip-10-100-1-26", "1001")}


def test_labels_align_with_sequences(beth_entries, feature_pipeline):
    vectors = feature_pipeline.transform(beth_entries)
    X, y = build_sequences(beth_entries, vectors, sequence_length=10)
    assert len(X) == len(y)


def test_fnn_data_is_two_dimensional(beth_entries, tmp_path, feature_pipeline):
    vector_file = tmp_path / "vectors.npy"
    np.save(vector_file, feature_pipeline.transform(beth_entries))
    X, y = prepare_fnn_data(beth_entries, str(vector_file))
    assert X.ndim == 2
    assert len(X) == len(y) == len(beth_entries)


def test_length_mismatch_is_rejected(beth_entries, tmp_path, feature_pipeline):
    vector_file = tmp_path / "short.npy"
    np.save(vector_file, feature_pipeline.transform(beth_entries)[:5])
    with pytest.raises(ValueError):
        prepare_fnn_data(beth_entries, str(vector_file))


def test_cnn_and_lstm_agree_on_length(beth_entries, tmp_path, feature_pipeline):
    vector_file = tmp_path / "vectors.npy"
    np.save(vector_file, feature_pipeline.transform(beth_entries))

    X_cnn, _ = prepare_cnn_data(beth_entries, str(vector_file))
    X_lstm, y_lstm = prepare_lstm_data_mmap(beth_entries, str(vector_file), str(tmp_path / "lstm"))
    assert len(X_cnn) == len(X_lstm) == len(y_lstm)


def test_timestamp_sort_handles_iso_strings(feature_pipeline):
    entries = [
        {"timestamp": "1970-01-01T00:00:02+00:00", "details": {"hostName": "h", "processId": "1", "evil": False}},
        {"timestamp": "1970-01-01T00:00:01+00:00", "details": {"hostName": "h", "processId": "1", "evil": False}},
    ]
    vectors = np.zeros((2, 3))
    X, _ = build_sequences(entries, vectors, sequence_length=2)
    assert len(X) == 1
