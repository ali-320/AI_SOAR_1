import numpy as np
import pytest

from Preprocessing.event_profiler import (
    add_profile_labels,
    assign_profiles,
    fit_profile_model,
    load_profile_model,
    save_profile_model,
)


@pytest.fixture
def vectors():
    rng = np.random.default_rng(0)
    return rng.normal(size=(30, 5))


def test_clusters_are_shrunk_for_small_inputs():
    with pytest.warns(UserWarning):
        model = fit_profile_model(np.zeros((3, 4)), n_clusters=5)
    assert model.n_clusters == 3


def test_fitting_is_deterministic(vectors):
    first = fit_profile_model(vectors, n_clusters=5).labels_
    second = fit_profile_model(vectors, n_clusters=5).labels_
    assert np.array_equal(first, second)


def test_profiles_round_trip(tmp_path, vectors):
    model = fit_profile_model(vectors, n_clusters=4)
    path = save_profile_model(model, tmp_path / "kmeans.joblib")
    reloaded = load_profile_model(path)
    assert np.array_equal(assign_profiles(vectors, model), assign_profiles(vectors, reloaded))


def test_profile_labels_are_integers(beth_entries):
    clusters = np.array([0] * len(beth_entries))
    add_profile_labels(beth_entries, clusters)
    assert all(isinstance(entry["profile"], int) for entry in beth_entries)


def test_profile_label_count_must_match(beth_entries):
    with pytest.raises(ValueError):
        add_profile_labels(beth_entries, np.array([0]))
