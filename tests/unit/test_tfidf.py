import numpy as np
import pytest

from Preprocessing.tfidf_features import (
    FeaturePipeline,
    _arg_pairs,
    extract_numerical_features,
    extract_textual_features,
)


def test_transform_before_fit_fails_loudly(beth_entries):
    with pytest.raises(RuntimeError):
        FeaturePipeline().transform(beth_entries)


def test_feature_width_is_text_plus_two(feature_pipeline, beth_entries):
    vectors = feature_pipeline.transform(beth_entries)
    assert vectors.shape == (len(beth_entries), feature_pipeline.feature_width)
    assert feature_pipeline.feature_width == feature_pipeline.text_width + 2
    assert feature_pipeline.text_width <= 500


def test_numeric_features_are_y_wide(beth_entries):
    assert extract_numerical_features(beth_entries).shape == (len(beth_entries), 2)


def test_numeric_features_tolerate_non_numeric(beth_entries):
    # Index 10 is the row with the malformed args literal; it must not raise.
    numeric = extract_numerical_features(beth_entries)
    assert numeric[10].tolist() == [0.0, 0.0]


def test_transform_does_not_refit(feature_pipeline, beth_entries):
    before = feature_pipeline.vectorizer.idf_.copy()
    feature_pipeline.transform(beth_entries[:3])
    assert np.array_equal(before, feature_pipeline.vectorizer.idf_)


def test_artifact_round_trip(tmp_path, beth_entries):
    pipeline = FeaturePipeline(max_features=200).fit(beth_entries)
    pipeline.save(tmp_path)
    reloaded = FeaturePipeline.load(tmp_path)
    assert np.allclose(pipeline.transform(beth_entries), reloaded.transform(beth_entries))
    assert (tmp_path / "feature_pipeline.joblib").exists()


def test_arg_pairs_handles_list_of_dicts():
    assert _arg_pairs([{"name": "a", "value": "b"}]) == [("a", "b")]


def test_arg_pairs_handles_dict_of_lists():
    pairs = _arg_pairs({"name": ["openat", "openat"], "value": ["/a", "/b"]})
    assert ("name", "openat") in pairs and ("value", "/b") in pairs


def test_text_features_include_process_and_event(beth_entries):
    text = extract_textual_features(beth_entries)[0]
    assert "cat" in text and "openat" in text
