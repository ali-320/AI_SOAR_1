import json
import os

import numpy as np

from pipeline.artifacts import build_from_vocabulary, load_artifacts, model_feature_width
from pipeline.config import FEATURE_ARTIFACT_DIR
from pipeline.contract import normalize_event


def test_models_expect_502_features():
    assert model_feature_width() == 502


def test_vocabulary_build_has_model_width(tmp_path, beth_entries):
    profile_path = tmp_path / "kmeans.joblib"
    path, meta = build_from_vocabulary(artifact_dir=tmp_path, profile_model_path=profile_path)
    assert meta["feature_width"] == 502
    assert meta["source"] == "vocabulary_fallback"
    assert meta["scores_trustworthy"] is False
    assert os.path.exists(path) and profile_path.exists()


def test_vocabulary_artifacts_transform_events(tmp_path, beth_entries):
    build_from_vocabulary(artifact_dir=tmp_path, profile_model_path=tmp_path / "k.joblib")
    pipeline, meta = load_artifacts(tmp_path)
    events = [normalize_event(entry) for entry in beth_entries]
    vectors = pipeline.transform(events)
    assert vectors.shape == (len(events), 502)
    assert np.isfinite(vectors).all()


def test_artifact_metadata_is_written(tmp_path):
    build_from_vocabulary(artifact_dir=tmp_path, profile_model_path=tmp_path / "k.joblib")
    with open(tmp_path / "artifacts.json") as f:
        meta = json.load(f)
    assert meta["text_features"] == 500
    assert meta["n_profiles"] >= 1


def test_repo_artifacts_exist_when_built():
    # Not a build step: skip if the repository checkout has no artifacts yet.
    import os

    if not os.path.exists(os.path.join(FEATURE_ARTIFACT_DIR, "feature_pipeline.joblib")):
        return
    pipeline, meta = load_artifacts(FEATURE_ARTIFACT_DIR)
    assert pipeline.feature_width == 502
