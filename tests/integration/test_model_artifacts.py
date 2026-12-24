import numpy as np
import pytest

from pipeline import config
from pipeline.artifacts import build_from_vocabulary
from pipeline.contract import normalize_event

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("artifacts")
    build_from_vocabulary(artifact_dir=directory, profile_model_path=directory / "kmeans.joblib")
    return directory


@pytest.fixture(scope="module")
def runtime(artifacts, beth_entries):
    from Preprocessing.tfidf_features import FeaturePipeline
    from tensorflow.keras.models import load_model
    import os

    pipeline = FeaturePipeline.load(artifacts)
    events = [normalize_event(entry) for entry in beth_entries]
    vectors = pipeline.transform(events)
    windows = np.repeat(vectors[:, None, :], 10, axis=1)
    models = {
        name: load_model(os.path.join(config.MODELS_DIR, f"{name}_model.h5"), compile=False)
        for name in ("fnn", "cnn", "lstm")
    }
    return {"pipeline": pipeline, "events": events, "vectors": vectors, "windows": windows, "models": models}


def test_fnn_accepts_documented_shape(runtime):
    predictions = runtime["models"]["fnn"].predict(runtime["vectors"], verbose=0)
    assert predictions.shape == (len(runtime["vectors"]), 1)
    assert ((predictions >= 0) & (predictions <= 1)).all()


@pytest.mark.parametrize("name", ["cnn", "lstm"])
def test_sequence_models_accept_10_event_windows(runtime, name):
    predictions = runtime["models"][name].predict(runtime["windows"], verbose=0)
    assert predictions.shape == (len(runtime["windows"]), 1)


def test_ensemble_aligns_on_fresh_batch(runtime):
    from Preprocessing.Model_Training.ensemble_models import predict_with_models

    scores = predict_with_models(
        runtime["models"], runtime["vectors"], runtime["windows"], runtime["windows"]
    )
    assert len(scores) == len(runtime["vectors"])
    assert np.isfinite(scores).all()


def test_repo_artifacts_score_events(beth_entries):
    import os

    from pipeline.analyze import Analyzer

    if not os.path.exists(os.path.join(config.FEATURE_ARTIFACT_DIR, "feature_pipeline.joblib")):
        pytest.skip("no persisted artifacts in this checkout")
    analyzer = Analyzer.load()
    alerts = analyzer.score([normalize_event(entry) for entry in beth_entries])
    assert len(alerts) == len(beth_entries)
    assert all(0.0 <= alert["score"] <= 1.0 for alert in alerts)
