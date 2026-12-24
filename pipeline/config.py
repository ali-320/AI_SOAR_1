"""Single source of configuration. No thresholds or index names hardcoded elsewhere."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
STIX_INDEX = os.environ.get("STIX_INDEX", "stix_objects")
EVENTS_INDEX = os.environ.get("EVENTS_INDEX", "events")
ALERTS_INDEX = os.environ.get("ALERTS_INDEX", "alerts")

ALERT_THRESHOLD = float(os.environ.get("ALERT_THRESHOLD", "0.5"))
SEQUENCE_LENGTH = int(os.environ.get("SEQUENCE_LENGTH", "10"))
ALERT_VERDICT_POSITIVE = os.environ.get("ALERT_VERDICT_POSITIVE", "malicious")
ALERT_VERDICT_NEGATIVE = os.environ.get("ALERT_VERDICT_NEGATIVE", "benign")

PREPROCESSING_DIR = os.path.join(REPO_ROOT, "Preprocessing")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", os.path.join(PREPROCESSING_DIR, "artifacts"))
FEATURE_ARTIFACT_DIR = os.path.join(ARTIFACTS_DIR, "features")
PROFILE_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "kmeans_profiles.joblib")
MODELS_DIR = os.path.join(PREPROCESSING_DIR, "DL_Models")
VECTORIZED_DIR = os.path.join(PREPROCESSING_DIR, "Vectorized_tfidf")

SCHEMA_VERSION = 1
