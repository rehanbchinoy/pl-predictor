"""Train and persist ML model using feature_json from the database."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import joblib
import numpy as np
from sqlalchemy.orm import Session

from ..database import Fixture, Result, Feature

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
MODEL_PATH = MODELS_DIR / "pl_predictor_ml.joblib"

# Numeric feature keys used for training/prediction (must exist in feature_json)
FEATURE_KEYS = [
    "home_position", "away_position", "home_points", "away_points",
    "home_form_points", "away_form_points", "home_form_goals_for", "away_form_goals_for",
    "home_form_goals_against", "away_form_goals_against",
    "h2h_home_wins", "h2h_away_wins", "h2h_draws",
    "home_market_value", "away_market_value", "market_value_ratio",
    "position_difference", "points_difference",
    "days_since_last_match_home", "days_since_last_match_away",
    "gameweek", "is_home_advantage",
]


def _feature_vector(features: Dict[str, Any]) -> np.ndarray:
    """Extract feature vector from feature_json dict."""
    vals = []
    for k in FEATURE_KEYS:
        v = features.get(k)
        if v is None:
            vals.append(0.0)
        elif isinstance(v, (int, float)):
            vals.append(float(v))
        elif isinstance(v, bool):
            vals.append(1.0 if v else 0.0)
        else:
            vals.append(0.0)
    return np.array(vals, dtype=np.float32)


def get_training_data(db: Session) -> Tuple[np.ndarray, np.ndarray]:
    """Get X, y from database (finished fixtures with features and results)."""
    rows = (
        db.query(Fixture, Result, Feature)
        .join(Result, Result.fixture_id == Fixture.fixture_id)
        .join(Feature, Feature.fixture_id == Fixture.fixture_id)
        .filter(Fixture.status == "finished")
        .filter(Feature.feature_json.isnot(None))
        .all()
    )

    X_list = []
    y_list = []

    for fixture, result, feat in rows:
        if not feat.feature_json:
            continue
        # Outcome: 0=away_win, 1=draw, 2=home_win
        if result.home_goals > result.away_goals:
            y = 2
        elif result.home_goals == result.away_goals:
            y = 1
        else:
            y = 0
        X_list.append(_feature_vector(feat.feature_json))
        y_list.append(y)

    if not X_list:
        return np.array([]).reshape(0, len(FEATURE_KEYS)), np.array([])

    return np.array(X_list), np.array(y_list)


def train_and_save(db: Session) -> Dict[str, Any]:
    """Train model and save to disk. Returns metrics."""
    from sklearn.preprocessing import StandardScaler

    try:
        import xgboost as xgb
        use_xgb = True
    except ImportError:
        from sklearn.linear_model import LogisticRegression
        use_xgb = False

    X, y = get_training_data(db)
    if len(X) < 20:
        raise ValueError(
            f"Not enough training data (need at least 20 samples, got {len(X)}). "
            "Run Refresh first to populate fixtures and features."
        )

    # 80/20 split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if use_xgb:
        clf = xgb.XGBClassifier(
            random_state=42, max_depth=5, n_estimators=100,
            objective="multi:softprob", num_class=3, eval_metric="mlogloss"
        )
    else:
        clf = LogisticRegression(random_state=42, max_iter=1000, multi_class="ovr")

    clf.fit(X_train_s, y_train)
    train_acc = float(clf.score(X_train_s, y_train))
    test_acc = float(clf.score(X_test_s, y_test))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": clf,
        "scaler": scaler,
        "feature_keys": FEATURE_KEYS,
        "train_acc": train_acc,
        "test_acc": test_acc,
    }
    joblib.dump(artifact, MODEL_PATH)
    logger.info("Model saved to %s (train_acc=%.3f, test_acc=%.3f)", MODEL_PATH, train_acc, test_acc)

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "samples": len(X),
        "model_path": str(MODEL_PATH),
    }


def load_model() -> Optional[Dict[str, Any]]:
    """Load persisted model artifact if exists."""
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        logger.warning("Failed to load model: %s", e)
        return None


def predict_proba(features: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """
    Predict (p_home, p_draw, p_away) using persisted model.
    Returns None if no model or prediction fails.
    """
    artifact = load_model()
    if not artifact:
        return None

    try:
        vec = _feature_vector(features).reshape(1, -1)
        vec_s = artifact["scaler"].transform(vec)
        probs = artifact["model"].predict_proba(vec_s)[0]
        # Assuming class order 0=away, 1=draw, 2=home
        if len(probs) >= 3:
            return (float(probs[2]), float(probs[1]), float(probs[0]))
        return None
    except Exception as e:
        logger.warning("Prediction failed: %s", e)
        return None
