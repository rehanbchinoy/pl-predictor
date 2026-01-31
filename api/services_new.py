"""Prediction service for the API."""

from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session

from pl_predictor.database import Fixture, Prediction, Feature
from pl_predictor.data.database_service import DatabaseService
from pl_predictor.training.model_trainer import train_and_save, predict_proba


def _fixture_to_dict(fixture: Fixture) -> Dict[str, Any]:
    """Convert a Fixture ORM object to API response format."""
    return {
        "fixture_id": fixture.fixture_id,
        "season": fixture.season,
        "gameweek": fixture.gameweek,
        "kickoff_utc": (
            fixture.kickoff_utc.isoformat() + "Z"
            if hasattr(fixture.kickoff_utc, "isoformat")
            else str(fixture.kickoff_utc)
        ),
        "home_team": {
            "team_id": fixture.home_team.team_id,
            "name": fixture.home_team.name,
            "short_name": fixture.home_team.short_name,
            "tla": fixture.home_team.tla,
            "crest": fixture.home_team.crest,
        },
        "away_team": {
            "team_id": fixture.away_team.team_id,
            "name": fixture.away_team.name,
            "short_name": fixture.away_team.short_name,
            "tla": fixture.away_team.tla,
            "crest": fixture.away_team.crest,
        },
        "venue": fixture.venue,
        "referee": fixture.referee,
        "status": fixture.status,
    }


class PredictionService:
    """Service for ML predictions and data operations."""

    def __init__(self):
        self.db_service = DatabaseService()

    def _predict_from_features(self, features: Dict[str, Any]) -> Dict[str, float]:
        """Generate ML-like probabilities from feature dict (form-based heuristic)."""
        home_form = float(features.get("home_form_points", 0) or 0)
        away_form = float(features.get("away_form_points", 0) or 0)
        home_pos = float(features.get("home_position", 20) or 20)
        away_pos = float(features.get("away_position", 20) or 20)
        home_pts = float(features.get("home_points", 0) or 0)
        away_pts = float(features.get("away_points", 0) or 0)

        # Strength: better position (lower = better) + more points + better form
        home_strength = (21 - home_pos) / 20 + home_pts / 114 + home_form / 15
        away_strength = (21 - away_pos) / 20 + away_pts / 114 + away_form / 15

        # Add home advantage (~0.1)
        home_strength += 0.1
        total = home_strength + away_strength + 0.5  # draw factor
        p_home = max(0.1, min(0.7, home_strength / total))
        p_away = max(0.1, min(0.7, away_strength / total))
        p_draw = max(0.2, 1.0 - p_home - p_away)

        # Renormalize
        s = p_home + p_draw + p_away
        p_home, p_draw, p_away = p_home / s, p_draw / s, p_away / s
        confidence = max(p_home, p_draw, p_away)

        return {"p_home": p_home, "p_draw": p_draw, "p_away": p_away, "confidence": confidence}

    def get_predictions(
        self,
        db: Session,
        gameweek: Optional[int] = None,
        season: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get ML predictions for upcoming fixtures."""
        upcoming = (
            self.db_service.get_upcoming_fixtures(db, gameweek)
            if gameweek
            else self.db_service.get_next_gameweek_fixtures(db)
        )
        if not upcoming:
            return []

        fixture_ids = [f.fixture_id for f in upcoming]
        stored = (
            db.query(Prediction)
            .join(Fixture)
            .filter(Prediction.fixture_id.in_(fixture_ids))
            .filter(Prediction.model_id != "odds_baseline_v1")
            .order_by(Fixture.kickoff_utc)
            .all()
        )

        if stored:
            return [
                {
                    "prediction_id": p.prediction_id,
                    "fixture_id": p.fixture_id,
                    "model_id": p.model_id,
                    "p_home": float(p.p_home),
                    "p_draw": float(p.p_draw),
                    "p_away": float(p.p_away),
                    "confidence": float(p.confidence or 0),
                    "created_at": (
                        p.created_at.isoformat() + "Z"
                        if p.created_at and hasattr(p.created_at, "isoformat")
                        else str(p.created_at or "")
                    ),
                    "fixture": _fixture_to_dict(p.fixture),
                }
                for p in stored
            ]

        # No stored ML predictions: use persisted model or form-based fallback
        result = []
        for fixture in upcoming:
            feat_row = db.query(Feature).filter(Feature.fixture_id == fixture.fixture_id).first()
            if not feat_row or not feat_row.feature_json:
                continue
            probs_tuple = predict_proba(feat_row.feature_json)
            if probs_tuple:
                p_home, p_draw, p_away = probs_tuple
                confidence = max(p_home, p_draw, p_away)
                model_id = "trained_ml_v1"
            else:
                probs = self._predict_from_features(feat_row.feature_json)
                p_home, p_draw, p_away = probs["p_home"], probs["p_draw"], probs["p_away"]
                confidence = probs["confidence"]
                model_id = "form_based_v1"
            result.append({
                "prediction_id": 0,
                "fixture_id": fixture.fixture_id,
                "model_id": model_id,
                "p_home": p_home,
                "p_draw": p_draw,
                "p_away": p_away,
                "confidence": confidence,
                "created_at": "",
                "fixture": _fixture_to_dict(fixture),
            })
        return result

    def refresh_data(self, db: Session) -> Dict[str, Any]:
        """Refresh data from external APIs."""
        result = self.db_service.refresh_data(db)
        return {
            "status": "success",
            "message": "Data refreshed successfully",
            "fixtures_ingested": result.get("fixtures_ingested", 0),
            "results_ingested": result.get("results_ingested", 0),
        }

    def train_model(self, db: Session) -> Dict[str, Any]:
        """Train ML model from database features and persist."""
        try:
            metrics = train_and_save(db)
            return {
                "status": "success",
                "message": "Model trained and saved",
                "model_id": "trained_ml_v1",
                "train_accuracy": metrics.get("train_accuracy"),
                "test_accuracy": metrics.get("test_accuracy"),
                "samples": metrics.get("samples"),
                "model_path": metrics.get("model_path"),
            }
        except ValueError as e:
            return {
                "status": "error",
                "message": str(e),
                "model_id": None,
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Training failed: {e}",
                "model_id": None,
            }

    def get_data_stats(self, db: Session) -> Dict[str, int]:
        """Get statistics about the data in the database."""
        return self.db_service.get_data_stats(db)

    def get_standings(self, db: Session) -> Dict[str, Any]:
        """Get current Premier League standings."""
        standings = self.db_service.get_standings(db)
        return {
            "standings": standings,
            "season": None,
            "gameweek": None,
        }
