"""Baseline odds-based prediction model."""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import and_, func
from sqlalchemy.exc import SQLAlchemyError

from ..database import Fixture, Odds, Prediction, Result
from .base import BaseModel

# Set up logging
logger = logging.getLogger(__name__)


class OddsBasedModel(BaseModel):
    """Baseline model that uses bookmaker odds to predict match outcomes."""
    
    def __init__(self):
        super().__init__(
            model_id="odds_baseline_v1",
            model_type="odds_based"
        )
        self.params = {
            "method": "average_bookmaker_probabilities",
            "min_bookmakers": 1,
            "normalize_probabilities": True
        }
        self.is_trained = True  # Odds model doesn't need training
    
    def get_average_odds_probabilities(self, db: Session, fixture_id: int) -> Optional[Tuple[float, float, float]]:
        """Get average odds probabilities across all bookmakers for a fixture."""
        odds_records = db.query(Odds).filter(Odds.fixture_id == fixture_id).all()
        
        if not odds_records:
            return None
        
        # Filter out invalid probabilities
        valid_odds = [odds for odds in odds_records if 
                     odds.p_home_odds and odds.p_draw_odds and odds.p_away_odds and
                     0 < odds.p_home_odds < 1 and 0 < odds.p_draw_odds < 1 and 0 < odds.p_away_odds < 1]
        
        if not valid_odds:
            return None
        
        # Calculate averages
        p_home_avg = np.mean([odds.p_home_odds for odds in valid_odds])
        p_draw_avg = np.mean([odds.p_draw_odds for odds in valid_odds])
        p_away_avg = np.mean([odds.p_away_odds for odds in valid_odds])
        
        # Normalize probabilities to sum to 1
        total_prob = p_home_avg + p_draw_avg + p_away_avg
        if total_prob > 0:
            p_home_avg /= total_prob
            p_draw_avg /= total_prob
            p_away_avg /= total_prob
        
        return p_home_avg, p_draw_avg, p_away_avg
    
    def predict_fixture(self, db: Session, fixture_id: int) -> Optional[Dict]:
        """Predict outcome for a single fixture using odds data."""
        probabilities = self.get_average_odds_probabilities(db, fixture_id)
        
        if not probabilities:
            return None
        
        p_home, p_draw, p_away = probabilities
        
        # Calculate confidence as the inverse of entropy
        entropy = -(p_home * np.log(p_home + 1e-10) + 
                   p_draw * np.log(p_draw + 1e-10) + 
                   p_away * np.log(p_away + 1e-10))
        confidence = 1.0 - (entropy / np.log(3))  # Normalize by max entropy for 3 outcomes
        
        # Determine predicted outcome with exact tie-breaking logic
        # Round to 1 decimal place for comparison
        p_home_rounded = round(p_home * 100, 1)
        p_draw_rounded = round(p_draw * 100, 1)
        p_away_rounded = round(p_away * 100, 1)
        
        # Find the highest probability
        max_prob = max(p_home_rounded, p_draw_rounded, p_away_rounded)
        
        # Count how many outcomes have the highest probability
        tied_outcomes = []
        if p_home_rounded == max_prob:
            tied_outcomes.append("home_win")
        if p_draw_rounded == max_prob:
            tied_outcomes.append("draw")
        if p_away_rounded == max_prob:
            tied_outcomes.append("away_win")
        
        # If there's a tie (multiple outcomes with same percentage), default to home team
        if len(tied_outcomes) > 1:
            predicted_outcome = "home_win"
        elif len(tied_outcomes) == 1:
            # No tie - use the highest probability
            predicted_outcome = tied_outcomes[0]
        else:
            # Fallback (shouldn't happen)
            predicted_outcome = "home_win"
        
        return {
            "fixture_id": fixture_id,
            "model_id": self.model_id,
            "p_home": float(p_home),
            "p_draw": float(p_draw),
            "p_away": float(p_away),
            "confidence": float(confidence),
            "predicted_outcome": predicted_outcome,
            "prediction_method": "odds_based"
        }
    
    def predict_upcoming_fixtures(self, db: Session, limit: int = 10) -> List[Dict]:
        """Predict outcomes for upcoming fixtures that have odds data."""
        # Get the next gameweek (earliest upcoming gameweek)
        next_gameweek = db.query(Fixture.gameweek).filter(
            and_(
                Fixture.status.in_(["scheduled", "timed"]),
                Fixture.kickoff_utc > func.now()
            )
        ).order_by(Fixture.gameweek.asc()).first()
        
        if not next_gameweek:
            return []
        
        # Get upcoming fixtures with odds data for the next gameweek only, ordered chronologically
        upcoming_fixtures = db.query(Fixture).join(Odds).filter(
            and_(
                Fixture.status.in_(["scheduled", "timed"]),
                Fixture.kickoff_utc > func.now(),
                Fixture.gameweek == next_gameweek[0]
            )
        ).distinct().order_by(Fixture.kickoff_utc.asc()).limit(limit).all()
        
        predictions = []
        for fixture in upcoming_fixtures:
            prediction = self.predict_fixture(db, fixture.fixture_id)
            if prediction:
                # Add fixture information to the prediction
                prediction["fixture"] = {
                    "fixture_id": fixture.fixture_id,
                    "season": fixture.season,
                    "gameweek": fixture.gameweek,
                    "kickoff_utc": fixture.kickoff_utc.isoformat(),
                    "home_team": {
                        "team_id": fixture.home_team.team_id,
                        "name": fixture.home_team.name,
                        "short_name": fixture.home_team.short_name,
                        "tla": fixture.home_team.tla,
                        "crest": fixture.home_team.crest
                    },
                    "away_team": {
                        "team_id": fixture.away_team.team_id,
                        "name": fixture.away_team.name,
                        "short_name": fixture.away_team.short_name,
                        "tla": fixture.away_team.tla,
                        "crest": fixture.away_team.crest
                    },
                    "venue": fixture.venue,
                    "referee": fixture.referee,
                    "status": fixture.status
                }
                predictions.append(prediction)
        
        return predictions
    
    def store_predictions(self, db: Session, predictions: List[Dict]) -> int:
        """Store predictions in the database."""
        stored_count = 0
        
        for pred in predictions:
            # Check if prediction already exists
            existing = db.query(Prediction).filter(
                and_(
                    Prediction.fixture_id == pred["fixture_id"],
                    Prediction.model_id == pred["model_id"]
                )
            ).first()
            
            if existing:
                # Update existing prediction
                existing.p_home = pred["p_home"]
                existing.p_draw = pred["p_draw"]
                existing.p_away = pred["p_away"]
                existing.confidence = pred["confidence"]
            else:
                # Create new prediction
                new_prediction = Prediction(
                    fixture_id=pred["fixture_id"],
                    model_id=pred["model_id"],
                    p_home=pred["p_home"],
                    p_draw=pred["p_draw"],
                    p_away=pred["p_away"],
                    confidence=pred["confidence"]
                )
                db.add(new_prediction)
            
            stored_count += 1
        
        return stored_count
    
    def evaluate_model(self, db: Session, test_fixtures: List[int] = None) -> Dict:
        """Evaluate model performance on test fixtures."""
        if test_fixtures is None:
            # Get completed fixtures with results and odds data
            test_fixtures = db.query(Fixture.fixture_id).join(Result).join(Odds).filter(
                Fixture.status == "completed"
            ).limit(100).all()
            test_fixtures = [f[0] for f in test_fixtures]
        
        if not test_fixtures:
            return {"error": "No test fixtures available"}
        
        predictions = []
        actual_outcomes = []
        
        for fixture_id in test_fixtures:
            prediction = self.predict_fixture(db, fixture_id)
            if prediction:
                predictions.append(prediction)
                
                # Get actual result
                result = db.query(Result).filter(Result.fixture_id == fixture_id).first()
                if result:
                    if result.home_goals > result.away_goals:
                        actual_outcomes.append("home")
                    elif result.home_goals < result.away_goals:
                        actual_outcomes.append("away")
                    else:
                        actual_outcomes.append("draw")
        
        if not predictions:
            return {"error": "No valid predictions generated"}
        
        # Calculate metrics
        correct_predictions = 0
        log_loss = 0.0
        
        for i, pred in enumerate(predictions):
            actual = actual_outcomes[i]
            
            # Check if prediction was correct
            predicted_outcome = max(pred, key=lambda k: pred[k] if k.startswith('p_') else 0)
            predicted_outcome = predicted_outcome.replace('p_', '')
            
            if predicted_outcome == actual:
                correct_predictions += 1
            
            # Calculate log loss
            if actual == "home":
                log_loss += -np.log(pred["p_home"] + 1e-10)
            elif actual == "draw":
                log_loss += -np.log(pred["p_draw"] + 1e-10)
            else:  # away
                log_loss += -np.log(pred["p_away"] + 1e-10)
        
        accuracy = correct_predictions / len(predictions)
        avg_log_loss = log_loss / len(predictions)
        
        return {
            "model_id": self.model_id,
            "test_fixtures": len(predictions),
            "accuracy": float(accuracy),
            "log_loss": float(avg_log_loss),
            "correct_predictions": correct_predictions
        }
    
    def train(self, X, y, **kwargs):
        """Training method for odds-based model (no actual training needed)."""
        # For odds-based model, we don't need training data
        self.is_trained = True
        return {"status": "completed", "message": "Odds model doesn't require training"}
    
    def predict_proba(self, X):
        """Predict class probabilities (not used for odds model)."""
        raise NotImplementedError("Use predict_fixture method for odds-based predictions")
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "params": self.params,
            "description": "Baseline model using bookmaker odds probabilities"
        }
