"""Feature engineering for Premier League predictions."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
import json

from ..database import Team, Fixture, Result, Feature
from ..config import settings


class FeatureEngineer:
    """Feature engineering for match predictions."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.team_elo = {}
        self.team_form = {}
        self.team_xg_stats = {}
    
    def calculate_elo_rating(self, team_id: int, result: str, opponent_elo: float, 
                           k_factor: float = 32) -> float:
        """Calculate Elo rating for a team."""
        if team_id not in self.team_elo:
            self.team_elo[team_id] = 1500.0
        
        current_elo = self.team_elo[team_id]
        
        # Expected score
        expected = 1 / (1 + 10 ** ((opponent_elo - current_elo) / 400))
        
        # Actual score
        if result == "win":
            actual = 1.0
        elif result == "draw":
            actual = 0.5
        else:  # loss
            actual = 0.0
        
        # New rating
        new_elo = current_elo + k_factor * (actual - expected)
        self.team_elo[team_id] = new_elo
        
        return new_elo
    
    def calculate_form(self, team_id: int, results: List[str], window: int = 5) -> float:
        """Calculate team form over last N matches."""
        if len(results) < window:
            return 0.0
        
        recent_results = results[-window:]
        points = sum(3 if r == "win" else 1 if r == "draw" else 0 for r in recent_results)
        return points / (window * 3)  # Normalize to 0-1
    
    def calculate_xg_stats(self, team_id: int, xg_for: List[float], 
                          xg_against: List[float], window: int = 10) -> Dict[str, float]:
        """Calculate xG statistics for a team."""
        if len(xg_for) < window:
            return {"avg_xg_for": 0.0, "avg_xg_against": 0.0, "xg_difference": 0.0}
        
        recent_xg_for = xg_for[-window:]
        recent_xg_against = xg_against[-window:]
        
        return {
            "avg_xg_for": np.mean(recent_xg_for),
            "avg_xg_against": np.mean(recent_xg_against),
            "xg_difference": np.mean(recent_xg_for) - np.mean(recent_xg_against)
        }
    
    def extract_fixture_features(self, fixture: Fixture, db_session) -> Dict:
        """Extract features for a specific fixture."""
        features = {}
        
        # Basic fixture info
        features["home_team_id"] = fixture.home_team_id
        features["away_team_id"] = fixture.away_team_id
        features["gameweek"] = fixture.gameweek
        features["is_home"] = 1  # Always 1 for home team perspective
        
        # Time-based features
        kickoff = fixture.kickoff_utc
        features["hour_of_day"] = kickoff.hour
        features["day_of_week"] = kickoff.weekday()
        features["month"] = kickoff.month
        
        # Team Elo ratings
        home_elo = self.team_elo.get(fixture.home_team_id, 1500.0)
        away_elo = self.team_elo.get(fixture.away_team_id, 1500.0)
        features["home_elo"] = home_elo
        features["away_elo"] = away_elo
        features["elo_difference"] = home_elo - away_elo
        
        # Team form (last 5 matches)
        home_form = self.team_form.get(fixture.home_team_id, 0.0)
        away_form = self.team_form.get(fixture.away_team_id, 0.0)
        features["home_form"] = home_form
        features["away_form"] = away_form
        features["form_difference"] = home_form - away_form
        
        # xG statistics
        home_xg = self.team_xg_stats.get(fixture.home_team_id, {})
        away_xg = self.team_xg_stats.get(fixture.away_team_id, {})
        
        features["home_avg_xg_for"] = home_xg.get("avg_xg_for", 0.0)
        features["home_avg_xg_against"] = home_xg.get("avg_xg_against", 0.0)
        features["away_avg_xg_for"] = away_xg.get("avg_xg_for", 0.0)
        features["away_avg_xg_against"] = away_xg.get("avg_xg_against", 0.0)
        
        # Congestion (days since last match)
        features["home_days_rest"] = self._calculate_days_rest(fixture.home_team_id, fixture.kickoff_utc, db_session)
        features["away_days_rest"] = self._calculate_days_rest(fixture.away_team_id, fixture.kickoff_utc, db_session)
        
        # Head-to-head record (simplified)
        features["h2h_home_wins"] = self._calculate_h2h_wins(fixture.home_team_id, fixture.away_team_id, db_session)
        features["h2h_away_wins"] = self._calculate_h2h_wins(fixture.away_team_id, fixture.home_team_id, db_session)
        
        return features
    
    def _calculate_days_rest(self, team_id: int, current_kickoff: datetime, db_session) -> int:
        """Calculate days since team's last match."""
        last_fixture = db_session.query(Fixture).join(Result).filter(
            (Fixture.home_team_id == team_id) | (Fixture.away_team_id == team_id),
            Fixture.kickoff_utc < current_kickoff,
            Fixture.status == "completed"
        ).order_by(Fixture.kickoff_utc.desc()).first()
        
        if not last_fixture:
            return 7  # Default to 7 days if no previous match
        
        return (current_kickoff - last_fixture.kickoff_utc).days
    
    def _calculate_h2h_wins(self, team1_id: int, team2_id: int, db_session) -> int:
        """Calculate head-to-head wins for team1 against team2."""
        wins = db_session.query(Fixture).join(Result).filter(
            ((Fixture.home_team_id == team1_id) & (Fixture.away_team_id == team2_id)) |
            ((Fixture.home_team_id == team2_id) & (Fixture.away_team_id == team1_id)),
            Fixture.status == "completed"
        ).all()
        
        team1_wins = 0
        for fixture in wins:
            if fixture.home_team_id == team1_id:
                if fixture.result.home_goals > fixture.result.away_goals:
                    team1_wins += 1
            else:
                if fixture.result.away_goals > fixture.result.home_goals:
                    team1_wins += 1
        
        return team1_wins
    
    def build_training_features(self, fixtures: List[Fixture], db_session) -> pd.DataFrame:
        """Build feature matrix for training."""
        feature_rows = []
        
        for fixture in fixtures:
            if fixture.status != "completed":
                continue
            
            # Extract features
            features = self.extract_fixture_features(fixture, db_session)
            
            # Add target variable
            if fixture.result:
                if fixture.result.home_goals > fixture.result.away_goals:
                    features["target"] = "home_win"
                elif fixture.result.home_goals < fixture.result.away_goals:
                    features["target"] = "away_win"
                else:
                    features["target"] = "draw"
            else:
                continue
            
            feature_rows.append(features)
        
        return pd.DataFrame(feature_rows)
    
    def build_prediction_features(self, fixture: Fixture, db_session) -> np.ndarray:
        """Build feature vector for prediction."""
        features = self.extract_fixture_features(fixture, db_session)
        
        # Convert to numpy array (excluding target and team IDs)
        feature_names = [
            "gameweek", "is_home", "hour_of_day", "day_of_week", "month",
            "home_elo", "away_elo", "elo_difference", "home_form", "away_form",
            "form_difference", "home_avg_xg_for", "home_avg_xg_against",
            "away_avg_xg_for", "away_avg_xg_against", "home_days_rest",
            "away_days_rest", "h2h_home_wins", "h2h_away_wins"
        ]
        
        feature_vector = np.array([features.get(name, 0.0) for name in feature_names])
        return feature_vector.reshape(1, -1)
