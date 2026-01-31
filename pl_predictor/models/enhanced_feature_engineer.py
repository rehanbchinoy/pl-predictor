"""Enhanced feature engineering for Premier League predictions."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc, func, or_

from ..database import Team, Fixture, Result, Feature


class EnhancedFeatureEngineer:
    """Advanced feature engineering for improved model performance."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.team_elo = {}
        self.team_form = {}
        self.team_xg_stats = {}
        self.team_home_away_stats = {}
        self.venue_factors = {}
        
    def calculate_elo_rating(self, team_id: int, result: str, opponent_elo: float, 
                           k_factor: float = 32) -> float:
        """Calculate Elo rating for a team with dynamic K-factor."""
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
        
        # Dynamic K-factor based on goal difference and match importance
        goal_diff = abs(result.count('goal') if isinstance(result, str) else 0)
        importance_factor = 1.0  # Could be adjusted based on competition
        
        dynamic_k = k_factor * importance_factor * (1 + goal_diff * 0.1)
        
        # New rating
        new_elo = current_elo + dynamic_k * (actual - expected)
        self.team_elo[team_id] = new_elo
        
        return new_elo
    
    def calculate_rolling_form(self, team_id: int, results: List[Dict], 
                             windows: List[int] = [3, 5, 10]) -> Dict[str, float]:
        """Calculate team form over multiple time windows."""
        form_stats = {}
        
        for window in windows:
            if len(results) < window:
                form_stats[f'form_{window}'] = 0.0
                form_stats[f'goals_for_{window}'] = 0.0
                form_stats[f'goals_against_{window}'] = 0.0
                form_stats[f'xg_for_{window}'] = 0.0
                form_stats[f'xg_against_{window}'] = 0.0
                continue
            
            recent_results = results[-window:]
            
            # Points calculation
            points = sum(3 if r['result'] == "win" else 1 if r['result'] == "draw" else 0 
                        for r in recent_results)
            form_stats[f'form_{window}'] = points / (window * 3)
            
            # Goals statistics
            goals_for = sum(r.get('goals_for', 0) for r in recent_results)
            goals_against = sum(r.get('goals_against', 0) for r in recent_results)
            form_stats[f'goals_for_{window}'] = goals_for / window
            form_stats[f'goals_against_{window}'] = goals_against / window
            
            # Expected goals (if available)
            xg_for = sum(r.get('xg_for', 0) for r in recent_results)
            xg_against = sum(r.get('xg_against', 0) for r in recent_results)
            form_stats[f'xg_for_{window}'] = xg_for / window
            form_stats[f'xg_against_{window}'] = xg_against / window
        
        return form_stats
    
    def calculate_team_specific_stats(self, team_id: int, db_session: Session, 
                                    current_date: datetime) -> Dict[str, float]:
        """Calculate comprehensive team-specific statistics."""
        stats = {}
        
        # Get team's recent matches
        recent_matches = db_session.query(Fixture).join(Result).filter(
            and_(
                or_(Fixture.home_team_id == team_id, Fixture.away_team_id == team_id),
                Fixture.kickoff_utc < current_date,
                Fixture.status == "finished"
            )
        ).order_by(desc(Fixture.kickoff_utc)).limit(20).all()
        
        if not recent_matches:
            return self._get_default_team_stats()
        
        # Process match results
        results = []
        for match in recent_matches:
            is_home = match.home_team_id == team_id
            if is_home:
                goals_for = match.result.home_goals
                goals_against = match.result.away_goals
                venue = "home"
            else:
                goals_for = match.result.away_goals
                goals_against = match.result.home_goals
                venue = "away"
            
            if goals_for > goals_against:
                result = "win"
            elif goals_for < goals_against:
                result = "loss"
            else:
                result = "draw"
            
            results.append({
                'result': result,
                'goals_for': goals_for,
                'goals_against': goals_against,
                'venue': venue,
                'xg_for': 0,  # Would need xG data
                'xg_against': 0
            })
        
        # Calculate rolling form statistics
        form_stats = self.calculate_rolling_form(team_id, results)
        stats.update(form_stats)
        
        # Calculate home/away specific performance
        home_results = [r for r in results if r['venue'] == 'home']
        away_results = [r for r in results if r['venue'] == 'away']
        
        if home_results:
            home_points = sum(3 if r['result'] == "win" else 1 if r['result'] == "draw" else 0 
                            for r in home_results)
            stats['home_performance'] = home_points / (len(home_results) * 3)
            stats['home_goals_ratio'] = sum(r['goals_for'] for r in home_results) / len(home_results)
        
        if away_results:
            away_points = sum(3 if r['result'] == "win" else 1 if r['result'] == "draw" else 0 
                            for r in away_results)
            stats['away_performance'] = away_points / (len(away_results) * 3)
            stats['away_goals_ratio'] = sum(r['goals_for'] for r in away_results) / len(away_results)
        
        # Calculate momentum (recent trend)
        if len(results) >= 6:
            recent_3 = results[:3]
            previous_3 = results[3:6]
            
            recent_points = sum(3 if r['result'] == "win" else 1 if r['result'] == "draw" else 0 
                              for r in recent_3)
            previous_points = sum(3 if r['result'] == "win" else 1 if r['result'] == "draw" else 0 
                                for r in previous_3)
            
            stats['momentum'] = (recent_points - previous_points) / 9  # Normalized momentum
        
        return stats
    
    def calculate_head_to_head_weighted(self, team1_id: int, team2_id: int, 
                                      db_session: Session, current_date: datetime) -> Dict[str, float]:
        """Calculate weighted head-to-head statistics (recent matches matter more)."""
        h2h_matches = db_session.query(Fixture).join(Result).filter(
            and_(
                or_(
                    and_(Fixture.home_team_id == team1_id, Fixture.away_team_id == team2_id),
                    and_(Fixture.home_team_id == team2_id, Fixture.away_team_id == team1_id)
                ),
                Fixture.kickoff_utc < current_date,
                Fixture.status == "finished"
            )
        ).order_by(desc(Fixture.kickoff_utc)).limit(10).all()
        
        if not h2h_matches:
            return {'h2h_weighted_home': 0.5, 'h2h_weighted_away': 0.5, 'h2h_weighted_draw': 0.0}
        
        weighted_home_wins = 0
        weighted_away_wins = 0
        weighted_draws = 0
        total_weight = 0
        
        for i, match in enumerate(h2h_matches):
            weight = 1.0 / (i + 1)  # Recent matches have higher weight
            total_weight += weight
            
            is_team1_home = match.home_team_id == team1_id
            
            if match.result.home_goals > match.result.away_goals:
                if is_team1_home:
                    weighted_home_wins += weight
                else:
                    weighted_away_wins += weight
            elif match.result.home_goals < match.result.away_goals:
                if is_team1_home:
                    weighted_away_wins += weight
                else:
                    weighted_home_wins += weight
            else:
                weighted_draws += weight
        
        if total_weight == 0:
            return {'h2h_weighted_home': 0.5, 'h2h_weighted_away': 0.5, 'h2h_weighted_draw': 0.0}
        
        return {
            'h2h_weighted_home': weighted_home_wins / total_weight,
            'h2h_weighted_away': weighted_away_wins / total_weight,
            'h2h_weighted_draw': weighted_draws / total_weight
        }
    
    def calculate_venue_factors(self, fixture: Fixture, db_session: Session) -> Dict[str, float]:
        """Calculate venue-specific factors."""
        venue_factors = {}
        
        # Home advantage calculation
        home_matches = db_session.query(Fixture).join(Result).filter(
            and_(
                Fixture.home_team_id == fixture.home_team_id,
                Fixture.kickoff_utc < fixture.kickoff_utc,
                Fixture.status == "finished"
            )
        ).limit(20).all()
        
        if home_matches:
            home_wins = sum(1 for m in home_matches if m.result.home_goals > m.result.away_goals)
            venue_factors['home_advantage'] = home_wins / len(home_matches)
        else:
            venue_factors['home_advantage'] = 0.5
        
        # Venue capacity and atmosphere (if available)
        venue_factors['venue_factor'] = 1.0  # Could be enhanced with actual venue data
        
        return venue_factors
    
    def extract_enhanced_features(self, fixture: Fixture, db_session: Session) -> Dict:
        """Extract comprehensive features for a fixture."""
        features = {}
        
        # Basic fixture info
        features["fixture_id"] = fixture.fixture_id
        features["gameweek"] = fixture.gameweek
        features["is_home"] = 1  # Always from home team perspective
        
        # Temporal features
        kickoff = fixture.kickoff_utc
        features["hour_of_day"] = kickoff.hour
        features["day_of_week"] = kickoff.weekday()
        features["month"] = kickoff.month
        features["season_progress"] = fixture.gameweek / 38.0  # Season progression
        
        # Team Elo ratings
        home_elo = self.team_elo.get(fixture.home_team_id, 1500.0)
        away_elo = self.team_elo.get(fixture.away_team_id, 1500.0)
        features["home_elo"] = home_elo
        features["away_elo"] = away_elo
        features["elo_difference"] = home_elo - away_elo
        features["elo_ratio"] = home_elo / away_elo if away_elo > 0 else 1.0
        
        # Team-specific statistics
        home_stats = self.calculate_team_specific_stats(fixture.home_team_id, db_session, kickoff)
        away_stats = self.calculate_team_specific_stats(fixture.away_team_id, db_session, kickoff)
        
        # Add team stats with prefixes
        for key, value in home_stats.items():
            features[f"home_{key}"] = value
        
        for key, value in away_stats.items():
            features[f"away_{key}"] = value
        
        # Calculate differences and ratios
        for key in home_stats.keys():
            if key in away_stats:
                features[f"{key}_difference"] = home_stats[key] - away_stats[key]
                if away_stats[key] != 0:
                    features[f"{key}_ratio"] = home_stats[key] / away_stats[key]
                else:
                    features[f"{key}_ratio"] = 1.0
        
        # Head-to-head statistics
        h2h_stats = self.calculate_head_to_head_weighted(
            fixture.home_team_id, fixture.away_team_id, db_session, kickoff
        )
        features.update(h2h_stats)
        
        # Venue factors
        venue_stats = self.calculate_venue_factors(fixture, db_session)
        features.update(venue_stats)
        
        # Fatigue and scheduling
        features["home_days_rest"] = self._calculate_days_rest(fixture.home_team_id, kickoff, db_session)
        features["away_days_rest"] = self._calculate_days_rest(fixture.away_team_id, kickoff, db_session)
        features["rest_difference"] = features["home_days_rest"] - features["away_days_rest"]
        
        # Competition context (if available)
        features["competition_factor"] = 1.0  # Could be enhanced based on competition type
        
        return features
    
    def _calculate_days_rest(self, team_id: int, current_kickoff: datetime, db_session: Session) -> int:
        """Calculate days since team's last match."""
        last_fixture = db_session.query(Fixture).join(Result).filter(
            and_(
                or_(Fixture.home_team_id == team_id, Fixture.away_team_id == team_id),
                Fixture.kickoff_utc < current_kickoff,
                Fixture.status == "finished"
            )
        ).order_by(desc(Fixture.kickoff_utc)).first()
        
        if not last_fixture:
            return 7  # Default to 7 days if no previous match
        
        return (current_kickoff - last_fixture.kickoff_utc).days
    
    def _get_default_team_stats(self) -> Dict[str, float]:
        """Return default statistics for teams with no match history."""
        return {
            'form_3': 0.33, 'form_5': 0.33, 'form_10': 0.33,
            'goals_for_3': 1.0, 'goals_for_5': 1.0, 'goals_for_10': 1.0,
            'goals_against_3': 1.0, 'goals_against_5': 1.0, 'goals_against_10': 1.0,
            'xg_for_3': 1.0, 'xg_for_5': 1.0, 'xg_for_10': 1.0,
            'xg_against_3': 1.0, 'xg_against_5': 1.0, 'xg_against_10': 1.0,
            'home_performance': 0.5, 'away_performance': 0.5,
            'home_goals_ratio': 1.0, 'away_goals_ratio': 1.0,
            'momentum': 0.0
        }
    
    def build_enhanced_training_features(self, fixtures: List[Fixture], db_session: Session) -> pd.DataFrame:
        """Build enhanced feature matrix for training."""
        feature_rows = []
        
        # Initialize Elo ratings for all teams
        teams = db_session.query(Team).all()
        for team in teams:
            self.team_elo[team.team_id] = 1500.0
        
        # Process fixtures chronologically to maintain Elo rating accuracy
        sorted_fixtures = sorted(fixtures, key=lambda x: x.kickoff_utc)
        
        for fixture in sorted_fixtures:
            if fixture.status != "completed" or not fixture.result:
                continue
            
            # Extract enhanced features
            features = self.extract_enhanced_features(fixture, db_session)
            
            # Add target variable
            if fixture.result.home_goals > fixture.result.away_goals:
                features["target"] = "home_win"
            elif fixture.result.home_goals < fixture.result.away_goals:
                features["target"] = "away_win"
            else:
                features["target"] = "draw"
            
            # Update Elo ratings based on result
            home_elo = self.team_elo[fixture.home_team_id]
            away_elo = self.team_elo[fixture.away_team_id]
            
            if fixture.result.home_goals > fixture.result.away_goals:
                result = "win"
            elif fixture.result.home_goals < fixture.result.away_goals:
                result = "loss"
            else:
                result = "draw"
            
            # Update both teams' Elo ratings
            self.calculate_elo_rating(fixture.home_team_id, result, away_elo)
            self.calculate_elo_rating(fixture.away_team_id, 
                                    "loss" if result == "win" else "win" if result == "loss" else "draw", 
                                    home_elo)
            
            feature_rows.append(features)
        
        return pd.DataFrame(feature_rows)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names for the enhanced model."""
        return [
            "gameweek", "is_home", "hour_of_day", "day_of_week", "month", "season_progress",
            "home_elo", "away_elo", "elo_difference", "elo_ratio",
            "home_form_3", "home_form_5", "home_form_10",
            "away_form_3", "away_form_5", "away_form_10",
            "form_3_difference", "form_5_difference", "form_10_difference",
            "home_goals_for_3", "home_goals_for_5", "home_goals_for_10",
            "away_goals_for_3", "away_goals_for_5", "away_goals_for_10",
            "goals_for_3_difference", "goals_for_5_difference", "goals_for_10_difference",
            "home_performance", "away_performance", "performance_difference",
            "h2h_weighted_home", "h2h_weighted_away", "h2h_weighted_draw",
            "home_advantage", "venue_factor",
            "home_days_rest", "away_days_rest", "rest_difference",
            "competition_factor"
        ]
