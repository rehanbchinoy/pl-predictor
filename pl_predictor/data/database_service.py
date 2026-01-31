"""Database service for managing data operations."""

from datetime import datetime, timedelta
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc, func

from ..database import Team, Fixture, Result, Feature, Prediction
from .rich_ingestion import RichDataIngestion


class DatabaseService:
    """Service for managing database operations and data retrieval."""
    
    def __init__(self):
        self.rich_ingestion = RichDataIngestion()
    
    def get_upcoming_fixtures(self, db: Session, gameweek: Optional[int] = None) -> List[Fixture]:
        """Get upcoming fixtures from the database."""
        query = db.query(Fixture).filter(
            and_(
                Fixture.kickoff_utc > datetime.utcnow(),
                Fixture.status.in_(['scheduled', 'timed'])
            )
        )
        
        if gameweek:
            query = query.filter(Fixture.gameweek == gameweek)
        
        return query.order_by(Fixture.kickoff_utc).all()
    
    def get_next_gameweek_fixtures(self, db: Session) -> List[Fixture]:
        """Get fixtures for the next gameweek."""
        # Get all upcoming fixtures
        upcoming = self.get_upcoming_fixtures(db)
        
        if not upcoming:
            return []
        
        # Find the next gameweek (smallest gameweek number)
        next_gameweek = min(fixture.gameweek for fixture in upcoming)
        
        # Return fixtures for that gameweek
        return [f for f in upcoming if f.gameweek == next_gameweek]
    
    def get_team_data(self, db: Session, team_id: int) -> Optional[Team]:
        """Get team data from the database."""
        return db.query(Team).filter(Team.team_id == team_id).first()
    
    def get_all_teams(self, db: Session) -> List[Team]:
        """Get all teams from the database."""
        return db.query(Team).all()
    
    def get_fixture_with_features(self, db: Session, fixture_id: int) -> Optional[Dict]:
        """Get a fixture with its features."""
        fixture = db.query(Fixture).filter(Fixture.fixture_id == fixture_id).first()
        if not fixture:
            return None
        
        features = db.query(Feature).filter(Feature.fixture_id == fixture_id).first()
        
        return {
            'fixture': fixture,
            'features': features.feature_json if features else None
        }
    
    def get_training_data(self, db: Session, limit: Optional[int] = None) -> List[Dict]:
        """Get training data (fixtures with results and features)."""
        query = db.query(Fixture).join(Result).join(Feature).filter(
            Fixture.status == 'finished'
        ).order_by(desc(Fixture.kickoff_utc))
        
        if limit:
            query = query.limit(limit)
        
        fixtures = query.all()
        
        training_data = []
        for fixture in fixtures:
            result = fixture.result
            features = db.query(Feature).filter(Feature.fixture_id == fixture.fixture_id).first()
            
            if result and features:
                # Determine outcome (0: away win, 1: draw, 2: home win)
                if result.home_goals > result.away_goals:
                    outcome = 2  # Home win
                elif result.home_goals == result.away_goals:
                    outcome = 1  # Draw
                else:
                    outcome = 0  # Away win
                
                training_data.append({
                    'fixture_id': fixture.fixture_id,
                    'features': features.feature_json,
                    'outcome': outcome,
                    'home_goals': result.home_goals,
                    'away_goals': result.away_goals
                })
        
        return training_data
    
    def refresh_data(self, db: Session) -> Dict[str, int]:
        """Refresh data from external APIs."""
        print("Starting data refresh...")
        return self.rich_ingestion.ingest_all_data(db)
    
    def get_team_form(self, db: Session, team_id: int, games: int = 5) -> Dict:
        """Get team's recent form."""
        recent_matches = db.query(Fixture).join(Result).filter(
            and_(
                (Fixture.home_team_id == team_id) | (Fixture.away_team_id == team_id),
                Fixture.kickoff_utc < datetime.utcnow(),
                Fixture.status == 'finished'
            )
        ).order_by(desc(Fixture.kickoff_utc)).limit(games).all()
        
        points = 0
        goals_for = 0
        goals_against = 0
        
        for match in recent_matches:
            result = match.result
            if result:
                if match.home_team_id == team_id:
                    # Team was home
                    if result.home_goals > result.away_goals:
                        points += 3
                    elif result.home_goals == result.away_goals:
                        points += 1
                    goals_for += result.home_goals
                    goals_against += result.away_goals
                else:
                    # Team was away
                    if result.away_goals > result.home_goals:
                        points += 3
                    elif result.away_goals == result.home_goals:
                        points += 1
                    goals_for += result.away_goals
                    goals_against += result.home_goals
        
        return {
            'points': points,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'games_played': len(recent_matches)
        }
    
    def get_standings(self, db: Session) -> List[Dict]:
        """Get current standings from team data."""
        teams = db.query(Team).all()
        
        standings = []
        for team in teams:
            if team.coords and 'position' in team.coords:
                standings.append({
                    'team_id': team.team_id,
                    'name': team.name,
                    'short_name': team.short_name,
                    'position': team.coords.get('position', 20),
                    'points': team.coords.get('points', 0),
                    'played_games': team.coords.get('played_games', 0),
                    'won': team.coords.get('won', 0),
                    'draw': team.coords.get('draw', 0),
                    'lost': team.coords.get('lost', 0),
                    'goals_for': team.coords.get('goals_for', 0),
                    'goals_against': team.coords.get('goals_against', 0),
                    'goal_difference': team.coords.get('goal_difference', 0)
                })
        
        # Sort by position
        standings.sort(key=lambda x: x['position'])
        return standings
    
    def is_data_fresh(self, db: Session, max_age_hours: int = 24) -> bool:
        """Check if the data is fresh enough."""
        # Check if we have recent fixtures
        recent_fixture = db.query(Fixture).filter(
            Fixture.last_updated > datetime.utcnow() - timedelta(hours=max_age_hours)
        ).first()
        
        return recent_fixture is not None
    
    def get_data_stats(self, db: Session) -> Dict[str, int]:
        """Get statistics about the data in the database."""
        return {
            'total_teams': db.query(Team).count(),
            'total_fixtures': db.query(Fixture).count(),
            'finished_fixtures': db.query(Fixture).filter(Fixture.status == 'finished').count(),
            'upcoming_fixtures': db.query(Fixture).filter(
                and_(
                    Fixture.kickoff_utc > datetime.utcnow(),
                    Fixture.status.in_(['scheduled', 'timed'])
                )
            ).count(),
            'total_results': db.query(Result).count(),
            'total_features': db.query(Feature).count(),
            'total_predictions': db.query(Prediction).count()
        }
