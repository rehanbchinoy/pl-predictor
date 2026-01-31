"""Database models for Premier League Predictor."""

from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, JSON, Text
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

try:
    from .config import settings
    _database_url = settings.database_url
except ImportError:
    _database_url = "sqlite:///./pl_predictor.db"

# SQLite needs check_same_thread=False for FastAPI
_connect_args = {"check_same_thread": False} if _database_url.startswith("sqlite") else {}
engine = create_engine(_database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class Team(Base):
    """Team information."""
    __tablename__ = "teams"
    
    team_id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    short_name = Column(String(50), nullable=False)
    tla = Column(String(3), nullable=True)  # Three Letter Abbreviation
    crest = Column(String(200), nullable=True)  # Team crest URL
    founded = Column(Integer, nullable=True)
    venue = Column(String(100), nullable=True)
    website = Column(String(200), nullable=True)
    colors = Column(String(100), nullable=True)  # Team colors
    coords = Column(JSON, nullable=True)  # Flexible storage: position, points, market_value, etc.
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    home_fixtures = relationship("Fixture", foreign_keys="Fixture.home_team_id", back_populates="home_team")
    away_fixtures = relationship("Fixture", foreign_keys="Fixture.away_team_id", back_populates="away_team")


class Fixture(Base):
    """Match fixtures."""
    __tablename__ = "fixtures"
    
    fixture_id = Column(Integer, primary_key=True)
    season = Column(String(10), nullable=False)  # e.g., "2023/24"
    gameweek = Column(Integer, nullable=False)
    kickoff_utc = Column(DateTime, nullable=False)
    home_team_id = Column(Integer, ForeignKey("teams.team_id"), nullable=False)
    away_team_id = Column(Integer, ForeignKey("teams.team_id"), nullable=False)
    venue = Column(String(100), nullable=True)
    referee = Column(String(100), nullable=True)
    status = Column(String(20), nullable=False, default="scheduled")  # scheduled, timed, in_play, finished, cancelled
    competition = Column(String(50), nullable=False, default="Premier League")
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    home_team = relationship("Team", foreign_keys=[home_team_id], back_populates="home_fixtures")
    away_team = relationship("Team", foreign_keys=[away_team_id], back_populates="away_fixtures")
    result = relationship("Result", back_populates="fixture", uselist=False)
    predictions = relationship("Prediction", back_populates="fixture")
    odds = relationship("Odds", back_populates="fixture")


class Result(Base):
    """Match results."""
    __tablename__ = "results"
    
    result_id = Column(Integer, primary_key=True)
    fixture_id = Column(Integer, ForeignKey("fixtures.fixture_id"), nullable=False)
    home_goals = Column(Integer, nullable=True)
    away_goals = Column(Integer, nullable=True)
    home_goals_halftime = Column(Integer, nullable=True)
    away_goals_halftime = Column(Integer, nullable=True)
    home_goals_extra_time = Column(Integer, nullable=True)
    away_goals_extra_time = Column(Integer, nullable=True)
    home_goals_penalties = Column(Integer, nullable=True)
    away_goals_penalties = Column(Integer, nullable=True)
    full_time_result = Column(String(10), nullable=True)  # "HOME_WIN", "DRAW", "AWAY_WIN"
    half_time_result = Column(String(10), nullable=True)
    winner = Column(String(10), nullable=True)  # "HOME_TEAM", "DRAW", "AWAY_TEAM"
    duration = Column(String(20), nullable=True)  # "REGULAR", "EXTRA_TIME", "PENALTY_SHOOTOUT"
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    fixture = relationship("Fixture", back_populates="result")


class Feature(Base):
    """Feature data for machine learning models."""
    __tablename__ = "features"
    
    feature_id = Column(Integer, primary_key=True, autoincrement=True)
    fixture_id = Column(Integer, ForeignKey("fixtures.fixture_id"), nullable=False)
    feature_name = Column(String(100), nullable=True)  # Legacy normalized format
    feature_value = Column(Float, nullable=True)
    feature_category = Column(String(50), nullable=True)  # e.g., "team_stats", "form", "elo"
    feature_json = Column(JSON, nullable=True)  # Full feature dict for ML models
    version = Column(String(20), nullable=True)
    calculated_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    fixture = relationship("Fixture")


class Prediction(Base):
    """Model predictions."""
    __tablename__ = "predictions"
    
    prediction_id = Column(Integer, primary_key=True)
    fixture_id = Column(Integer, ForeignKey("fixtures.fixture_id"), nullable=False)
    model_id = Column(String(50), nullable=False)  # e.g., "logistic_regression_v1"
    p_home = Column(Float, nullable=False)
    p_draw = Column(Float, nullable=False)
    p_away = Column(Float, nullable=False)
    confidence = Column(Float, nullable=True)
    predicted_outcome = Column(String(20), nullable=True)  # "home_win", "draw", "away_win"
    prediction_metadata = Column(JSON, nullable=True)  # Additional model-specific data
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    fixture = relationship("Fixture", back_populates="predictions")


class Bookmaker(Base):
    """Bookmaker information from odds API."""
    __tablename__ = "bookmakers"
    
    bookmaker_id = Column(String(50), primary_key=True)
    title = Column(String(100), nullable=False)
    last_update = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)


class Odds(Base):
    """Odds data for fixtures."""
    __tablename__ = "odds"
    
    odds_id = Column(Integer, primary_key=True)
    fixture_id = Column(Integer, ForeignKey("fixtures.fixture_id"), nullable=False)
    bookmaker_id = Column(String(50), ForeignKey("bookmakers.bookmaker_id"), nullable=False)
    sport_key = Column(String(50), nullable=False)  # e.g., "soccer_epl"
    commence_time = Column(DateTime, nullable=False)
    h2h_odds = Column(JSON)  # Head-to-head odds data
    spreads_odds = Column(JSON)  # Spread betting odds
    totals_odds = Column(JSON)  # Over/under odds
    p_home_odds = Column(Float)  # Calculated home win probability
    p_draw_odds = Column(Float)  # Calculated draw probability
    p_away_odds = Column(Float)  # Calculated away win probability
    last_update = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    fixture = relationship("Fixture", back_populates="odds", overlaps="odds")
    bookmaker = relationship("Bookmaker")


class Model(Base):
    """Model metadata and performance tracking."""
    __tablename__ = "models"
    
    model_id = Column(String(50), primary_key=True)
    model_type = Column(String(50), nullable=False)  # e.g., "LogisticRegression", "XGBoost"
    model_version = Column(String(20), nullable=False, default="v1")
    is_active = Column(Boolean, default=True)
    training_date = Column(DateTime, default=datetime.utcnow)
    performance_metrics = Column(JSON, nullable=True)
    model_parameters = Column(JSON, nullable=True)
    feature_importance = Column(JSON, nullable=True)
    training_data_size = Column(Integer, nullable=True)
    validation_accuracy = Column(Float, nullable=True)
    validation_log_loss = Column(Float, nullable=True)
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)


class Standing(Base):
    """League standings data."""
    __tablename__ = "standings"
    
    standing_id = Column(Integer, primary_key=True)
    season = Column(String(10), nullable=False)
    gameweek = Column(Integer, nullable=False)
    team_id = Column(Integer, ForeignKey("teams.team_id"), nullable=False)
    position = Column(Integer, nullable=False)
    points = Column(Integer, nullable=False)
    played = Column(Integer, nullable=False)
    won = Column(Integer, nullable=False)
    drawn = Column(Integer, nullable=False)
    lost = Column(Integer, nullable=False)
    goals_for = Column(Integer, nullable=False)
    goals_against = Column(Integer, nullable=False)
    goal_difference = Column(Integer, nullable=False)
    form = Column(String(20), nullable=True)  # Last 5 results as string
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    team = relationship("Team")


class Player(Base):
    """Player information."""
    __tablename__ = "players"
    
    player_id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    position = Column(String(20), nullable=True)
    team_id = Column(Integer, ForeignKey("teams.team_id"), nullable=True)
    nationality = Column(String(50), nullable=True)
    date_of_birth = Column(DateTime, nullable=True)
    market_value = Column(Integer, nullable=True)  # In euros
    jersey_number = Column(Integer, nullable=True)
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    team = relationship("Team")
