"""Pydantic models for API responses."""

from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class DataRefreshResponse(BaseModel):
    """Response for data refresh operations."""

    status: str = "success"
    message: str = "Data refreshed successfully"
    fixtures_ingested: int = 0
    results_ingested: int = 0


class ModelTrainResponse(BaseModel):
    """Response for model training operations."""

    status: str = "success"
    message: str = "Model trained successfully"
    model_id: Optional[str] = None


class DataStatsResponse(BaseModel):
    """Response for data statistics."""

    total_teams: int = 0
    total_fixtures: int = 0
    finished_fixtures: int = 0
    upcoming_fixtures: int = 0
    total_results: int = 0
    total_features: int = 0
    total_predictions: int = 0


class StandingEntry(BaseModel):
    """Single standing entry."""

    team_id: int
    name: str
    short_name: str
    position: int
    points: int
    played_games: int
    won: int
    draw: int
    lost: int
    goals_for: int
    goals_against: int
    goal_difference: int


class StandingsResponse(BaseModel):
    """Response for standings."""

    standings: List[StandingEntry] = []
    season: Optional[str] = None
    gameweek: Optional[int] = None


class PredictionResponse(BaseModel):
    """Generic prediction response - used for type hints."""

    predictions: List[Dict[str, Any]] = []
    status: str = "success"
    model_type: str = "ml"
