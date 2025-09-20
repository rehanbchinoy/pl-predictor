"""Data ingestion from various sources."""

import requests
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import os
import json
from pathlib import Path

from ..config import settings


class FootballDataIngestion:
    """Ingest data from football-data.org API."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.football_data_api_key
        self.base_url = "https://api.football-data.org/v4"
        self.headers = {"X-Auth-Token": self.api_key} if self.api_key else {}
    
    def get_competitions(self) -> List[Dict]:
        """Get available competitions."""
        response = requests.get(f"{self.base_url}/competitions", headers=self.headers)
        response.raise_for_status()
        return response.json()["competitions"]
    
    def get_teams(self, competition_code: str = "PL") -> List[Dict]:
        """Get teams for a competition."""
        response = requests.get(
            f"{self.base_url}/competitions/{competition_code}/teams",
            headers=self.headers
        )
        response.raise_for_status()
        return response.json()["teams"]
    
    def get_fixtures(self, competition_code: str = "PL", season: Optional[str] = None) -> List[Dict]:
        """Get fixtures for a competition."""
        url = f"{self.base_url}/competitions/{competition_code}/matches"
        params = {}
        if season:
            params["season"] = season
        
        response = requests.get(url, headers=self.headers, params=params)
        response.raise_for_status()
        return response.json()["matches"]
    
    def get_all_matches(self) -> List[Dict]:
        """Get all matches using the working /matches endpoint."""
        response = requests.get(f"{self.base_url}/matches", headers=self.headers)
        response.raise_for_status()
        return response.json()["matches"]
    
    def get_premier_league_matches(self) -> List[Dict]:
        """Get Premier League matches from the working endpoint."""
        all_matches = self.get_all_matches()
        pl_matches = []
        
        for match in all_matches:
            competition = match.get('competition', {})
            if competition.get('name') == 'Premier League':
                pl_matches.append(match)
        
        return pl_matches
    
    def get_standings(self, competition_code: str = "PL", season: Optional[str] = None) -> List[Dict]:
        """Get league standings."""
        url = f"{self.base_url}/competitions/{competition_code}/standings"
        params = {}
        if season:
            params["season"] = season
        
        response = requests.get(url, headers=self.headers, params=params)
        response.raise_for_status()
        return response.json()["standings"][0]["table"]


class OddsIngestion:
    """Ingest odds data from TheOddsAPI."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.odds_api_key
        self.base_url = "https://api.the-odds-api.com/v4"
    
    def get_soccer_odds(self, sport: str = "soccer_epl", markets: str = "h2h") -> List[Dict]:
        """Get soccer odds."""
        url = f"{self.base_url}/sports/{sport}/odds"
        params = {
            "apiKey": self.api_key,
            "regions": "uk",
            "markets": markets,
            "oddsFormat": "decimal"
        }
        
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json()


class DataCache:
    """Cache data locally to avoid API rate limits."""
    
    def __init__(self, cache_dir: str = None):
        self.cache_dir = Path(cache_dir or settings.data_dir) / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def get_cached_data(self, key: str, max_age_hours: int = 24) -> Optional[Dict]:
        """Get cached data if it exists and is not expired."""
        cache_file = self.cache_dir / f"{key}.json"
        
        if not cache_file.exists():
            return None
        
        # Check if cache is expired
        cache_time = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if datetime.now() - cache_time > timedelta(hours=max_age_hours):
            cache_file.unlink()
            return None
        
        with open(cache_file, 'r') as f:
            return json.load(f)
    
    def cache_data(self, key: str, data: Dict) -> None:
        """Cache data."""
        cache_file = self.cache_dir / f"{key}.json"
        with open(cache_file, 'w') as f:
            json.dump(data, f, default=str)


class DataIngestionPipeline:
    """Main data ingestion pipeline."""
    
    def __init__(self):
        self.football_data = FootballDataIngestion()
        self.odds = OddsIngestion()
        self.cache = DataCache()
    
    def ingest_teams(self, competition_code: str = "PL") -> List[Dict]:
        """Ingest team data."""
        cache_key = f"teams_{competition_code}"
        cached_data = self.cache.get_cached_data(cache_key, max_age_hours=24*7)  # Cache for a week
        
        if cached_data:
            return cached_data
        
        teams = self.football_data.get_teams(competition_code)
        self.cache.cache_data(cache_key, teams)
        return teams
    
    def ingest_fixtures(self, competition_code: str = "PL", season: str = None) -> List[Dict]:
        """Ingest fixture data."""
        if not season:
            season = f"{datetime.now().year}-{str(datetime.now().year + 1)[2:]}"
        
        cache_key = f"fixtures_{competition_code}_{season}"
        cached_data = self.cache.get_cached_data(cache_key, max_age_hours=6)  # Cache for 6 hours
        
        if cached_data:
            return cached_data
        
        fixtures = self.football_data.get_fixtures(competition_code, season)
        self.cache.cache_data(cache_key, fixtures)
        return fixtures
    
    def ingest_odds(self) -> List[Dict]:
        """Ingest odds data."""
        cache_key = "odds_epl"
        cached_data = self.cache.get_cached_data(cache_key, max_age_hours=1)  # Cache for 1 hour
        
        if cached_data:
            return cached_data
        
        odds = self.odds.get_soccer_odds()
        self.cache.cache_data(cache_key, odds)
        return odds
