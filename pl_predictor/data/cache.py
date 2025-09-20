"""Data caching service to avoid API rate limits."""

import requests
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from sqlalchemy.orm import Session
from sqlalchemy import and_

from ..database import Team, Fixture, Prediction
from ..config import settings


class DataCache:
    """Handles caching of team and fixture data to avoid API rate limits."""
    
    def __init__(self):
        self.api_headers = {'X-Auth-Token': settings.football_data_api_key}
        self.base_url = 'https://api.football-data.org/v4'
    
    def get_or_fetch_teams(self, db: Session, team_ids: List[int]) -> Dict[int, Dict]:
        """Get team data from cache or fetch from API if not available."""
        # Check what teams we already have in the database
        existing_teams = db.query(Team).filter(Team.team_id.in_(team_ids)).all()
        existing_team_ids = {team.team_id for team in existing_teams}
        missing_team_ids = set(team_ids) - existing_team_ids
        
        # Convert existing teams to dict format
        team_data = {}
        for team in existing_teams:
            team_data[team.team_id] = {
                'name': team.name,
                'short_name': team.short_name,
                'tla': team.tla or '',
                'crest': team.crest or f"https://crests.football-data.org/{team.team_id}.png"
            }
        
        # Fetch missing teams from API (with rate limiting)
        if missing_team_ids:
            print(f"DEBUG: Fetching {len(missing_team_ids)} missing teams from API")
            for team_id in missing_team_ids:
                try:
                    team_info = self._fetch_team_from_api(team_id)
                    if team_info:
                        # Save to database
                        team = Team(
                            team_id=team_id,
                            name=team_info['name'],
                            short_name=team_info['shortName'],
                            tla=team_info.get('tla', ''),
                            crest=team_info.get('crest', f"https://crests.football-data.org/{team_id}.png")
                        )
                        db.add(team)
                        
                        # Add to return data
                        team_data[team_id] = {
                            'name': team_info['name'],
                            'short_name': team_info['shortName'],
                            'tla': team_info.get('tla', ''),
                            'crest': team_info.get('crest', f"https://crests.football-data.org/{team_id}.png")
                        }
                        
                        # Rate limiting - wait 6 seconds between requests (10 requests per minute)
                        import time
                        time.sleep(6)
                        
                except Exception as e:
                    print(f"Warning: Could not fetch team {team_id}: {e}")
                    # Use fallback data
                    team_data[team_id] = {
                        'name': f'Team {team_id}',
                        'short_name': f'T{team_id}',
                        'tla': '',
                        'crest': f"https://crests.football-data.org/{team_id}.png"
                    }
            
            # Commit all new teams
            db.commit()
        
        return team_data
    
    def _fetch_team_from_api(self, team_id: int) -> Optional[Dict]:
        """Fetch a single team from the API."""
        try:
            response = requests.get(f"{self.base_url}/teams/{team_id}", headers=self.api_headers)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                print(f"Rate limit hit while fetching team {team_id}")
                return None
            raise e
    
    def get_or_fetch_fixtures(self, db: Session, gameweek: Optional[int] = None) -> List[Dict]:
        """Get fixture data from cache or fetch from API if not available."""
        # Check if we have recent fixture data (within last hour)
        cutoff_time = datetime.utcnow() - timedelta(hours=1)
        recent_fixtures = db.query(Fixture).filter(
            and_(
                Fixture.kickoff_utc > datetime.utcnow(),
                Fixture.updated_at > cutoff_time
            )
        ).all()
        
        if recent_fixtures and len(recent_fixtures) >= 5:  # If we have at least 5 recent fixtures
            print("DEBUG: Using cached fixture data")
            return self._convert_fixtures_to_dict(recent_fixtures)
        
        # Fetch fresh data from API
        print("DEBUG: Fetching fresh fixture data from API")
        try:
            response = requests.get(f"{self.base_url}/competitions/PL/matches", headers=self.api_headers)
            response.raise_for_status()
            
            data = response.json()
            all_matches = data.get('matches', [])
            
            # Filter for upcoming matches
            upcoming_matches = [match for match in all_matches 
                              if match.get('status') in ['TIMED', 'SCHEDULED']]
            
            # Find the next gameweek
            if upcoming_matches:
                next_gameweek = min(match.get('matchday', 1) for match in upcoming_matches)
                upcoming_matches = [match for match in upcoming_matches 
                                  if match.get('matchday', 1) == next_gameweek]
                
                print(f"DEBUG: Found {len(upcoming_matches)} matches for gameweek {next_gameweek}")
                
                # Cache the fixtures in the database
                self._cache_fixtures(db, upcoming_matches)
                
                return upcoming_matches
            else:
                print("DEBUG: No upcoming matches found")
                return []
                
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                print("DEBUG: Rate limit hit, using cached data or mock data")
                # Try to use any cached data we have
                if recent_fixtures:
                    return self._convert_fixtures_to_dict(recent_fixtures)
                else:
                    return self._get_mock_fixtures()
            raise e
    
    def _cache_fixtures(self, db: Session, matches: List[Dict]):
        """Cache fixture data in the database."""
        for match in matches:
            # Check if fixture already exists
            existing_fixture = db.query(Fixture).filter(Fixture.fixture_id == match['id']).first()
            
            if existing_fixture:
                # Update existing fixture
                existing_fixture.kickoff_utc = datetime.fromisoformat(match['utcDate'].replace('Z', '+00:00'))
                existing_fixture.status = match.get('status', 'SCHEDULED').lower()
                existing_fixture.updated_at = datetime.utcnow()
            else:
                # Create new fixture
                fixture = Fixture(
                    fixture_id=match['id'],
                    season="2024-25",
                    gameweek=match.get('matchday', 1),
                    kickoff_utc=datetime.fromisoformat(match['utcDate'].replace('Z', '+00:00')),
                    home_team_id=match['homeTeam']['id'],
                    away_team_id=match['awayTeam']['id'],
                    venue=None,
                    referee=None,
                    status=match.get('status', 'SCHEDULED').lower()
                )
                db.add(fixture)
        
        db.commit()
    
    def _convert_fixtures_to_dict(self, fixtures: List[Fixture]) -> List[Dict]:
        """Convert database fixtures to API-like format."""
        result = []
        for fixture in fixtures:
            result.append({
                'id': fixture.fixture_id,
                'utcDate': fixture.kickoff_utc.isoformat() + 'Z',
                'matchday': fixture.gameweek,
                'status': fixture.status.upper(),
                'homeTeam': {
                    'id': fixture.home_team_id,
                    'name': fixture.home_team.name,
                    'shortName': fixture.home_team.short_name,
                    'tla': fixture.home_team.tla or ''
                },
                'awayTeam': {
                    'id': fixture.away_team_id,
                    'name': fixture.away_team.name,
                    'shortName': fixture.away_team.short_name,
                    'tla': fixture.away_team.tla or ''
                }
            })
        return result
    
    def _get_mock_fixtures(self) -> List[Dict]:
        """Get mock fixtures when API is unavailable."""
        return [
            {"id": 537817, "homeTeam": {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "tla": "ARS"}, 
             "awayTeam": {"id": 351, "name": "Nottingham Forest FC", "shortName": "Nottingham", "tla": "NFO"}, 
             "utcDate": "2025-09-13T11:30:00Z", "matchday": 4, "status": "TIMED"},
            {"id": 537818, "homeTeam": {"id": 63, "name": "Fulham FC", "shortName": "Fulham", "tla": "FUL"}, 
             "awayTeam": {"id": 341, "name": "Leeds United FC", "shortName": "Leeds", "tla": "LEE"}, 
             "utcDate": "2025-09-13T14:00:00Z", "matchday": 4, "status": "TIMED"},
            {"id": 537819, "homeTeam": {"id": 354, "name": "Crystal Palace FC", "shortName": "Crystal Palace", "tla": "CRY"}, 
             "awayTeam": {"id": 71, "name": "Sunderland AFC", "shortName": "Sunderland", "tla": "SUN"}, 
             "utcDate": "2025-09-13T14:00:00Z", "matchday": 4, "status": "TIMED"},
            {"id": 537820, "homeTeam": {"id": 62, "name": "Everton FC", "shortName": "Everton", "tla": "EVE"}, 
             "awayTeam": {"id": 58, "name": "Aston Villa FC", "shortName": "Aston Villa", "tla": "AVL"}, 
             "utcDate": "2025-09-13T14:00:00Z", "matchday": 4, "status": "TIMED"},
            {"id": 537821, "homeTeam": {"id": 1044, "name": "AFC Bournemouth", "shortName": "Bournemouth", "tla": "BOU"}, 
             "awayTeam": {"id": 397, "name": "Brighton & Hove Albion FC", "shortName": "Brighton", "tla": "BHA"}, 
             "utcDate": "2025-09-13T14:00:00Z", "matchday": 4, "status": "TIMED"}
        ]
