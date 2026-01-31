"""Rich data ingestion service for comprehensive team and match data."""

import requests
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc

from ..database import Team, Fixture, Result, Feature
from ..config import settings


class RichDataIngestion:
    """Comprehensive data ingestion service for training ML models."""
    
    def __init__(self):
        self.api_headers = {'X-Auth-Token': settings.football_data_api_key}
        self.base_url = 'https://api.football-data.org/v4'
        self.rate_limit_delay = 6  # 6 seconds between requests (10 per minute)
    
    def ingest_all_data(self, db: Session, include_historical: bool = True) -> Dict[str, int]:
        """Ingest all available data for current and historical seasons."""
        results = {
            'teams_updated': 0,
            'fixtures_updated': 0,
            'results_updated': 0,
            'features_generated': 0
        }
        
        print("Starting comprehensive data ingestion...")
        
        # 1. Get all Premier League teams
        teams = self._get_premier_league_teams()
        results['teams_updated'] = self._update_teams(db, teams)
        
        # 2. Get matches for current season
        matches = self._get_all_premier_league_matches()
        results['fixtures_updated'] = self._update_fixtures(db, matches)
        
        # 3. Get historical data if requested
        if include_historical:
            historical_matches = self._get_historical_matches()
            results['fixtures_updated'] += self._update_fixtures(db, historical_matches)
        
        # 4. Get detailed team data (squad, market value, etc.)
        self._update_team_details(db, teams)
        
        # 5. Get standings data
        standings = self._get_standings()
        self._update_standings_data(db, standings)
        
        # 6. Generate features for all fixtures
        results['features_generated'] = self._generate_features(db)
        
        print(f"Data ingestion complete: {results}")
        return results
    
    def _get_premier_league_teams(self) -> List[Dict]:
        """Get all Premier League teams."""
        print("Fetching Premier League teams...")
        response = requests.get(f"{self.base_url}/competitions/PL/teams", headers=self.api_headers)
        response.raise_for_status()
        
        data = response.json()
        teams = data.get('teams', [])
        print(f"Found {len(teams)} Premier League teams")
        
        time.sleep(self.rate_limit_delay)
        return teams
    
    def _get_all_premier_league_matches(self) -> List[Dict]:
        """Get all Premier League matches for the current season."""
        print("Fetching all Premier League matches...")
        response = requests.get(f"{self.base_url}/competitions/PL/matches", headers=self.api_headers)
        response.raise_for_status()
        
        data = response.json()
        matches = data.get('matches', [])
        print(f"Found {len(matches)} Premier League matches")
        
        time.sleep(self.rate_limit_delay)
        return matches
    
    def _get_historical_matches(self) -> List[Dict]:
        """Get historical Premier League matches from previous seasons."""
        print("Fetching historical Premier League matches...")
        all_matches = []
        
        # Get data for the last 2 seasons (2022-23, 2023-24)
        historical_seasons = [
            {'year': 2022, 'season': '2022-23'},
            {'year': 2023, 'season': '2023-24'}
        ]
        
        for season_info in historical_seasons:
            try:
                print(f"Fetching matches for season {season_info['season']}...")
                
                # Get matches for this season
                response = requests.get(
                    f"{self.base_url}/competitions/PL/matches",
                    headers=self.api_headers,
                    params={'season': season_info['year']}
                )
                response.raise_for_status()
                
                data = response.json()
                matches = data.get('matches', [])
                
                # Add season information to each match
                for match in matches:
                    match['season'] = season_info['season']
                
                all_matches.extend(matches)
                print(f"Found {len(matches)} matches for {season_info['season']}")
                
                time.sleep(self.rate_limit_delay)
                
            except Exception as e:
                print(f"Error fetching data for season {season_info['season']}: {e}")
                continue
        
        print(f"Total historical matches found: {len(all_matches)}")
        return all_matches
    
    def _get_standings(self) -> Dict:
        """Get Premier League standings."""
        print("Fetching Premier League standings...")
        response = requests.get(f"{self.base_url}/competitions/PL/standings", headers=self.api_headers)
        response.raise_for_status()
        
        data = response.json()
        print("Standings data retrieved")
        
        time.sleep(self.rate_limit_delay)
        return data
    
    def _update_teams(self, db: Session, teams: List[Dict]) -> int:
        """Update teams in the database."""
        updated_count = 0
        
        for team_data in teams:
            team_id = team_data['id']
            
            # Check if team exists
            existing_team = db.query(Team).filter(Team.team_id == team_id).first()
            
            if existing_team:
                # Update existing team
                existing_team.name = team_data['name']
                existing_team.short_name = team_data['shortName']
                existing_team.tla = team_data.get('tla', '')
                existing_team.crest = team_data.get('crest', f"https://crests.football-data.org/{team_id}.png")
                existing_team.coords = {
                    'lat': team_data.get('area', {}).get('id', 0),
                    'lng': 0  # API doesn't provide coordinates
                }
            else:
                # Create new team
                team = Team(
                    team_id=team_id,
                    name=team_data['name'],
                    short_name=team_data['shortName'],
                    tla=team_data.get('tla', ''),
                    crest=team_data.get('crest', f"https://crests.football-data.org/{team_id}.png"),
                    coords={
                        'lat': team_data.get('area', {}).get('id', 0),
                        'lng': 0
                    }
                )
                db.add(team)
            
            updated_count += 1
        
        db.commit()
        return updated_count
    
    def _update_fixtures(self, db: Session, matches: List[Dict]) -> int:
        """Update fixtures in the database."""
        updated_count = 0
        skipped_count = 0
        
        for match_data in matches:
            fixture_id = match_data['id']
            home_team_id = match_data['homeTeam']['id']
            away_team_id = match_data['awayTeam']['id']
            
            # Check if both teams exist in our database
            home_team_exists = db.query(Team).filter(Team.team_id == home_team_id).first() is not None
            away_team_exists = db.query(Team).filter(Team.team_id == away_team_id).first() is not None
            
            if not (home_team_exists and away_team_exists):
                skipped_count += 1
                continue
            
            # Check if fixture exists
            existing_fixture = db.query(Fixture).filter(Fixture.fixture_id == fixture_id).first()
            
            # Parse match date
            match_date = datetime.fromisoformat(match_data['utcDate'].replace('Z', '+00:00'))
            
            if existing_fixture:
                # Update existing fixture
                existing_fixture.kickoff_utc = match_date
                existing_fixture.status = match_data.get('status', 'SCHEDULED').lower()
                existing_fixture.venue = match_data.get('venue', '')
                existing_fixture.referee = match_data.get('referee', '')
            else:
                # Create new fixture
                # Football Data API v4 returns season as dict {startDate, endDate, ...}
                season_data = match_data.get('season', {})
                if isinstance(season_data, dict) and season_data.get('startDate'):
                    start_year = int(season_data['startDate'][:4])
                    end_year = int(season_data.get('endDate', '')[:4]) if season_data.get('endDate') else start_year + 1
                    season = f"{start_year}/{str(end_year)[-2:]}"
                else:
                    season = str(season_data) if season_data else '2024-25'

                fixture = Fixture(
                    fixture_id=fixture_id,
                    season=season,
                    gameweek=match_data.get('matchday', 1),
                    kickoff_utc=match_date,
                    home_team_id=home_team_id,
                    away_team_id=away_team_id,
                    venue=match_data.get('venue', ''),
                    referee=match_data.get('referee', ''),
                    status=match_data.get('status', 'SCHEDULED').lower()
                )
                db.add(fixture)
            
            # Update result if match is finished
            if match_data.get('status') == 'FINISHED' and 'score' in match_data:
                self._update_result(db, fixture_id, match_data['score'])
            
            updated_count += 1
        
        if skipped_count > 0:
            print(f"Skipped {skipped_count} fixtures with unknown teams")
        
        db.commit()
        return updated_count
    
    def _update_result(self, db: Session, fixture_id: int, score_data: Dict):
        """Update match result in the database."""
        full_time = score_data.get('fullTime', {})
        home_goals = full_time.get('home', 0)
        away_goals = full_time.get('away', 0)
        
        # Check if result exists
        existing_result = db.query(Result).filter(Result.fixture_id == fixture_id).first()
        
        if existing_result:
            # Update existing result
            existing_result.home_goals = home_goals
            existing_result.away_goals = away_goals
        else:
            # Create new result
            result = Result(
                fixture_id=fixture_id,
                home_goals=home_goals,
                away_goals=away_goals
            )
            db.add(result)
    
    def _update_team_details(self, db: Session, teams: List[Dict]):
        """Update detailed team information."""
        print("Updating detailed team information...")
        
        for team_data in teams:
            team_id = team_data['id']
            
            try:
                # Get detailed team information
                response = requests.get(f"{self.base_url}/teams/{team_id}", headers=self.api_headers)
                if response.status_code == 200:
                    detailed_data = response.json()
                    
                    # Update team with additional data
                    team = db.query(Team).filter(Team.team_id == team_id).first()
                    if team:
                        # Store additional data in coords field for now
                        team.coords = {
                            'lat': detailed_data.get('area', {}).get('id', 0),
                            'lng': 0,
                            'market_value': detailed_data.get('marketValue', 0),
                            'founded': detailed_data.get('founded', 0),
                            'venue': detailed_data.get('venue', ''),
                            'club_colors': detailed_data.get('clubColors', '')
                        }
                
                time.sleep(self.rate_limit_delay)
                
            except Exception as e:
                print(f"Error updating team {team_id}: {e}")
                continue
        
        db.commit()
    
    def _update_standings_data(self, db: Session, standings_data: Dict):
        """Update standings data for teams."""
        print("Updating standings data...")
        
        standings = standings_data.get('standings', [])
        if not standings:
            return
        
        # Get the main table (usually the first one)
        table = standings[0].get('table', [])
        
        for position_data in table:
            team_id = position_data['team']['id']
            team = db.query(Team).filter(Team.team_id == team_id).first()
            
            if team:
                # Store standings data in coords field
                current_coords = team.coords or {}
                current_coords.update({
                    'position': position_data['position'],
                    'points': position_data['points'],
                    'played_games': position_data['playedGames'],
                    'won': position_data['won'],
                    'draw': position_data['draw'],
                    'lost': position_data['lost'],
                    'goals_for': position_data['goalsFor'],
                    'goals_against': position_data['goalsAgainst'],
                    'goal_difference': position_data['goalDifference']
                })
                team.coords = current_coords
        
        db.commit()
    
    def _generate_features(self, db: Session) -> int:
        """Generate features for all fixtures."""
        print("Generating features for fixtures...")
        
        # Get all fixtures
        fixtures = db.query(Fixture).all()
        features_generated = 0
        
        for fixture in fixtures:
            try:
                # Generate features for this fixture
                features = self._create_fixture_features(fixture, db)
                
                # Check if features already exist
                existing_features = db.query(Feature).filter(
                    Feature.fixture_id == fixture.fixture_id
                ).first()
                
                if existing_features:
                    # Update existing features
                    existing_features.feature_json = features
                    existing_features.version = "v1.0"
                else:
                    # Create new features
                    feature = Feature(
                        fixture_id=fixture.fixture_id,
                        feature_json=features,
                        version="v1.0"
                    )
                    db.add(feature)
                
                features_generated += 1
                
            except Exception as e:
                print(f"Error generating features for fixture {fixture.fixture_id}: {e}")
                continue
        
        db.commit()
        return features_generated
    
    def _create_fixture_features(self, fixture: Fixture, db: Session) -> Dict:
        """Create feature vector for a fixture."""
        home_team = fixture.home_team
        away_team = fixture.away_team
        
        # Get recent form for both teams
        home_form = self._get_team_form(db, home_team.team_id, fixture.kickoff_utc)
        away_form = self._get_team_form(db, away_team.team_id, fixture.kickoff_utc)
        
        # Get head-to-head record
        h2h_record = self._get_head_to_head(db, home_team.team_id, away_team.team_id, fixture.kickoff_utc)
        
        features = {
            # Basic fixture info
            'fixture_id': fixture.fixture_id,
            'gameweek': fixture.gameweek,
            'is_home_advantage': True,  # Always true for home team
            
            # Team market values
            'home_market_value': home_team.coords.get('market_value', 0) if home_team.coords else 0,
            'away_market_value': away_team.coords.get('market_value', 0) if away_team.coords else 0,
            
            # Current standings
            'home_position': home_team.coords.get('position', 20) if home_team.coords else 20,
            'away_position': away_team.coords.get('position', 20) if away_team.coords else 20,
            'home_points': home_team.coords.get('points', 0) if home_team.coords else 0,
            'away_points': away_team.coords.get('points', 0) if away_team.coords else 0,
            
            # Recent form (last 5 games)
            'home_form_points': home_form['points'],
            'away_form_points': away_form['points'],
            'home_form_goals_for': home_form['goals_for'],
            'away_form_goals_for': away_form['goals_for'],
            'home_form_goals_against': home_form['goals_against'],
            'away_form_goals_against': away_form['goals_against'],
            
            # Head-to-head record
            'h2h_home_wins': h2h_record['home_wins'],
            'h2h_away_wins': h2h_record['away_wins'],
            'h2h_draws': h2h_record['draws'],
            
            # Time-based features
            'days_since_last_match_home': home_form['days_since_last_match'],
            'days_since_last_match_away': away_form['days_since_last_match'],
            
            # Derived features
            'market_value_ratio': self._safe_divide(home_team.coords.get('market_value', 0), away_team.coords.get('market_value', 1)) if home_team.coords and away_team.coords else 1,
            'position_difference': (home_team.coords.get('position', 20) - away_team.coords.get('position', 20)) if home_team.coords and away_team.coords else 0,
            'points_difference': (home_team.coords.get('points', 0) - away_team.coords.get('points', 0)) if home_team.coords and away_team.coords else 0
        }
        
        return features
    
    def _get_team_form(self, db: Session, team_id: int, before_date: datetime, games: int = 5) -> Dict:
        """Get team's recent form."""
        # Get recent finished matches for this team
        recent_matches = db.query(Fixture).join(Result).filter(
            and_(
                (Fixture.home_team_id == team_id) | (Fixture.away_team_id == team_id),
                Fixture.kickoff_utc < before_date,
                Fixture.status == 'finished'
            )
        ).order_by(desc(Fixture.kickoff_utc)).limit(games).all()
        
        points = 0
        goals_for = 0
        goals_against = 0
        days_since_last_match = 999
        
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
                
                # Calculate days since last match
                if days_since_last_match == 999:
                    days_since_last_match = (before_date - match.kickoff_utc).days
        
        return {
            'points': points,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'days_since_last_match': days_since_last_match
        }
    
    def _get_head_to_head(self, db: Session, home_team_id: int, away_team_id: int, before_date: datetime) -> Dict:
        """Get head-to-head record between two teams."""
        h2h_matches = db.query(Fixture).join(Result).filter(
            and_(
                Fixture.home_team_id == home_team_id,
                Fixture.away_team_id == away_team_id,
                Fixture.kickoff_utc < before_date,
                Fixture.status == 'finished'
            )
        ).all()
        
        home_wins = 0
        away_wins = 0
        draws = 0
        
        for match in h2h_matches:
            result = match.result
            if result:
                if result.home_goals > result.away_goals:
                    home_wins += 1
                elif result.away_goals > result.home_goals:
                    away_wins += 1
                else:
                    draws += 1
        
        return {
            'home_wins': home_wins,
            'away_wins': away_wins,
            'draws': draws
        }
    
    def _safe_divide(self, numerator: float, denominator: float) -> float:
        """Safely divide two numbers, returning 1 if denominator is 0."""
        return numerator / denominator if denominator != 0 else 1.0
