"""Odds data ingestion service for The Odds API integration."""

import requests
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import and_, desc, or_
from sqlalchemy.exc import SQLAlchemyError

from ..database import Team, Fixture, Bookmaker, Odds
from ..config import settings

# Set up logging
logger = logging.getLogger(__name__)


class OddsDataIngestion:
    """Odds data ingestion service for The Odds API."""
    
    def __init__(self):
        self.api_key = settings.odds_api_key
        self.base_url = 'https://api.the-odds-api.com/v4'
        self.rate_limit_delay = 1  # 1 second between requests
        
        if not self.api_key:
            logger.warning("ODDS_API_KEY not set - odds ingestion endpoints will fail until configured")
    
    def get_sports(self) -> List[Dict]:
        """Get list of available sports from the API."""
        try:
            logger.info(f"Fetching sports from {self.base_url}/sports")
            response = requests.get(
                f'{self.base_url}/sports',
                params={'api_key': self.api_key},
                timeout=30
            )
            
            if response.status_code != 200:
                logger.error(f'Failed to get sports: {response.status_code} - {response.text}')
                raise Exception(f'Failed to get sports: {response.status_code} - {response.text}')
            
            sports = response.json()
            logger.info(f"Successfully fetched {len(sports)} sports")
            return sports
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error fetching sports: {e}")
            raise Exception(f"Request error fetching sports: {e}")
        except Exception as e:
            logger.error(f"Unexpected error fetching sports: {e}")
            raise
    
    def get_soccer_sports(self) -> List[Dict]:
        """Get soccer-related sports from the API."""
        sports = self.get_sports()
        soccer_sports = [sport for sport in sports if 'soccer' in sport['key'].lower()]
        return soccer_sports
    
    def get_premier_league_sport_key(self) -> Optional[str]:
        """Get the sport key for Premier League."""
        sports = self.get_sports()
        for sport in sports:
            if 'premier' in sport['title'].lower() or 'epl' in sport['key'].lower():
                return sport['key']
        return None
    
    def get_odds_for_sport(
        self, 
        sport_key: str, 
        regions: str = 'us',
        markets: str = 'h2h,spreads',
        odds_format: str = 'decimal',
        date_format: str = 'iso'
    ) -> List[Dict]:
        """Get odds data for a specific sport."""
        
        response = requests.get(
            f'{self.base_url}/sports/{sport_key}/odds',
            params={
                'api_key': self.api_key,
                'regions': regions,
                'markets': markets,
                'oddsFormat': odds_format,
                'dateFormat': date_format,
            }
        )
        
        if response.status_code != 200:
            raise Exception(f'Failed to get odds: {response.status_code} - {response.text}')
        
        # Check usage quota
        remaining_requests = response.headers.get('x-requests-remaining', 'Unknown')
        used_requests = response.headers.get('x-requests-used', 'Unknown')
        print(f'Odds API usage - Remaining: {remaining_requests}, Used: {used_requests}')
        
        return response.json()
    
    def convert_decimal_odds_to_probability(self, decimal_odds: float) -> float:
        """Convert decimal odds to implied probability."""
        if decimal_odds <= 0:
            return 0.0
        return 1.0 / decimal_odds
    
    def calculate_probabilities_from_h2h_odds(self, h2h_odds: List[Dict], home_team_name: str = None, away_team_name: str = None) -> Tuple[float, float, float]:
        """Calculate home, draw, away probabilities from head-to-head odds."""
        # The Odds API returns outcomes in order that may vary: [team1, team2, draw]
        # We need to identify which team is home vs away based on team names
        
        if len(h2h_odds) != 3:
            # Fallback for unexpected format
            return 0.0, 0.0, 0.0
        
        # Find draw odds (always last or clearly labeled)
        draw_odds = None
        team_odds = []
        
        for outcome in h2h_odds:
            name = outcome['name'].lower()
            if 'draw' in name or 'x' in name:
                draw_odds = outcome['price']
            else:
                team_odds.append(outcome)
        
        if draw_odds is None or len(team_odds) != 2:
            return 0.0, 0.0, 0.0
        
        # If we have team names, try to match them to determine home/away
        if home_team_name and away_team_name:
            home_odds = None
            away_odds = None
            
            for team_outcome in team_odds:
                team_name = team_outcome['name'].lower()
                if self._team_name_matches(team_name, home_team_name.lower()):
                    home_odds = team_outcome['price']
                elif self._team_name_matches(team_name, away_team_name.lower()):
                    away_odds = team_outcome['price']
            
            if home_odds and away_odds:
                p_home = self.convert_decimal_odds_to_probability(home_odds)
                p_away = self.convert_decimal_odds_to_probability(away_odds)
                p_draw = self.convert_decimal_odds_to_probability(draw_odds)
            else:
                # Fallback to order-based assignment
                p_home = self.convert_decimal_odds_to_probability(team_odds[0]['price'])
                p_away = self.convert_decimal_odds_to_probability(team_odds[1]['price'])
                p_draw = self.convert_decimal_odds_to_probability(draw_odds)
        else:
            # Fallback: assume first team is home, second is away
            p_home = self.convert_decimal_odds_to_probability(team_odds[0]['price'])
            p_away = self.convert_decimal_odds_to_probability(team_odds[1]['price'])
            p_draw = self.convert_decimal_odds_to_probability(draw_odds)
        
        # Normalize probabilities (bookmakers typically overround)
        total_prob = p_home + p_draw + p_away
        if total_prob > 0:
            p_home = p_home / total_prob
            p_draw = p_draw / total_prob
            p_away = p_away / total_prob
        
        return p_home, p_draw, p_away
    
    def _team_name_matches(self, odds_name: str, fixture_name: str) -> bool:
        """Check if team names match (handles variations in naming)."""
        # Handle common abbreviations first (before cleaning)
        abbreviations = {
            'man city': 'manchester city',
            'man utd': 'manchester united',
            'man united': 'manchester united',
            'west ham': 'west ham united',
            'newcastle': 'newcastle united',
            'brighton': 'brighton & hove albion',
            'spurs': 'tottenham hotspur',
            'tottenham': 'tottenham hotspur'
        }
        
        # Check if one is an abbreviation of the other
        for abbr, full in abbreviations.items():
            if (odds_name.lower() == abbr and fixture_name.lower() == full) or \
               (odds_name.lower() == full and fixture_name.lower() == abbr):
                return True
        
        # Remove common suffixes and prefixes
        odds_clean = odds_name.replace(' fc', '').replace(' united', '').replace(' city', '').strip()
        fixture_clean = fixture_name.replace(' fc', '').replace(' united', '').replace(' city', '').strip()
        
        # Check exact match first
        if odds_clean == fixture_clean:
            return True
        
        # For partial matches, ensure one is a significant substring of the other
        # Avoid false positives like "manchester united" matching "manchester city"
        # Only allow partial matches if the difference is substantial
        if len(odds_clean) > 3 and len(fixture_clean) > 3 and odds_clean != fixture_clean:
            # Calculate similarity ratio
            longer = max(odds_clean, fixture_clean, key=len)
            shorter = min(odds_clean, fixture_clean, key=len)
            
            # Only match if the shorter string is at least 70% of the longer one
            # and the longer one contains the shorter one
            if shorter in longer and len(shorter) >= len(longer) * 0.7:
                return True
        
        return False
    
    def match_odds_to_fixtures(self, odds_data: List[Dict], db: Session) -> List[Dict]:
        """Match odds data to existing fixtures in the database."""
        matched_odds = []
        
        for odds_item in odds_data:
            home_team_name = odds_item['home_team']
            away_team_name = odds_item['away_team']
            commence_time = datetime.fromisoformat(odds_item['commence_time'].replace('Z', '+00:00'))
            
            # Find matching fixture
            from sqlalchemy import alias
            home_team_alias = alias(Team)
            away_team_alias = alias(Team)
            
            fixture = db.query(Fixture).join(
                home_team_alias, Fixture.home_team_id == home_team_alias.c.team_id
            ).join(
                away_team_alias, Fixture.away_team_id == away_team_alias.c.team_id
            ).filter(
                and_(
                    or_(
                        home_team_alias.c.name.ilike(f'%{home_team_name}%'),
                        home_team_alias.c.short_name.ilike(f'%{home_team_name}%')
                    ),
                    or_(
                        away_team_alias.c.name.ilike(f'%{away_team_name}%'),
                        away_team_alias.c.short_name.ilike(f'%{away_team_name}%')
                    ),
                    Fixture.kickoff_utc >= commence_time - timedelta(hours=2),
                    Fixture.kickoff_utc <= commence_time + timedelta(hours=2)
                )
            ).first()
            
            if fixture:
                odds_item['matched_fixture'] = fixture
                matched_odds.append(odds_item)
            else:
                print(f"No fixture found for {home_team_name} vs {away_team_name} at {commence_time}")
        
        return matched_odds
    
    def update_bookmakers(self, odds_data: List[Dict], db: Session) -> Dict[str, Bookmaker]:
        """Update bookmakers table with new bookmakers."""
        bookmakers = {}
        
        for odds_item in odds_data:
            for bookmaker_data in odds_item.get('bookmakers', []):
                bookmaker_id = bookmaker_data['key']
                title = bookmaker_data['title']
                last_update = datetime.fromisoformat(
                    bookmaker_data['last_update'].replace('Z', '+00:00')
                )
                
                if bookmaker_id not in bookmakers:
                    bookmaker = db.query(Bookmaker).filter(Bookmaker.bookmaker_id == bookmaker_id).first()
                    
                    if not bookmaker:
                        bookmaker = Bookmaker(
                            bookmaker_id=bookmaker_id,
                            title=title,
                            last_update=last_update
                        )
                        db.add(bookmaker)
                        bookmakers[bookmaker_id] = bookmaker
                    else:
                        bookmaker.title = title
                        bookmaker.last_update = last_update
                        bookmakers[bookmaker_id] = bookmaker
        
        return bookmakers
    
    def store_odds_data(self, odds_data: List[Dict], db: Session) -> int:
        """Store odds data in the database."""
        stored_count = 0
        
        # Update bookmakers first
        bookmakers = self.update_bookmakers(odds_data, db)
        
        for odds_item in odds_data:
            if 'matched_fixture' not in odds_item:
                continue
                
            fixture = odds_item['matched_fixture']
            commence_time = datetime.fromisoformat(odds_item['commence_time'].replace('Z', '+00:00'))
            
            for bookmaker_data in odds_item.get('bookmakers', []):
                bookmaker_id = bookmaker_data['key']
                
                # Extract market odds
                h2h_odds = None
                spreads_odds = None
                totals_odds = None
                p_home, p_draw, p_away = 0.0, 0.0, 0.0
                
                for market in bookmaker_data.get('markets', []):
                    if market['key'] == 'h2h':
                        h2h_odds = market['outcomes']
                        # Get team names from the fixture
                        home_team_name = fixture.home_team.name
                        away_team_name = fixture.away_team.name
                        p_home, p_draw, p_away = self.calculate_probabilities_from_h2h_odds(
                            h2h_odds, home_team_name, away_team_name
                        )
                    elif market['key'] == 'spreads':
                        spreads_odds = market['outcomes']
                    elif market['key'] == 'totals':
                        totals_odds = market['outcomes']
                
                # Check if odds already exist for this fixture/bookmaker combination
                existing_odds = db.query(Odds).filter(
                    and_(
                        Odds.fixture_id == fixture.fixture_id,
                        Odds.bookmaker_id == bookmaker_id
                    )
                ).first()
                
                if existing_odds:
                    # Update existing odds
                    existing_odds.h2h_odds = h2h_odds
                    existing_odds.spreads_odds = spreads_odds
                    existing_odds.totals_odds = totals_odds
                    existing_odds.p_home_odds = p_home
                    existing_odds.p_draw_odds = p_draw
                    existing_odds.p_away_odds = p_away
                    existing_odds.last_update = datetime.utcnow()
                else:
                    # Create new odds record
                    new_odds = Odds(
                        fixture_id=fixture.fixture_id,
                        bookmaker_id=bookmaker_id,
                        sport_key=odds_item['sport_key'],
                        commence_time=commence_time,
                        h2h_odds=h2h_odds,
                        spreads_odds=spreads_odds,
                        totals_odds=totals_odds,
                        p_home_odds=p_home,
                        p_draw_odds=p_draw,
                        p_away_odds=p_away
                    )
                    db.add(new_odds)
                
                stored_count += 1
        
        return stored_count
    
    def ingest_premier_league_odds(self, db: Session) -> Dict[str, int]:
        """Ingest odds data for Premier League fixtures."""
        results = {
            'odds_stored': 0,
            'fixtures_matched': 0
        }
        
        print("Starting Premier League odds ingestion...")
        
        # Get Premier League sport key
        sport_key = self.get_premier_league_sport_key()
        if not sport_key:
            print("Premier League sport key not found")
            return results
        
        print(f"Using sport key: {sport_key}")
        
        # Get odds data
        odds_data = self.get_odds_for_sport(sport_key)
        print(f"Retrieved {len(odds_data)} odds records")
        
        # Match odds to fixtures
        matched_odds = self.match_odds_to_fixtures(odds_data, db)
        results['fixtures_matched'] = len(matched_odds)
        print(f"Matched {len(matched_odds)} odds records to fixtures")
        
        # Store odds data
        stored_count = self.store_odds_data(matched_odds, db)
        results['odds_stored'] = stored_count
        print(f"Stored {stored_count} odds records")
        
        return results
    
    def get_average_odds_probabilities(self, db: Session, fixture_id: int) -> Optional[Tuple[float, float, float]]:
        """Get average odds probabilities across all bookmakers for a fixture."""
        odds_records = db.query(Odds).filter(Odds.fixture_id == fixture_id).all()
        
        if not odds_records:
            return None
        
        p_home_avg = sum(odds.p_home_odds for odds in odds_records if odds.p_home_odds) / len(odds_records)
        p_draw_avg = sum(odds.p_draw_odds for odds in odds_records if odds.p_draw_odds) / len(odds_records)
        p_away_avg = sum(odds.p_away_odds for odds in odds_records if odds.p_away_odds) / len(odds_records)
        
        return p_home_avg, p_draw_avg, p_away_avg
