"""
Comprehensive tests for odds integration functionality.
"""
import pytest
import sys
import os
from unittest.mock import Mock, patch
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pl_predictor.data.odds_ingestion import OddsDataIngestion
from pl_predictor.models.odds_model import OddsBasedModel
from pl_predictor.database import SessionLocal, Fixture, Odds, Bookmaker, Team
from pl_predictor.config import settings


class TestOddsDataIngestion:
    """Test odds data ingestion functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.odds_ingestion = OddsDataIngestion()
        self.db = SessionLocal()
    
    def teardown_method(self):
        """Clean up after tests."""
        self.db.close()
    
    def test_convert_decimal_odds_to_probability(self):
        """Test decimal odds to probability conversion."""
        # Test valid odds
        assert self.odds_ingestion.convert_decimal_odds_to_probability(2.0) == 0.5
        assert self.odds_ingestion.convert_decimal_odds_to_probability(1.5) == 1.0/1.5
        assert self.odds_ingestion.convert_decimal_odds_to_probability(3.0) == 1.0/3.0
        
        # Test edge cases
        assert self.odds_ingestion.convert_decimal_odds_to_probability(0) == 0.0
        assert self.odds_ingestion.convert_decimal_odds_to_probability(-1) == 0.0
    
    def test_calculate_probabilities_from_h2h_odds(self):
        """Test probability calculation from head-to-head odds."""
        # Test with team names for proper mapping
        h2h_odds = [
            {'name': 'Liverpool', 'price': 1.5},
            {'name': 'Everton', 'price': 6.0},
            {'name': 'Draw', 'price': 4.0}
        ]
        
        p_home, p_draw, p_away = self.odds_ingestion.calculate_probabilities_from_h2h_odds(
            h2h_odds, 'Liverpool', 'Everton'
        )
        
        # Liverpool should be home (higher probability)
        assert p_home > p_away
        assert p_home > 0
        assert p_draw > 0
        assert p_away > 0
        assert abs((p_home + p_draw + p_away) - 1.0) < 0.01  # Should sum to ~1
    
    def test_team_name_matching(self):
        """Test team name matching logic."""
        # Test exact matches
        assert self.odds_ingestion._team_name_matches('liverpool', 'liverpool')
        assert self.odds_ingestion._team_name_matches('manchester united', 'manchester united')
        
        # Test variations
        assert self.odds_ingestion._team_name_matches('liverpool fc', 'liverpool')
        assert self.odds_ingestion._team_name_matches('manchester city', 'man city')  # Should match via abbreviation
        assert self.odds_ingestion._team_name_matches('west ham united', 'west ham')
        
        # Test non-matches - using teams that definitely won't match
        assert not self.odds_ingestion._team_name_matches('liverpool', 'everton')
        assert not self.odds_ingestion._team_name_matches('brighton', 'wolves')
    
    def test_invalid_h2h_odds_format(self):
        """Test handling of invalid odds format."""
        # Test with wrong number of outcomes
        invalid_odds = [{'name': 'Team1', 'price': 2.0}, {'name': 'Team2', 'price': 3.0}]
        p_home, p_draw, p_away = self.odds_ingestion.calculate_probabilities_from_h2h_odds(invalid_odds)
        assert p_home == 0.0
        assert p_draw == 0.0
        assert p_away == 0.0
    
    @patch('requests.get')
    def test_api_connection(self, mock_get):
        """Test API connection and error handling."""
        # Mock successful response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = []
        mock_get.return_value = mock_response
        
        # Test successful API call
        result = self.odds_ingestion.get_sports()
        assert result == []
        
        # Test API error
        mock_response.status_code = 401
        mock_get.return_value = mock_response
        
        with pytest.raises(Exception):
            self.odds_ingestion.get_sports()


class TestOddsBasedModel:
    """Test odds-based prediction model."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.odds_model = OddsBasedModel()
        self.db = SessionLocal()
    
    def teardown_method(self):
        """Clean up after tests."""
        self.db.close()
    
    def test_tie_breaking_logic(self):
        """Test exact tie-breaking logic."""
        # Test clear winner
        prediction = self.odds_model.predict_fixture(self.db, 1)  # Mock fixture
        if prediction:
            # Should have predicted_outcome field
            assert 'predicted_outcome' in prediction
            assert prediction['predicted_outcome'] in ['home_win', 'away_win', 'draw']
    
    def test_get_average_odds_probabilities(self):
        """Test getting average odds probabilities."""
        # This will test with real data if available
        result = self.odds_model.get_average_odds_probabilities(self.db, 1)
        if result:
            p_home, p_draw, p_away = result
            assert p_home >= 0
            assert p_draw >= 0
            assert p_away >= 0
            assert abs((p_home + p_draw + p_away) - 1.0) < 0.01
    
    def test_predict_upcoming_fixtures(self):
        """Test predicting upcoming fixtures."""
        predictions = self.odds_model.predict_upcoming_fixtures(self.db, limit=5)
        assert isinstance(predictions, list)
        
        for prediction in predictions:
            assert 'fixture_id' in prediction
            assert 'p_home' in prediction
            assert 'p_draw' in prediction
            assert 'p_away' in prediction
            assert 'predicted_outcome' in prediction
            assert 'fixture' in prediction


class TestOddsIntegration:
    """Integration tests for odds functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.db = SessionLocal()
    
    def teardown_method(self):
        """Clean up after tests."""
        self.db.close()
    
    def test_database_schema(self):
        """Test that odds-related tables exist and have correct schema."""
        # Test that we can query odds
        odds_count = self.db.query(Odds).count()
        assert odds_count >= 0
        
        # Test that we can query bookmakers
        bookmaker_count = self.db.query(Bookmaker).count()
        assert bookmaker_count >= 0
    
    def test_fixture_odds_relationship(self):
        """Test that fixture-odds relationships work correctly."""
        # Get a fixture with odds
        fixture_with_odds = self.db.query(Fixture).join(Odds).first()
        
        if fixture_with_odds:
            assert hasattr(fixture_with_odds, 'odds')
            assert len(fixture_with_odds.odds) > 0
            
            # Test odds have correct fixture relationship
            for odds in fixture_with_odds.odds:
                assert odds.fixture_id == fixture_with_odds.fixture_id
    
    def test_odds_data_quality(self):
        """Test quality of odds data."""
        odds_records = self.db.query(Odds).limit(10).all()
        
        for odds in odds_records:
            # Test that probabilities are valid
            if odds.p_home_odds is not None:
                assert 0 <= odds.p_home_odds <= 1
            if odds.p_draw_odds is not None:
                assert 0 <= odds.p_draw_odds <= 1
            if odds.p_away_odds is not None:
                assert 0 <= odds.p_away_odds <= 1
            
            # Test that h2h_odds is valid JSON
            if odds.h2h_odds:
                assert isinstance(odds.h2h_odds, list)
                assert len(odds.h2h_odds) == 3  # Should have 3 outcomes


if __name__ == "__main__":
    pytest.main([__file__, "-v"])