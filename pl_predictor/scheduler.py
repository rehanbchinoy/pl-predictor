"""Background scheduler for periodic data refresh and odds ingestion."""

import logging
import time

from pl_predictor.database import SessionLocal
from pl_predictor.data.database_service import DatabaseService
from pl_predictor.data.odds_ingestion import OddsDataIngestion

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Run refresh every 6 hours, odds ingest every 2 hours
REFRESH_INTERVAL_SEC = 6 * 3600
ODDS_INTERVAL_SEC = 2 * 3600


def run_refresh():
    """Refresh teams, fixtures, and features."""
    logger.info("Running scheduled data refresh...")
    db = SessionLocal()
    try:
        db_service = DatabaseService()
        result = db_service.refresh_data(db)
        db.commit()
        logger.info("Refresh complete: %s", result)
    except Exception as e:
        db.rollback()
        logger.exception("Refresh failed: %s", e)
    finally:
        db.close()


def run_odds_ingest():
    """Ingest odds from The Odds API."""
    logger.info("Running scheduled odds ingest...")
    db = SessionLocal()
    try:
        odds_ingestion = OddsDataIngestion()
        result = odds_ingestion.ingest_premier_league_odds(db)
        db.commit()
        logger.info("Odds ingest complete: %s", result)
    except Exception as e:
        db.rollback()
        logger.exception("Odds ingest failed: %s", e)
    finally:
        db.close()


def main():
    """Run scheduler loop."""
    logger.info("Starting PL Predictor scheduler")
    last_refresh = 0
    last_odds = 0

    while True:
        now = time.time()
        if now - last_refresh >= REFRESH_INTERVAL_SEC:
            run_refresh()
            last_refresh = now
        if now - last_odds >= ODDS_INTERVAL_SEC:
            run_odds_ingest()
            last_odds = now

        time.sleep(300)  # Check every 5 minutes


if __name__ == "__main__":
    main()
