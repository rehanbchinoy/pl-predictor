"""Updated FastAPI application with database-driven architecture."""

import logging
import os
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError, ProgrammingError
from typing import List, Optional, Dict, Any
import uvicorn

from pl_predictor.database import SessionLocal, engine, Base
from pl_predictor.config import settings
from pl_predictor.data.database_service import DatabaseService
from pl_predictor.data.odds_ingestion import OddsDataIngestion
from pl_predictor.models.odds_model import OddsBasedModel
from .services_new import PredictionService
from .models_new import PredictionResponse, DataRefreshResponse, ModelTrainResponse, DataStatsResponse, StandingsResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables on startup; app starts even if DB is unavailable."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created/verified")
    except Exception as e:
        logger.warning("Could not create database tables (is Postgres running?): %s", e)
    yield


app = FastAPI(
    title="Premier League Predictor API",
    description="API for Premier League match predictions using ML models",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(OperationalError)
@app.exception_handler(ProgrammingError)
async def db_exception_handler(request, exc):
    """Return clearer messages for database errors."""
    err = str(exc)
    if "connection" in err.lower() or "refused" in err.lower():
        detail = "Database unavailable. Is Postgres running? For SQLite, omit DATABASE_URL."
    elif "does not exist" in err or "relation" in err.lower() or "no such table" in err.lower():
        detail = "Schema error. Try removing pl_predictor.db for a fresh start."
    else:
        detail = f"Database error: {err[:200]}"
    return JSONResponse(status_code=503, content={"detail": detail})


# CORS middleware (add extra origins via CORS_ORIGINS env, e.g. for Render)
_cors_origins = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
    "http://frontend:3000",
]
_extra = os.getenv("CORS_ORIGINS", "")
if _extra:
    _cors_origins.extend(o.strip() for o in _extra.split(",") if o.strip())

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job status (single job at a time per type)
_refresh_status: Dict[str, Any] = {"running": False, "message": "", "result": None, "error": None}
_odds_status: Dict[str, Any] = {"running": False, "message": "", "result": None, "error": None}
_refresh_lock = Lock()
_odds_lock = Lock()

def _require_football_data_key():
    """Raise 400 if Football Data API key is missing."""
    if not settings.football_data_api_key:
        raise HTTPException(
            status_code=400,
            detail="FOOTBALL_DATA_API_KEY not set. Add it to .env for data refresh.",
        )


def _require_odds_key():
    """Raise 400 if Odds API key is missing."""
    if not settings.odds_api_key:
        raise HTTPException(
            status_code=400,
            detail="ODDS_API_KEY not set. Add it to .env for odds ingestion.",
        )


def _run_refresh_sync():
    """Run refresh in a thread (blocking)."""
    global _refresh_status
    db = SessionLocal()
    try:
        _refresh_status["message"] = "Refreshing teams and fixtures..."
        result = prediction_service.refresh_data(db)
        db.commit()
        _refresh_status["result"] = result
        _refresh_status["message"] = "Complete"
        _refresh_status["error"] = None
    except Exception as e:
        db.rollback()
        _refresh_status["error"] = str(e)
        _refresh_status["message"] = "Failed"
        logging.exception("Refresh failed")
    finally:
        db.close()
        with _refresh_lock:
            _refresh_status["running"] = False

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Initialize services
prediction_service = PredictionService()
db_service = DatabaseService()
odds_ingestion = OddsDataIngestion()
odds_model = OddsBasedModel()

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Premier League Predictor API v2.0", "status": "running"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "2.0.0"}


@app.get("/config/check")
async def config_check():
    """Check API key configuration (does not reveal keys)."""
    return {
        "football_data_api_key": "configured" if settings.football_data_api_key else "missing",
        "odds_api_key": "configured" if settings.odds_api_key else "missing",
        "hint": "Set FOOTBALL_DATA_API_KEY and ODDS_API_KEY in .env for full functionality",
    }



@app.get("/predictions")
async def get_predictions(
    gameweek: Optional[int] = None,
    season: Optional[str] = None,
    model_type: str = "odds",  # Default to odds-based predictions
    db: Session = Depends(get_db)
):
    """Get predictions for upcoming fixtures."""
    if model_type == "odds":
        # Return odds-based predictions
        odds_predictions = odds_model.predict_upcoming_fixtures(db, limit=20)
        return {
            "status": "success",
            "predictions": odds_predictions,
            "model_type": "odds_based"
        }
    else:
        # Return ML predictions
        predictions = prediction_service.get_predictions(db, gameweek, season)
        return {
            "status": "success", 
            "predictions": predictions,
            "model_type": "ml"
        }

@app.post("/data/refresh")
@app.post("/refresh")
async def refresh_data(background_tasks: BackgroundTasks):
    """Start data refresh in background. Poll GET /refresh/status for progress."""
    _require_football_data_key()
    with _refresh_lock:
        if _refresh_status["running"]:
            return {
                "status": "already_running",
                "message": "Refresh already in progress",
                "poll": "/refresh/status",
            }
        _refresh_status["running"] = True
        _refresh_status["message"] = "Starting..."
        _refresh_status["result"] = None
        _refresh_status["error"] = None

    background_tasks.add_task(_run_refresh_sync)
    return {
        "status": "started",
        "message": "Refresh started. Poll GET /refresh/status for progress.",
        "poll": "/refresh/status",
    }


@app.get("/refresh/status")
async def refresh_status():
    """Get current refresh job status."""
    return {
        "running": _refresh_status["running"],
        "message": _refresh_status["message"],
        "result": _refresh_status["result"],
        "error": _refresh_status["error"],
    }

@app.post("/models/train", response_model=ModelTrainResponse)
async def train_model(db: Session = Depends(get_db)):
    """Train a new ML model."""
    result = prediction_service.train_model(db)
    return result

@app.get("/data/stats", response_model=DataStatsResponse)
async def get_data_stats(db: Session = Depends(get_db)):
    """Get statistics about the data in the database."""
    result = prediction_service.get_data_stats(db)
    return result

@app.get("/standings", response_model=StandingsResponse)
async def get_standings(db: Session = Depends(get_db)):
    """Get current Premier League standings."""
    result = prediction_service.get_standings(db)
    return result

@app.get("/fixtures/upcoming")
async def get_upcoming_fixtures(
    gameweek: Optional[int] = None,
    db: Session = Depends(get_db)
):
    """Get upcoming fixtures from the database."""
    if gameweek:
        fixtures = db_service.get_upcoming_fixtures(db, gameweek)
    else:
        fixtures = db_service.get_next_gameweek_fixtures(db)
    
    return {
        "fixtures": [
            {
                "fixture_id": f.fixture_id,
                "season": f.season,
                "gameweek": f.gameweek,
                "kickoff_utc": f.kickoff_utc.isoformat() + "Z",
                "home_team": {
                    "team_id": f.home_team.team_id,
                    "name": f.home_team.name,
                    "short_name": f.home_team.short_name,
                    "tla": f.home_team.tla,
                    "crest": f.home_team.crest
                },
                "away_team": {
                    "team_id": f.away_team.team_id,
                    "name": f.away_team.name,
                    "short_name": f.away_team.short_name,
                    "tla": f.away_team.tla,
                    "crest": f.away_team.crest
                },
                "venue": f.venue,
                "referee": f.referee,
                "status": f.status
            }
            for f in fixtures
        ]
    }

# Odds-related endpoints
def _run_odds_ingest_sync():
    """Run odds ingest in a thread."""
    global _odds_status
    db = SessionLocal()
    try:
        _odds_status["message"] = "Ingesting odds..."
        results = odds_ingestion.ingest_premier_league_odds(db)
        db.commit()
        _odds_status["result"] = {"status": "success", "results": results}
        _odds_status["message"] = "Complete"
        _odds_status["error"] = None
    except Exception as e:
        db.rollback()
        _odds_status["error"] = str(e)
        _odds_status["message"] = "Failed"
        logging.exception("Odds ingest failed")
    finally:
        db.close()
        with _odds_lock:
            _odds_status["running"] = False

@app.post("/odds/ingest")
async def ingest_odds_data(background_tasks: BackgroundTasks):
    """Start odds ingest in background. Poll GET /odds/ingest/status for progress."""
    _require_odds_key()
    with _odds_lock:
        if _odds_status["running"]:
            return {
                "status": "already_running",
                "message": "Odds ingest already in progress",
                "poll": "/odds/ingest/status",
            }
        _odds_status["running"] = True
        _odds_status["message"] = "Starting..."
        _odds_status["result"] = None
        _odds_status["error"] = None

    background_tasks.add_task(_run_odds_ingest_sync)
    return {
        "status": "started",
        "message": "Odds ingest started. Poll GET /odds/ingest/status for progress.",
        "poll": "/odds/ingest/status",
    }

@app.get("/odds/ingest/status")
async def odds_ingest_status():
    """Get current odds ingest job status."""
    return {
        "running": _odds_status["running"],
        "message": _odds_status["message"],
        "result": _odds_status["result"],
        "error": _odds_status["error"],
    }

@app.get("/odds/predictions")
async def get_odds_predictions(
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """Get odds-based predictions for upcoming fixtures."""
    try:
        predictions = odds_model.predict_upcoming_fixtures(db, limit=limit)
        
        # Store predictions in database
        stored_count = odds_model.store_predictions(db, predictions)
        db.commit()
        
        return {
            "status": "success",
            "predictions": predictions,
            "stored_count": stored_count
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to generate odds predictions: {str(e)}")

@app.get("/odds/evaluate")
async def evaluate_odds_model(db: Session = Depends(get_db)):
    """Evaluate the odds-based model performance."""
    try:
        evaluation_results = odds_model.evaluate_model(db)
        return {
            "status": "success",
            "evaluation": evaluation_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to evaluate odds model: {str(e)}")

@app.get("/odds/sports")
async def get_available_sports():
    """Get available sports from The Odds API."""
    try:
        sports = odds_ingestion.get_soccer_sports()
        return {
            "status": "success",
            "sports": sports
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get sports: {str(e)}")

@app.get("/odds/fixture/{fixture_id}")
async def get_fixture_odds(fixture_id: int, db: Session = Depends(get_db)):
    """Get odds data for a specific fixture."""
    try:
        from pl_predictor.database import Odds
        
        odds_records = db.query(Odds).filter(Odds.fixture_id == fixture_id).all()
        
        if not odds_records:
            raise HTTPException(status_code=404, detail="No odds data found for this fixture")
        
        # Get average probabilities
        avg_probs = odds_model.get_average_odds_probabilities(db, fixture_id)
        
        return {
            "status": "success",
            "fixture_id": fixture_id,
            "odds_records": [
                {
                    "bookmaker_id": odds.bookmaker_id,
                    "sport_key": odds.sport_key,
                    "commence_time": odds.commence_time.isoformat(),
                    "h2h_odds": odds.h2h_odds,
                    "spreads_odds": odds.spreads_odds,
                    "totals_odds": odds.totals_odds,
                    "p_home_odds": odds.p_home_odds,
                    "p_draw_odds": odds.p_draw_odds,
                    "p_away_odds": odds.p_away_odds,
                    "last_update": odds.last_update.isoformat()
                }
                for odds in odds_records
            ],
            "average_probabilities": {
                "p_home": avg_probs[0] if avg_probs else None,
                "p_draw": avg_probs[1] if avg_probs else None,
                "p_away": avg_probs[2] if avg_probs else None
            } if avg_probs else None
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get fixture odds: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
