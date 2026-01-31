# Premier League Predictor

Predict Premier League match outcomes using odds-based and ML predictions.

## Features

- **Odds-Based Predictions**: Bookmaker odds from [The Odds API](https://the-odds-api.com)
- **ML Predictions**: Form-based heuristic or trained XGBoost model from fixture features
- **Data Ingestion**: Teams, fixtures, and features from [Football-Data.org](https://www.football-data.org)
- **Web UI**: Next.js frontend with real-time predictions
- **API**: FastAPI backend with async refresh and odds ingest
- **Docker**: Full stack (API, UI, Postgres, scheduler)
- **Background Scheduler**: Periodic data refresh and odds ingestion

## Quick Start

### Option A: Docker (recommended)

```bash
cp env.example .env
# Add FOOTBALL_DATA_API_KEY and ODDS_API_KEY to .env

docker compose up -d
# API: http://localhost:8000
# UI:  http://localhost:3000
```

### Option B: Manual

**Prerequisites:** Python 3.11+, Node.js 18+

```bash
cp env.example .env
# Add API keys to .env

pip install -r requirements.txt
cd ui && npm install && cd ..

# Terminal 1
./scripts/run_api.sh

# Terminal 2
cd ui && npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### Load Data

1. **Refresh** – Fetches teams, fixtures, and features (runs in background; poll `/refresh/status`)
2. **Ingest Odds** – Fetches odds from The Odds API (runs in background; poll `/odds/ingest/status`)
3. Switch between **Odds-Based** and **ML Models** to view predictions

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predictions?model_type=odds` | GET | Odds-based predictions |
| `/predictions?model_type=ml` | GET | ML predictions (trained or form-based fallback) |
| `/refresh` | POST | Start data refresh (async) |
| `/refresh/status` | GET | Poll refresh job status |
| `/odds/ingest` | POST | Start odds ingest (async) |
| `/odds/ingest/status` | GET | Poll odds ingest status |
| `/models/train` | POST | Train ML model and persist to `models/` |
| `/config/check` | GET | Check API key configuration |
| `/health` | GET | Health check |

## Database

- **SQLite** (default): No setup. DB file: `pl_predictor.db`
- **Postgres**: Set `DATABASE_URL` in `.env` and run `docker compose up -d postgres`

If you hit schema errors, remove `pl_predictor.db` and restart the API.

## ML Model Training

1. Run **Refresh** to populate fixtures and features.
2. Train via API: `POST /models/train`
3. Or via CLI: `python scripts/train_enhanced_model.py`

The trained model is saved to `models/pl_predictor_ml.joblib` and used for ML predictions.

## Background Scheduler (Docker)

The scheduler container runs data refresh every 6 hours and odds ingest every 2 hours.

## Project Structure

```
pl-predictor/
├── api/              # FastAPI app
├── pl_predictor/     # Core (database, data, models, training, scheduler)
├── scripts/          # run_api.sh, train_enhanced_model.py
├── ui/               # Next.js frontend
└── tests/
```

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step Render deployment (API + UI + Postgres).

## Testing

```bash
pytest tests/ -v
```

## License

MIT
