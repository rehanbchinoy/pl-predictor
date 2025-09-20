# Premier League Predictor

A comprehensive machine learning system for predicting Premier League match outcomes using both traditional ML models and odds-based predictions.

## Features

- **Odds-Based Baseline Model**: Real-time predictions using bookmaker odds from The Odds API
- **Machine Learning Models**: XGBoost, Logistic Regression, and Neural Networks
- **Live Data Integration**: Automatic fixture and match data ingestion
- **Web Interface**: Modern React/Next.js frontend with real-time predictions
- **API**: FastAPI backend with comprehensive endpoints
- **Testing**: Comprehensive test suite with pytest

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- Node.js 18+

### Environment Setup

1. Copy the environment template:
```bash
cp env.example .env
```

2. Add your API keys to `.env`:
```bash
FOOTBALL_DATA_API_KEY=your_key_here
ODDS_API_KEY=your_key_here
```

### Running with Docker

```bash
# Start all services
docker compose up -d

# View logs
docker compose logs -f api
```

### Manual Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install Node dependencies
cd ui && npm install

# Run database migrations
alembic upgrade head

# Start services
python -m uvicorn api.main_new:app --reload
cd ui && npm run dev
```

## API Endpoints

- `GET /predictions` - Get predictions (default: odds-based)
- `POST /odds/ingest` - Ingest latest odds data
- `GET /odds/predictions` - Get odds-based predictions only
- `GET /predictions?model_type=ml` - Get ML model predictions

## Testing

```bash
# Run all tests
pytest

# Run odds integration tests
pytest tests/test_odds_integration.py -v
```

## Architecture

- **Backend**: FastAPI with SQLAlchemy ORM
- **Frontend**: Next.js with TypeScript and Tailwind CSS
- **Database**: PostgreSQL with Alembic migrations
- **ML**: MLflow for model tracking
- **Deployment**: Docker containers

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details