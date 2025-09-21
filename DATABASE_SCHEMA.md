# Premier League Predictor - Database Schema & Feature Set

## Database Overview

The Premier League Predictor uses a PostgreSQL database with SQLAlchemy ORM to store comprehensive football data for machine learning predictions.

## Core Database Tables

### 1. **Teams** (`teams`)
```sql
- team_id (PK): Integer, Primary Key
- name: String(100), Full team name (e.g., "Arsenal FC")
- short_name: String(50), Short name (e.g., "Arsenal")
- tla: String(3), Three Letter Abbreviation (e.g., "ARS")
- crest: String(200), Team crest URL
- founded: Integer, Year founded
- venue: String(100), Stadium name
- website: String(200), Official website
- colors: String(100), Team colors
- last_updated: DateTime
- created_at: DateTime
```

### 2. **Fixtures** (`fixtures`)
```sql
- fixture_id (PK): Integer, Primary Key
- season: String(10), Season (e.g., "2023/24")
- gameweek: Integer, Gameweek number
- kickoff_utc: DateTime, Match start time
- home_team_id (FK): Integer → teams.team_id
- away_team_id (FK): Integer → teams.team_id
- venue: String(100), Stadium name
- referee: String(100), Match referee
- status: String(20), Match status (scheduled, timed, in_play, finished, cancelled)
- competition: String(50), Competition name
- last_updated: DateTime
- created_at: DateTime
```

### 3. **Results** (`results`)
```sql
- result_id (PK): Integer, Primary Key
- fixture_id (FK): Integer → fixtures.fixture_id
- home_goals: Integer, Home team goals
- away_goals: Integer, Away team goals
- home_goals_halftime: Integer, Home goals at halftime
- away_goals_halftime: Integer, Away goals at halftime
- home_goals_extra_time: Integer, Extra time goals
- away_goals_extra_time: Integer, Extra time goals
- home_goals_penalties: Integer, Penalty shootout goals
- away_goals_penalties: Integer, Penalty shootout goals
- full_time_result: String(10), Final result (HOME_WIN, DRAW, AWAY_WIN)
- half_time_result: String(10), Halftime result
- winner: String(10), Match winner
- duration: String(20), Match duration type
- last_updated: DateTime
- created_at: DateTime
```

### 4. **Odds** (`odds`) - The Odds API Integration
```sql
- odds_id (PK): Integer, Primary Key
- fixture_id (FK): Integer → fixtures.fixture_id
- bookmaker_id (FK): String(50) → bookmakers.bookmaker_id
- sport_key: String(50), Sport identifier (e.g., "soccer_epl")
- commence_time: DateTime, Odds timestamp
- h2h_odds: JSONB, Head-to-head odds data
- spreads_odds: JSONB, Spread betting odds
- totals_odds: JSONB, Over/under odds
- p_home_odds: Float, Calculated home win probability
- p_draw_odds: Float, Calculated draw probability
- p_away_odds: Float, Calculated away win probability
- last_update: DateTime
- created_at: DateTime
```

### 5. **Bookmakers** (`bookmakers`)
```sql
- bookmaker_id (PK): String(50), Primary Key
- title: String(100), Bookmaker name (e.g., "Bet365")
- last_update: DateTime
- created_at: DateTime
```

### 6. **Predictions** (`predictions`)
```sql
- prediction_id (PK): Integer, Primary Key
- fixture_id (FK): Integer → fixtures.fixture_id
- model_id: String(50), Model identifier
- p_home: Float, Home win probability
- p_draw: Float, Draw probability
- p_away: Float, Away win probability
- confidence: Float, Prediction confidence
- predicted_outcome: String(20), Predicted result (home_win, draw, away_win)
- prediction_metadata: JSONB, Additional model data
- created_at: DateTime
```

### 7. **Features** (`features`)
```sql
- feature_id (PK): Integer, Primary Key
- fixture_id (FK): Integer → fixtures.fixture_id
- feature_name: String(100), Feature name
- feature_value: Float, Feature value
- feature_category: String(50), Feature category
- calculated_at: DateTime
```

### 8. **Models** (`models`)
```sql
- model_id (PK): String(50), Primary Key
- model_type: String(50), Model type (LogisticRegression, XGBoost, etc.)
- model_version: String(20), Model version
- is_active: Boolean, Whether model is active
- training_date: DateTime
- performance_metrics: JSONB, Model performance data
- model_parameters: JSONB, Model hyperparameters
- feature_importance: JSONB, Feature importance scores
- training_data_size: Integer, Number of training samples
- validation_accuracy: Float, Validation accuracy
- validation_log_loss: Float, Validation log loss
- last_updated: DateTime
- created_at: DateTime
```

## Logistic Regression Feature Set

Based on the `FeatureEngineer` class, the logistic regression model uses **18 key features**:

### **Temporal Features**
1. **gameweek**: Gameweek number (1-38)
2. **is_home**: Binary indicator (always 1 for home team perspective)
3. **hour_of_day**: Kickoff hour (0-23)
4. **day_of_week**: Day of week (0-6, Monday=0)
5. **month**: Month of year (1-12)

### **Team Strength Features (Elo Ratings)**
6. **home_elo**: Home team Elo rating
7. **away_elo**: Away team Elo rating
8. **elo_difference**: Home Elo - Away Elo

### **Form Features**
9. **home_form**: Home team form (last 5 matches, normalized 0-1)
10. **away_form**: Away team form (last 5 matches, normalized 0-1)
11. **form_difference**: Home form - Away form

### **Expected Goals (xG) Features**
12. **home_avg_xg_for**: Home team average xG scored (last 10 matches)
13. **home_avg_xg_against**: Home team average xG conceded (last 10 matches)
14. **away_avg_xg_for**: Away team average xG scored (last 10 matches)
15. **away_avg_xg_against**: Away team average xG conceded (last 10 matches)

### **Fatigue & Scheduling Features**
16. **home_days_rest**: Days since home team's last match
17. **away_days_rest**: Days since away team's last match

### **Head-to-Head Features**
18. **h2h_home_wins**: Historical home team wins vs away team
19. **h2h_away_wins**: Historical away team wins vs home team

## Odds-Based Model Features

The odds-based model uses **bookmaker probabilities** directly:

### **Input Data**
- **h2h_odds**: Raw odds from multiple bookmakers
- **Bookmaker averaging**: Combines odds from multiple sources
- **Probability normalization**: Ensures probabilities sum to 1

### **Output Probabilities**
- **p_home**: Home team win probability
- **p_draw**: Draw probability  
- **p_away**: Away team win probability
- **confidence**: Calculated using entropy (1 - normalized_entropy)

### **Tie-Breaking Logic**
- **Exact ties** (same probability to 1 decimal place): Default to home team win
- **No margin needed**: Only applies to exact mathematical ties

## Model Comparison

| Model Type | Features | Training Required | Data Sources |
|------------|----------|-------------------|--------------|
| **Logistic Regression** | 18 engineered features | Yes | Historical matches, team stats |
| **XGBoost** | Same 18 features | Yes | Historical matches, team stats |
| **Neural Poisson** | Same 18 features | Yes | Historical matches, team stats |
| **Odds-Based** | Bookmaker probabilities | No | Real-time odds API |

## Data Flow

1. **Data Ingestion**: Football Data API → Database
2. **Odds Ingestion**: The Odds API → Database  
3. **Feature Engineering**: Historical data → Feature vectors
4. **Model Training**: Features + Results → Trained models
5. **Prediction**: New fixtures → Predictions
6. **Evaluation**: Predictions vs Results → Performance metrics

## Key Relationships

```
Teams (1) ←→ (N) Fixtures ←→ (1) Results
Teams (1) ←→ (N) Fixtures ←→ (N) Odds
Teams (1) ←→ (N) Fixtures ←→ (N) Predictions
Teams (1) ←→ (N) Fixtures ←→ (N) Features
Bookmakers (1) ←→ (N) Odds
```

This schema supports both traditional ML approaches (using engineered features) and modern odds-based predictions (using real-time bookmaker data).
