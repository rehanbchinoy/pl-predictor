# Sample Feature Data - Premier League Predictor

## Example Feature Vector for Logistic Regression

Here's what a typical feature vector looks like for a Premier League fixture:

### Sample Fixture: Arsenal vs Chelsea (Gameweek 15)

```python
{
    # Basic fixture info
    "home_team_id": 57,        # Arsenal
    "away_team_id": 61,        # Chelsea  
    "gameweek": 15,
    "is_home": 1,              # Always 1 for home team perspective
    
    # Temporal features
    "hour_of_day": 15,         # 3:00 PM kickoff
    "day_of_week": 6,          # Sunday (0=Monday, 6=Sunday)
    "month": 12,               # December
    
    # Team strength (Elo ratings)
    "home_elo": 1650.5,        # Arsenal's current Elo
    "away_elo": 1620.3,        # Chelsea's current Elo
    "elo_difference": 30.2,    # Arsenal advantage
    
    # Form features (last 5 matches, normalized 0-1)
    "home_form": 0.73,         # Arsenal: W-W-D-W-L = 10/15 points = 0.67
    "away_form": 0.60,         # Chelsea: W-L-D-W-L = 9/15 points = 0.60
    "form_difference": 0.13,   # Arsenal's form advantage
    
    # Expected Goals (xG) - last 10 matches
    "home_avg_xg_for": 1.85,   # Arsenal average xG scored
    "home_avg_xg_against": 1.12, # Arsenal average xG conceded
    "away_avg_xg_for": 1.45,   # Chelsea average xG scored
    "away_avg_xg_against": 1.28, # Chelsea average xG conceded
    
    # Fatigue & scheduling
    "home_days_rest": 7,       # Arsenal last played 7 days ago
    "away_days_rest": 4,       # Chelsea played in midweek (4 days ago)
    
    # Head-to-head history
    "h2h_home_wins": 3,        # Arsenal wins vs Chelsea in last 5 meetings
    "h2h_away_wins": 2         # Chelsea wins vs Arsenal in last 5 meetings
}
```

## Feature Categories Explained

### 1. **Temporal Features**
- **gameweek**: Season progression (1-38)
- **hour_of_day**: Kickoff time (affects performance)
- **day_of_week**: Weekend vs midweek matches
- **month**: Seasonal effects (December congestion, etc.)

### 2. **Team Strength (Elo Ratings)**
- **home_elo/away_elo**: Dynamic team strength ratings
- **elo_difference**: Relative strength advantage
- *Example*: Arsenal (1650) vs Chelsea (1620) = +30 advantage

### 3. **Form Features**
- **home_form/away_form**: Recent performance (last 5 matches)
- **form_difference**: Momentum difference
- *Calculation*: (3×wins + 1×draws) / (5×3) = points/15

### 4. **Expected Goals (xG)**
- **avg_xg_for**: Offensive quality
- **avg_xg_against**: Defensive quality
- *Example*: Arsenal scores 1.85 xG per game, concedes 1.12

### 5. **Fatigue & Scheduling**
- **days_rest**: Recovery time since last match
- *Example*: Arsenal 7 days (well-rested), Chelsea 4 days (fatigued)

### 6. **Head-to-Head**
- **h2h_wins**: Historical matchup record
- *Example*: Arsenal leads 3-2 in recent meetings

## Odds-Based Model Example

### Sample Odds Data from Multiple Bookmakers

```python
# Raw odds from The Odds API
{
    "bookmaker": "Bet365",
    "h2h_odds": [
        {"name": "Arsenal", "price": 2.10},    # Home win
        {"name": "Chelsea", "price": 3.40},    # Away win  
        {"name": "Draw", "price": 3.20}        # Draw
    ]
}

# Converted probabilities
{
    "p_home": 0.476,    # 1/2.10 = 0.476
    "p_draw": 0.313,    # 1/3.20 = 0.313
    "p_away": 0.294,    # 1/3.40 = 0.294
}

# After normalization (bookmakers overround)
{
    "p_home": 0.438,    # 0.476 / 1.083 = 0.438
    "p_draw": 0.289,    # 0.313 / 1.083 = 0.289  
    "p_away": 0.271,    # 0.294 / 1.083 = 0.271
}

# Final prediction
{
    "predicted_outcome": "home_win",
    "confidence": 0.67,
    "p_home": 0.438,
    "p_draw": 0.289,
    "p_away": 0.271
}
```

## Model Training Data Structure

### Training Sample Format

```python
training_sample = {
    "fixture_id": 12345,
    "features": {
        "gameweek": 15,
        "hour_of_day": 15,
        "day_of_week": 6,
        "month": 12,
        "home_elo": 1650.5,
        "away_elo": 1620.3,
        "elo_difference": 30.2,
        "home_form": 0.73,
        "away_form": 0.60,
        "form_difference": 0.13,
        "home_avg_xg_for": 1.85,
        "home_avg_xg_against": 1.12,
        "away_avg_xg_for": 1.45,
        "away_avg_xg_against": 1.28,
        "home_days_rest": 7,
        "away_days_rest": 4,
        "h2h_home_wins": 3,
        "h2h_away_wins": 2
    },
    "outcome": "home_win",  # Target variable
    "home_goals": 2,        # Actual result
    "away_goals": 1
}
```

## Feature Importance (Example)

After training, the logistic regression model might show these feature importances:

```python
feature_importance = {
    "elo_difference": 0.245,      # Most important
    "home_form": 0.189,           # Recent form matters
    "away_form": 0.167,
    "home_avg_xg_for": 0.134,     # Offensive quality
    "away_avg_xg_against": 0.112, # Defensive quality
    "home_days_rest": 0.089,      # Fatigue factor
    "away_days_rest": 0.067,
    "h2h_home_wins": 0.045,       # Historical record
    "h2h_away_wins": 0.038,
    "hour_of_day": 0.034,         # Kickoff time
    "day_of_week": 0.028,
    "month": 0.024,
    "gameweek": 0.019,
    "home_avg_xg_against": 0.016,
    "away_avg_xg_for": 0.014,
    "form_difference": 0.012,
    "is_home": 0.008,
    "home_elo": 0.005,
    "away_elo": 0.004
}
```

## Data Quality & Preprocessing

### Missing Data Handling
```python
# Fill missing values
X = df[self.feature_columns].fillna(0).values

# Standard scaling for logistic regression
X_scaled = scaler.fit_transform(X)
```

### Feature Scaling
- **StandardScaler**: Normalizes features to mean=0, std=1
- **Important for**: Logistic regression (sensitive to scale)
- **Not needed for**: XGBoost (tree-based, scale-invariant)

### Target Encoding
```python
target_classes = ["away_win", "draw", "home_win"]
# Logistic regression uses One-vs-Rest (OvR) for 3-class classification
```

This feature set provides a comprehensive view of team performance, form, and contextual factors that influence match outcomes in the Premier League.
