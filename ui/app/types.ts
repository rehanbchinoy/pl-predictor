export interface Team {
  team_id: number
  name: string
  short_name: string
  tla?: string
  crest?: string
  coords?: {
    lat: number
    lng: number
  }
}

export interface Fixture {
  fixture_id: number
  season: string
  gameweek: number
  kickoff_utc: string
  home_team: Team
  away_team: Team
  venue?: string
  referee?: string
  status: string
}

export interface Prediction {
  prediction_id: number
  fixture_id: number
  model_id: string
  p_home: number
  p_draw: number
  p_away: number
  confidence: number
  created_at: string
  fixture: Fixture
}

export interface OddsPrediction {
  fixture_id: number
  model_id: string
  p_home: number
  p_draw: number
  p_away: number
  confidence: number
  predicted_outcome: string
  prediction_method: string
  fixture: Fixture
}

export interface FixtureWithOdds {
  fixture_id: number
  odds_records: Array<{
    bookmaker_id: string
    sport_key: string
    commence_time: string
    h2h_odds: any
    spreads_odds: any
    totals_odds: any
    p_home_odds: number
    p_draw_odds: number
    p_away_odds: number
    last_update: string
  }>
  average_probabilities: {
    p_home: number
    p_draw: number
    p_away: number
  }
}

export interface ApiResponse<T> {
  data: T
  success: boolean
  message?: string
}
