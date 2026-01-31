'use client'

import { OddsPrediction } from '../types'
import { format } from 'date-fns'
import { Calendar, Clock, TrendingUp } from 'lucide-react'

interface OddsPredictionCardProps {
  prediction: OddsPrediction
}

export default function OddsPredictionCard({ prediction }: OddsPredictionCardProps) {
  const { fixture_id, p_home, p_draw, p_away, predicted_outcome, fixture } = prediction
  
  const getOutcomeColor = (probability: number) => {
    if (probability >= 0.4) return 'text-green-600'
    if (probability >= 0.3) return 'text-yellow-600'
    return 'text-gray-600'
  }

  const getOutcomeBgColor = (probability: number) => {
    if (probability >= 0.4) return 'bg-green-50'
    if (probability >= 0.3) return 'bg-yellow-50'
    return 'bg-gray-50'
  }

  const getPredictedOutcome = () => {
    switch (predicted_outcome) {
      case 'home_win':
        return 'Home Win'
      case 'away_win':
        return 'Away Win'
      case 'draw':
        return 'Draw'
      default:
        // Fallback to probability-based logic if predicted_outcome is missing
        if (p_home > p_draw && p_home > p_away) return 'Home Win'
        if (p_away > p_draw && p_away > p_home) return 'Away Win'
        return 'Draw'
    }
  }

  return (
    <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6 hover:shadow-md transition-shadow">
      {/* Header with date */}
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center space-x-2">
          <Calendar className="h-4 w-4 text-gray-500" />
          <span className="text-sm text-gray-500">
            {format(new Date(fixture.kickoff_utc), 'EEEE, MMM dd, yyyy')}
          </span>
        </div>
        <div className="flex items-center space-x-4">
          <div className="flex items-center space-x-2">
            <Clock className="h-4 w-4 text-gray-500" />
            <span className="text-sm text-gray-500">
              {format(new Date(fixture.kickoff_utc), 'HH:mm')}
            </span>
          </div>
          <div className="flex items-center space-x-2">
            <TrendingUp className="h-4 w-4 text-gray-500" />
            <span className="text-xs text-gray-500">Odds-Based</span>
          </div>
        </div>
      </div>

      {/* Teams with crests */}
      <div className="flex items-center justify-between mb-6">
        {/* Home Team */}
        <div className="flex items-center space-x-3 flex-1">
          <div className="flex-shrink-0">
            {fixture.home_team.crest ? (
              <img 
                src={fixture.home_team.crest} 
                alt={fixture.home_team.name}
                className="h-12 w-12 object-contain"
                onError={(e) => {
                  e.currentTarget.style.display = 'none'
                }}
              />
            ) : (
              <div className="h-12 w-12 bg-gray-200 rounded-full flex items-center justify-center">
                <span className="text-gray-500 font-bold text-sm">
                  {fixture.home_team.tla || fixture.home_team.short_name.substring(0, 3).toUpperCase()}
                </span>
              </div>
            )}
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-900">{fixture.home_team.name}</h3>
            <p className="text-sm text-gray-500">{fixture.home_team.short_name}</p>
          </div>
        </div>

        {/* VS */}
        <div className="mx-6 text-center">
          <div className="text-2xl font-bold text-gray-400">VS</div>
          <div className="text-xs text-gray-500 mt-1">Gameweek {fixture.gameweek}</div>
        </div>

        {/* Away Team */}
        <div className="flex items-center space-x-3 flex-1 justify-end">
          <div className="text-right">
            <h3 className="text-lg font-semibold text-gray-900">{fixture.away_team.name}</h3>
            <p className="text-sm text-gray-500">{fixture.away_team.short_name}</p>
          </div>
          <div className="flex-shrink-0">
            {fixture.away_team.crest ? (
              <img 
                src={fixture.away_team.crest} 
                alt={fixture.away_team.name}
                className="h-12 w-12 object-contain"
                onError={(e) => {
                  e.currentTarget.style.display = 'none'
                }}
              />
            ) : (
              <div className="h-12 w-12 bg-gray-200 rounded-full flex items-center justify-center">
                <span className="text-gray-500 font-bold text-sm">
                  {fixture.away_team.tla || fixture.away_team.short_name.substring(0, 3).toUpperCase()}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Predictions */}
      <div className="space-y-4">
        {/* Predicted Outcome */}
        <div className="text-center">
          <div className="inline-flex items-center px-4 py-2 rounded-full bg-primary-50 text-primary-700 font-medium">
            Predicted: {getPredictedOutcome()}
          </div>
        </div>

        {/* Probability Bars */}
        <div className="space-y-3">
          {/* Home Win */}
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-gray-700 w-20">Home</span>
            <div className="flex-1 mx-4">
              <div className="w-full bg-gray-200 rounded-full h-3">
                <div 
                  className="bg-green-500 h-3 rounded-full transition-all duration-500"
                  style={{ width: `${p_home * 100}%` }}
                />
              </div>
            </div>
            <span className={`text-sm font-bold w-12 text-right ${getOutcomeColor(p_home)}`}>
              {Math.round(p_home * 100)}%
            </span>
          </div>

          {/* Draw */}
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-gray-700 w-20">Draw</span>
            <div className="flex-1 mx-4">
              <div className="w-full bg-gray-200 rounded-full h-3">
                <div 
                  className="bg-yellow-500 h-3 rounded-full transition-all duration-500"
                  style={{ width: `${p_draw * 100}%` }}
                />
              </div>
            </div>
            <span className={`text-sm font-bold w-12 text-right ${getOutcomeColor(p_draw)}`}>
              {Math.round(p_draw * 100)}%
            </span>
          </div>

          {/* Away Win */}
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-gray-700 w-20">Away</span>
            <div className="flex-1 mx-4">
              <div className="w-full bg-gray-200 rounded-full h-3">
                <div 
                  className="bg-red-500 h-3 rounded-full transition-all duration-500"
                  style={{ width: `${p_away * 100}%` }}
                />
              </div>
            </div>
            <span className={`text-sm font-bold w-12 text-right ${getOutcomeColor(p_away)}`}>
              {Math.round(p_away * 100)}%
            </span>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div className="mt-6 pt-4 border-t border-gray-200">
        <div className="flex items-center justify-between text-xs text-gray-500">
          <span>Model: {prediction.model_id}</span>
          <span>Method: {prediction.prediction_method}</span>
        </div>
      </div>
    </div>
  )
}
