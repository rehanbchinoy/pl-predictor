'use client'

import { Prediction } from '../types'
import { format } from 'date-fns'
import { Calendar, Clock, TrendingUp } from 'lucide-react'

interface FixtureCardProps {
  prediction: Prediction
}

export default function FixtureCard({ prediction }: FixtureCardProps) {
  const { p_home, p_draw, p_away, confidence, fixture, model_id } = prediction

  const getOutcomeColor = (probability: number) => {
    if (probability >= 0.4) return 'text-green-600'
    if (probability >= 0.3) return 'text-yellow-600'
    return 'text-gray-600'
  }

  const predictedOutcome =
    p_home >= p_draw && p_home >= p_away
      ? 'Home Win'
      : p_away >= p_draw && p_away >= p_home
        ? 'Away Win'
        : 'Draw'

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-6 shadow-sm transition-shadow hover:shadow-md">
      <div className="mb-6 flex items-center justify-between">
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
            <span className="text-xs text-gray-500">ML</span>
          </div>
        </div>
      </div>

      <div className="mb-6 flex items-center justify-between">
        <div className="flex flex-1 items-center space-x-3">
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
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-gray-200">
                <span className="text-sm font-bold text-gray-500">
                  {fixture.home_team.tla ||
                    fixture.home_team.short_name.substring(0, 3).toUpperCase()}
                </span>
              </div>
            )}
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-900">
              {fixture.home_team.name}
            </h3>
            <p className="text-sm text-gray-500">
              {fixture.home_team.short_name}
            </p>
          </div>
        </div>

        <div className="mx-6 text-center">
          <div className="text-2xl font-bold text-gray-400">VS</div>
          <div className="mt-1 text-xs text-gray-500">
            Gameweek {fixture.gameweek}
          </div>
        </div>

        <div className="flex flex-1 items-center space-x-3 justify-end">
          <div className="text-right">
            <h3 className="text-lg font-semibold text-gray-900">
              {fixture.away_team.name}
            </h3>
            <p className="text-sm text-gray-500">
              {fixture.away_team.short_name}
            </p>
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
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-gray-200">
                <span className="text-sm font-bold text-gray-500">
                  {fixture.away_team.tla ||
                    fixture.away_team.short_name.substring(0, 3).toUpperCase()}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="space-y-4">
        <div className="text-center">
          <span className="inline-flex rounded-full bg-primary-50 px-4 py-2 font-medium text-primary-700">
            Predicted: {predictedOutcome} ({(confidence * 100).toFixed(0)}%
            confidence)
          </span>
        </div>

        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="w-20 text-sm font-medium text-gray-700">Home</span>
            <div className="mx-4 flex-1">
              <div className="h-3 w-full rounded-full bg-gray-200">
                <div
                  className="h-3 rounded-full bg-green-500 transition-all duration-500"
                  style={{ width: `${p_home * 100}%` }}
                />
              </div>
            </div>
            <span
              className={`w-12 text-right text-sm font-bold ${getOutcomeColor(p_home)}`}
            >
              {Math.round(p_home * 100)}%
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="w-20 text-sm font-medium text-gray-700">Draw</span>
            <div className="mx-4 flex-1">
              <div className="h-3 w-full rounded-full bg-gray-200">
                <div
                  className="h-3 rounded-full bg-yellow-500 transition-all duration-500"
                  style={{ width: `${p_draw * 100}%` }}
                />
              </div>
            </div>
            <span
              className={`w-12 text-right text-sm font-bold ${getOutcomeColor(p_draw)}`}
            >
              {Math.round(p_draw * 100)}%
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="w-20 text-sm font-medium text-gray-700">Away</span>
            <div className="mx-4 flex-1">
              <div className="h-3 w-full rounded-full bg-gray-200">
                <div
                  className="h-3 rounded-full bg-red-500 transition-all duration-500"
                  style={{ width: `${p_away * 100}%` }}
                />
              </div>
            </div>
            <span
              className={`w-12 text-right text-sm font-bold ${getOutcomeColor(p_away)}`}
            >
              {Math.round(p_away * 100)}%
            </span>
          </div>
        </div>
      </div>

      <div className="mt-6 border-t border-gray-200 pt-4">
        <p className="text-xs text-gray-500">Model: {model_id}</p>
      </div>
    </div>
  )
}
