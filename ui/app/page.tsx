'use client'

import { useState, useEffect } from 'react'
import { format } from 'date-fns'
import { Calendar, TrendingUp, Target, RefreshCw } from 'lucide-react'
import FixtureCard from './components/FixtureCard'
import OddsPredictionCard from './components/OddsPredictionCard'
import LoadingSpinner from './components/LoadingSpinner'
import { Prediction, Fixture, OddsPrediction } from './types'

// Empty = use Next.js proxy (/api/* → backend); set for production direct URL
const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? ''
const apiUrl = (path: string) => API_BASE ? `${API_BASE}${path}` : `/api${path}`

export default function HomePage() {
  const [predictions, setPredictions] = useState<Prediction[]>([])
  const [oddsPredictions, setOddsPredictions] = useState<OddsPrediction[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [lastRefresh, setLastRefresh] = useState<Date | null>(null)
  const [gameweek, setGameweek] = useState<number | null>(null)
  const [selectedModel, setSelectedModel] = useState<'ml' | 'odds'>('odds')

  const fetchMLPredictions = async () => {
    try {
      const response = await fetch(apiUrl('/predictions?model_type=ml'))
      if (!response.ok) {
        throw new Error('Failed to fetch ML predictions')
      }
      
      const data = await response.json()
      setPredictions(data.predictions || [])
      
      // Extract gameweek from first prediction
      if (data.predictions && data.predictions.length > 0) {
        setGameweek(data.predictions[0].fixture.gameweek)
      }
    } catch (err) {
      console.error('Failed to fetch ML predictions:', err)
      setPredictions([])
    }
  }

  const fetchOddsPredictions = async () => {
    try {
      const response = await fetch(apiUrl('/predictions?model_type=odds'))
      if (!response.ok) {
        throw new Error('Failed to fetch odds predictions')
      }
      
      const data = await response.json()
      setOddsPredictions(data.predictions || [])
    } catch (err) {
      console.error('Failed to fetch odds predictions:', err)
      setOddsPredictions([])
    }
  }

  const fetchAllPredictions = async () => {
    try {
      setLoading(true)
      setError(null)
      
      await Promise.all([
        fetchMLPredictions(),
        fetchOddsPredictions()
      ])
      
      setLastRefresh(new Date())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred')
    } finally {
      setLoading(false)
    }
  }

  const refreshPredictions = async () => {
    try {
      setLoading(true)
      setError(null)
      const startRes = await fetch(apiUrl('/refresh'), { method: 'POST' })
      if (!startRes.ok) throw new Error('Failed to start refresh')
      const startData = await startRes.json()

      if (startData.status === 'already_running') {
        setError('Refresh already in progress. Please wait.')
        setLoading(false)
        return
      }

      // Poll status until complete (max 10 min)
      const pollInterval = 2000
      const maxAttempts = 300
      for (let i = 0; i < maxAttempts; i++) {
        await new Promise((r) => setTimeout(r, pollInterval))
        const statusRes = await fetch(apiUrl('/refresh/status'))
        const status = await statusRes.json()
        if (!status.running) {
          if (status.error) throw new Error(status.error)
          await fetchAllPredictions()
          setLoading(false)
          return
        }
      }
      throw new Error('Refresh timed out')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to refresh predictions')
    } finally {
      setLoading(false)
    }
  }

  const ingestOddsData = async () => {
    try {
      setLoading(true)
      setError(null)
      const startRes = await fetch(apiUrl('/odds/ingest'), { method: 'POST' })
      if (!startRes.ok) throw new Error('Failed to start odds ingest')
      const startData = await startRes.json()

      if (startData.status === 'already_running') {
        setError('Odds ingest already in progress. Please wait.')
        setLoading(false)
        return
      }

      const pollInterval = 1500
      const maxAttempts = 60
      for (let i = 0; i < maxAttempts; i++) {
        await new Promise((r) => setTimeout(r, pollInterval))
        const statusRes = await fetch(apiUrl('/odds/ingest/status'))
        const status = await statusRes.json()
        if (!status.running) {
          if (status.error) throw new Error(status.error)
          await fetchAllPredictions()
          setLoading(false)
          return
        }
      }
      throw new Error('Odds ingest timed out')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to ingest odds data')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchAllPredictions()
  }, [])

  if (loading && predictions.length === 0) {
    return <LoadingSpinner />
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white rounded-lg shadow-sm p-6">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-2xl font-bold text-gray-900">
              {gameweek ? `Gameweek ${gameweek}` : 'Upcoming Fixtures'} - {selectedModel === 'odds' ? 'Odds-Based Predictions' : 'ML Predictions'}
            </h2>
          </div>
          <div className="flex items-center space-x-3">
            {/* Model Selection */}
            <div className="flex items-center space-x-2">
              <label className="text-sm font-medium text-gray-700">Model:</label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value as 'ml' | 'odds')}
                className="border border-gray-300 rounded-md px-3 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
              >
                <option value="odds">Odds-Based</option>
                <option value="ml">ML Models</option>
              </select>
            </div>
            
            {/* Action Buttons */}
            <button
              onClick={ingestOddsData}
              disabled={loading}
              className="inline-flex items-center px-3 py-2 border border-gray-300 text-sm font-medium rounded-md text-gray-700 bg-white hover:bg-gray-50 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-primary-500 disabled:opacity-50"
            >
              <RefreshCw className={`w-4 h-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
              Ingest Odds
            </button>
            
            <button
              onClick={refreshPredictions}
              disabled={loading}
              className="inline-flex items-center px-4 py-2 border border-transparent text-sm font-medium rounded-md text-white bg-primary-600 hover:bg-primary-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-primary-500 disabled:opacity-50"
            >
              <RefreshCw className={`w-4 h-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </button>
          </div>
        </div>
        
        {lastRefresh && (
          <p className="text-sm text-gray-500 mt-2">
            Last updated: {format(lastRefresh, 'PPpp')}
          </p>
        )}
      </div>

      {/* Stats Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white rounded-lg shadow-sm p-6">
          <div className="flex items-center">
            <div className="flex-shrink-0">
              <Calendar className="h-8 w-8 text-primary-600" />
            </div>
            <div className="ml-4">
              <p className="text-sm font-medium text-gray-500">Fixtures</p>
              <p className="text-2xl font-semibold text-gray-900">
                {selectedModel === 'ml' ? predictions.length : oddsPredictions.length}
              </p>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-lg shadow-sm p-6">
          <div className="flex items-center">
            <div className="flex-shrink-0">
              <TrendingUp className="h-8 w-8 text-success-600" />
            </div>
            <div className="ml-4">
              <p className="text-sm font-medium text-gray-500">
                {selectedModel === 'ml' ? 'Avg Confidence' : 'Avg Home Win %'}
              </p>
              <p className="text-2xl font-semibold text-gray-900">
                {(() => {
                  const currentPredictions = selectedModel === 'ml' ? predictions : oddsPredictions;
                  if (currentPredictions.length > 0) {
                    if (selectedModel === 'ml') {
                      return (currentPredictions.reduce((sum, p) => sum + p.confidence, 0) / currentPredictions.length * 100).toFixed(1) + '%';
                    } else {
                      return (currentPredictions.reduce((sum, p) => sum + p.p_home, 0) / currentPredictions.length * 100).toFixed(1) + '%';
                    }
                  }
                  return '0%';
                })()}
              </p>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-lg shadow-sm p-6">
          <div className="flex items-center">
            <div className="flex-shrink-0">
              <Target className="h-8 w-8 text-warning-600" />
            </div>
            <div className="ml-4">
              <p className="text-sm font-medium text-gray-500">Model</p>
              <p className="text-2xl font-semibold text-gray-900">
                {(() => {
                  const currentPredictions = selectedModel === 'ml' ? predictions : oddsPredictions;
                  return currentPredictions.length > 0 
                    ? (selectedModel === 'ml' ? predictions[0].model_id : oddsPredictions[0].model_id)
                    : 'N/A';
                })()}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Error Message */}
      {error && (
        <div className="bg-danger-50 border border-danger-200 rounded-md p-4">
          <div className="flex">
            <div className="ml-3">
              <h3 className="text-sm font-medium text-danger-800">Error</h3>
              <div className="mt-2 text-sm text-danger-700">
                <p>{error}</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Predictions List - One per row */}
      {(() => {
        const currentPredictions = selectedModel === 'ml' ? predictions : oddsPredictions;
        
        if (currentPredictions.length > 0) {
          return (
            <div className="space-y-6">
              {selectedModel === 'ml' ? (
                predictions.map((prediction) => (
                  <FixtureCard key={prediction.prediction_id} prediction={prediction} />
                ))
              ) : (
                oddsPredictions.map((prediction, index) => (
                  <OddsPredictionCard key={`${prediction.fixture_id}-${index}`} prediction={prediction} />
                ))
              )}
            </div>
          );
        } else {
          return (
            <div className="text-center py-12">
              <Calendar className="mx-auto h-12 w-12 text-gray-400" />
              <h3 className="mt-2 text-sm font-medium text-gray-900">
                No {selectedModel === 'ml' ? 'ML' : 'odds-based'} predictions available
              </h3>
              <p className="mt-1 text-sm text-gray-500">
                {selectedModel === 'ml' 
                  ? 'Try refreshing or check back later for new predictions.'
                  : 'Click "Ingest Odds" to fetch the latest odds data, then refresh to see predictions.'
                }
              </p>
            </div>
          );
        }
      })()}
    </div>
  )
}
