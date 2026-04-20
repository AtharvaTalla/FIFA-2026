/**
 * App.jsx — Main dashboard layout.
 * 
 * Flow:
 * 1. User enters video path → POST /api/analyze → gets job_id
 * 2. WebSocket connects to /ws/stream/{job_id} for live progress
 * 3. On complete → REST fetches all cached data (stats, events, etc.)
 * 4. Copilot chat available after analysis completes
 */
import React, { useState, useEffect, useCallback } from 'react';
import useWebSocket from './hooks/useWebSocket';
import {
  startAnalysis, getStats, getEvents,
  getInsights, getPrediction, getZones,
} from './api';
import StatusBar from './components/StatusBar';
import StatsGrid from './components/StatsGrid';
import EventTimeline from './components/EventTimeline';
import ZoneHeatmap from './components/ZoneHeatmap';
import PredictionGauge from './components/PredictionGauge';
import InsightsPanel from './components/InsightsPanel';
import CopilotChat from './components/CopilotChat';

export default function App() {
  // Job state
  const [jobId, setJobId] = useState(null);
  const [videoPath, setVideoPath] = useState('data/match.mp4');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);

  // Data (fetched via REST after completion)
  const [stats, setStats] = useState(null);
  const [events, setEvents] = useState(null);
  const [insights, setInsights] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [zones, setZones] = useState(null);

  // WebSocket for live progress
  const ws = useWebSocket(jobId);

  // Fetch all cached data when pipeline completes
  const fetchAllData = useCallback(async (id) => {
    try {
      const [s, e, i, p, z] = await Promise.all([
        getStats(id), getEvents(id), getInsights(id),
        getPrediction(id), getZones(id),
      ]);
      setStats(s);
      setEvents(e);
      setInsights(i);
      setPrediction(p);
      setZones(z);
    } catch (err) {
      console.error('Failed to fetch data:', err);
    }
  }, []);

  useEffect(() => {
    if (ws.isComplete && jobId) {
      fetchAllData(jobId);
    }
  }, [ws.isComplete, jobId, fetchAllData]);

  // Start analysis
  const handleStart = async () => {
    if (!videoPath.trim()) return;
    setSubmitting(true);
    setError(null);
    setStats(null);
    setEvents(null);
    setInsights(null);
    setPrediction(null);
    setZones(null);

    try {
      const res = await startAnalysis(videoPath);
      setJobId(res.job_id);
    } catch (err) {
      setError(err.message);
    }
    setSubmitting(false);
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <div className="header-brand">
          <span className="brand-icon">🏟️</span>
          <div>
            <h1>AI Tactical Analyst</h1>
            <p className="subtitle">FIFA 2026 World Cup Edition</p>
          </div>
        </div>
        <div className="header-controls">
          <input
            type="text"
            value={videoPath}
            onChange={e => setVideoPath(e.target.value)}
            placeholder="Video path..."
            className="video-input"
          />
          <button
            onClick={handleStart}
            disabled={submitting || (jobId && !ws.isComplete)}
            className="analyze-btn"
          >
            {submitting ? 'Starting...' : '▶ Analyze'}
          </button>
        </div>
        {jobId && <span className="job-tag">Job: {jobId}</span>}
      </header>

      {error && (
        <div className="global-error">
          <span>⚠️ {error}</span>
          <button onClick={() => setError(null)}>✕</button>
        </div>
      )}

      {/* Pipeline Status */}
      {jobId && (
        <StatusBar
          progress={ws.progress}
          currentAgent={ws.currentAgent}
          isComplete={ws.isComplete}
          error={ws.error}
        />
      )}

      {/* Dashboard Grid */}
      <div className="dashboard-grid">
        <div className="grid-left">
          <StatsGrid stats={stats} />
          <PredictionGauge prediction={prediction} />
          <ZoneHeatmap zones={zones} />
        </div>
        <div className="grid-center">
          <InsightsPanel insights={insights} />
          <EventTimeline events={events} />
        </div>
        <div className="grid-right">
          <CopilotChat jobId={jobId} isReady={ws.isComplete} />
        </div>
      </div>

      {/* Footer */}
      <footer className="app-footer">
        <span>Multi-Agent System — 7 Agents • FastAPI • React</span>
      </footer>
    </div>
  );
}
