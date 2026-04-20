/**
 * StatusBar — Pipeline progress indicator.
 * Shows per-agent progress with animated bar.
 */
import React from 'react';

const AGENTS = [
  { key: 'perception', label: 'Perception', icon: '👁️', at: 25 },
  { key: 'events', label: 'Events', icon: '📋', at: 40 },
  { key: 'fusion', label: 'Fusion', icon: '🔗', at: 55 },
  { key: 'reasoning', label: 'Reasoning', icon: '🧠', at: 70 },
  { key: 'prediction', label: 'Prediction', icon: '🔮', at: 85 },
  { key: 'memory', label: 'Memory', icon: '💾', at: 95 },
  { key: 'complete', label: 'Done', icon: '✅', at: 100 },
];

export default function StatusBar({ progress, currentAgent, isComplete, error }) {
  return (
    <div className="panel status-bar">
      <div className="panel-header">
        <span className="panel-icon">⚡</span>
        <h2>Pipeline Status</h2>
        {isComplete && <span className="badge badge-success">Complete</span>}
        {error && <span className="badge badge-error">Error</span>}
      </div>

      <div className="progress-track">
        <div
          className="progress-fill"
          style={{ width: `${progress}%` }}
        />
      </div>
      <div className="progress-label">{Math.round(progress)}%</div>

      <div className="agent-dots">
        {AGENTS.map(a => (
          <div
            key={a.key}
            className={`agent-dot ${progress >= a.at ? 'done' : ''} ${currentAgent === a.key ? 'active' : ''}`}
            title={a.label}
          >
            <span className="dot-icon">{a.icon}</span>
            <span className="dot-label">{a.label}</span>
          </div>
        ))}
      </div>

      {error && <div className="error-msg">{error}</div>}
    </div>
  );
}
