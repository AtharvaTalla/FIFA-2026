/**
 * StatsGrid — Key metric cards in a responsive grid.
 */
import React from 'react';

const STAT_CARDS = [
  { key: 'total_frames', label: 'Frames', icon: '🎞️', format: v => v },
  { key: 'ball_detection_rate', label: 'Ball Detection', icon: '⚽', format: v => `${(v * 100).toFixed(0)}%` },
  { key: 'avg_players_per_frame', label: 'Avg Players', icon: '👥', format: v => v?.toFixed(1) },
  { key: 'ball_avg_velocity', label: 'Ball Avg Vel', icon: '💨', format: v => `${v?.toFixed(0)} px/f` },
  { key: 'ball_max_velocity', label: 'Ball Max Vel', icon: '🚀', format: v => `${v?.toFixed(0)} px/f` },
  { key: 'player_spread', label: 'Player Spread', icon: '↔️', format: v => `${v?.toFixed(0)} px` },
  { key: 'events_per_minute', label: 'Events/Min', icon: '📊', format: v => v?.toFixed(1) },
  { key: 'ball_territory_left_pct', label: 'Territory L', icon: '⬅️', format: v => `${v?.toFixed(0)}%` },
];

export default function StatsGrid({ stats }) {
  if (!stats) return <div className="panel"><p className="muted">Waiting for stats...</p></div>;

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-icon">📊</span>
        <h2>Match Statistics</h2>
      </div>
      <div className="stats-grid">
        {STAT_CARDS.map(card => (
          <div key={card.key} className="stat-card">
            <div className="stat-icon">{card.icon}</div>
            <div className="stat-value">{card.format(stats[card.key])}</div>
            <div className="stat-label">{card.label}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
