/**
 * EventTimeline — Scrolling event list with icons.
 */
import React from 'react';

const EVENT_ICONS = {
  pass: '🔄',
  shot: '⚽',
  possession_change: '🔀',
  ball_out: '↗️',
  interception: '🛡️',
};

export default function EventTimeline({ events }) {
  if (!events) return <div className="panel"><p className="muted">Waiting for events...</p></div>;

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-icon">📋</span>
        <h2>Event Timeline</h2>
        <span className="badge">{events.total_events} events</span>
      </div>
      <div className="event-list">
        {events.events?.length === 0 && <p className="muted">No events detected</p>}
        {events.events?.map((e, i) => (
          <div key={i} className="event-item">
            <span className="event-icon">{EVENT_ICONS[e.event_type] || '❓'}</span>
            <span className="event-time">{e.timestamp_sec.toFixed(1)}s</span>
            <span className="event-type">{e.event_type}</span>
            <span className="event-desc">{e.description}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
