/**
 * InsightsPanel — Priority-ranked insight cards.
 */
import React from 'react';

const PRIORITY_STYLES = {
  1: { icon: '🔴', cls: 'critical' },
  2: { icon: '🟠', cls: 'high' },
  3: { icon: '🟡', cls: 'medium' },
  4: { icon: '🟢', cls: 'low' },
  5: { icon: 'ℹ️', cls: 'info' },
};

export default function InsightsPanel({ insights }) {
  if (!insights) return <div className="panel"><p className="muted">Waiting for insights...</p></div>;

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-icon">💡</span>
        <h2>Tactical Insights</h2>
        <span className="badge">{insights.total_insights}</span>
      </div>
      <div className="insights-list">
        {insights.insights?.map((insight, i) => {
          const style = PRIORITY_STYLES[insight.priority] || PRIORITY_STYLES[5];
          return (
            <div key={i} className={`insight-card insight-${style.cls}`}>
              <div className="insight-header">
                <span className="insight-icon">{style.icon}</span>
                <span className="insight-title">{insight.title}</span>
                <span className="insight-cat">{insight.category}</span>
              </div>
              <p className="insight-desc">{insight.description}</p>
              {insight.recommendation && (
                <p className="insight-rec">💡 {insight.recommendation}</p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
