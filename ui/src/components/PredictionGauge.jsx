/**
 * PredictionGauge — Win/Draw/Loss probability bars.
 */
import React from 'react';

export default function PredictionGauge({ prediction }) {
  if (!prediction) return <div className="panel"><p className="muted">Waiting for prediction...</p></div>;

  const items = [
    { label: 'Win', value: prediction.win_probability, icon: '🏆', cls: 'win' },
    { label: 'Draw', value: prediction.draw_probability, icon: '🤝', cls: 'draw' },
    { label: 'Loss', value: prediction.loss_probability, icon: '😞', cls: 'loss' },
  ];

  const outcomeIcons = { win: '🏆', draw: '🤝', loss: '😞' };

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-icon">🔮</span>
        <h2>Match Prediction</h2>
        <span className="badge">{prediction.model_name}</span>
      </div>

      <div className="prediction-outcome">
        <span className="outcome-icon">{outcomeIcons[prediction.predicted_outcome] || '❓'}</span>
        <span className="outcome-label">{prediction.predicted_outcome?.toUpperCase()}</span>
        <span className="outcome-conf">{(prediction.confidence * 100).toFixed(0)}% confidence</span>
      </div>

      <div className="prediction-bars">
        {items.map(item => (
          <div key={item.cls} className="pred-bar-row">
            <span className="pred-icon">{item.icon}</span>
            <span className="pred-label">{item.label}</span>
            <div className="pred-track">
              <div
                className={`pred-fill pred-${item.cls}`}
                style={{ width: `${item.value * 100}%` }}
              />
            </div>
            <span className="pred-pct">{(item.value * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </div>
  );
}
