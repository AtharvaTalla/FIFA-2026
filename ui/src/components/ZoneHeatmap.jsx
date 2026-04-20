/**
 * ZoneHeatmap — 3×3 pitch zone grid with color intensity.
 */
import React from 'react';

const ROWS = [
  ['def_left', 'def_center', 'def_right'],
  ['mid_left', 'mid_center', 'mid_right'],
  ['atk_left', 'atk_center', 'atk_right'],
];

const ROW_LABELS = ['DEF', 'MID', 'ATK'];

function getHeatColor(pct) {
  if (pct <= 0) return 'rgba(99,102,241,0.08)';
  const intensity = Math.min(pct / 40, 1);
  return `rgba(99,102,241,${0.15 + intensity * 0.65})`;
}

export default function ZoneHeatmap({ zones }) {
  if (!zones) return <div className="panel"><p className="muted">Waiting for zones...</p></div>;

  const occ = zones.zone_occupancy || {};

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-icon">🗺️</span>
        <h2>Zone Occupancy</h2>
      </div>
      <div className="zone-grid-wrapper">
        <div className="zone-grid">
          {ROWS.map((row, ri) => (
            <div key={ri} className="zone-row">
              <div className="zone-row-label">{ROW_LABELS[ri]}</div>
              {row.map(zone => {
                const pct = occ[zone] || 0;
                return (
                  <div
                    key={zone}
                    className="zone-cell"
                    style={{ background: getHeatColor(pct) }}
                  >
                    <span className="zone-pct">{pct.toFixed(0)}%</span>
                  </div>
                );
              })}
            </div>
          ))}
          <div className="zone-col-labels">
            <span></span>
            <span>LEFT</span>
            <span>CENTER</span>
            <span>RIGHT</span>
          </div>
        </div>
        <div className="flank-summary">
          <span>⬅️ Left: {zones.flank_left_pct?.toFixed(0)}%</span>
          <span>➡️ Right: {zones.flank_right_pct?.toFixed(0)}%</span>
        </div>
      </div>
    </div>
  );
}
