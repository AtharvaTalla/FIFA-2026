/**
 * API client — all REST calls to the FastAPI backend.
 * Data sync strategy: REST for final cached data.
 */

const BASE = '';  // Vite proxy handles /api → localhost:8000

export async function startAnalysis(videoPath, options = {}) {
  const res = await fetch(`${BASE}/api/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      video_path: videoPath,
      model_type: options.modelType || 'random_forest',
      confidence: options.confidence || 0.35,
      device: options.device || 'cpu',
      max_frames: options.maxFrames || 0,
      frame_skip: options.frameSkip || 2,
    }),
  });
  if (!res.ok) throw new Error((await res.json()).detail || 'Analysis failed');
  return res.json();
}

export async function getJobStatus(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/status`);
  if (!res.ok) throw new Error('Job not found');
  return res.json();
}

export async function getStats(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/stats`);
  if (!res.ok) return null;
  return res.json();
}

export async function getEvents(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/events`);
  if (!res.ok) return null;
  return res.json();
}

export async function getInsights(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/insights`);
  if (!res.ok) return null;
  return res.json();
}

export async function getPrediction(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/prediction`);
  if (!res.ok) return null;
  return res.json();
}

export async function getZones(jobId) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/zones`);
  if (!res.ok) return null;
  return res.json();
}

export async function sendCopilotQuery(jobId, query) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/copilot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error('Copilot error');
  return res.json();
}

export async function listJobs() {
  const res = await fetch(`${BASE}/api/jobs`);
  return res.json();
}
