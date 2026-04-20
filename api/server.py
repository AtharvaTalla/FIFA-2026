"""
FastAPI Server — Production API for AI Tactical Analyst
=========================================================
All endpoints are job-scoped via {job_id}.
Results are read from JobStore cache — zero recomputation.

Endpoints:
    POST   /api/analyze                  → Start pipeline, returns job_id
    GET    /api/jobs                      → List all jobs
    GET    /api/jobs/{job_id}/status      → Job status + progress
    GET    /api/jobs/{job_id}/stats       → Cached match stats
    GET    /api/jobs/{job_id}/events      → Cached events
    GET    /api/jobs/{job_id}/insights    → Cached insights
    GET    /api/jobs/{job_id}/prediction  → Cached prediction
    GET    /api/jobs/{job_id}/zones       → Cached zone occupancy
    POST   /api/jobs/{job_id}/copilot    → Chat (context-injected)
    WS     /ws/stream/{job_id}           → Real-time progress

Data sync strategy:
    - WebSocket → live updates (progress, frame events) during processing
    - REST → final cached data (stats, insights) after completion
"""

import asyncio
import uuid
from pathlib import Path
from typing import Dict, List, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.schemas import (
    AnalyzeRequest, JobResponse, JobStatusResponse, ErrorResponse,
    StatsResponse, EventItem, EventsResponse,
    InsightItem, InsightsResponse,
    PredictionResponse, ZonesResponse,
    CopilotRequest, CopilotResponse as CopilotResponseSchema,
    WSMessage,
)
from api.job_store import store
from api.pipeline import run_pipeline
from utils.logger import setup_logger

logger = setup_logger("API")

# ── App ────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Tactical Analyst API",
    description="Multi-Agent Football Analysis System — FIFA 2026",
    version="1.0.0",
)

# CORS — allow React dev server and any origin in dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── WebSocket connection manager ──────────────────────────────

class ConnectionManager:
    """Manages WebSocket connections per job_id."""

    def __init__(self):
        self._connections: Dict[str, Set[WebSocket]] = {}

    async def connect(self, job_id: str, websocket: WebSocket):
        await websocket.accept()
        if job_id not in self._connections:
            self._connections[job_id] = set()
        self._connections[job_id].add(websocket)

    def disconnect(self, job_id: str, websocket: WebSocket):
        if job_id in self._connections:
            self._connections[job_id].discard(websocket)

    async def broadcast(self, job_id: str, message: WSMessage):
        if job_id in self._connections:
            dead = set()
            for ws in self._connections[job_id]:
                try:
                    await ws.send_json(message.model_dump())
                except Exception:
                    dead.add(ws)
            self._connections[job_id] -= dead


ws_manager = ConnectionManager()


# ── Helper ─────────────────────────────────────────────────────

def get_job_or_404(job_id: str):
    """Get job from store or raise 404."""
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found",
        )
    return job


# ── Endpoints ──────────────────────────────────────────────────

@app.post("/api/analyze", response_model=JobResponse)
async def analyze_video(request: AnalyzeRequest):
    """
    Start a new analysis pipeline.
    Returns a job_id immediately — poll status or connect WebSocket.
    """
    # Validate video exists
    video_path = Path(request.video_path)
    if not video_path.exists():
        raise HTTPException(400, detail=f"Video not found: {request.video_path}")

    # Create job
    job_id = str(uuid.uuid4())[:8]
    store.create_job(job_id, str(video_path))

    # Progress callback that broadcasts to WebSocket clients
    async def on_progress(msg: WSMessage):
        await ws_manager.broadcast(job_id, msg)

    # Launch pipeline in background
    asyncio.create_task(
        run_pipeline(
            job_id=job_id,
            video_path=str(video_path),
            model_type=request.model_type,
            confidence=request.confidence,
            device=request.device,
            max_frames=request.max_frames,
            frame_skip=request.frame_skip,
            progress_callback=on_progress,
        )
    )

    return JobResponse(
        job_id=job_id,
        status="queued",
        message=f"Analysis started for {video_path.name}",
    )


@app.get("/api/jobs")
async def list_jobs():
    """List all analysis jobs."""
    return store.list_jobs()


@app.get("/api/jobs/{job_id}/status", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Get current status and progress of a job."""
    job = get_job_or_404(job_id)
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress,
        current_agent=job.current_agent,
        message=job.message,
        video_path=job.video_path,
    )


@app.get("/api/jobs/{job_id}/stats", response_model=StatsResponse)
async def get_stats(job_id: str):
    """Get cached match statistics."""
    job = get_job_or_404(job_id)
    if not job.match_state:
        raise HTTPException(400, detail="Stats not ready yet")

    s = job.match_state.stats
    return StatsResponse(
        job_id=job_id,
        total_frames=s.total_frames,
        avg_players_per_frame=round(s.avg_players_per_frame, 1),
        ball_detection_rate=round(s.ball_detection_rate, 3),
        ball_avg_velocity=round(s.ball_avg_velocity, 1),
        ball_max_velocity=round(s.ball_max_velocity, 1),
        player_spread=round(s.player_spread, 1),
        ball_territory_left_pct=round(s.ball_territory_left_pct, 1),
        ball_territory_right_pct=round(s.ball_territory_right_pct, 1),
        events_per_minute=round(s.events_per_minute, 2),
        possession_pct={k: round(v, 1) for k, v in s.possession_pct.items()},
        event_counts=s.event_counts,
    )


@app.get("/api/jobs/{job_id}/events", response_model=EventsResponse)
async def get_events(job_id: str):
    """Get cached events."""
    job = get_job_or_404(job_id)
    return EventsResponse(
        job_id=job_id,
        total_events=len(job.events),
        events=[
            EventItem(
                event_type=e.event_type.value,
                frame_number=e.frame_number,
                timestamp_sec=round(e.timestamp_sec, 2),
                position=list(e.position),
                confidence=round(e.confidence, 3),
                description=e.description,
            )
            for e in job.events
        ],
    )


@app.get("/api/jobs/{job_id}/insights", response_model=InsightsResponse)
async def get_insights(job_id: str):
    """Get cached tactical insights."""
    job = get_job_or_404(job_id)
    return InsightsResponse(
        job_id=job_id,
        total_insights=len(job.insights),
        insights=[
            InsightItem(
                category=i.category.value,
                priority=i.priority.value,
                priority_label=i.priority.name,
                title=i.title,
                description=i.description,
                confidence=round(i.confidence, 3),
                recommendation=i.recommendation,
                supporting_data=i.supporting_data,
            )
            for i in job.insights
        ],
    )


@app.get("/api/jobs/{job_id}/prediction", response_model=PredictionResponse)
async def get_prediction(job_id: str):
    """Get cached prediction."""
    job = get_job_or_404(job_id)
    if not job.prediction:
        raise HTTPException(400, detail="Prediction not ready yet")

    p = job.prediction
    return PredictionResponse(
        job_id=job_id,
        win_probability=round(p.win_probability, 4),
        draw_probability=round(p.draw_probability, 4),
        loss_probability=round(p.loss_probability, 4),
        predicted_outcome=p.predicted_outcome,
        confidence=round(p.confidence, 4),
        model_name=p.model_name,
    )


@app.get("/api/jobs/{job_id}/zones", response_model=ZonesResponse)
async def get_zones(job_id: str):
    """Get cached zone occupancy."""
    job = get_job_or_404(job_id)
    if not job.match_state:
        raise HTTPException(400, detail="Zone data not ready yet")

    zones = job.match_state.stats.zone_occupancy
    left = sum(v for k, v in zones.items() if "left" in k)
    right = sum(v for k, v in zones.items() if "right" in k)

    return ZonesResponse(
        job_id=job_id,
        zone_occupancy={k: round(v, 1) for k, v in zones.items()},
        flank_left_pct=round(left, 1),
        flank_right_pct=round(right, 1),
    )


@app.post("/api/jobs/{job_id}/copilot", response_model=CopilotResponseSchema)
async def copilot_chat(job_id: str, request: CopilotRequest):
    """
    Chat with the Copilot — context-injected.

    The copilot pulls match_state, insights, and prediction
    from the job's cached results. This is what makes it
    intelligent, not generic.
    """
    job = get_job_or_404(job_id)

    # Initialize copilot if not yet created (or if job completed after copilot init)
    if job.copilot is None:
        if not job.match_state:
            raise HTTPException(400, detail="Analysis not complete — copilot not ready")
        from agents.copilot_agent import CopilotAgent
        job.copilot = CopilotAgent(
            match_state=job.match_state,
            insights=job.insights,
            prediction=job.prediction,
        )
        store.update_job(job_id, copilot=job.copilot)

    response = job.copilot.query(request.query)

    return CopilotResponseSchema(
        job_id=job_id,
        query=request.query,
        intent=response.intent.value,
        confidence=response.confidence,
        response_text=response.text,
        suggestions=response.suggestions,
        data=response.data,
    )


# ── WebSocket ──────────────────────────────────────────────────

@app.websocket("/ws/stream/{job_id}")
async def websocket_stream(websocket: WebSocket, job_id: str):
    """
    Real-time progress stream for a specific job.

    Messages:
        { "type": "progress", "agent": "perception", "progress": 25 }
        { "type": "event",    "data": { ... } }
        { "type": "complete", "progress": 100 }
        { "type": "error",    "message": "..." }

    Frontend connects here BEFORE calling /api/analyze,
    then polls REST for final data after "complete".
    """
    await ws_manager.connect(job_id, websocket)
    try:
        # Keep connection alive until client disconnects
        while True:
            # We don't expect client messages, but we need to listen
            # to detect disconnection
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(job_id, websocket)


# ── Serve frontend ────────────────────────────────────────────

# Priority 1: React build (if npm run build has been done)
ui_build_path = Path(__file__).parent.parent / "ui" / "dist"
# Priority 2: Self-contained HTML dashboard (no Node.js needed)
static_path = Path(__file__).parent.parent / "static"

if ui_build_path.exists():
    app.mount("/assets", StaticFiles(directory=str(ui_build_path / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_react(full_path: str):
        """Serve React SPA."""
        file_path = ui_build_path / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(str(file_path))
        return FileResponse(str(ui_build_path / "index.html"))

elif static_path.exists():
    @app.get("/")
    async def serve_dashboard():
        """Serve self-contained dashboard (no Node.js needed)."""
        return FileResponse(str(static_path / "index.html"))
