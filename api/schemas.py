"""
Pydantic schemas for the API layer.
All request/response models live here — typed, validated, documented.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


# ── Job ────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETE = "complete"
    ERROR = "error"


class AnalyzeRequest(BaseModel):
    """Request to start a new analysis job."""
    model_config = {"protected_namespaces": ()}
    video_path: str = Field(..., description="Path to video file on server")
    model_type: str = Field("random_forest", description="ML model: logistic | random_forest")
    confidence: float = Field(0.35, ge=0.0, le=1.0)
    device: str = Field("cpu", description="cpu | cuda | mps")
    max_frames: int = Field(0, ge=0, description="0 = all frames")
    frame_skip: int = Field(2, ge=1)


class JobResponse(BaseModel):
    """Returned when a job is created."""
    job_id: str
    status: JobStatus
    message: str = ""


class JobStatusResponse(BaseModel):
    """Current status of a job."""
    job_id: str
    status: JobStatus
    progress: float = Field(0.0, ge=0.0, le=100.0)
    current_agent: str = ""
    message: str = ""
    video_path: str = ""


# ── Error ──────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """Standard error response."""
    status: str = "error"
    message: str
    detail: Optional[str] = None


# ── Stats ──────────────────────────────────────────────────────

class StatsResponse(BaseModel):
    job_id: str
    total_frames: int = 0
    avg_players_per_frame: float = 0.0
    ball_detection_rate: float = 0.0
    ball_avg_velocity: float = 0.0
    ball_max_velocity: float = 0.0
    player_spread: float = 0.0
    ball_territory_left_pct: float = 0.0
    ball_territory_right_pct: float = 0.0
    events_per_minute: float = 0.0
    possession_pct: Dict[str, float] = {}
    event_counts: Dict[str, int] = {}


# ── Events ─────────────────────────────────────────────────────

class EventItem(BaseModel):
    event_type: str
    frame_number: int
    timestamp_sec: float
    position: List[int]
    confidence: float
    description: str


class EventsResponse(BaseModel):
    job_id: str
    total_events: int
    events: List[EventItem]


# ── Insights ───────────────────────────────────────────────────

class InsightItem(BaseModel):
    category: str
    priority: int
    priority_label: str
    title: str
    description: str
    confidence: float
    recommendation: str = ""
    supporting_data: Dict[str, Any] = {}


class InsightsResponse(BaseModel):
    job_id: str
    total_insights: int
    insights: List[InsightItem]


# ── Prediction ─────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    job_id: str
    win_probability: float
    draw_probability: float
    loss_probability: float
    predicted_outcome: str
    confidence: float
    model_name: str


# ── Zones ──────────────────────────────────────────────────────

class ZonesResponse(BaseModel):
    job_id: str
    zone_occupancy: Dict[str, float]
    flank_left_pct: float = 0.0
    flank_right_pct: float = 0.0


# ── Copilot ────────────────────────────────────────────────────

class CopilotRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language question")


class CopilotResponse(BaseModel):
    job_id: str
    query: str
    intent: str
    confidence: float
    response_text: str
    suggestions: List[str] = []
    data: Dict[str, Any] = {}


# ── WebSocket Messages ────────────────────────────────────────

class WSMessage(BaseModel):
    """Structured WebSocket message."""
    type: str  # progress | event | frame | complete | error
    job_id: str = ""
    agent: str = ""
    progress: float = 0.0
    message: str = ""
    data: Dict[str, Any] = {}
