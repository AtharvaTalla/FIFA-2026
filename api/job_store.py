"""
Job Store — In-memory cache for analysis results.

Each job_id maps to a complete set of results from the pipeline.
No recomputation on subsequent queries — everything is cached here.
Redis-ready interface: swap the dict for a Redis client later.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from api.schemas import JobStatus
from agents.fusion_agent import MatchState
from agents.reasoning_agent import TacticalInsight
from agents.prediction_agent import MatchPrediction
from agents.copilot_agent import CopilotAgent
from utils.match_models import MatchEvent


@dataclass
class JobResult:
    """
    Complete cached results for a single analysis job.

    Populated progressively as each agent completes.
    All GET endpoints read from this — zero recomputation.
    """

    # Metadata
    job_id: str = ""
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    current_agent: str = ""
    message: str = ""
    video_path: str = ""
    created_at: float = 0.0
    completed_at: float = 0.0
    error: Optional[str] = None

    # Agent outputs (cached)
    detections: Dict[int, list] = field(default_factory=dict)
    events: List[MatchEvent] = field(default_factory=list)
    match_state: Optional[MatchState] = None
    insights: List[TacticalInsight] = field(default_factory=list)
    prediction: Optional[MatchPrediction] = None

    # Copilot instance (preserves conversation history per job)
    copilot: Optional[CopilotAgent] = None

    # Video metadata
    video_fps: float = 30.0
    video_width: int = 1280
    video_height: int = 720


class JobStore:
    """
    Thread-safe in-memory store for job results.

    All API endpoints read from here. The pipeline writes here.
    Swap with Redis later by implementing the same interface.
    """

    def __init__(self) -> None:
        self._jobs: Dict[str, JobResult] = {}
        self._lock = threading.Lock()

    def create_job(self, job_id: str, video_path: str) -> JobResult:
        """Create a new job entry."""
        with self._lock:
            job = JobResult(
                job_id=job_id,
                status=JobStatus.QUEUED,
                video_path=video_path,
                created_at=time.time(),
            )
            self._jobs[job_id] = job
            return job

    def get_job(self, job_id: str) -> Optional[JobResult]:
        """Get a job by ID. Returns None if not found."""
        with self._lock:
            return self._jobs.get(job_id)

    def update_job(self, job_id: str, **kwargs) -> None:
        """Update job fields."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                for key, value in kwargs.items():
                    if hasattr(job, key):
                        setattr(job, key, value)

    def list_jobs(self) -> List[Dict[str, Any]]:
        """List all jobs (summary only)."""
        with self._lock:
            return [
                {
                    "job_id": j.job_id,
                    "status": j.status.value,
                    "progress": j.progress,
                    "video_path": j.video_path,
                    "created_at": j.created_at,
                }
                for j in self._jobs.values()
            ]

    def delete_job(self, job_id: str) -> bool:
        """Delete a job and free memory."""
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                return True
            return False


# Singleton instance
store = JobStore()
