"""
Async Pipeline Orchestrator
=============================
Wraps the 7-agent pipeline in an async context.
Emits progress callbacks for WebSocket streaming.
Writes results to JobStore — endpoints read from cache.
"""

import asyncio
import traceback
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Optional

from config import PerceptionConfig
from agents.perception_agent import PerceptionAgent
from agents.event_agent import EventAgent
from agents.fusion_agent import FusionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.prediction_agent import PredictionAgent
from agents.copilot_agent import CopilotAgent
from agents.memory_agent import MemoryAgent
from utils.video_utils import VideoProcessor
from utils.logger import setup_logger
from api.schemas import JobStatus, WSMessage
from api.job_store import store, JobResult

logger = setup_logger("Pipeline")

# Type for progress callback: async fn(WSMessage) -> None
ProgressCallback = Callable[[WSMessage], Coroutine[Any, Any, None]]


async def emit(
    callback: Optional[ProgressCallback],
    msg_type: str,
    job_id: str,
    agent: str = "",
    progress: float = 0.0,
    message: str = "",
    data: Optional[Dict[str, Any]] = None,
) -> None:
    """Helper to emit a progress message if callback exists."""
    if callback:
        msg = WSMessage(
            type=msg_type,
            job_id=job_id,
            agent=agent,
            progress=progress,
            message=message,
            data=data or {},
        )
        await callback(msg)


async def run_pipeline(
    job_id: str,
    video_path: str,
    model_type: str = "random_forest",
    confidence: float = 0.35,
    device: str = "cpu",
    max_frames: int = 0,
    frame_skip: int = 2,
    progress_callback: Optional[ProgressCallback] = None,
) -> None:
    """
    Run the full 7-agent pipeline asynchronously.

    Results are written to the JobStore as each agent completes.
    Progress is emitted via callback for WebSocket streaming.

    Args:
        job_id: Unique job identifier.
        video_path: Path to video file.
        model_type: ML model type for prediction.
        confidence: Detection confidence threshold.
        device: Inference device.
        max_frames: Max frames to process (0 = all).
        frame_skip: Process every Nth frame.
        progress_callback: Async function to receive progress updates.
    """
    try:
        store.update_job(job_id, status=JobStatus.PROCESSING, progress=0.0)
        await emit(progress_callback, "progress", job_id,
                   agent="pipeline", progress=0, message="Pipeline started")

        # ── Agent 1: Perception ────────────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="perception", progress=5, message="Starting object detection...")

        store.update_job(job_id, current_agent="perception", progress=5)

        perception_config = PerceptionConfig(
            model_name="models/yolov8n.pt",
            confidence_threshold=confidence,
            device=device,
            max_frames=max_frames,
            frame_skip=frame_skip,
        )

        perception = PerceptionAgent(config=perception_config)

        # Run CPU-bound work in thread pool
        loop = asyncio.get_event_loop()
        all_detections = await loop.run_in_executor(
            None, perception.process_video, video_path, "output"
        )

        # Get video metadata
        video_proc = VideoProcessor(video_path)
        video_fps = video_proc.metadata.fps
        video_width = video_proc.metadata.width
        video_height = video_proc.metadata.height
        video_proc.release()

        store.update_job(
            job_id,
            detections=all_detections,
            video_fps=video_fps,
            video_width=video_width,
            video_height=video_height,
            progress=25,
        )

        total_dets = sum(len(d) for d in all_detections.values())
        await emit(progress_callback, "progress", job_id,
                   agent="perception", progress=25,
                   message=f"Detected {total_dets} objects in {len(all_detections)} frames")

        # ── Agent 2: Event Detection ───────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="events", progress=30, message="Detecting match events...")
        store.update_job(job_id, current_agent="events", progress=30)

        event_agent = EventAgent()
        events = await loop.run_in_executor(
            None, event_agent.analyze, all_detections,
            video_fps, video_width, video_height,
        )

        store.update_job(job_id, events=events, progress=40)
        await emit(progress_callback, "progress", job_id,
                   agent="events", progress=40,
                   message=f"Found {len(events)} events")

        # Emit individual events for live timeline
        for event in events:
            await emit(progress_callback, "event", job_id,
                       data=event.to_dict())

        # ── Agent 3: Data Fusion ───────────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="fusion", progress=45, message="Building match state...")
        store.update_job(job_id, current_agent="fusion", progress=45)

        fusion = FusionAgent(
            frame_width=video_width,
            frame_height=video_height,
            fps=video_fps,
        )
        match_state = await loop.run_in_executor(
            None, fusion.fuse, all_detections, events,
        )

        store.update_job(job_id, match_state=match_state, progress=55)
        await emit(progress_callback, "progress", job_id,
                   agent="fusion", progress=55,
                   message=f"Match state: {match_state.stats.total_frames} frames")

        # ── Agent 4: Tactical Reasoning ────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="reasoning", progress=60, message="Generating tactical insights...")
        store.update_job(job_id, current_agent="reasoning", progress=60)

        reasoner = ReasoningAgent()
        insights = await loop.run_in_executor(
            None, reasoner.analyze, match_state,
        )

        store.update_job(job_id, insights=insights, progress=70)
        await emit(progress_callback, "progress", job_id,
                   agent="reasoning", progress=70,
                   message=f"Generated {len(insights)} insights")

        # ── Agent 5: Prediction ────────────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="prediction", progress=75, message="Training prediction model...")
        store.update_job(job_id, current_agent="prediction", progress=75)

        predictor = PredictionAgent(model_type=model_type)
        await loop.run_in_executor(None, predictor.train)
        prediction = await loop.run_in_executor(
            None, predictor.predict, match_state,
        )

        store.update_job(job_id, prediction=prediction, progress=85)
        await emit(progress_callback, "progress", job_id,
                   agent="prediction", progress=85,
                   message=f"Prediction: {prediction.predicted_outcome.upper()}")

        # ── Agent 7: Memory ────────────────────────────────────
        await emit(progress_callback, "progress", job_id,
                   agent="memory", progress=90, message="Storing to memory...")
        store.update_job(job_id, current_agent="memory", progress=90)

        memory = MemoryAgent()
        await loop.run_in_executor(
            None, memory.store_match,
            match_state, events, insights, prediction, video_path,
        )

        # ── Agent 6: Copilot (initialize, don't run CLI) ──────
        copilot = CopilotAgent(
            match_state=match_state,
            insights=insights,
            prediction=prediction,
        )
        store.update_job(job_id, copilot=copilot, progress=95)

        # ── Complete ───────────────────────────────────────────
        store.update_job(
            job_id,
            status=JobStatus.COMPLETE,
            progress=100.0,
            current_agent="complete",
            message="Analysis complete",
        )

        await emit(progress_callback, "complete", job_id,
                   progress=100, message="Analysis complete",
                   data={
                       "total_frames": len(all_detections),
                       "total_events": len(events),
                       "total_insights": len(insights),
                       "prediction": prediction.predicted_outcome,
                   })

        logger.info(f"Pipeline complete for job {job_id}")

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Pipeline failed for job {job_id}: {error_msg}")
        logger.error(traceback.format_exc())

        store.update_job(
            job_id,
            status=JobStatus.ERROR,
            error=error_msg,
            message=f"Pipeline failed: {error_msg}",
        )

        await emit(progress_callback, "error", job_id,
                   message=error_msg)
