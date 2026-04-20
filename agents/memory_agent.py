"""
Memory Agent
=============
Agent 7 of the Multi-Agent System.

Responsible for:
- Storing the complete match timeline
- Persisting context across queries and sessions
- Providing temporal queries (events in time range, state at time T)
- Enabling match comparison and historical analysis
- Maintaining a structured memory for the Copilot and Reasoning agents

Input:  MatchState + MatchEvents + Insights + Predictions
Output: Queryable memory store with temporal and categorical access

Architecture:
    All Agent Outputs → MemoryAgent → Structured Memory Store
                                       ├─ Timeline (events by time)
                                       ├─ Snapshots (state at time T)
                                       ├─ Insights cache
                                       ├─ Predictions log
                                       └─ Session history
"""

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import OUTPUT_DIR
from utils.logger import setup_logger
from utils.match_models import EventType, FrameState, MatchEvent
from agents.fusion_agent import MatchState, MatchStats
from agents.reasoning_agent import TacticalInsight, InsightCategory
from agents.prediction_agent import MatchPrediction

logger = setup_logger("MemoryAgent")


@dataclass
class MatchSnapshot:
    """
    A snapshot of the match state at a specific point in time.

    Used for temporal queries like "What was happening at 30 seconds?"
    """

    timestamp_sec: float
    frame_number: int
    player_count: int
    ball_detected: bool
    ball_position: Optional[Tuple[int, int]]
    ball_velocity: float
    events_at_time: List[Dict[str, Any]]
    possession: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "timestamp_sec": round(self.timestamp_sec, 2),
            "frame_number": self.frame_number,
            "player_count": self.player_count,
            "ball_detected": self.ball_detected,
            "ball_position": list(self.ball_position) if self.ball_position else None,
            "ball_velocity": round(self.ball_velocity, 1),
            "events": self.events_at_time,
            "possession": self.possession,
        }


@dataclass
class MatchMemory:
    """
    Complete structured memory for a single match analysis.

    Stores all agent outputs in a queryable format with temporal
    indexing for time-based lookups.
    """

    # Core data
    match_state: Optional[MatchState] = None
    events: List[MatchEvent] = field(default_factory=list)
    insights: List[TacticalInsight] = field(default_factory=list)
    predictions: List[MatchPrediction] = field(default_factory=list)

    # Temporal index
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    snapshots: Dict[int, MatchSnapshot] = field(default_factory=dict)

    # Metadata
    video_path: str = ""
    analysis_timestamp: str = ""
    duration_seconds: float = 0.0
    total_frames: int = 0

    # Session
    queries_asked: List[Dict[str, str]] = field(default_factory=list)
    session_notes: List[str] = field(default_factory=list)


class MemoryAgent:
    """
    Memory Agent: Persistent memory store for match analysis.

    Stores and indexes all outputs from the multi-agent pipeline,
    enabling:
    - Temporal queries ("What happened at 30s?")
    - Categorical queries ("Show all passes")
    - Historical comparison (multiple analyses)
    - Session persistence (save/load analysis)
    - Context building for Copilot and Reasoning agents

    Example:
        >>> memory = MemoryAgent()
        >>> memory.store_match(match_state, events, insights, prediction)
        >>> snapshot = memory.get_snapshot_at_time(30.0)
        >>> passes = memory.get_events_by_type("pass")
        >>> memory.save_session("output/session.json")
    """

    def __init__(self) -> None:
        """Initialize the Memory Agent."""
        self.memory = MatchMemory()
        self._event_index: Dict[str, List[MatchEvent]] = defaultdict(list)
        self._insight_index: Dict[str, List[TacticalInsight]] = defaultdict(list)

        logger.info("MemoryAgent initialized")

    def store_match(
        self,
        match_state: MatchState,
        events: List[MatchEvent],
        insights: List[TacticalInsight],
        prediction: Optional[MatchPrediction] = None,
        video_path: str = "",
    ) -> None:
        """
        Store all analysis outputs into structured memory.

        This is the main ingestion method. It indexes all data
        for fast temporal and categorical queries.

        Args:
            match_state: MatchState from FusionAgent.
            events: Events from EventAgent.
            insights: Insights from ReasoningAgent.
            prediction: Prediction from PredictionAgent.
            video_path: Path to the source video.
        """
        logger.info("=" * 60)
        logger.info("  MEMORY STORAGE STARTED")
        logger.info("=" * 60)

        start_time = time.time()

        # Store core data
        self.memory.match_state = match_state
        self.memory.events = events
        self.memory.insights = insights
        if prediction:
            self.memory.predictions.append(prediction)
        self.memory.video_path = video_path
        self.memory.analysis_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        # Extract metadata
        meta = match_state.metadata
        self.memory.duration_seconds = meta.get("duration_seconds", 0.0)
        self.memory.total_frames = meta.get("total_frames_analyzed", 0)

        # ── Build timeline ─────────────────────────────────────
        self._build_timeline(match_state, events)

        # ── Build snapshots ────────────────────────────────────
        self._build_snapshots(match_state)

        # ── Build indexes ──────────────────────────────────────
        self._build_event_index(events)
        self._build_insight_index(insights)

        elapsed = time.time() - start_time

        logger.info("=" * 60)
        logger.info("  MEMORY STORAGE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Storage time       : {elapsed:.3f}s")
        logger.info(f"  Timeline entries   : {len(self.memory.timeline)}")
        logger.info(f"  Snapshots          : {len(self.memory.snapshots)}")
        logger.info(f"  Events indexed     : {len(events)}")
        logger.info(f"  Insights indexed   : {len(insights)}")
        logger.info(f"  Predictions stored : {len(self.memory.predictions)}")

    def _build_timeline(
        self,
        match_state: MatchState,
        events: List[MatchEvent],
    ) -> None:
        """Build a unified timeline of all events and state changes."""
        timeline: List[Dict[str, Any]] = []

        # Add events to timeline
        for event in events:
            timeline.append({
                "type": "event",
                "timestamp_sec": event.timestamp_sec,
                "frame_number": event.frame_number,
                "event_type": event.event_type.value,
                "description": event.description,
                "confidence": event.confidence,
            })

        # Add key state changes (sample every N frames)
        sample_interval = max(1, len(match_state.frame_states) // 20)
        for i, fs in enumerate(match_state.frame_states):
            if i % sample_interval == 0:
                timeline.append({
                    "type": "state",
                    "timestamp_sec": fs.timestamp_sec,
                    "frame_number": fs.frame_number,
                    "player_count": fs.player_count,
                    "ball_detected": fs.ball_detected,
                    "ball_velocity": round(fs.ball_velocity, 1),
                    "possession": fs.possession.value,
                })

        # Sort by timestamp
        timeline.sort(key=lambda x: x["timestamp_sec"])
        self.memory.timeline = timeline

    def _build_snapshots(self, match_state: MatchState) -> None:
        """Build temporal snapshots for time-based queries."""
        for fs in match_state.frame_states:
            # Events at this exact frame
            frame_events = [
                e.to_dict() for e in match_state.events
                if e.frame_number == fs.frame_number
            ]

            snapshot = MatchSnapshot(
                timestamp_sec=fs.timestamp_sec,
                frame_number=fs.frame_number,
                player_count=fs.player_count,
                ball_detected=fs.ball_detected,
                ball_position=fs.ball_position,
                ball_velocity=fs.ball_velocity,
                events_at_time=frame_events,
                possession=fs.possession.value,
            )
            self.memory.snapshots[fs.frame_number] = snapshot

    def _build_event_index(self, events: List[MatchEvent]) -> None:
        """Index events by type for fast categorical queries."""
        self._event_index.clear()
        for event in events:
            self._event_index[event.event_type.value].append(event)

    def _build_insight_index(self, insights: List[TacticalInsight]) -> None:
        """Index insights by category."""
        self._insight_index.clear()
        for insight in insights:
            self._insight_index[insight.category.value].append(insight)

    # ── Query Methods ──────────────────────────────────────────

    def get_snapshot_at_time(self, timestamp_sec: float) -> Optional[MatchSnapshot]:
        """
        Get the match state closest to a given timestamp.

        Args:
            timestamp_sec: Time in seconds.

        Returns:
            MatchSnapshot at the nearest frame, or None.
        """
        if not self.memory.snapshots:
            return None

        # Find nearest frame
        best_frame = None
        best_diff = float("inf")

        for frame_num, snapshot in self.memory.snapshots.items():
            diff = abs(snapshot.timestamp_sec - timestamp_sec)
            if diff < best_diff:
                best_diff = diff
                best_frame = frame_num

        return self.memory.snapshots.get(best_frame)

    def get_events_by_type(self, event_type: str) -> List[MatchEvent]:
        """
        Get all events of a specific type.

        Args:
            event_type: Event type string (e.g., 'pass', 'shot').

        Returns:
            List of matching MatchEvent objects.
        """
        return self._event_index.get(event_type, [])

    def get_events_in_range(
        self,
        start_sec: float,
        end_sec: float,
    ) -> List[MatchEvent]:
        """
        Get all events within a time range.

        Args:
            start_sec: Start time in seconds.
            end_sec: End time in seconds.

        Returns:
            Events within the range, sorted by time.
        """
        return [
            e for e in self.memory.events
            if start_sec <= e.timestamp_sec <= end_sec
        ]

    def get_insights_by_category(self, category: str) -> List[TacticalInsight]:
        """
        Get insights by category.

        Args:
            category: Category string (e.g., 'possession', 'attacking').

        Returns:
            List of matching TacticalInsight objects.
        """
        return self._insight_index.get(category, [])

    def get_timeline(
        self,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        event_types_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Get the match timeline, optionally filtered.

        Args:
            start_sec: Start time filter.
            end_sec: End time filter (None = no limit).
            event_types_only: If True, only return event entries.

        Returns:
            List of timeline entries.
        """
        result = []
        for entry in self.memory.timeline:
            ts = entry["timestamp_sec"]
            if ts < start_sec:
                continue
            if end_sec is not None and ts > end_sec:
                break
            if event_types_only and entry["type"] != "event":
                continue
            result.append(entry)
        return result

    def get_latest_prediction(self) -> Optional[MatchPrediction]:
        """Get the most recent prediction."""
        if self.memory.predictions:
            return self.memory.predictions[-1]
        return None

    def add_query(self, query: str, response: str) -> None:
        """Log a copilot query for session history."""
        self.memory.queries_asked.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "query": query,
            "response": response[:200],
        })

    def add_note(self, note: str) -> None:
        """Add an analyst's note to the session."""
        self.memory.session_notes.append(note)
        logger.info(f"Note added: {note[:60]}...")

    def get_context_summary(self) -> str:
        """
        Build a context summary string for LLM/Copilot use.

        Returns:
            Formatted string with key match data for context injection.
        """
        lines = ["=== MATCH MEMORY CONTEXT ==="]

        if self.memory.match_state:
            stats = self.memory.match_state.stats
            lines.extend([
                f"Video: {self.memory.video_path}",
                f"Duration: {self.memory.duration_seconds:.1f}s",
                f"Frames: {self.memory.total_frames}",
                f"Ball detection rate: {stats.ball_detection_rate:.1%}",
                f"Ball territory L/R: {stats.ball_territory_left_pct:.0f}% / "
                f"{stats.ball_territory_right_pct:.0f}%",
                f"Events: {stats.event_counts}",
            ])

        if self.memory.insights:
            lines.append(f"\nTop insights ({len(self.memory.insights)}):")
            for i in self.memory.insights[:5]:
                lines.append(f"  - {i.title}")

        if self.memory.predictions:
            p = self.memory.predictions[-1]
            lines.append(
                f"\nPrediction: {p.predicted_outcome} "
                f"(W:{p.win_probability:.0%} D:{p.draw_probability:.0%} "
                f"L:{p.loss_probability:.0%})"
            )

        return "\n".join(lines)

    # ── Persistence ────────────────────────────────────────────

    def save_session(self, output_path: Optional[str] = None) -> str:
        """
        Save the complete memory to a JSON file.

        Args:
            output_path: Output path. Defaults to output/memory.json.

        Returns:
            Path to saved file.
        """
        if output_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(OUTPUT_DIR / "memory.json")

        data = {
            "agent": "MemoryAgent",
            "analysis_timestamp": self.memory.analysis_timestamp,
            "video_path": self.memory.video_path,
            "duration_seconds": self.memory.duration_seconds,
            "total_frames": self.memory.total_frames,
            "timeline_entries": len(self.memory.timeline),
            "snapshots_count": len(self.memory.snapshots),
            "events_count": len(self.memory.events),
            "insights_count": len(self.memory.insights),
            "predictions_count": len(self.memory.predictions),
            "queries_asked": len(self.memory.queries_asked),
            "timeline": self.memory.timeline,
            "events": [e.to_dict() for e in self.memory.events],
            "insights": [i.to_dict() for i in self.memory.insights],
            "predictions": [p.to_dict() for p in self.memory.predictions],
            "session_notes": self.memory.session_notes,
            "queries_log": self.memory.queries_asked,
            "context_summary": self.get_context_summary(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"✓ Session saved to {output_path}")
        return output_path

    def load_session(self, session_path: str) -> None:
        """
        Load a previously saved session (partial restore).

        Args:
            session_path: Path to the session JSON file.
        """
        with open(session_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.memory.video_path = data.get("video_path", "")
        self.memory.analysis_timestamp = data.get("analysis_timestamp", "")
        self.memory.duration_seconds = data.get("duration_seconds", 0.0)
        self.memory.total_frames = data.get("total_frames", 0)
        self.memory.timeline = data.get("timeline", [])
        self.memory.session_notes = data.get("session_notes", [])
        self.memory.queries_asked = data.get("queries_log", [])

        logger.info(f"✓ Session loaded from {session_path}")
        logger.info(f"  Timeline entries: {len(self.memory.timeline)}")
        logger.info(f"  Session notes: {len(self.memory.session_notes)}")

    def get_status(self) -> Dict[str, str]:
        """Get current agent status."""
        return {
            "agent": "MemoryAgent",
            "status": "loaded" if self.memory.match_state else "empty",
            "timeline_entries": str(len(self.memory.timeline)),
            "snapshots": str(len(self.memory.snapshots)),
            "events": str(len(self.memory.events)),
            "insights": str(len(self.memory.insights)),
            "predictions": str(len(self.memory.predictions)),
            "queries_logged": str(len(self.memory.queries_asked)),
        }
