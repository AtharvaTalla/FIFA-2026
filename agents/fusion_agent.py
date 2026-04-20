"""
Data Fusion Agent
==================
Agent 3 of the Multi-Agent System.

Responsible for:
- Combining CV detections + event data into unified FrameStates
- Building a complete MatchState across all frames
- Computing aggregate statistics (possession %, heatmaps, zones)
- Providing a single source of truth for Reasoning & Prediction agents

Input:  Dict[frame, List[Detection]] + List[MatchEvent]
Output: MatchState — complete, queryable match state

Architecture:
    PerceptionAgent output ─┐
                            ├─→ FusionAgent → MatchState
    EventAgent output ──────┘
"""

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import OUTPUT_DIR
from utils.logger import setup_logger
from utils.geometry import euclidean_distance, find_nearest_point
from utils.match_models import (
    BallState,
    EventType,
    FrameState,
    MatchEvent,
    PossessionState,
)
from utils.visualization import Detection

logger = setup_logger("FusionAgent")


# ── Zone definitions ───────────────────────────────────────────

@dataclass
class PitchZones:
    """
    Pitch divided into spatial zones for tactical analysis.

    The frame is split into a grid (default 3 columns × 3 rows):
        ┌──────────┬──────────┬──────────┐
        │ DEF_LEFT │ DEF_MID  │ DEF_RIGHT│  (defensive third)
        ├──────────┼──────────┼──────────┤
        │ MID_LEFT │ MID_MID  │ MID_RIGHT│  (midfield)
        ├──────────┼──────────┼──────────┤
        │ ATK_LEFT │ ATK_MID  │ ATK_RIGHT│  (attacking third)
        └──────────┴──────────┴──────────┘
    """

    cols: int = 3
    rows: int = 3

    ZONE_NAMES = [
        ["def_left", "def_center", "def_right"],
        ["mid_left", "mid_center", "mid_right"],
        ["atk_left", "atk_center", "atk_right"],
    ]

    def get_zone(
        self,
        x: int,
        y: int,
        frame_width: int,
        frame_height: int,
    ) -> str:
        """
        Determine which zone a point belongs to.

        Args:
            x: Horizontal pixel position.
            y: Vertical pixel position.
            frame_width: Frame width.
            frame_height: Frame height.

        Returns:
            Zone name string (e.g. 'mid_left').
        """
        col = min(int(x / frame_width * self.cols), self.cols - 1)
        row = min(int(y / frame_height * self.rows), self.rows - 1)
        return self.ZONE_NAMES[row][col]


# ── Match State ────────────────────────────────────────────────

@dataclass
class MatchStats:
    """
    Aggregate match statistics computed by the Fusion Agent.

    These feed directly into the Reasoning and Prediction agents.
    """

    total_frames: int = 0
    total_players_detected: int = 0
    total_ball_detections: int = 0
    ball_detection_rate: float = 0.0

    # Possession
    possession_frames: Dict[str, int] = field(
        default_factory=lambda: {"left": 0, "right": 0, "center": 0}
    )
    possession_pct: Dict[str, float] = field(
        default_factory=lambda: {"left": 0.0, "right": 0.0, "center": 0.0}
    )

    # Spatial
    avg_players_per_frame: float = 0.0
    ball_avg_velocity: float = 0.0
    ball_max_velocity: float = 0.0
    player_spread: float = 0.0  # avg distance between players

    # Zone occupancy (% of time players in each zone)
    zone_occupancy: Dict[str, float] = field(default_factory=dict)

    # Events
    event_counts: Dict[str, int] = field(default_factory=dict)
    events_per_minute: float = 0.0

    # Ball territory (which half of pitch ball spends time in)
    ball_territory_left_pct: float = 0.0
    ball_territory_right_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "total_frames": self.total_frames,
            "total_players_detected": self.total_players_detected,
            "total_ball_detections": self.total_ball_detections,
            "ball_detection_rate": round(self.ball_detection_rate, 3),
            "avg_players_per_frame": round(self.avg_players_per_frame, 1),
            "ball_avg_velocity": round(self.ball_avg_velocity, 1),
            "ball_max_velocity": round(self.ball_max_velocity, 1),
            "player_spread": round(self.player_spread, 1),
            "possession_pct": {
                k: round(v, 1) for k, v in self.possession_pct.items()
            },
            "zone_occupancy": {
                k: round(v, 1) for k, v in self.zone_occupancy.items()
            },
            "ball_territory_left_pct": round(self.ball_territory_left_pct, 1),
            "ball_territory_right_pct": round(self.ball_territory_right_pct, 1),
            "event_counts": self.event_counts,
            "events_per_minute": round(self.events_per_minute, 2),
        }


@dataclass
class MatchState:
    """
    Complete, unified match state — the single source of truth.

    Built by the Fusion Agent from Perception + Event outputs.
    Consumed by Reasoning Agent (insights) and Prediction Agent (probabilities).

    Attributes:
        frame_states: Ordered list of per-frame states.
        events: All detected match events.
        stats: Aggregate statistics.
        ball_trajectory: List of ball (x, y) positions over time.
        metadata: Video/processing metadata.
    """

    frame_states: List[FrameState] = field(default_factory=list)
    events: List[MatchEvent] = field(default_factory=list)
    stats: MatchStats = field(default_factory=MatchStats)
    ball_trajectory: List[Tuple[int, int]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_frame(self, frame_number: int) -> Optional[FrameState]:
        """Get a specific frame's state by number."""
        for fs in self.frame_states:
            if fs.frame_number == frame_number:
                return fs
        return None

    def get_events_in_range(
        self,
        start_sec: float,
        end_sec: float,
    ) -> List[MatchEvent]:
        """Get events within a time range."""
        return [
            e for e in self.events
            if start_sec <= e.timestamp_sec <= end_sec
        ]

    def get_events_by_type(self, event_type: EventType) -> List[MatchEvent]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.event_type == event_type]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "metadata": self.metadata,
            "stats": self.stats.to_dict(),
            "total_frames": len(self.frame_states),
            "total_events": len(self.events),
            "events": [e.to_dict() for e in self.events],
            "ball_trajectory_length": len(self.ball_trajectory),
        }


# ── Fusion Agent ───────────────────────────────────────────────

class FusionAgent:
    """
    Data Fusion Agent: Merges perception + event data into MatchState.

    This agent is the bridge between raw CV output and high-level analysis.
    It takes detection data (bounding boxes, labels) and event data (passes,
    shots) and builds a structured, queryable MatchState with computed
    statistics.

    Architecture:
        ┌─────────────────┐
        │ PerceptionAgent  │──→ Dict[frame, List[Detection]]
        └────────┬────────┘                                   ┌────────────┐
                 ├─────────────────────────────────────────────→│            │
                 │                                             │ FusionAgent│──→ MatchState
                 ├─────────────────────────────────────────────→│            │
        ┌────────┴────────┐                                   └────────────┘
        │   EventAgent     │──→ List[MatchEvent]
        └─────────────────┘

    Example:
        >>> fusion = FusionAgent(frame_width=1280, frame_height=720, fps=30.0)
        >>> match_state = fusion.fuse(detections, events)
        >>> print(match_state.stats.avg_players_per_frame)
    """

    def __init__(
        self,
        frame_width: int = 1280,
        frame_height: int = 720,
        fps: float = 30.0,
    ) -> None:
        """
        Initialize the Fusion Agent.

        Args:
            frame_width: Video frame width in pixels.
            frame_height: Video frame height in pixels.
            fps: Video frames per second.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.zones = PitchZones()
        self.match_state: Optional[MatchState] = None

        logger.info("FusionAgent initialized")
        logger.info(f"  Frame: {frame_width}x{frame_height} @ {fps:.1f} FPS")

    def fuse(
        self,
        all_detections: Dict[int, List[Detection]],
        events: List[MatchEvent],
    ) -> MatchState:
        """
        Fuse perception detections and events into a unified MatchState.

        This is the main entry point. It:
        1. Builds FrameState for each processed frame
        2. Attaches relevant events to frames
        3. Computes aggregate statistics
        4. Builds ball trajectory

        Args:
            all_detections: Frame → detections mapping from PerceptionAgent.
            events: List of MatchEvents from EventAgent.

        Returns:
            Complete MatchState object.
        """
        logger.info("=" * 60)
        logger.info("  DATA FUSION STARTED")
        logger.info("=" * 60)

        start_time = time.time()

        # ── Step 1: Build per-frame states ─────────────────────
        frame_states: List[FrameState] = []
        ball_trajectory: List[Tuple[int, int]] = []
        prev_ball_pos: Optional[Tuple[int, int]] = None

        # Index events by frame for fast lookup
        events_by_frame: Dict[int, List[MatchEvent]] = defaultdict(list)
        for event in events:
            events_by_frame[event.frame_number].append(event)

        sorted_frames = sorted(all_detections.keys())

        for frame_num in sorted_frames:
            detections = all_detections[frame_num]
            fs = self._build_frame_state(
                frame_num, detections, events_by_frame.get(frame_num, []),
                prev_ball_pos,
            )
            frame_states.append(fs)

            if fs.ball_position:
                ball_trajectory.append(fs.ball_position)
                prev_ball_pos = fs.ball_position

        logger.info(f"  Built {len(frame_states)} frame states")
        logger.info(f"  Ball trajectory: {len(ball_trajectory)} points")

        # ── Step 2: Compute statistics ─────────────────────────
        stats = self._compute_stats(frame_states, events, ball_trajectory)

        # ── Step 3: Assemble MatchState ────────────────────────
        duration = len(sorted_frames) / max(self.fps, 1.0)
        self.match_state = MatchState(
            frame_states=frame_states,
            events=events,
            stats=stats,
            ball_trajectory=ball_trajectory,
            metadata={
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
                "fps": self.fps,
                "total_frames_analyzed": len(sorted_frames),
                "duration_seconds": round(duration, 2),
                "frame_range": (
                    sorted_frames[0] if sorted_frames else 0,
                    sorted_frames[-1] if sorted_frames else 0,
                ),
            },
        )

        elapsed = time.time() - start_time

        # ── Summary ────────────────────────────────────────────
        logger.info("=" * 60)
        logger.info("  DATA FUSION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Fusion time         : {elapsed:.3f}s")
        logger.info(f"  Frame states        : {len(frame_states)}")
        logger.info(f"  Events attached     : {len(events)}")
        logger.info(f"  Ball trajectory pts : {len(ball_trajectory)}")
        logger.info(f"  Avg players/frame   : {stats.avg_players_per_frame:.1f}")
        logger.info(f"  Ball detection rate  : {stats.ball_detection_rate:.1%}")
        logger.info(f"  Ball avg velocity   : {stats.ball_avg_velocity:.1f} px/f")
        logger.info(f"  Ball territory L/R  : {stats.ball_territory_left_pct:.0f}% / "
                     f"{stats.ball_territory_right_pct:.0f}%")

        return self.match_state

    def _build_frame_state(
        self,
        frame_num: int,
        detections: List[Detection],
        frame_events: List[MatchEvent],
        prev_ball_pos: Optional[Tuple[int, int]],
    ) -> FrameState:
        """
        Build a FrameState from a single frame's detections and events.

        Args:
            frame_num: Frame number.
            detections: Detections from this frame.
            frame_events: Events occurring in this frame.
            prev_ball_pos: Previous frame's ball position (for velocity).

        Returns:
            Populated FrameState object.
        """
        players = [d for d in detections if d.label == "player"]
        balls = [d for d in detections if d.label == "ball"]

        player_positions = [p.center for p in players]

        # Ball info
        ball_pos = None
        ball_vel = 0.0
        ball_detected = False
        if balls:
            ball = max(balls, key=lambda b: b.confidence)
            ball_pos = ball.center
            ball_detected = True
            if prev_ball_pos:
                ball_vel = euclidean_distance(ball_pos, prev_ball_pos)

        # Simple possession heuristic: which side of pitch is ball on
        possession = PossessionState.UNKNOWN
        if ball_pos:
            if ball_pos[0] < self.frame_width * 0.4:
                possession = PossessionState.TEAM_A
            elif ball_pos[0] > self.frame_width * 0.6:
                possession = PossessionState.TEAM_B
            else:
                possession = PossessionState.CONTESTED

        return FrameState(
            frame_number=frame_num,
            timestamp_sec=frame_num / self.fps,
            player_positions=player_positions,
            ball_position=ball_pos,
            ball_velocity=ball_vel,
            player_count=len(players),
            ball_detected=ball_detected,
            possession=possession,
            events=frame_events,
        )

    def _compute_stats(
        self,
        frame_states: List[FrameState],
        events: List[MatchEvent],
        ball_trajectory: List[Tuple[int, int]],
    ) -> MatchStats:
        """
        Compute aggregate statistics from all frame states.

        Args:
            frame_states: All per-frame states.
            events: All detected events.
            ball_trajectory: Ball positions over time.

        Returns:
            Populated MatchStats object.
        """
        stats = MatchStats()

        if not frame_states:
            return stats

        stats.total_frames = len(frame_states)

        # ── Player stats ───────────────────────────────────────
        player_counts = [fs.player_count for fs in frame_states]
        stats.total_players_detected = sum(player_counts)
        stats.avg_players_per_frame = (
            stats.total_players_detected / stats.total_frames
        )

        # ── Ball stats ─────────────────────────────────────────
        ball_frames = [fs for fs in frame_states if fs.ball_detected]
        stats.total_ball_detections = len(ball_frames)
        stats.ball_detection_rate = (
            len(ball_frames) / stats.total_frames
        )

        velocities = [fs.ball_velocity for fs in ball_frames if fs.ball_velocity > 0]
        if velocities:
            stats.ball_avg_velocity = sum(velocities) / len(velocities)
            stats.ball_max_velocity = max(velocities)

        # ── Possession by territory ───────────────────────────
        left_count = sum(
            1 for fs in frame_states
            if fs.possession == PossessionState.TEAM_A
        )
        right_count = sum(
            1 for fs in frame_states
            if fs.possession == PossessionState.TEAM_B
        )
        center_count = sum(
            1 for fs in frame_states
            if fs.possession == PossessionState.CONTESTED
        )
        total_pos = left_count + right_count + center_count
        if total_pos > 0:
            stats.possession_pct = {
                "left": (left_count / total_pos) * 100,
                "right": (right_count / total_pos) * 100,
                "center": (center_count / total_pos) * 100,
            }
            stats.possession_frames = {
                "left": left_count,
                "right": right_count,
                "center": center_count,
            }

        # ── Ball territory ─────────────────────────────────────
        if ball_trajectory:
            left_ball = sum(
                1 for pos in ball_trajectory
                if pos[0] < self.frame_width / 2
            )
            stats.ball_territory_left_pct = (
                left_ball / len(ball_trajectory)
            ) * 100
            stats.ball_territory_right_pct = 100 - stats.ball_territory_left_pct

        # ── Zone occupancy ─────────────────────────────────────
        zone_counts: Dict[str, int] = defaultdict(int)
        total_zone_samples = 0

        for fs in frame_states:
            for pos in fs.player_positions:
                zone = self.zones.get_zone(
                    pos[0], pos[1], self.frame_width, self.frame_height
                )
                zone_counts[zone] += 1
                total_zone_samples += 1

        if total_zone_samples > 0:
            stats.zone_occupancy = {
                zone: (count / total_zone_samples) * 100
                for zone, count in zone_counts.items()
            }

        # ── Player spread ──────────────────────────────────────
        spreads: List[float] = []
        for fs in frame_states:
            if len(fs.player_positions) >= 2:
                distances = []
                positions = fs.player_positions
                for i in range(len(positions)):
                    for j in range(i + 1, len(positions)):
                        distances.append(
                            euclidean_distance(positions[i], positions[j])
                        )
                if distances:
                    spreads.append(sum(distances) / len(distances))
        if spreads:
            stats.player_spread = sum(spreads) / len(spreads)

        # ── Event stats ────────────────────────────────────────
        for event in events:
            name = event.event_type.value
            stats.event_counts[name] = stats.event_counts.get(name, 0) + 1

        duration_min = (stats.total_frames / max(self.fps, 1.0)) / 60.0
        if duration_min > 0:
            stats.events_per_minute = len(events) / duration_min

        return stats

    def save_match_state(self, output_path: Optional[str] = None) -> str:
        """
        Save the match state to a JSON file.

        Args:
            output_path: Output file path. Defaults to output/match_state.json.

        Returns:
            Path to the saved file.
        """
        if self.match_state is None:
            raise RuntimeError("No match state to save. Run fuse() first.")

        if output_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(OUTPUT_DIR / "match_state.json")

        data = self.match_state.to_dict()

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"✓ Match state saved to {output_path}")
        return output_path

    def get_status(self) -> Dict[str, str]:
        """Get current agent status."""
        has_state = self.match_state is not None
        return {
            "agent": "FusionAgent",
            "status": "fused" if has_state else "ready",
            "frames": str(
                len(self.match_state.frame_states) if has_state else 0
            ),
            "events": str(
                len(self.match_state.events) if has_state else 0
            ),
        }
