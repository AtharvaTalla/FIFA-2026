"""
Event Detection Agent
======================
Agent 2 of the Multi-Agent System.

Responsible for:
- Tracking ball movement across frames
- Detecting match events: passes, shots, possession changes
- Using rule-based logic (extensible to ML)
- Outputting structured MatchEvent objects

Input:  Dict[frame_num, List[Detection]] from Perception Agent
Output: List[MatchEvent] — timeline of detected events

Detection Rules:
────────────────
PASS:
  Ball moves from proximity of Player A to proximity of Player B
  with sufficient velocity and both players detected.

SHOT:
  Ball moves at high velocity toward a goal region
  (left/right edge of frame).

POSSESSION CHANGE:
  The nearest player to the ball changes between consecutive frames,
  indicating control has shifted.
"""

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from config import OUTPUT_DIR
from utils.logger import setup_logger
from utils.geometry import (
    euclidean_distance,
    compute_velocity,
    compute_direction,
    find_nearest_point,
)
from utils.match_models import (
    BallState,
    EventType,
    MatchEvent,
    PossessionState,
)
from utils.visualization import Detection

logger = setup_logger("EventAgent")


# ── Tunable thresholds ─────────────────────────────────────────

@dataclass
class EventConfig:
    """Configuration for event detection thresholds."""

    # Ball-to-player proximity (pixels)
    # Ball is "controlled by" a player if within this radius
    ball_possession_radius: float = 120.0

    # Pass detection
    pass_min_ball_velocity: float = 80.0      # px/frame — ball must move fast
    pass_min_distance: float = 100.0           # px — must travel meaningful distance
    pass_max_frames: int = 30                  # max frames for ball to reach target
    pass_min_confidence: float = 0.5

    # Shot detection
    shot_min_velocity: float = 150.0           # px/frame — very fast ball movement
    shot_goal_region_pct: float = 0.10         # 10% of frame width = goal zone

    # Possession tracking
    possession_change_min_gap: int = 5         # min frames between possession changes
    possession_smoothing_window: int = 3       # frames to confirm possession

    # Ball tracking
    ball_history_size: int = 30                # frames of ball history to keep
    ball_missing_threshold: int = 10           # frames before ball is "lost"

    # Video properties (overridden at runtime)
    fps: float = 30.0
    frame_width: int = 1280
    frame_height: int = 720


class EventAgent:
    """
    Event Detection Agent: Detects match events from detection data.

    Architecture:
        Detection Data → Ball Tracking → Event Rules → MatchEvent Objects

    This agent processes the output of the Perception Agent frame-by-frame,
    tracking ball movement and player proximity to detect meaningful
    match events.

    The design is rule-based but extensible:
    - Each event detector is a separate method
    - New event types can be added by implementing a new detector
    - Thresholds are configurable via EventConfig
    - Can be replaced with ML-based detectors in future phases

    Attributes:
        config: EventConfig with tunable thresholds.
        ball_history: Recent ball positions (ring buffer).
        events: All detected events.
        possession_history: Recent possession states.

    Example:
        >>> agent = EventAgent()
        >>> events = agent.analyze(detections_dict, fps=30.0)
        >>> for event in events:
        ...     print(f"[{event.timestamp_sec:.1f}s] {event.description}")
    """

    def __init__(self, config: Optional[EventConfig] = None) -> None:
        """
        Initialize the Event Detection Agent.

        Args:
            config: Optional EventConfig. Uses defaults if None.
        """
        self.config = config or EventConfig()
        self.ball_history: Deque[BallState] = deque(
            maxlen=self.config.ball_history_size
        )
        self.events: List[MatchEvent] = []
        self.possession_history: Deque[int] = deque(
            maxlen=self.config.possession_smoothing_window
        )
        self._last_possession_change_frame: int = -999
        self._last_controlling_player_idx: int = -1
        self._pass_start: Optional[Dict] = None

        logger.info("EventAgent initialized")
        logger.info(f"  Possession radius  : {self.config.ball_possession_radius}px")
        logger.info(f"  Pass min velocity  : {self.config.pass_min_ball_velocity}px/f")
        logger.info(f"  Shot min velocity  : {self.config.shot_min_velocity}px/f")

    def analyze(
        self,
        all_detections: Dict[int, List[Detection]],
        fps: float = 30.0,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> List[MatchEvent]:
        """
        Analyze detection data across all frames to detect events.

        This is the main entry point. It processes frames in order,
        tracks the ball, and runs event detection rules on each frame.

        Args:
            all_detections: Dict mapping frame_number → List[Detection]
                           (output from PerceptionAgent.process_video).
            fps: Video FPS for timestamp calculation.
            frame_width: Video width in pixels.
            frame_height: Video height in pixels.

        Returns:
            List of MatchEvent objects sorted by frame number.
        """
        # Update config with runtime values
        self.config.fps = fps
        self.config.frame_width = frame_width
        self.config.frame_height = frame_height

        # Reset state
        self.events.clear()
        self.ball_history.clear()
        self.possession_history.clear()
        self._last_possession_change_frame = -999
        self._last_controlling_player_idx = -1
        self._pass_start = None

        logger.info("=" * 60)
        logger.info("  EVENT DETECTION STARTED")
        logger.info("=" * 60)
        logger.info(f"  Total frames to analyze: {len(all_detections)}")
        logger.info(f"  Video: {frame_width}x{frame_height} @ {fps:.1f} FPS")

        start_time = time.time()

        # Process frames in order
        sorted_frames = sorted(all_detections.keys())
        prev_frame_num = -1

        for frame_num in sorted_frames:
            detections = all_detections[frame_num]
            self._process_frame(frame_num, detections, prev_frame_num)
            prev_frame_num = frame_num

        elapsed = time.time() - start_time

        # Sort events by frame number
        self.events.sort(key=lambda e: e.frame_number)

        # Summary
        logger.info("=" * 60)
        logger.info("  EVENT DETECTION COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Processing time    : {elapsed:.2f}s")
        logger.info(f"  Total events found : {len(self.events)}")

        # Event breakdown
        event_counts: Dict[str, int] = {}
        for event in self.events:
            name = event.event_type.value
            event_counts[name] = event_counts.get(name, 0) + 1
        for etype, count in sorted(event_counts.items()):
            logger.info(f"    {etype:>20s} : {count}")

        return self.events

    def _process_frame(
        self,
        frame_num: int,
        detections: List[Detection],
        prev_frame_num: int,
    ) -> None:
        """
        Process a single frame's detections for event detection.

        Args:
            frame_num: Current frame number.
            detections: Detections from this frame.
            prev_frame_num: Previous frame number (for velocity calc).
        """
        # Separate players and ball
        players = [d for d in detections if d.label == "player"]
        balls = [d for d in detections if d.label == "ball"]

        player_positions = [p.center for p in players]

        # ── Ball tracking ──────────────────────────────────────
        if balls:
            # Use highest confidence ball detection
            ball = max(balls, key=lambda b: b.confidence)
            ball_pos = ball.center

            # Compute velocity from history
            velocity = 0.0
            direction = 0.0
            if self.ball_history and prev_frame_num >= 0:
                prev_ball = self.ball_history[-1]
                if prev_ball.is_visible:
                    frame_gap = max(1, frame_num - prev_frame_num)
                    velocity = euclidean_distance(
                        ball_pos, prev_ball.position
                    ) / frame_gap
                    direction = compute_direction(prev_ball.position, ball_pos)

            # Nearest player distance
            nearest_dist = float("inf")
            if player_positions:
                _, nearest_dist = find_nearest_point(ball_pos, player_positions)

            ball_state = BallState(
                frame_number=frame_num,
                position=ball_pos,
                velocity=velocity,
                direction=direction,
                nearest_player_distance=nearest_dist,
                is_visible=True,
            )
        else:
            # Ball not detected — interpolate if possible
            if self.ball_history:
                last = self.ball_history[-1]
                ball_state = BallState(
                    frame_number=frame_num,
                    position=last.position,
                    velocity=0.0,
                    direction=last.direction,
                    nearest_player_distance=last.nearest_player_distance,
                    is_visible=False,
                )
            else:
                return  # No ball info at all

        self.ball_history.append(ball_state)

        # ── Run event detectors ────────────────────────────────
        if ball_state.is_visible and player_positions:
            self._detect_possession_change(
                frame_num, ball_state, player_positions
            )
            self._detect_pass(frame_num, ball_state, player_positions)
            self._detect_shot(frame_num, ball_state)

    def _detect_possession_change(
        self,
        frame_num: int,
        ball_state: BallState,
        player_positions: List[Tuple[int, int]],
    ) -> None:
        """
        Detect when possession changes from one player to another.

        Rule: If the nearest player to the ball changes and enough
        frames have passed since the last change, register a
        possession change event.

        Args:
            frame_num: Current frame number.
            ball_state: Current ball state.
            player_positions: All player center positions.
        """
        if not player_positions:
            return

        nearest_idx, nearest_dist = find_nearest_point(
            ball_state.position, player_positions
        )

        # Player must be close enough to the ball
        if nearest_dist > self.config.ball_possession_radius:
            return

        self.possession_history.append(nearest_idx)

        # Check if controlling player changed
        if (
            self._last_controlling_player_idx >= 0
            and nearest_idx != self._last_controlling_player_idx
            and (frame_num - self._last_possession_change_frame)
            >= self.config.possession_change_min_gap
        ):
            # Confirm with smoothing window
            if len(self.possession_history) >= self.config.possession_smoothing_window:
                recent = list(self.possession_history)
                # If majority of recent frames show new player, confirm change
                new_count = sum(1 for p in recent if p == nearest_idx)
                if new_count >= len(recent) // 2 + 1:
                    timestamp = frame_num / self.config.fps
                    event = MatchEvent(
                        event_type=EventType.POSSESSION_CHANGE,
                        frame_number=frame_num,
                        timestamp_sec=timestamp,
                        position=ball_state.position,
                        confidence=0.7,
                        description=(
                            f"Possession changed at ({ball_state.position[0]}, "
                            f"{ball_state.position[1]})"
                        ),
                        metadata={
                            "from_player_idx": self._last_controlling_player_idx,
                            "to_player_idx": nearest_idx,
                            "ball_distance": round(nearest_dist, 1),
                        },
                    )
                    self.events.append(event)
                    self._last_possession_change_frame = frame_num

                    if len(self.events) <= 50:  # Limit log verbosity
                        logger.debug(
                            f"  Frame {frame_num}: POSSESSION CHANGE "
                            f"(player {self._last_controlling_player_idx} → "
                            f"{nearest_idx})"
                        )

        self._last_controlling_player_idx = nearest_idx

    def _detect_pass(
        self,
        frame_num: int,
        ball_state: BallState,
        player_positions: List[Tuple[int, int]],
    ) -> None:
        """
        Detect pass events.

        Rule: A pass occurs when:
        1. Ball is near Player A (pass start)
        2. Ball velocity exceeds threshold (ball is released)
        3. Ball arrives near Player B (pass received)
        4. Players A and B are different
        5. It happens within a reasonable time window

        Args:
            frame_num: Current frame number.
            ball_state: Current ball state.
            player_positions: All player center positions.
        """
        if not player_positions:
            return

        nearest_idx, nearest_dist = find_nearest_point(
            ball_state.position, player_positions
        )

        # State machine: looking for pass start
        if self._pass_start is None:
            # Ball near a player and velocity is high → pass initiated
            if (
                nearest_dist < self.config.ball_possession_radius
                and ball_state.velocity > self.config.pass_min_ball_velocity
            ):
                self._pass_start = {
                    "frame": frame_num,
                    "player_idx": nearest_idx,
                    "position": ball_state.position,
                    "player_pos": player_positions[nearest_idx],
                }
        else:
            # Check if pass timed out
            frames_elapsed = frame_num - self._pass_start["frame"]
            if frames_elapsed > self.config.pass_max_frames:
                self._pass_start = None
                return

            # Ball arrived near a different player → pass completed
            if (
                nearest_dist < self.config.ball_possession_radius
                and nearest_idx != self._pass_start["player_idx"]
            ):
                # Check minimum travel distance
                dist_traveled = euclidean_distance(
                    ball_state.position, self._pass_start["position"]
                )
                if dist_traveled >= self.config.pass_min_distance:
                    timestamp = frame_num / self.config.fps
                    event = MatchEvent(
                        event_type=EventType.PASS,
                        frame_number=frame_num,
                        timestamp_sec=timestamp,
                        position=ball_state.position,
                        confidence=min(
                            0.9,
                            self.config.pass_min_confidence
                            + (dist_traveled / 500.0) * 0.3,
                        ),
                        description=(
                            f"Pass completed: Player {self._pass_start['player_idx']} "
                            f"→ Player {nearest_idx} "
                            f"({dist_traveled:.0f}px, "
                            f"{frames_elapsed} frames)"
                        ),
                        metadata={
                            "from_player_idx": self._pass_start["player_idx"],
                            "to_player_idx": nearest_idx,
                            "distance_px": round(dist_traveled, 1),
                            "frames_elapsed": frames_elapsed,
                            "start_position": list(self._pass_start["position"]),
                            "end_position": list(ball_state.position),
                        },
                    )
                    self.events.append(event)

                    if len(self.events) <= 50:
                        logger.debug(
                            f"  Frame {frame_num}: PASS "
                            f"({dist_traveled:.0f}px in {frames_elapsed}f)"
                        )

                self._pass_start = None

    def _detect_shot(
        self,
        frame_num: int,
        ball_state: BallState,
    ) -> None:
        """
        Detect shot events.

        Rule: A shot is detected when the ball moves at high velocity
        toward a goal region (left or right edge of the frame).

        Args:
            frame_num: Current frame number.
            ball_state: Current ball state.
        """
        if ball_state.velocity < self.config.shot_min_velocity:
            return

        # Define goal regions (left and right edges of frame)
        goal_zone_width = int(
            self.config.frame_width * self.config.shot_goal_region_pct
        )
        x = ball_state.position[0]

        is_near_left_goal = x < goal_zone_width
        is_near_right_goal = x > (self.config.frame_width - goal_zone_width)

        if not (is_near_left_goal or is_near_right_goal):
            return

        # Check direction — ball should be moving toward the goal
        direction = ball_state.direction
        moving_toward_goal = False

        if is_near_left_goal and (135 < direction < 225):
            moving_toward_goal = True  # Moving left
        elif is_near_right_goal and (direction < 45 or direction > 315):
            moving_toward_goal = True  # Moving right

        if not moving_toward_goal:
            return

        # Avoid duplicate shots close together
        recent_shots = [
            e for e in self.events
            if e.event_type == EventType.SHOT
            and abs(e.frame_number - frame_num) < 15
        ]
        if recent_shots:
            return

        goal_side = "left" if is_near_left_goal else "right"
        timestamp = frame_num / self.config.fps
        event = MatchEvent(
            event_type=EventType.SHOT,
            frame_number=frame_num,
            timestamp_sec=timestamp,
            position=ball_state.position,
            confidence=min(0.85, ball_state.velocity / 300.0),
            description=(
                f"Shot detected toward {goal_side} goal "
                f"(velocity: {ball_state.velocity:.0f}px/f, "
                f"direction: {direction:.0f}°)"
            ),
            metadata={
                "velocity": round(ball_state.velocity, 1),
                "direction": round(direction, 1),
                "goal_side": goal_side,
            },
        )
        self.events.append(event)

        if len(self.events) <= 50:
            logger.info(
                f"  Frame {frame_num}: SHOT toward {goal_side} "
                f"(vel={ball_state.velocity:.0f})"
            )

    def get_event_timeline(self) -> List[Dict]:
        """
        Get all events as a serializable timeline.

        Returns:
            List of event dictionaries sorted by time.
        """
        return [event.to_dict() for event in self.events]

    def get_event_summary(self) -> Dict[str, int]:
        """
        Get a count of each event type.

        Returns:
            Dictionary mapping event_type_name → count.
        """
        summary: Dict[str, int] = {}
        for event in self.events:
            name = event.event_type.value
            summary[name] = summary.get(name, 0) + 1
        return summary

    def save_events(self, output_path: Optional[str] = None) -> str:
        """
        Save detected events to a JSON file.

        Args:
            output_path: Output file path. Defaults to output/events.json.

        Returns:
            Path to the saved file.
        """
        if output_path is None:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(OUTPUT_DIR / "events.json")

        data = {
            "agent": "EventAgent",
            "total_events": len(self.events),
            "summary": self.get_event_summary(),
            "config": {
                "ball_possession_radius": self.config.ball_possession_radius,
                "pass_min_velocity": self.config.pass_min_ball_velocity,
                "shot_min_velocity": self.config.shot_min_velocity,
                "fps": self.config.fps,
            },
            "events": self.get_event_timeline(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"✓ Events saved to {output_path}")
        return output_path

    def get_status(self) -> Dict[str, str]:
        """
        Get current agent status information.

        Returns:
            Dictionary with agent status details.
        """
        return {
            "agent": "EventAgent",
            "status": "ready",
            "events_detected": str(len(self.events)),
            "ball_history_size": str(len(self.ball_history)),
        }
