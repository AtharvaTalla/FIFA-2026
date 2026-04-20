"""
Match Models
=============
Shared data models for match state, events, and ball tracking.
Used across multiple agents for consistent data exchange.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class EventType(Enum):
    """Types of match events detected by the Event Agent."""

    PASS = "pass"
    SHOT = "shot"
    POSSESSION_CHANGE = "possession_change"
    BALL_OUT = "ball_out"
    DRIBBLE = "dribble"
    INTERCEPTION = "interception"
    UNKNOWN = "unknown"


class PossessionState(Enum):
    """Which team currently has possession."""

    TEAM_A = "team_a"
    TEAM_B = "team_b"
    CONTESTED = "contested"
    DEAD_BALL = "dead_ball"
    UNKNOWN = "unknown"


@dataclass
class BallState:
    """
    Tracks the ball's state at a given frame.

    Attributes:
        frame_number: Frame index.
        position: (x, y) pixel coordinates.
        velocity: Speed in pixels/second.
        direction: Direction angle in degrees.
        nearest_player_distance: Distance to closest player.
        is_visible: Whether the ball was detected in this frame.
    """

    frame_number: int
    position: Tuple[int, int]
    velocity: float = 0.0
    direction: float = 0.0
    nearest_player_distance: float = 0.0
    is_visible: bool = True


@dataclass
class MatchEvent:
    """
    A detected match event.

    Attributes:
        event_type: Type of event (pass, shot, etc.).
        frame_number: Frame when event occurred.
        timestamp_sec: Approximate time in seconds.
        position: (x, y) where event occurred.
        confidence: Detection confidence [0.0, 1.0].
        description: Human-readable description.
        metadata: Extra data specific to the event type.
    """

    event_type: EventType
    frame_number: int
    timestamp_sec: float
    position: Tuple[int, int]
    confidence: float = 0.0
    description: str = ""
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "event_type": self.event_type.value,
            "frame_number": self.frame_number,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "position": list(self.position),
            "confidence": round(self.confidence, 3),
            "description": self.description,
            "metadata": self.metadata,
        }


@dataclass
class FrameState:
    """
    Complete state of a single frame — used by Data Fusion Agent.

    Attributes:
        frame_number: Frame index.
        timestamp_sec: Time in seconds.
        player_positions: List of (x, y) player centers.
        ball_position: Ball center position (or None if not detected).
        ball_velocity: Ball velocity in px/s.
        player_count: Number of players detected.
        ball_detected: Whether ball was found.
        possession: Current possession state.
        events: Events detected in this frame.
    """

    frame_number: int
    timestamp_sec: float = 0.0
    player_positions: List[Tuple[int, int]] = field(default_factory=list)
    ball_position: Optional[Tuple[int, int]] = None
    ball_velocity: float = 0.0
    player_count: int = 0
    ball_detected: bool = False
    possession: PossessionState = PossessionState.UNKNOWN
    events: List[MatchEvent] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "frame_number": self.frame_number,
            "timestamp_sec": round(self.timestamp_sec, 2),
            "player_count": self.player_count,
            "ball_detected": self.ball_detected,
            "ball_position": list(self.ball_position) if self.ball_position else None,
            "ball_velocity": round(self.ball_velocity, 1),
            "possession": self.possession.value,
            "events": [e.to_dict() for e in self.events],
        }
