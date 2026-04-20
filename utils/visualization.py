"""
Visualization Utilities
========================
Draw bounding boxes, labels, and overlays on video frames
for detection output visualization.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from utils.logger import setup_logger

logger = setup_logger("Visualizer")


# ── Color palette (BGR format for OpenCV) ──────────────────────
COLORS: Dict[str, Tuple[int, int, int]] = {
    "player":       (0, 255, 128),    # Bright green
    "ball":         (0, 165, 255),    # Orange
    "goalkeeper":   (255, 100, 100),  # Light blue
    "referee":      (0, 255, 255),    # Yellow
    "unknown":      (200, 200, 200),  # Gray
    "team_a":       (255, 100, 50),   # Blue-ish
    "team_b":       (50, 50, 255),    # Red-ish
    "text_bg":      (30, 30, 30),     # Dark background
    "header_bg":    (40, 40, 40),     # Header background
}


@dataclass
class Detection:
    """
    A single detection result from the Perception Agent.

    Attributes:
        bbox: Bounding box as (x1, y1, x2, y2) in pixel coordinates.
        label: Class label (e.g. 'player', 'ball').
        confidence: Detection confidence score [0.0, 1.0].
        center: Center point (x, y) of the bounding box.
        track_id: Optional tracking ID for persistent identity.
    """

    bbox: Tuple[int, int, int, int]
    label: str
    confidence: float
    center: Tuple[int, int]
    track_id: Optional[int] = None

    @property
    def width(self) -> int:
        """Width of the bounding box."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        """Height of the bounding box."""
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        """Area of the bounding box in pixels."""
        return self.width * self.height


class Visualizer:
    """
    Draws detection results, overlays, and HUD elements
    onto video frames.

    Example:
        >>> viz = Visualizer()
        >>> annotated = viz.draw_detections(frame, detections)
        >>> annotated = viz.draw_hud(annotated, frame_num=42, stats=stats)
    """

    def __init__(
        self,
        font_scale: float = 0.5,
        thickness: int = 2,
        show_confidence: bool = True,
        show_center: bool = False,
    ) -> None:
        """
        Initialize the Visualizer.

        Args:
            font_scale: Scale factor for text.
            thickness: Line thickness for bounding boxes.
            show_confidence: Whether to display confidence scores.
            show_center: Whether to draw center points.
        """
        self.font_scale = font_scale
        self.thickness = thickness
        self.show_confidence = show_confidence
        self.show_center = show_center
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """
        Draw all detections on a frame.

        Args:
            frame: Input BGR frame (will not be modified in place).
            detections: List of Detection objects.

        Returns:
            Annotated copy of the frame.
        """
        annotated = frame.copy()

        for det in detections:
            color = COLORS.get(det.label, COLORS["unknown"])
            x1, y1, x2, y2 = map(int, det.bbox)

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, int(self.thickness))

            # Label text
            label_text = det.label.upper()
            if det.track_id is not None:
                label_text = f"#{det.track_id} {label_text}"
            if self.show_confidence:
                label_text += f" {det.confidence:.0%}"

            # Label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, self.font, self.font_scale, 1
            )
            cv2.rectangle(
                annotated,
                (x1, int(y1 - text_h - baseline - 6)),
                (int(x1 + text_w + 6), y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 3, y1 - baseline - 3),
                self.font,
                self.font_scale,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

            # Center point
            if self.show_center:
                cx, cy = map(int, det.center)
                cv2.circle(annotated, (cx, cy), 4, color, -1)

        return annotated

    def draw_hud(
        self,
        frame: np.ndarray,
        frame_num: int,
        stats: Dict[str, int],
        fps: float = 0.0,
    ) -> np.ndarray:
        """
        Draw a heads-up display overlay with detection stats.

        Args:
            frame: Input BGR frame.
            frame_num: Current frame number.
            stats: Dictionary of label -> count.
            fps: Processing FPS to display.

        Returns:
            Frame with HUD overlay.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Semi-transparent header bar
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), COLORS["header_bg"], -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)

        # Title
        title = "AI TACTICAL ANALYST | FIFA 2026"
        cv2.putText(
            annotated, title, (15, 32),
            self.font, 0.65, (0, 255, 200), 2, cv2.LINE_AA,
        )

        # Frame counter
        frame_text = f"Frame: {frame_num}"
        cv2.putText(
            annotated, frame_text, (w - 180, 32),
            self.font, 0.55, (200, 200, 200), 1, cv2.LINE_AA,
        )

        # Stats panel (bottom-left)
        panel_y = h - 30 - len(stats) * 28
        overlay2 = annotated.copy()
        cv2.rectangle(
            overlay2, (10, panel_y - 10), (220, h - 10),
            COLORS["text_bg"], -1,
        )
        cv2.addWeighted(overlay2, 0.65, annotated, 0.35, 0, annotated)

        y_offset = panel_y + 10
        for label, count in stats.items():
            color = COLORS.get(label, COLORS["unknown"])
            text = f"{label.upper()}: {count}"
            cv2.putText(
                annotated, text, (20, y_offset),
                self.font, 0.55, color, 1, cv2.LINE_AA,
            )
            y_offset += 28

        # FPS display
        if fps > 0:
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(
                annotated, fps_text, (w - 130, h - 20),
                self.font, 0.55, (0, 200, 255), 1, cv2.LINE_AA,
            )

        return annotated

    def create_detection_summary(
        self,
        detections: List[Detection],
    ) -> Dict[str, int]:
        """
        Count detections by label.

        Args:
            detections: List of Detection objects.

        Returns:
            Dictionary mapping label -> count.
        """
        summary: Dict[str, int] = {}
        for det in detections:
            summary[det.label] = summary.get(det.label, 0) + 1
        return summary
