"""
Global Configuration
=====================
Centralized configuration for the AI Tactical Analyst system.
All tunable parameters live here — no magic numbers in agent code.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# ── Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass
class PerceptionConfig:
    """Configuration for the Perception Agent."""

    # YOLOv8 model variant: n/s/m/l/x
    model_name: str = "models/yolov8n.pt"

    # Detection confidence threshold
    confidence_threshold: float = 0.35

    # Non-max suppression IoU threshold
    nms_iou_threshold: float = 0.45

    # COCO class IDs relevant to football
    # 0=person, 32=sports ball
    target_class_ids: List[int] = field(
        default_factory=lambda: [0, 32]
    )

    # Human-readable mapping for target classes
    class_labels: Dict[int, str] = field(
        default_factory=lambda: {
            0: "player",
            32: "ball",
        }
    )

    # Device for inference: 'cpu', 'cuda', 'mps'
    device: str = "cpu"

    # Input frame size for YOLO (square)
    input_size: int = 640

    # Frame processing
    frame_skip: int = 1       # Process every Nth frame (1 = every frame)
    max_frames: int = 0       # 0 = process all frames
    resize_width: int = 0     # 0 = keep original resolution
    resize_height: int = 0

    # Output
    save_annotated_video: bool = True
    save_detections_json: bool = True
    show_preview: bool = False  # Show cv2 window during processing


@dataclass
class VisualizationConfig:
    """Configuration for visualization overlays."""

    font_scale: float = 0.5
    box_thickness: int = 2
    show_confidence: bool = True
    show_center_points: bool = False


# ── Default instances ──────────────────────────────────────────
PERCEPTION = PerceptionConfig()
VISUALIZATION = VisualizationConfig()
