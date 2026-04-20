"""
Perception Agent
=================
Agent 1 of the Multi-Agent System.

Responsible for:
- Processing video frames through YOLOv8
- Detecting players and the ball
- Outputting structured Detection objects
- Generating annotated video output

Input:  Video file path
Output: List[Detection] per frame + annotated video
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from config import PERCEPTION, OUTPUT_DIR, PerceptionConfig
from utils.logger import setup_logger
from utils.video_utils import VideoProcessor, VideoMetadata
from utils.visualization import Detection, Visualizer, COLORS

logger = setup_logger("PerceptionAgent")


class PerceptionAgent:
    """
    Perception Agent: First stage of the analysis pipeline.

    Uses YOLOv8 to detect players and the ball in football match
    video frames. Outputs structured detection data and optionally
    saves an annotated video.

    Architecture:
        Video Frames → YOLOv8 → Raw Detections → Filter & Map → Detection Objects

    Attributes:
        config: PerceptionConfig with all tunable parameters.
        model: Loaded YOLOv8 model instance.
        visualizer: Visualizer for drawing annotations.

    Example:
        >>> agent = PerceptionAgent()
        >>> results = agent.process_video("data/match.mp4")
        >>> print(f"Processed {len(results)} frames")
    """

    def __init__(self, config: Optional[PerceptionConfig] = None) -> None:
        """
        Initialize the Perception Agent.

        Args:
            config: Optional PerceptionConfig. Uses defaults if None.
        """
        self.config = config or PERCEPTION
        self.model: Optional[YOLO] = None
        self.visualizer = Visualizer(
            font_scale=0.5,
            thickness=self.config.confidence_threshold,
            show_confidence=True,
            show_center=False,
        )
        self._load_model()

    def _load_model(self) -> None:
        """
        Load the YOLOv8 model.

        Downloads the model weights automatically if not found locally.
        """
        logger.info(f"Loading YOLOv8 model: {self.config.model_name}")
        logger.info(f"Device: {self.config.device}")

        self.model = YOLO(self.config.model_name)

        logger.info("✓ Model loaded successfully")
        logger.info(f"  Confidence threshold: {self.config.confidence_threshold}")
        logger.info(f"  NMS IoU threshold:    {self.config.nms_iou_threshold}")
        logger.info(f"  Target classes:       {list(self.config.class_labels.values())}")

    def detect_frame(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a single frame.

        Args:
            frame: BGR numpy array (a single video frame).

        Returns:
            List of Detection objects found in the frame.
        """
        results = self.model(
            frame,
            conf=self.config.confidence_threshold,
            iou=self.config.nms_iou_threshold,
            device=self.config.device,
            imgsz=self.config.input_size,
            verbose=False,
        )

        detections: List[Detection] = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())

                # Only keep target classes (person, sports ball)
                if cls_id not in self.config.target_class_ids:
                    continue

                # Extract bounding box
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                confidence = float(boxes.conf[i].item())
                label = self.config.class_labels.get(cls_id, "unknown")

                # Compute center
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                detection = Detection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    label=label,
                    confidence=confidence,
                    center=(int(cx), int(cy)),
                )
                detections.append(detection)

        return detections

    def process_video(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
    ) -> Dict[int, List[Detection]]:
        """
        Process an entire video file through the perception pipeline.

        Pipeline:
            1. Read video frames (with optional skip/resize)
            2. Run YOLOv8 detection on each frame
            3. Draw annotations and HUD
            4. Save annotated output video
            5. Save detection data as JSON

        Args:
            video_path: Path to the input video file.
            output_dir: Directory for output files. Defaults to ./output/

        Returns:
            Dictionary mapping frame_number -> List[Detection]
        """
        # Setup
        out_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        video = VideoProcessor(video_path)
        all_detections: Dict[int, List[Detection]] = {}

        # Determine resize
        resize = None
        if self.config.resize_width > 0 and self.config.resize_height > 0:
            resize = (self.config.resize_width, self.config.resize_height)

        # Determine max frames
        max_frames = self.config.max_frames if self.config.max_frames > 0 else None

        # Setup video writer
        writer = None
        if self.config.save_annotated_video:
            output_video_path = out_dir / f"annotated_{Path(video_path).stem}.mp4"
            effective_fps = video.metadata.fps / (self.config.frame_skip)
            if resize:
                writer = video.create_writer(
                    str(output_video_path), fps=effective_fps, resolution=resize,
                )
            else:
                writer = video.create_writer(
                    str(output_video_path), fps=effective_fps,
                )

        # ── Processing loop ────────────────────────────────────
        logger.info("=" * 60)
        logger.info("  PERCEPTION PIPELINE STARTED")
        logger.info("=" * 60)

        frame_count = 0
        total_detections = 0
        start_time = time.time()

        skip = max(0, self.config.frame_skip - 1)

        for frame_num, frame in video.read_frames(
            skip=skip, max_frames=max_frames, resize=resize,
        ):
            # Detect
            detections = self.detect_frame(frame)
            all_detections[frame_num] = detections
            total_detections += len(detections)
            frame_count += 1

            # Stats
            stats = self.visualizer.create_detection_summary(detections)

            # Annotate
            annotated = self.visualizer.draw_detections(frame, detections)
            annotated = self.visualizer.draw_hud(
                annotated,
                frame_num=frame_num,
                stats=stats,
                fps=frame_count / max(time.time() - start_time, 0.001),
            )

            # Write output
            if writer:
                writer.write(annotated)

            # Optional preview window
            if self.config.show_preview:
                cv2.imshow("AI Tactical Analyst - Perception", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Preview closed by user")
                    break

            # Progress logging (every 50 frames)
            if frame_count % 50 == 0:
                elapsed = time.time() - start_time
                fps = frame_count / max(elapsed, 0.001)
                logger.info(
                    f"  Frame {frame_num:>6d} | "
                    f"Detections: {len(detections):>3d} | "
                    f"FPS: {fps:.1f}"
                )

        # ── Cleanup & Summary ──────────────────────────────────
        elapsed = time.time() - start_time
        avg_fps = frame_count / max(elapsed, 0.001)

        if writer:
            writer.release()
        if self.config.show_preview:
            cv2.destroyAllWindows()
        video.release()

        # Save detections JSON
        if self.config.save_detections_json:
            json_path = out_dir / f"detections_{Path(video_path).stem}.json"
            self._save_detections_json(all_detections, str(json_path))

        # Print summary
        logger.info("=" * 60)
        logger.info("  PERCEPTION PIPELINE COMPLETE")
        logger.info("=" * 60)
        logger.info(f"  Frames processed : {frame_count}")
        logger.info(f"  Total detections : {total_detections}")
        logger.info(f"  Avg detections/frame: {total_detections / max(frame_count, 1):.1f}")
        logger.info(f"  Processing time  : {elapsed:.1f}s")
        logger.info(f"  Average FPS      : {avg_fps:.1f}")
        if self.config.save_annotated_video:
            logger.info(f"  Output video     : {output_video_path}")
        if self.config.save_detections_json:
            logger.info(f"  Detections JSON  : {json_path}")

        return all_detections

    def _save_detections_json(
        self,
        all_detections: Dict[int, List[Detection]],
        json_path: str,
    ) -> None:
        """
        Serialize all detections to a JSON file.

        Args:
            all_detections: Dictionary of frame_number -> detections.
            json_path: Output file path.
        """
        serializable: Dict[str, list] = {}
        for frame_num, dets in all_detections.items():
            serializable[str(frame_num)] = [
                {
                    "bbox": list(d.bbox),
                    "label": d.label,
                    "confidence": round(d.confidence, 4),
                    "center": list(d.center),
                }
                for d in dets
            ]

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "agent": "PerceptionAgent",
                    "model": self.config.model_name,
                    "confidence_threshold": self.config.confidence_threshold,
                    "total_frames": len(all_detections),
                    "total_detections": sum(
                        len(d) for d in all_detections.values()
                    ),
                    "frames": serializable,
                },
                f,
                indent=2,
            )

        logger.info(f"✓ Detections saved to {json_path}")

    def process_single_frame(
        self,
        frame: np.ndarray,
        frame_num: int = 0,
    ) -> Tuple[np.ndarray, List[Detection]]:
        """
        Process a single frame and return the annotated result.

        Useful for testing and real-time preview.

        Args:
            frame: BGR numpy array.
            frame_num: Frame number for HUD display.

        Returns:
            Tuple of (annotated_frame, detections).
        """
        detections = self.detect_frame(frame)
        stats = self.visualizer.create_detection_summary(detections)
        annotated = self.visualizer.draw_detections(frame, detections)
        annotated = self.visualizer.draw_hud(annotated, frame_num, stats)
        return annotated, detections

    def get_status(self) -> Dict[str, str]:
        """
        Get current agent status information.

        Returns:
            Dictionary with agent status details.
        """
        return {
            "agent": "PerceptionAgent",
            "status": "ready" if self.model else "not_loaded",
            "model": self.config.model_name,
            "device": self.config.device,
            "confidence_threshold": str(self.config.confidence_threshold),
        }
