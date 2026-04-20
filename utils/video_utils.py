"""
Video Processing Utilities
===========================
Handles video I/O: reading frames, extracting metadata,
and writing processed output videos.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Optional, Tuple
from dataclasses import dataclass

from utils.logger import setup_logger

logger = setup_logger("VideoProcessor")


@dataclass
class VideoMetadata:
    """Container for video file metadata."""

    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str

    def __str__(self) -> str:
        return (
            f"Video: {Path(self.path).name}\n"
            f"  Resolution : {self.width}x{self.height}\n"
            f"  FPS        : {self.fps:.1f}\n"
            f"  Frames     : {self.total_frames}\n"
            f"  Duration   : {self.duration_seconds:.1f}s\n"
            f"  Codec      : {self.codec}"
        )


class VideoProcessor:
    """
    Video I/O handler for reading match footage and writing
    annotated output.

    Attributes:
        video_path: Path to the input video file.
        metadata: Extracted video metadata.

    Example:
        >>> processor = VideoProcessor("data/match.mp4")
        >>> for frame_num, frame in processor.read_frames(skip=2):
        ...     # Process every 3rd frame
        ...     pass
    """

    def __init__(self, video_path: str) -> None:
        """
        Initialize VideoProcessor with a video file.

        Args:
            video_path: Path to the video file.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If the video cannot be opened.
        """
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        self.metadata = self._extract_metadata()
        logger.info(f"Loaded video: {self.video_path.name}")
        logger.info(f"  {self.metadata.width}x{self.metadata.height} @ "
                     f"{self.metadata.fps:.1f} FPS | "
                     f"{self.metadata.total_frames} frames | "
                     f"{self.metadata.duration_seconds:.1f}s")

    def _extract_metadata(self) -> VideoMetadata:
        """Extract metadata from the loaded video capture."""
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(
            [chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]
        )
        duration = total_frames / fps if fps > 0 else 0.0

        return VideoMetadata(
            path=str(self.video_path),
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration,
            codec=codec,
        )

    def read_frames(
        self,
        skip: int = 0,
        max_frames: Optional[int] = None,
        resize: Optional[Tuple[int, int]] = None,
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Yield video frames one at a time.

        Args:
            skip: Number of frames to skip between yields.
                  0 = every frame, 1 = every other frame, etc.
            max_frames: Maximum number of frames to yield.
                        None = all frames.
            resize: Optional (width, height) to resize frames.

        Yields:
            Tuple of (frame_number, frame_array) where frame_array
            is a BGR numpy array.
        """
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_count = 0
        yielded = 0

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            if frame_count % (skip + 1) == 0:
                if resize:
                    frame = cv2.resize(frame, resize)
                yield frame_count, frame
                yielded += 1

                if max_frames and yielded >= max_frames:
                    break

            frame_count += 1

        logger.info(f"Read {yielded} frames (of {frame_count} total)")

    def get_single_frame(self, frame_number: int) -> Optional[np.ndarray]:
        """
        Retrieve a single frame by its index.

        Args:
            frame_number: 0-based frame index.

        Returns:
            Frame as BGR numpy array, or None if invalid.
        """
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self._cap.read()
        return frame if ret else None

    def create_writer(
        self,
        output_path: str,
        fps: Optional[float] = None,
        resolution: Optional[Tuple[int, int]] = None,
    ) -> cv2.VideoWriter:
        """
        Create a VideoWriter for saving annotated output.

        Args:
            output_path: Path for the output video.
            fps: Output FPS (defaults to source FPS).
            resolution: Output resolution (defaults to source).

        Returns:
            cv2.VideoWriter instance.
        """
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        _fps = fps or self.metadata.fps
        _res = resolution or (self.metadata.width, self.metadata.height)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(str(out_path), fourcc, _fps, _res)
        logger.info(f"Created video writer: {out_path.name} "
                     f"({_res[0]}x{_res[1]} @ {_fps:.1f} FPS)")
        return writer

    def release(self) -> None:
        """Release the video capture resource."""
        if self._cap:
            self._cap.release()
            logger.info("Video capture released")

    def __del__(self) -> None:
        """Cleanup on garbage collection."""
        self.release()
