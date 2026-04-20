"""
Geometry Utilities
===================
Distance, velocity, and spatial calculations used by
multiple agents for analyzing player/ball positions.
"""

import math
from typing import List, Tuple

import numpy as np


def euclidean_distance(
    p1: Tuple[int, int],
    p2: Tuple[int, int],
) -> float:
    """
    Calculate Euclidean distance between two 2D points.

    Args:
        p1: First point (x, y).
        p2: Second point (x, y).

    Returns:
        Distance in pixels.
    """
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def compute_velocity(
    pos_current: Tuple[int, int],
    pos_previous: Tuple[int, int],
    fps: float = 30.0,
) -> float:
    """
    Compute the velocity (pixels/second) between two positions.

    Args:
        pos_current: Current position (x, y).
        pos_previous: Previous position (x, y).
        fps: Video frames per second (for time normalization).

    Returns:
        Velocity in pixels per second.
    """
    dist = euclidean_distance(pos_current, pos_previous)
    return dist * fps


def compute_direction(
    pos_from: Tuple[int, int],
    pos_to: Tuple[int, int],
) -> float:
    """
    Compute the direction angle (in degrees) from one point to another.

    Args:
        pos_from: Source point (x, y).
        pos_to: Destination point (x, y).

    Returns:
        Angle in degrees [0, 360). 0 = right, 90 = down.
    """
    dx = pos_to[0] - pos_from[0]
    dy = pos_to[1] - pos_from[1]
    angle = math.degrees(math.atan2(dy, dx))
    return angle % 360


def find_nearest_point(
    target: Tuple[int, int],
    candidates: List[Tuple[int, int]],
) -> Tuple[int, float]:
    """
    Find the nearest point from a list of candidates.

    Args:
        target: The reference point (x, y).
        candidates: List of candidate points.

    Returns:
        Tuple of (index_of_nearest, distance).

    Raises:
        ValueError: If candidates list is empty.
    """
    if not candidates:
        raise ValueError("Candidates list is empty")

    min_dist = float("inf")
    min_idx = 0

    for i, point in enumerate(candidates):
        dist = euclidean_distance(target, point)
        if dist < min_dist:
            min_dist = dist
            min_idx = i

    return min_idx, min_dist


def is_in_region(
    point: Tuple[int, int],
    x_min: int,
    y_min: int,
    x_max: int,
    y_max: int,
) -> bool:
    """
    Check if a point lies within a rectangular region.

    Args:
        point: The point to check (x, y).
        x_min: Left boundary.
        y_min: Top boundary.
        x_max: Right boundary.
        y_max: Bottom boundary.

    Returns:
        True if the point is within the region.
    """
    return x_min <= point[0] <= x_max and y_min <= point[1] <= y_max


def compute_displacement_vector(
    pos_current: Tuple[int, int],
    pos_previous: Tuple[int, int],
) -> Tuple[float, float]:
    """
    Compute the displacement vector between two positions.

    Args:
        pos_current: Current position (x, y).
        pos_previous: Previous position (x, y).

    Returns:
        Displacement vector (dx, dy).
    """
    return (
        float(pos_current[0] - pos_previous[0]),
        float(pos_current[1] - pos_previous[1]),
    )


def moving_average(
    values: List[float],
    window: int = 5,
) -> List[float]:
    """
    Compute a simple moving average over a list of values.

    Args:
        values: List of numeric values.
        window: Window size for averaging.

    Returns:
        Smoothed values (same length, padded at edges).
    """
    if len(values) < window:
        return values

    result: List[float] = []
    for i in range(len(values)):
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2 + 1)
        result.append(sum(values[start:end]) / (end - start))

    return result
