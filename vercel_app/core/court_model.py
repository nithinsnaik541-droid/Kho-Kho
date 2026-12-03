"""
Module 1: 2D Kho-Kho Court Modelling (Serverless Core)
------------------------------------------------------
Lightweight NumPy-only court geometry and boundary clamping for Vercel.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class CourtConfig:
    """Configuration for the simplified 2D Kho-Kho court dimensions (in meters)."""

    length: float = 27.0
    width: float = 16.0
    free_zone_width: float = 2.5
    central_lane_width: float = 0.6
    boundary_margin: float = 0.5
    num_cross_lanes: int = 8

    @property
    def min_x(self) -> float:
        return self.boundary_margin

    @property
    def max_x(self) -> float:
        return self.length - self.boundary_margin

    @property
    def min_y(self) -> float:
        return self.boundary_margin

    @property
    def max_y(self) -> float:
        return self.width - self.boundary_margin

    @property
    def area(self) -> float:
        return self.length * self.width

    @property
    def diagonal(self) -> float:
        return float(np.hypot(self.length, self.width))

    @property
    def poles(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        center_y = self.width / 2.0
        return (
            (self.free_zone_width, center_y),
            (self.length - self.free_zone_width, center_y),
        )


def clamp_positions(positions: np.ndarray, court: CourtConfig) -> np.ndarray:
    """Ensure all player (X, Y) coordinates stay strictly within court boundaries."""
    arr = np.asarray(positions, dtype=float).copy()
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected positions of shape (N, 2), got {arr.shape}.")

    arr[:, 0] = np.clip(arr[:, 0], court.min_x, court.max_x)
    arr[:, 1] = np.clip(arr[:, 1], court.min_y, court.max_y)
    return arr


def are_positions_inside_court(positions: np.ndarray, court: CourtConfig) -> bool:
    """Return True if all player positions lie inside the valid court region."""
    arr = np.asarray(positions, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return False
    in_x = np.all((arr[:, 0] >= court.min_x) & (arr[:, 0] <= court.max_x))
    in_y = np.all((arr[:, 1] >= court.min_y) & (arr[:, 1] <= court.max_y))
    return bool(in_x and in_y)
