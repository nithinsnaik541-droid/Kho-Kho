"""
Module 1: 2D Kho-Kho Court Modelling
------------------------------------
Defines the simplified 2D Kho-Kho court geometry, boundary validation/clamping,
and graphical rendering utilities using Matplotlib and NumPy.

Note: This is a simplified 2D mathematical simulation of Kho-Kho field
positioning, not a real-time gameplay engine.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


@dataclass
class CourtConfig:
    """Configuration for the simplified 2D Kho-Kho court dimensions (in meters)."""

    length: float = 27.0          # Total court length along X-axis (meters)
    width: float = 16.0           # Total court width along Y-axis (meters)
    free_zone_width: float = 2.5  # Free zone length at each end (poles at x=2.5, 24.5)
    central_lane_width: float = 0.6  # Width of central lane for visualization
    boundary_margin: float = 0.5  # Safe inner margin so players stay inside lines
    num_cross_lanes: int = 8      # Number of sitting-block cross lines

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
    """
    Ensure all player (X, Y) coordinates stay strictly within court boundaries.

    Parameters
    ----------
    positions : np.ndarray
        Array of shape (N, 2) containing player coordinates.
    court : CourtConfig
        Court boundary configuration.

    Returns
    -------
    np.ndarray
        Clamped coordinate array of shape (N, 2).
    """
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


def draw_khokho_court(
    ax: plt.Axes,
    court: CourtConfig,
    chasers: Optional[np.ndarray] = None,
    defenders: Optional[np.ndarray] = None,
    title: str = "2D Kho-Kho Court",
    show_coordinates: bool = True,
    show_reach_circles: bool = False,
    reach_radius: float = 4.5,
) -> None:
    """
    Render the simplified 2D Kho-Kho court with optional chaser and defender markers.
    """
    ax.clear()

    # Court playing surface
    surface = patches.Rectangle(
        (0, 0),
        court.length,
        court.width,
        linewidth=2.2,
        edgecolor="#1b4332",
        facecolor="#e9f5db",
        zorder=0,
    )
    ax.add_patch(surface)

    # Free zones at both ends (x < 2.5 and x > 24.5)
    left_fz = patches.Rectangle(
        (0, 0),
        court.free_zone_width,
        court.width,
        linewidth=1.0,
        edgecolor="#40916c",
        facecolor="#d8f3dc",
        alpha=0.7,
        zorder=1,
    )
    right_fz = patches.Rectangle(
        (court.length - court.free_zone_width, 0),
        court.free_zone_width,
        court.width,
        linewidth=1.0,
        edgecolor="#40916c",
        facecolor="#d8f3dc",
        alpha=0.7,
        zorder=1,
    )
    ax.add_patch(left_fz)
    ax.add_patch(right_fz)

    # Central lane between the two poles
    center_y = court.width / 2.0
    lane_y0 = center_y - court.central_lane_width / 2.0
    central_lane = patches.Rectangle(
        (court.free_zone_width, lane_y0),
        court.length - 2 * court.free_zone_width,
        court.central_lane_width,
        linewidth=1.0,
        edgecolor="#52b788",
        facecolor="#cfe1b9",
        zorder=2,
    )
    ax.add_patch(central_lane)

    # Cross-lane lines across the central playing rectangle
    cross_xs = np.linspace(
        court.free_zone_width + 2.2,
        court.length - court.free_zone_width - 2.2,
        court.num_cross_lanes,
    )
    for cx in cross_xs:
        ax.plot(
            [cx, cx],
            [0, court.width],
            color="#95d5b2",
            linestyle="--",
            linewidth=0.9,
            zorder=2,
        )

    # Poles
    for idx, (px, py) in enumerate(court.poles, start=1):
        ax.scatter(
            [px],
            [py],
            s=110,
            color="#2b2d42",
            marker="s",
            zorder=4,
            label="Pole" if idx == 1 else None,
        )

    # Plot Chasers
    if chasers is not None:
        chasers = np.asarray(chasers, dtype=float)
        if show_reach_circles:
            for cx, cy in chasers:
                circle = patches.Circle(
                    (cx, cy),
                    radius=reach_radius,
                    edgecolor="#1d4ed8",
                    facecolor="#3b82f6",
                    alpha=0.07,
                    linestyle=":",
                    linewidth=1.0,
                    zorder=3,
                )
                ax.add_patch(circle)

        ax.scatter(
            chasers[:, 0],
            chasers[:, 1],
            s=120,
            c="#1d4ed8",
            marker="o",
            edgecolors="white",
            linewidths=1.4,
            zorder=5,
            label=f"Chasers ({len(chasers)})",
        )
        for idx, (cx, cy) in enumerate(chasers, start=1):
            label = f"C{idx}\n({cx:.1f},{cy:.1f})" if show_coordinates else f"C{idx}"
            ax.annotate(
                label,
                (cx, cy),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=6.8,
                color="#1e3a8a",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                zorder=6,
            )

    # Plot Defenders
    if defenders is not None:
        defenders = np.asarray(defenders, dtype=float)
        ax.scatter(
            defenders[:, 0],
            defenders[:, 1],
            s=150,
            c="#dc2626",
            marker="^",
            edgecolors="white",
            linewidths=1.4,
            zorder=7,
            label=f"Defenders ({len(defenders)})",
        )
        for idx, (dx, dy) in enumerate(defenders, start=1):
            label = f"D{idx}\n({dx:.1f},{dy:.1f})" if show_coordinates else f"D{idx}"
            ax.annotate(
                label,
                (dx, dy),
                textcoords="offset points",
                xytext=(0, -19),
                ha="center",
                fontsize=7.0,
                color="#991b1b",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
                zorder=8,
            )

    ax.set_xlim(-0.8, court.length + 0.8)
    ax.set_ylim(-0.8, court.width + 0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Court Length X (meters)", fontsize=9.5)
    ax.set_ylabel("Court Width Y (meters)", fontsize=9.5)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
