"""
Module 3: Fitness Function (Serverless Core)
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np

from core.court_model import CourtConfig, are_positions_inside_court


@dataclass
class FitnessConfig:
    """Weights and physical constraints for the fitness evaluation."""

    w_escape: float = 0.45
    w_distance: float = 0.35
    w_coverage: float = 0.20
    grid_step: float = 0.5
    reach_radius: float = 4.5
    min_chaser_sep: float = 1.8
    min_chaser_def_sep: float = 1.0
    penalty_cc: float = 8.0
    penalty_cd: float = 10.0
    out_of_bounds_penalty: float = 100.0

    def __post_init__(self) -> None:
        total_w = self.w_escape + self.w_distance + self.w_coverage
        if not np.isclose(total_w, 1.0, atol=1e-6):
            raise ValueError(f"Fitness weights must sum to 1.0, got {total_w:.4f}.")


def build_court_grid(court: CourtConfig, step: float = 0.5) -> np.ndarray:
    xs = np.arange(step / 2.0, court.length, step)
    ys = np.arange(step / 2.0, court.width, step)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack((gx.ravel(), gy.ravel()))


def evaluate_arrangement(
    chasers: np.ndarray,
    defenders: np.ndarray,
    court: CourtConfig,
    config: FitnessConfig = FitnessConfig(),
    court_grid: np.ndarray = None,
) -> Dict[str, float]:
    chasers = np.asarray(chasers, dtype=float)
    defenders = np.asarray(defenders, dtype=float)

    if chasers.ndim != 2 or chasers.shape[1] != 2:
        raise ValueError(f"Expected chasers shape (Nc, 2), got {chasers.shape}.")
    if defenders.ndim != 2 or defenders.shape[1] != 2:
        raise ValueError(f"Expected defenders shape (Nd, 2), got {defenders.shape}.")

    if court_grid is None:
        court_grid = build_court_grid(court, step=config.grid_step)

    grid_to_chasers = np.linalg.norm(
        court_grid[:, None, :] - chasers[None, :, :], axis=2
    )
    grid_to_defenders = np.linalg.norm(
        court_grid[:, None, :] - defenders[None, :, :], axis=2
    )

    min_grid_chaser = np.min(grid_to_chasers, axis=1)
    min_grid_defender = np.min(grid_to_defenders, axis=1)

    escape_mask = min_grid_defender < min_grid_chaser
    escape_space_ratio = float(np.mean(escape_mask))
    escape_space_area_m2 = escape_space_ratio * court.area

    chaser_to_def = np.linalg.norm(
        chasers[:, None, :] - defenders[None, :, :], axis=2
    )
    nearest_chaser_per_def = np.min(chaser_to_def, axis=0)
    nearest_def_per_chaser = np.min(chaser_to_def, axis=1)

    avg_pursuit_dist = float(np.mean(nearest_chaser_per_def))
    avg_assign_dist = float(np.mean(nearest_def_per_chaser))
    chaser_movement_distance_m = 0.7 * avg_pursuit_dist + 0.3 * avg_assign_dist
    normalized_distance = float(
        np.clip(chaser_movement_distance_m / court.diagonal, 0.0, 1.0)
    )

    covered_mask = min_grid_chaser <= config.reach_radius
    coverage_ratio = float(np.mean(covered_mask))

    chaser_to_chaser = np.linalg.norm(
        chasers[:, None, :] - chasers[None, :, :], axis=2
    )
    upper_tri_indices = np.triu_indices(len(chasers), k=1)
    pair_dists = chaser_to_chaser[upper_tri_indices]
    min_inter_chaser_dist = float(np.min(pair_dists)) if len(pair_dists) > 0 else 0.0

    cc_violations = np.maximum(0.0, config.min_chaser_sep - pair_dists)
    penalty_cc = config.penalty_cc * float(np.sum(cc_violations ** 2))

    cd_violations = np.maximum(0.0, config.min_chaser_def_sep - chaser_to_def)
    penalty_cd = config.penalty_cd * float(np.sum(cd_violations ** 2))

    boundary_penalty = 0.0
    if not are_positions_inside_court(chasers, court):
        boundary_penalty = config.out_of_bounds_penalty

    total_penalty = penalty_cc + penalty_cd + boundary_penalty

    raw_score = 100.0 * (
        config.w_escape * (1.0 - escape_space_ratio)
        + config.w_distance * (1.0 - normalized_distance)
        + config.w_coverage * coverage_ratio
    )
    fitness_score = raw_score - total_penalty

    return {
        "fitness_score": float(fitness_score),
        "raw_objective_score": float(raw_score),
        "escape_space_ratio": escape_space_ratio,
        "escape_space_area_m2": float(escape_space_area_m2),
        "chaser_movement_distance_m": float(chaser_movement_distance_m),
        "avg_pursuit_distance_m": avg_pursuit_dist,
        "coverage_ratio": coverage_ratio,
        "physical_penalty": float(total_penalty),
        "min_inter_chaser_dist_m": min_inter_chaser_dist,
    }


def compute_court_layers_grid(
    chasers: np.ndarray,
    defenders: np.ndarray,
    court: CourtConfig,
    reach_radius: float = 4.5,
    step: float = 0.5,
) -> Dict[str, object]:
    """Compute grid heatmap intensities and Voronoi escape mask for frontend rendering."""
    xs = np.arange(step / 2.0, court.length, step)
    ys = np.arange(step / 2.0, court.width, step)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack((gx.ravel(), gy.ravel()))

    d_chasers = np.linalg.norm(grid[:, None, :] - chasers[None, :, :], axis=2)
    d_defs = np.linalg.norm(grid[:, None, :] - defenders[None, :, :], axis=2)

    min_c = np.min(d_chasers, axis=1)
    min_d = np.min(d_defs, axis=1)

    sigma = reach_radius * 0.62
    heat = np.sum(np.exp(-0.5 * (d_chasers / sigma) ** 2), axis=1)
    heat = np.clip(heat / 1.4, 0.0, 1.0)
    escape_mask = (min_d < min_c).astype(int)

    return {
        "nx": int(len(xs)),
        "ny": int(len(ys)),
        "heat": np.round(heat, 3).tolist(),
        "escape": escape_mask.tolist(),
    }
