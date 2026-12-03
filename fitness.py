"""
Module 3: Fitness Function
--------------------------
Evaluates a candidate chaser-positioning arrangement against a defender
arrangement on the simplified 2D Kho-Kho court.

Mathematical Formulation:
Let C = {C_1, ..., C_Nc} be chaser positions and D = {D_1, ..., D_Nd} be
defender positions inside the court of size L x W (diagonal L_diag).

Over a uniform 2D court evaluation grid G = {g_1, ..., g_M}:
1. Defender Escape Space Ratio (E_esc in [0, 1]):
   Fraction of court grid points where min_k ||g - D_k|| < min_i ||g - C_i||.
   Lower E_esc means defenders have less safe Voronoi space.

2. Normalized Chaser Movement Distance (D_norm in [0, 1]):
   D_pursuit = (1 / N_d) * sum_k min_i ||C_i - D_k||
   D_assign  = (1 / N_c) * sum_i min_k ||C_i - D_k||
   D_move    = 0.7 * D_pursuit + 0.3 * D_assign
   D_norm    = D_move / L_diag
   Lower D_norm means chasers can intercept defenders with shorter movement.

3. Strategic Court Coverage Effectiveness (C_cov in [0, 1]):
   Fraction of court grid points within reach radius R_reach (4.5 m) of at
   least one chaser. Higher C_cov means fewer blind spots on the court.

4. Physical Realism Penalty (P_real >= 0):
   Penalizes unrealistic overlapping/stacking of players:
   P_cc = lambda_cc * sum_{i < j} max(0, d_min_cc - ||C_i - C_j||)^2
   P_cd = lambda_cd * sum_{i, k} max(0, d_min_cd - ||C_i - D_k||)^2
   P_real = P_cc + P_cd

Total Fitness Score (higher is better, roughly in [0, 100]):
   F(C) = 100 * [ w1 * (1 - E_esc) + w2 * (1 - D_norm) + w3 * C_cov ] - P_real
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np

from court_model import CourtConfig, are_positions_inside_court


@dataclass
class FitnessConfig:
    """Weights and physical constraints for the fitness evaluation."""

    w_escape: float = 0.45         # Weight for reducing defender escape space
    w_distance: float = 0.35       # Weight for minimizing chaser movement distance
    w_coverage: float = 0.20       # Weight for strategic court coverage
    grid_step: float = 0.5         # Grid spacing in meters for area estimation
    reach_radius: float = 4.5      # Effective chaser control radius (meters)
    min_chaser_sep: float = 1.8    # Minimum realistic chaser-to-chaser spacing (m)
    min_chaser_def_sep: float = 1.0  # Minimum pre-chase chaser-to-defender spacing (m)
    penalty_cc: float = 8.0        # Quadratic penalty coefficient for chaser overlap
    penalty_cd: float = 10.0       # Quadratic penalty coefficient for chaser-defender overlap
    out_of_bounds_penalty: float = 100.0

    def __post_init__(self) -> None:
        total_w = self.w_escape + self.w_distance + self.w_coverage
        if not np.isclose(total_w, 1.0, atol=1e-6):
            raise ValueError(
                f"Fitness weights must sum to 1.0, got {total_w:.4f}."
            )


def build_court_grid(court: CourtConfig, step: float = 0.5) -> np.ndarray:
    """
    Create a uniform 2D grid of sample points across the entire court area.
    Returns an array of shape (M, 2).
    """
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
    """
    Compute the fitness score and detailed performance metrics for one arrangement.

    Returns
    -------
    dict
        Contains:
        - fitness_score: overall fitness score (higher is better)
        - escape_space_ratio: fraction of court safe for defenders (0 to 1)
        - escape_space_area_m2: safe defender area in square meters
        - chaser_movement_distance_m: weighted pursuit + assignment distance (m)
        - avg_pursuit_distance_m: average distance from each defender to nearest chaser (m)
        - coverage_ratio: fraction of court covered within reach_radius (0 to 1)
        - physical_penalty: total overlap/boundary penalty
        - min_inter_chaser_dist_m: closest pair of chasers (m)
    """
    chasers = np.asarray(chasers, dtype=float)
    defenders = np.asarray(defenders, dtype=float)

    if chasers.ndim != 2 or chasers.shape[1] != 2:
        raise ValueError(f"Expected chasers shape (Nc, 2), got {chasers.shape}.")
    if defenders.ndim != 2 or defenders.shape[1] != 2:
        raise ValueError(f"Expected defenders shape (Nd, 2), got {defenders.shape}.")

    if court_grid is None:
        court_grid = build_court_grid(court, step=config.grid_step)

    # Distances from every grid point to every chaser: shape (M, Nc)
    grid_to_chasers = np.linalg.norm(
        court_grid[:, None, :] - chasers[None, :, :], axis=2
    )
    # Distances from every grid point to every defender: shape (M, Nd)
    grid_to_defenders = np.linalg.norm(
        court_grid[:, None, :] - defenders[None, :, :], axis=2
    )

    min_grid_chaser = np.min(grid_to_chasers, axis=1)
    min_grid_defender = np.min(grid_to_defenders, axis=1)

    # 1. Defender Escape Space: grid cells closer to a defender than any chaser
    escape_mask = min_grid_defender < min_grid_chaser
    escape_space_ratio = float(np.mean(escape_mask))
    escape_space_area_m2 = escape_space_ratio * court.area

    # 2. Chaser Movement Distance (Chaser-to-Defender distance matrix: shape (Nc, Nd))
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

    # 3. Strategic Coverage Effectiveness
    covered_mask = min_grid_chaser <= config.reach_radius
    coverage_ratio = float(np.mean(covered_mask))

    # 4. Physical Realism Penalties (prevent overlapping / stacked players)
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

    # Combined Fitness Score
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
