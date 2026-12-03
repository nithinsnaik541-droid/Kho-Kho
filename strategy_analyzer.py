"""
Strategy Analysis Module
------------------------
Computes exact, data-grounded player movement statistics, per-defender
containment metrics, and mathematical fitness-score decomposition from a
completed GAResult. Every statement is derived strictly from computed data.
"""

from typing import Dict, List
import numpy as np

from court_model import CourtConfig
from fitness import FitnessConfig, build_court_grid
from genetic_algorithm import GAResult


def compute_player_movements(result: GAResult) -> List[Dict[str, float]]:
    """
    Compute exact per-chaser displacement and nearest-defender distance changes
    between the initial and optimized arrangements.
    """
    init_c = result.initial_chasers
    opt_c = result.optimized_chasers
    defs = result.defenders

    init_to_def = np.linalg.norm(init_c[:, None, :] - defs[None, :, :], axis=2)
    opt_to_def = np.linalg.norm(opt_c[:, None, :] - defs[None, :, :], axis=2)

    rows: List[Dict[str, float]] = []
    for i in range(len(init_c)):
        disp = float(np.linalg.norm(opt_c[i] - init_c[i]))
        d_init = float(np.min(init_to_def[i]))
        d_opt = float(np.min(opt_to_def[i]))
        nearest_def_idx = int(np.argmin(opt_to_def[i])) + 1

        rows.append(
            {
                "chaser_id": i + 1,
                "init_x": float(init_c[i, 0]),
                "init_y": float(init_c[i, 1]),
                "opt_x": float(opt_c[i, 0]),
                "opt_y": float(opt_c[i, 1]),
                "moved_m": disp,
                "init_def_dist_m": d_init,
                "opt_def_dist_m": d_opt,
                "def_dist_change_m": d_opt - d_init,
                "nearest_def_id": nearest_def_idx,
            }
        )
    return rows


def compute_defender_containment(
    result: GAResult,
    court: CourtConfig,
    fitness_config: FitnessConfig = FitnessConfig(),
) -> List[Dict[str, float]]:
    """
    Compute per-defender containment changes (nearest chaser distance, chasers
    within reach radius, and Voronoi safe escape area per defender).
    """
    init_c = result.initial_chasers
    opt_c = result.optimized_chasers
    defs = result.defenders
    grid = build_court_grid(court, step=fitness_config.grid_step)
    cell_area = (court.area) / len(grid)

    grid_to_defs = np.linalg.norm(grid[:, None, :] - defs[None, :, :], axis=2)
    nearest_def_idx = np.argmin(grid_to_defs, axis=1)
    min_grid_def = np.min(grid_to_defs, axis=1)

    min_grid_init_c = np.min(
        np.linalg.norm(grid[:, None, :] - init_c[None, :, :], axis=2), axis=1
    )
    min_grid_opt_c = np.min(
        np.linalg.norm(grid[:, None, :] - opt_c[None, :, :], axis=2), axis=1
    )

    init_to_def = np.linalg.norm(init_c[:, None, :] - defs[None, :, :], axis=2)
    opt_to_def = np.linalg.norm(opt_c[:, None, :] - defs[None, :, :], axis=2)

    rows: List[Dict[str, float]] = []
    for k in range(len(defs)):
        init_esc_cells = np.sum((nearest_def_idx == k) & (min_grid_def < min_grid_init_c))
        opt_esc_cells = np.sum((nearest_def_idx == k) & (min_grid_def < min_grid_opt_c))

        init_nearest_idx = int(np.argmin(init_to_def[:, k])) + 1
        opt_nearest_idx = int(np.argmin(opt_to_def[:, k])) + 1
        init_nearest_dist = float(np.min(init_to_def[:, k]))
        opt_nearest_dist = float(np.min(opt_to_def[:, k]))

        init_in_reach = int(np.sum(init_to_def[:, k] <= fitness_config.reach_radius))
        opt_in_reach = int(np.sum(opt_to_def[:, k] <= fitness_config.reach_radius))

        rows.append(
            {
                "defender_id": k + 1,
                "x": float(defs[k, 0]),
                "y": float(defs[k, 1]),
                "init_nearest_chaser": init_nearest_idx,
                "opt_nearest_chaser": opt_nearest_idx,
                "init_nearest_dist_m": init_nearest_dist,
                "opt_nearest_dist_m": opt_nearest_dist,
                "init_chasers_in_reach": init_in_reach,
                "opt_chasers_in_reach": opt_in_reach,
                "init_escape_m2": float(init_esc_cells * cell_area),
                "opt_escape_m2": float(opt_esc_cells * cell_area),
            }
        )
    return rows


def decompose_fitness_gain(
    result: GAResult,
    court: CourtConfig,
    fitness_config: FitnessConfig = FitnessConfig(),
) -> Dict[str, float]:
    """
    Break down the exact numeric contribution of each fitness objective term
    to the observed score change between initial and optimized arrangements.
    """
    init_m = result.initial_metrics
    opt_m = result.final_metrics

    esc_gain = (
        100.0
        * fitness_config.w_escape
        * (init_m["escape_space_ratio"] - opt_m["escape_space_ratio"])
    )
    init_d_norm = float(
        np.clip(init_m["chaser_movement_distance_m"] / court.diagonal, 0.0, 1.0)
    )
    opt_d_norm = float(
        np.clip(opt_m["chaser_movement_distance_m"] / court.diagonal, 0.0, 1.0)
    )
    dist_gain = 100.0 * fitness_config.w_distance * (init_d_norm - opt_d_norm)
    cov_gain = (
        100.0
        * fitness_config.w_coverage
        * (opt_m["coverage_ratio"] - init_m["coverage_ratio"])
    )
    penalty_effect = -(opt_m["physical_penalty"] - init_m["physical_penalty"])
    total_gain = opt_m["fitness_score"] - init_m["fitness_score"]

    return {
        "escape_contribution": float(esc_gain),
        "distance_contribution": float(dist_gain),
        "coverage_contribution": float(cov_gain),
        "penalty_contribution": float(penalty_effect),
        "total_fitness_gain": float(total_gain),
    }


def generate_strategy_report(
    result: GAResult,
    court: CourtConfig,
    fitness_config: FitnessConfig = FitnessConfig(),
) -> str:
    """
    Generate a clear, data-verified strategy analysis narrative explaining what
    changed during optimization and why the fitness score improved.
    """
    movements = compute_player_movements(result)
    defenders = compute_defender_containment(result, court, fitness_config)
    decomp = decompose_fitness_gain(result, court, fitness_config)

    init_m = result.initial_metrics
    opt_m = result.final_metrics

    total_disp = sum(r["moved_m"] for r in movements)
    avg_disp = total_disp / len(movements)
    max_mover = max(movements, key=lambda r: r["moved_m"])
    min_mover = min(movements, key=lambda r: r["moved_m"])
    moved_chasers = [r for r in movements if r["moved_m"] >= 0.25]

    init_esc_pct = init_m["escape_space_ratio"] * 100.0
    opt_esc_pct = opt_m["escape_space_ratio"] * 100.0
    esc_area_delta = opt_m["escape_space_area_m2"] - init_m["escape_space_area_m2"]

    lines = [
        "1. WHY THE OPTIMIZED ARRANGEMENT SCORED HIGHER (MATHEMATICAL BREAKDOWN)",
        f"   - Total Fitness Change: {init_m['fitness_score']:.2f} -> {opt_m['fitness_score']:.2f} "
        f"({decomp['total_fitness_gain']:+.2f} points)",
        f"   - Escape-Space Reduction Contribution (weight {fitness_config.w_escape:.2f}): "
        f"{decomp['escape_contribution']:+.2f} pts",
        f"   - Movement-Distance Reduction Contribution (weight {fitness_config.w_distance:.2f}): "
        f"{decomp['distance_contribution']:+.2f} pts",
        f"   - Court-Coverage Change Contribution (weight {fitness_config.w_coverage:.2f}): "
        f"{decomp['coverage_contribution']:+.2f} pts",
        f"   - Physical Realism Penalty Change: {decomp['penalty_contribution']:+.2f} pts "
        f"(final penalty: {opt_m['physical_penalty']:.2f}, min spacing: {opt_m['min_inter_chaser_dist_m']:.2f} m)",
        "",
        "2. ESCAPE-SPACE & CHASER MOVEMENT-DISTANCE CHANGES",
        f"   - Defender Escape Space dropped from {init_esc_pct:.2f}% ({init_m['escape_space_area_m2']:.2f} m^2) "
        f"to {opt_esc_pct:.2f}% ({opt_m['escape_space_area_m2']:.2f} m^2), a net change of {esc_area_delta:+.2f} m^2.",
        f"   - Weighted Chaser Movement Distance changed from {init_m['chaser_movement_distance_m']:.2f} m "
        f"to {opt_m['chaser_movement_distance_m']:.2f} m "
        f"({opt_m['chaser_movement_distance_m'] - init_m['chaser_movement_distance_m']:+.2f} m).",
        f"   - Average Pursuit Distance (nearest chaser per defender) changed from "
        f"{init_m['avg_pursuit_distance_m']:.2f} m to {opt_m['avg_pursuit_distance_m']:.2f} m.",
        f"   - Strategic Coverage Ratio changed from {init_m['coverage_ratio']*100:.2f}% "
        f"to {opt_m['coverage_ratio']*100:.2f}% (within {fitness_config.reach_radius:.1f} m reach radius).",
        "",
        "3. CHASER REPOSITIONING SUMMARY",
        f"   - {len(moved_chasers)} of {len(movements)} chasers shifted by at least 0.25 m "
        f"(average displacement: {avg_disp:.2f} m, total squad shift: {total_disp:.2f} m).",
        f"   - Largest adjustment: C{max_mover['chaser_id']} moved {max_mover['moved_m']:.2f} m "
        f"from ({max_mover['init_x']:.2f}, {max_mover['init_y']:.2f}) to "
        f"({max_mover['opt_x']:.2f}, {max_mover['opt_y']:.2f}) near Defender D{max_mover['nearest_def_id']}.",
        f"   - Smallest adjustment: C{min_mover['chaser_id']} moved {min_mover['moved_m']:.2f} m "
        f"from ({min_mover['init_x']:.2f}, {min_mover['init_y']:.2f}) to "
        f"({min_mover['opt_x']:.2f}, {min_mover['opt_y']:.2f}).",
        "",
        "4. PER-DEFENDER CONTAINMENT IMPACT",
    ]
    for d in defenders:
        lines.append(
            f"   - Defender D{d['defender_id']} at ({d['x']:.1f}, {d['y']:.1f}): "
            f"nearest chaser C{d['init_nearest_chaser']} ({d['init_nearest_dist_m']:.2f} m) -> "
            f"C{d['opt_nearest_chaser']} ({d['opt_nearest_dist_m']:.2f} m); "
            f"chasers within {fitness_config.reach_radius:.1f} m: {d['init_chasers_in_reach']} -> {d['opt_chasers_in_reach']}; "
            f"Voronoi escape area: {d['init_escape_m2']:.2f} -> {d['opt_escape_m2']:.2f} m^2."
        )

    return "\n".join(lines)
