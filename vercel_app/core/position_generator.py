"""
Module 2: Player Position Generation (Serverless Core)
"""

from typing import List, Optional
import numpy as np

from core.court_model import CourtConfig, clamp_positions


DEFAULT_DEFENDERS = np.array(
    [
        [6.5, 12.5],
        [13.5, 4.0],
        [21.0, 11.5],
    ],
    dtype=float,
)


def generate_random_positions(
    num_players: int,
    court: CourtConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if num_players <= 0:
        raise ValueError("num_players must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()

    xs = rng.uniform(court.min_x, court.max_x, size=num_players)
    ys = rng.uniform(court.min_y, court.max_y, size=num_players)
    return clamp_positions(np.column_stack((xs, ys)), court)


def generate_defender_positions(
    num_defenders: int = 3,
    court: Optional[CourtConfig] = None,
    rng: Optional[np.random.Generator] = None,
    use_default_scenario: bool = True,
) -> np.ndarray:
    if court is None:
        court = CourtConfig()
    if use_default_scenario and num_defenders == 3:
        return clamp_positions(DEFAULT_DEFENDERS, court)
    return generate_random_positions(num_defenders, court, rng=rng)


def generate_initial_population(
    population_size: int,
    num_chasers: int,
    court: CourtConfig,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    if population_size <= 0:
        raise ValueError("population_size must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()
    return [
        generate_random_positions(num_chasers, court, rng=rng)
        for _ in range(population_size)
    ]
