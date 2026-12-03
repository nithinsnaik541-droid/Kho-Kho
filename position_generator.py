"""
Module 2: Player Position Generation
------------------------------------
Generates initial player-positioning arrangements (chasers and defenders)
inside the simplified 2D Kho-Kho court boundaries using reproducible NumPy
random generators.
"""

from typing import List, Optional, Tuple
import numpy as np

from court_model import CourtConfig, clamp_positions


# Default tactical defender scenario (3 defenders on the court)
DEFAULT_DEFENDERS = np.array(
    [
        [6.5, 12.5],   # Defender 1 (upper-left zone)
        [13.5, 4.0],   # Defender 2 (lower-middle zone)
        [21.0, 11.5],  # Defender 3 (upper-right zone)
    ],
    dtype=float,
)


def generate_random_positions(
    num_players: int,
    court: CourtConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate `num_players` random (X, Y) coordinates uniformly inside court bounds.
    """
    if num_players <= 0:
        raise ValueError("num_players must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()

    xs = rng.uniform(court.min_x, court.max_x, size=num_players)
    ys = rng.uniform(court.min_y, court.max_y, size=num_players)
    positions = np.column_stack((xs, ys))
    return clamp_positions(positions, court)


def generate_defender_positions(
    num_defenders: int = 3,
    court: Optional[CourtConfig] = None,
    rng: Optional[np.random.Generator] = None,
    use_default_scenario: bool = True,
) -> np.ndarray:
    """
    Return defender (X, Y) positions for the simulation scenario.

    If `use_default_scenario` is True and `num_defenders == 3`, returns a clean,
    reproducible tactical defender arrangement inside the court. Otherwise,
    generates random defender positions inside the court.
    """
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
    """
    Generate an initial population of candidate chaser-positioning arrangements.

    Returns
    -------
    list of np.ndarray
        Each element has shape (num_chasers, 2) and lies inside court boundaries.
    """
    if population_size <= 0:
        raise ValueError("population_size must be a positive integer.")
    if rng is None:
        rng = np.random.default_rng()

    return [
        generate_random_positions(num_chasers, court, rng=rng)
        for _ in range(population_size)
    ]


def generate_initial_arrangement(
    num_chasers: int = 9,
    num_defenders: int = 3,
    court: Optional[CourtConfig] = None,
    seed: Optional[int] = 42,
    random_defenders: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience helper to generate a single initial (chasers, defenders) arrangement.
    """
    if court is None:
        court = CourtConfig()
    rng = np.random.default_rng(seed)

    defenders = generate_defender_positions(
        num_defenders=num_defenders,
        court=court,
        rng=rng,
        use_default_scenario=not random_defenders,
    )
    chasers = generate_random_positions(num_chasers, court, rng=rng)
    return chasers, defenders
