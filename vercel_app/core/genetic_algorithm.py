"""
Module 4: Genetic Algorithm Implementation (Serverless Core)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from core.court_model import CourtConfig, clamp_positions
from core.position_generator import generate_initial_population
from core.fitness import FitnessConfig, build_court_grid, evaluate_arrangement


@dataclass
class GAConfig:
    population_size: int = 50
    num_generations: int = 100
    crossover_rate: float = 0.80
    mutation_rate: float = 0.15
    mutation_sigma: float = 1.5
    selection_method: str = "tournament"
    tournament_size: int = 3
    elitism_count: int = 2
    convergence_patience: int = 25
    convergence_tol: float = 1e-4
    random_seed: Optional[int] = 42

    def validate(self) -> None:
        if not (4 <= self.population_size <= 200):
            raise ValueError("population_size must be between 4 and 200.")
        if not (1 <= self.num_generations <= 300):
            raise ValueError("num_generations must be between 1 and 300.")
        if not (0.0 <= self.crossover_rate <= 1.0):
            raise ValueError("crossover_rate must be between 0.0 and 1.0.")
        if not (0.0 <= self.mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be between 0.0 and 1.0.")
        if self.mutation_sigma <= 0.0:
            raise ValueError("mutation_sigma must be positive.")
        if self.selection_method not in ("tournament", "roulette"):
            raise ValueError("selection_method must be 'tournament' or 'roulette'.")
        if not (1 <= self.tournament_size <= self.population_size):
            raise ValueError("tournament_size must be between 1 and population_size.")
        if not (0 <= self.elitism_count < self.population_size):
            raise ValueError("elitism_count must be >= 0 and < population_size.")


@dataclass
class GAResult:
    initial_chasers: np.ndarray
    optimized_chasers: np.ndarray
    defenders: np.ndarray
    initial_metrics: Dict[str, float]
    final_metrics: Dict[str, float]
    best_fitness_history: List[float] = field(default_factory=list)
    avg_fitness_history: List[float] = field(default_factory=list)
    generations_completed: int = 0
    converged_early: bool = False


def select_parent(
    population: List[np.ndarray],
    fitness_scores: np.ndarray,
    method: str,
    tournament_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    pop_len = len(population)

    if method == "tournament":
        candidates = rng.choice(pop_len, size=tournament_size, replace=False)
        best_idx = candidates[int(np.argmax(fitness_scores[candidates]))]
        return population[best_idx].copy()

    if method == "roulette":
        min_score = float(np.min(fitness_scores))
        shifted = (fitness_scores - min_score) + 1e-6
        probs = shifted / float(np.sum(shifted))
        chosen_idx = int(rng.choice(pop_len, p=probs))
        return population[chosen_idx].copy()

    raise ValueError(f"Unsupported selection method: {method}")


def crossover_parents(
    parent1: np.ndarray,
    parent2: np.ndarray,
    crossover_rate: float,
    court: CourtConfig,
    rng: np.random.Generator,
) -> tuple:
    child1 = parent1.copy()
    child2 = parent2.copy()

    if rng.random() >= crossover_rate or len(parent1) < 2:
        return child1, child2

    cut = int(rng.integers(1, len(parent1)))
    alpha = float(rng.uniform(0.35, 0.65))

    child1[cut:] = parent2[cut:]
    child2[cut:] = parent1[cut:]

    child1[cut - 1] = alpha * parent1[cut - 1] + (1.0 - alpha) * parent2[cut - 1]
    child2[cut - 1] = alpha * parent2[cut - 1] + (1.0 - alpha) * parent1[cut - 1]

    return clamp_positions(child1, court), clamp_positions(child2, court)


def mutate_chromosome(
    chromosome: np.ndarray,
    mutation_rate: float,
    mutation_sigma: float,
    court: CourtConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if rng.random() < mutation_rate:
            mutated[i] = mutated[i] + rng.normal(loc=0.0, scale=mutation_sigma, size=2)
    return clamp_positions(mutated, court)


def run_genetic_algorithm(
    defenders: np.ndarray,
    num_chasers: int = 9,
    court: Optional[CourtConfig] = None,
    ga_config: Optional[GAConfig] = None,
    fitness_config: Optional[FitnessConfig] = None,
) -> GAResult:
    if court is None:
        court = CourtConfig()
    if ga_config is None:
        ga_config = GAConfig()
    if fitness_config is None:
        fitness_config = FitnessConfig()

    ga_config.validate()
    rng = np.random.default_rng(ga_config.random_seed)
    court_grid = build_court_grid(court, step=fitness_config.grid_step)

    population = generate_initial_population(
        population_size=ga_config.population_size,
        num_chasers=num_chasers,
        court=court,
        rng=rng,
    )

    eval_records = [
        evaluate_arrangement(ind, defenders, court, fitness_config, court_grid)
        for ind in population
    ]
    fitness_scores = np.array([rec["fitness_score"] for rec in eval_records], dtype=float)

    initial_best_idx = int(np.argmax(fitness_scores))
    initial_chasers = population[initial_best_idx].copy()
    initial_metrics = eval_records[initial_best_idx]

    best_fitness_history: List[float] = [float(fitness_scores[initial_best_idx])]
    avg_fitness_history: List[float] = [float(np.mean(fitness_scores))]

    best_so_far = float(fitness_scores[initial_best_idx])
    stagnant_gens = 0
    converged_early = False
    generations_completed = 0

    for gen in range(1, ga_config.num_generations + 1):
        sorted_indices = np.argsort(fitness_scores)[::-1]
        next_population: List[np.ndarray] = [
            population[int(idx)].copy()
            for idx in sorted_indices[: ga_config.elitism_count]
        ]

        while len(next_population) < ga_config.population_size:
            p1 = select_parent(
                population, fitness_scores, ga_config.selection_method, ga_config.tournament_size, rng
            )
            p2 = select_parent(
                population, fitness_scores, ga_config.selection_method, ga_config.tournament_size, rng
            )
            c1, c2 = crossover_parents(p1, p2, ga_config.crossover_rate, court, rng)
            c1 = mutate_chromosome(
                c1, ga_config.mutation_rate, ga_config.mutation_sigma, court, rng
            )
            next_population.append(c1)

            if len(next_population) < ga_config.population_size:
                c2 = mutate_chromosome(
                    c2, ga_config.mutation_rate, ga_config.mutation_sigma, court, rng
                )
                next_population.append(c2)

        population = next_population
        eval_records = [
            evaluate_arrangement(ind, defenders, court, fitness_config, court_grid)
            for ind in population
        ]
        fitness_scores = np.array([rec["fitness_score"] for rec in eval_records], dtype=float)

        gen_best_idx = int(np.argmax(fitness_scores))
        gen_best_score = float(fitness_scores[gen_best_idx])
        best_fitness_history.append(gen_best_score)
        avg_fitness_history.append(float(np.mean(fitness_scores)))
        generations_completed = gen

        if gen_best_score > best_so_far + ga_config.convergence_tol:
            best_so_far = gen_best_score
            stagnant_gens = 0
        else:
            stagnant_gens += 1

        if ga_config.convergence_patience > 0 and stagnant_gens >= ga_config.convergence_patience:
            converged_early = True
            break

    final_best_idx = int(np.argmax(fitness_scores))
    optimized_chasers = population[final_best_idx].copy()
    final_metrics = eval_records[final_best_idx]

    return GAResult(
        initial_chasers=initial_chasers,
        optimized_chasers=optimized_chasers,
        defenders=defenders.copy(),
        initial_metrics=initial_metrics,
        final_metrics=final_metrics,
        best_fitness_history=best_fitness_history,
        avg_fitness_history=avg_fitness_history,
        generations_completed=generations_completed,
        converged_early=converged_early,
    )
