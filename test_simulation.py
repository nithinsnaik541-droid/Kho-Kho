"""
Module 6 (Testing & Validation): Automated Unit & Integration Tests
-------------------------------------------------------------------
Verifies boundary clamping, fitness computation, physical-realism penalties,
GA selection/crossover/mutation operators, full GA convergence, reproducibility,
and Matplotlib chart generation.
"""

import os
import tempfile
import threading
import unittest
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless validation
from matplotlib.figure import Figure

from court_model import CourtConfig, are_positions_inside_court, clamp_positions
from position_generator import (
    generate_defender_positions,
    generate_initial_population,
    generate_random_positions,
)
from fitness import FitnessConfig, evaluate_arrangement
from genetic_algorithm import (
    GAConfig,
    crossover_parents,
    mutate_chromosome,
    run_genetic_algorithm,
    select_parent,
)
from pro_visuals import render_analytics_suite, render_pro_court_comparison
from strategy_analyzer import (
    compute_defender_containment,
    compute_player_movements,
    decompose_fitness_gain,
    generate_strategy_report,
)
from visualization import (
    format_performance_summary,
    plot_comparison_courts,
    plot_fitness_curve,
    plot_initial_court,
    plot_performance_metrics,
)


class TestKhoKhoGASimulation(unittest.TestCase):
    def setUp(self) -> None:
        self.court = CourtConfig()
        self.fitness_cfg = FitnessConfig()
        self.rng = np.random.default_rng(123)
        self.defenders = generate_defender_positions(3, self.court, use_default_scenario=True)

    def test_boundary_clamping_and_validation(self) -> None:
        out_of_bounds = np.array([[-5.0, 20.0], [30.0, -2.0], [13.5, 8.0]])
        self.assertFalse(are_positions_inside_court(out_of_bounds, self.court))
        clamped = clamp_positions(out_of_bounds, self.court)
        self.assertTrue(are_positions_inside_court(clamped, self.court))

    def test_position_generation_inside_court(self) -> None:
        pop = generate_initial_population(15, 9, self.court, rng=self.rng)
        self.assertEqual(len(pop), 15)
        for arr in pop:
            self.assertEqual(arr.shape, (9, 2))
            self.assertTrue(are_positions_inside_court(arr, self.court))

    def test_fitness_penalizes_unrealistic_stacking(self) -> None:
        # All 9 chasers stacked on top of Defender 1 (unrealistic)
        stacked_chasers = np.tile(self.defenders[0], (9, 1))
        spread_chasers = np.array(
            [
                [4.0, 12.5], [8.5, 13.5], [7.0, 9.5],
                [11.0, 4.0], [15.5, 5.0], [13.5, 7.5],
                [18.5, 11.5], [23.0, 12.0], [21.0, 8.0],
            ]
        )
        stacked_metrics = evaluate_arrangement(
            stacked_chasers, self.defenders, self.court, self.fitness_cfg
        )
        spread_metrics = evaluate_arrangement(
            spread_chasers, self.defenders, self.court, self.fitness_cfg
        )
        self.assertGreater(stacked_metrics["physical_penalty"], 50.0)
        self.assertEqual(spread_metrics["physical_penalty"], 0.0)
        self.assertGreater(spread_metrics["fitness_score"], stacked_metrics["fitness_score"])

    def test_ga_operators_preserve_boundaries(self) -> None:
        pop = generate_initial_population(10, 9, self.court, rng=self.rng)
        scores = np.array(
            [evaluate_arrangement(p, self.defenders, self.court)["fitness_score"] for p in pop]
        )

        for method in ("tournament", "roulette"):
            p1 = select_parent(pop, scores, method, 3, self.rng)
            p2 = select_parent(pop, scores, method, 3, self.rng)
            c1, c2 = crossover_parents(p1, p2, 1.0, self.court, self.rng)
            m1 = mutate_chromosome(c1, 1.0, 3.0, self.court, self.rng)
            self.assertTrue(are_positions_inside_court(c1, self.court))
            self.assertTrue(are_positions_inside_court(c2, self.court))
            self.assertTrue(are_positions_inside_court(m1, self.court))

    def test_full_ga_improves_fitness_and_is_reproducible(self) -> None:
        cfg = GAConfig(
            population_size=24,
            num_generations=35,
            mutation_rate=0.20,
            crossover_rate=0.80,
            selection_method="tournament",
            random_seed=42,
        )
        res1 = run_genetic_algorithm(self.defenders, num_chasers=9, court=self.court, ga_config=cfg)
        res2 = run_genetic_algorithm(self.defenders, num_chasers=9, court=self.court, ga_config=cfg)

        np.testing.assert_allclose(res1.optimized_chasers, res2.optimized_chasers)
        self.assertTrue(are_positions_inside_court(res1.optimized_chasers, self.court))
        self.assertGreater(
            res1.final_metrics["fitness_score"], res1.initial_metrics["fitness_score"]
        )
        # Elitism guarantees best fitness never drops across generations
        diffs = np.diff(res1.best_fitness_history)
        self.assertTrue(np.all(diffs >= -1e-9))

    def test_visualization_and_summary_generation(self) -> None:
        cfg = GAConfig(population_size=16, num_generations=15, random_seed=7)
        res = run_genetic_algorithm(self.defenders, num_chasers=9, court=self.court, ga_config=cfg)
        summary = format_performance_summary(res)
        self.assertIn("Fitness Score", summary)
        self.assertIn("Defender Escape Space", summary)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = os.path.join(tmpdir, "init.png")
            p2 = os.path.join(tmpdir, "comp.png")
            p3 = os.path.join(tmpdir, "fit.png")
            p4 = os.path.join(tmpdir, "perf.png")

            plot_initial_court(res.initial_chasers, res.defenders, self.court, save_path=p1, show=False)
            plot_comparison_courts(res, self.court, save_path=p2, show=False)
            plot_fitness_curve(res, save_path=p3, show=False)
            plot_performance_metrics(res, save_path=p4, show=False)

            for path in (p1, p2, p3, p4):
                self.assertTrue(os.path.exists(path))
                self.assertGreater(os.path.getsize(path), 1000)

    def test_strategy_analyzer_and_pro_visuals(self) -> None:
        cfg = GAConfig(population_size=20, num_generations=20, random_seed=42)
        progress_calls = []
        stop_ev = threading.Event()
        res = run_genetic_algorithm(
            self.defenders,
            num_chasers=9,
            court=self.court,
            ga_config=cfg,
            progress_callback=lambda g, t, b, a: progress_calls.append((g, t, b, a)),
            stop_event=stop_ev,
        )
        self.assertGreater(len(progress_calls), 1)
        self.assertFalse(res.stopped_early)

        movements = compute_player_movements(res)
        self.assertEqual(len(movements), 9)
        containment = compute_defender_containment(res, self.court, self.fitness_cfg)
        self.assertEqual(len(containment), 3)

        decomp = decompose_fitness_gain(res, self.court, self.fitness_cfg)
        reconstructed = (
            decomp["escape_contribution"]
            + decomp["distance_contribution"]
            + decomp["coverage_contribution"]
            + decomp["penalty_contribution"]
        )
        self.assertAlmostEqual(reconstructed, decomp["total_fitness_gain"], places=5)

        report = generate_strategy_report(res, self.court, self.fitness_cfg)
        self.assertIn("WHY THE OPTIMIZED ARRANGEMENT SCORED HIGHER", report)

        fig_court = Figure(figsize=(11, 5.4), dpi=100)
        render_pro_court_comparison(fig_court, res, self.court, self.fitness_config if hasattr(self, "fitness_config") else self.fitness_cfg)
        fig_analytics = Figure(figsize=(11, 6.2), dpi=100)
        render_analytics_suite(fig_analytics, res, self.court, self.fitness_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            pc = os.path.join(tmpdir, "pro_court.png")
            pa = os.path.join(tmpdir, "pro_analytics.png")
            fig_court.savefig(pc, dpi=100)
            fig_analytics.savefig(pa, dpi=100)
            self.assertGreater(os.path.getsize(pc), 5000)
            self.assertGreater(os.path.getsize(pa), 5000)

    def test_ga_stop_event_halts_early(self) -> None:
        cfg = GAConfig(population_size=12, num_generations=50, random_seed=42)
        stop_ev = threading.Event()

        def stop_after_3(gen: int, _tot: int, _b: float, _a: float) -> None:
            if gen >= 3:
                stop_ev.set()

        res = run_genetic_algorithm(
            self.defenders,
            num_chasers=9,
            court=self.court,
            ga_config=cfg,
            progress_callback=stop_after_3,
            stop_event=stop_ev,
        )
        self.assertTrue(res.stopped_early)
        self.assertEqual(res.generations_completed, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
