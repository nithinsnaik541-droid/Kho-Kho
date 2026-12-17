"""
Main Entry Point: Optimizing Strategic Play and Field Positioning in Kho-Kho
Using Genetic Algorithms.

Compatible with both VS Code (local Python execution + optional interactive UI)
and Google Colab (script or notebook execution).
"""

import argparse
import os
import sys
from typing import Optional

if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

from court_model import CourtConfig
from position_generator import generate_defender_positions
from fitness import FitnessConfig
from genetic_algorithm import GAConfig, GAResult, run_genetic_algorithm
from visualization import (
    launch_interactive_ui,
    plot_comparison_courts,
    plot_fitness_curve,
    plot_initial_court,
    plot_performance_metrics,
    print_performance_summary,
)


def run_khokho_optimization(
    population_size: int = 50,
    num_generations: int = 100,
    mutation_rate: float = 0.15,
    crossover_rate: float = 0.80,
    selection_method: str = "tournament",
    num_chasers: int = 9,
    num_defenders: int = 3,
    random_defenders: bool = False,
    seed: Optional[int] = 42,
    output_dir: str = "outputs",
    show_plots: bool = True,
) -> GAResult:
    """
    Run the complete Kho-Kho GA optimization pipeline, save figures, and
    print a detailed performance summary.
    """
    if population_size < 4:
        raise ValueError("population_size must be at least 4.")
    if num_chasers < 1 or num_defenders < 1:
        raise ValueError("num_chasers and num_defenders must both be >= 1.")

    os.makedirs(output_dir, exist_ok=True)

    court = CourtConfig()
    fitness_cfg = FitnessConfig()
    ga_cfg = GAConfig(
        population_size=population_size,
        num_generations=num_generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        selection_method=selection_method,
        random_seed=seed,
    )

    import numpy as np

    rng = np.random.default_rng(seed)
    defenders = generate_defender_positions(
        num_defenders=num_defenders,
        court=court,
        rng=rng,
        use_default_scenario=not random_defenders,
    )

    result = run_genetic_algorithm(
        defenders=defenders,
        num_chasers=num_chasers,
        court=court,
        ga_config=ga_cfg,
        fitness_config=fitness_cfg,
    )

    print_performance_summary(result)

    plot_initial_court(
        chasers=result.initial_chasers,
        defenders=result.defenders,
        court=court,
        fitness_score=result.initial_metrics["fitness_score"],
        save_path=os.path.join(output_dir, "01_initial_court.png"),
        show=show_plots,
    )
    plot_comparison_courts(
        result=result,
        court=court,
        save_path=os.path.join(output_dir, "02_initial_vs_optimized_court.png"),
        show=show_plots,
    )
    plot_fitness_curve(
        result=result,
        save_path=os.path.join(output_dir, "03_fitness_vs_generations.png"),
        show=show_plots,
    )
    plot_performance_metrics(
        result=result,
        save_path=os.path.join(output_dir, "04_performance_comparison.png"),
        show=show_plots,
    )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize 2D Kho-Kho chaser positioning using a Genetic Algorithm."
    )
    parser.add_argument("--pop-size", type=int, default=50, help="Population size")
    parser.add_argument("--generations", type=int, default=100, help="Max generations")
    parser.add_argument("--mutation-rate", type=float, default=0.15, help="Mutation probability")
    parser.add_argument("--crossover-rate", type=float, default=0.80, help="Crossover probability")
    parser.add_argument(
        "--selection",
        choices=["tournament", "roulette"],
        default="tournament",
        help="Parent selection method",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Folder for PNG outputs")
    parser.add_argument(
        "--full-studio",
        action="store_true",
        help="Launch the advanced multi-tab Kho-Kho Strategy Studio (app.py)",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in CLI/script mode instead of launching the desktop GUI",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening GUI windows (implies CLI mode)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch pure-Matplotlib slider dashboard",
    )
    parser.add_argument(
        "--random-defenders",
        action="store_true",
        help="Randomize defender positions instead of using default tactical scenario",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.interactive:
            import numpy as np

            court_cfg = CourtConfig()
            rng = np.random.default_rng(args.seed)
            defs = generate_defender_positions(
                num_defenders=3,
                court=court_cfg,
                rng=rng,
                use_default_scenario=not args.random_defenders,
            )
            ga_cfg = GAConfig(
                population_size=args.pop_size,
                num_generations=args.generations,
                mutation_rate=args.mutation_rate,
                crossover_rate=args.crossover_rate,
                selection_method=args.selection,
                random_seed=args.seed,
            )
            launch_interactive_ui(defenders=defs, court=court_cfg, initial_ga_config=ga_cfg)
        elif args.cli or args.no_show:
            run_khokho_optimization(
                population_size=args.pop_size,
                num_generations=args.generations,
                mutation_rate=args.mutation_rate,
                crossover_rate=args.crossover_rate,
                selection_method=args.selection,
                random_defenders=args.random_defenders,
                seed=args.seed,
                output_dir=args.output_dir,
                show_plots=not args.no_show,
            )
        elif args.full_studio:
            from app import launch_desktop_app

            launch_desktop_app()
        else:
            from khokho_optimizer import launch_balanced_app

            launch_balanced_app()
    except Exception as exc:
        print(f"[Error] Simulation failed: {exc}")
        raise
