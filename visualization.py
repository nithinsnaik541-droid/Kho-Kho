"""
Module 5 & Module 6: Optimization Visualization and Performance Analysis
------------------------------------------------------------------------
Generates clean, professional Matplotlib charts comparing Initial vs.
Optimized Kho-Kho player arrangements, fitness-vs-generations curves,
performance metric comparisons, console analysis tables, and an optional
interactive Matplotlib parameter dashboard.
"""

from typing import Optional
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider

from court_model import CourtConfig, draw_khokho_court
from fitness import FitnessConfig, build_court_grid
from genetic_algorithm import GAConfig, GAResult, run_genetic_algorithm


def _overlay_escape_zone(
    ax: plt.Axes,
    chasers: np.ndarray,
    defenders: np.ndarray,
    court: CourtConfig,
    step: float = 0.5,
) -> None:
    """
    Overlay subtle translucent red shading on court regions where a defender
    is closer than any chaser (defender safe escape space).
    """
    xs = np.arange(step / 2.0, court.length, step)
    ys = np.arange(step / 2.0, court.width, step)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack((gx.ravel(), gy.ravel()))

    d_chaser = np.min(
        np.linalg.norm(grid[:, None, :] - chasers[None, :, :], axis=2), axis=1
    )
    d_def = np.min(
        np.linalg.norm(grid[:, None, :] - defenders[None, :, :], axis=2), axis=1
    )
    escape_map = (d_def < d_chaser).astype(float).reshape(gx.shape)

    ax.imshow(
        escape_map,
        extent=(0, court.length, 0, court.width),
        origin="lower",
        cmap="Reds",
        alpha=0.20,
        vmin=0.0,
        vmax=1.0,
        zorder=1,
    )


def plot_initial_court(
    chasers: np.ndarray,
    defenders: np.ndarray,
    court: CourtConfig,
    fitness_score: Optional[float] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot a single 2D Kho-Kho court showing the initial player arrangement."""
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=120)
    title = "Initial Kho-Kho Player Arrangement"
    if fitness_score is not None:
        title += f" (Fitness Score: {fitness_score:.2f})"

    draw_khokho_court(
        ax,
        court,
        chasers=chasers,
        defenders=defenders,
        title=title,
        show_coordinates=True,
    )
    _overlay_escape_zone(ax, chasers, defenders, court)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_comparison_courts(
    result: GAResult,
    court: CourtConfig,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Display Initial and Optimized Kho-Kho court arrangements side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=120)

    init_fit = result.initial_metrics["fitness_score"]
    init_esc = result.initial_metrics["escape_space_ratio"] * 100.0
    init_dist = result.initial_metrics["chaser_movement_distance_m"]

    opt_fit = result.final_metrics["fitness_score"]
    opt_esc = result.final_metrics["escape_space_ratio"] * 100.0
    opt_dist = result.final_metrics["chaser_movement_distance_m"]

    draw_khokho_court(
        ax1,
        court,
        chasers=result.initial_chasers,
        defenders=result.defenders,
        title=(
            f"Initial Arrangement (Best of Gen 0)\n"
            f"Fitness: {init_fit:.2f} | Escape Space: {init_esc:.1f}% | "
            f"Move Dist: {init_dist:.2f} m"
        ),
        show_coordinates=True,
        show_reach_circles=False,
    )
    _overlay_escape_zone(ax1, result.initial_chasers, result.defenders, court)

    draw_khokho_court(
        ax2,
        court,
        chasers=result.optimized_chasers,
        defenders=result.defenders,
        title=(
            f"GA-Optimized Arrangement (Gen {result.generations_completed})\n"
            f"Fitness: {opt_fit:.2f} | Escape Space: {opt_esc:.1f}% | "
            f"Move Dist: {opt_dist:.2f} m"
        ),
        show_coordinates=True,
        show_reach_circles=True,
    )
    _overlay_escape_zone(ax2, result.optimized_chasers, result.defenders, court)

    fig.suptitle(
        "Kho-Kho Strategic Field Positioning: Initial vs. Optimized Court "
        "(Red Shading = Defender Escape Space)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_fitness_curve(
    result: GAResult,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot Best Fitness and Average Population Fitness versus Generations."""
    generations = np.arange(len(result.best_fitness_history))
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=120)

    ax.plot(
        generations,
        result.best_fitness_history,
        color="#1d4ed8",
        linewidth=2.3,
        marker="o",
        markersize=3,
        label="Best Fitness",
    )
    ax.plot(
        generations,
        result.avg_fitness_history,
        color="#059669",
        linewidth=1.8,
        linestyle="--",
        label="Average Population Fitness",
    )

    ax.set_title(
        "Genetic Algorithm Convergence: Fitness Score vs. Generations",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Generation", fontsize=10)
    ax.set_ylabel("Fitness Score", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9.5)

    init_score = result.best_fitness_history[0]
    final_score = result.best_fitness_history[-1]
    ax.annotate(
        f"Start: {init_score:.2f}",
        xy=(0, init_score),
        xytext=(12, -16),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
    )
    ax.annotate(
        f"Final: {final_score:.2f}",
        xy=(generations[-1], final_score),
        xytext=(-65, -18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
    )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_performance_metrics(
    result: GAResult,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Bar-chart comparison of Initial vs. Optimized tactical performance metrics."""
    init_m = result.initial_metrics
    opt_m = result.final_metrics

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), dpi=120)
    metrics_spec = [
        (
            "Fitness Score\n(Higher = Better)",
            init_m["fitness_score"],
            opt_m["fitness_score"],
            "",
        ),
        (
            "Defender Escape Space\n(Lower = Better)",
            init_m["escape_space_ratio"] * 100.0,
            opt_m["escape_space_ratio"] * 100.0,
            "%",
        ),
        (
            "Chaser Move Distance\n(Lower = Better)",
            init_m["chaser_movement_distance_m"],
            opt_m["chaser_movement_distance_m"],
            "m",
        ),
        (
            "Court Coverage\n(Higher = Better)",
            init_m["coverage_ratio"] * 100.0,
            opt_m["coverage_ratio"] * 100.0,
            "%",
        ),
    ]

    for ax, (label, v_init, v_opt, unit) in zip(axes, metrics_spec):
        bars = ax.bar(
            ["Initial", "Optimized"],
            [v_init, v_opt],
            color=["#94a3b8", "#2563eb"],
            width=0.52,
            edgecolor="#1e293b",
            linewidth=0.8,
        )
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        max_val = max(abs(v_init), abs(v_opt), 1.0)
        ax.set_ylim(min(0.0, min(v_init, v_opt) * 1.15), max_val * 1.22)

        for bar, val in zip(bars, [v_init, v_opt]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_val * 0.03,
                f"{val:.2f}{(' ' + unit) if unit else ''}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "Performance Analysis: Initial vs. GA-Optimized Arrangement",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def format_performance_summary(result: GAResult) -> str:
    """Build a structured plain-text summary comparing Initial vs. Optimized results."""
    init_m = result.initial_metrics
    opt_m = result.final_metrics

    fit_init = init_m["fitness_score"]
    fit_opt = opt_m["fitness_score"]
    fit_delta = fit_opt - fit_init
    fit_pct = (fit_delta / abs(fit_init) * 100.0) if fit_init != 0 else 0.0

    esc_init = init_m["escape_space_ratio"] * 100.0
    esc_opt = opt_m["escape_space_ratio"] * 100.0
    esc_area_init = init_m["escape_space_area_m2"]
    esc_area_opt = opt_m["escape_space_area_m2"]

    dist_init = init_m["chaser_movement_distance_m"]
    dist_opt = opt_m["chaser_movement_distance_m"]

    cov_init = init_m["coverage_ratio"] * 100.0
    cov_opt = opt_m["coverage_ratio"] * 100.0

    lines = [
        "=" * 72,
        "KHO-KHO STRATEGIC POSITIONING - GENETIC ALGORITHM PERFORMANCE SUMMARY",
        "=" * 72,
        f"Generations Executed : {result.generations_completed}"
        + (" (Early Convergence)" if result.converged_early else ""),
        "",
        f"{'Metric':<34} {'Initial':>12} {'Optimized':>12} {'Change':>12}",
        "-" * 72,
        f"{'Fitness Score':<34} {fit_init:>12.2f} {fit_opt:>12.2f} {fit_delta:>+12.2f}",
        f"{'Fitness Improvement (%)':<34} {'-':>12} {'-':>12} {fit_pct:>+11.2f}%",
        f"{'Defender Escape Space (%)':<34} {esc_init:>11.2f}% {esc_opt:>11.2f}% {esc_opt - esc_init:>+11.2f}%",
        f"{'Defender Escape Area (m^2)':<34} {esc_area_init:>12.2f} {esc_area_opt:>12.2f} {esc_area_opt - esc_area_init:>+12.2f}",
        f"{'Chaser Movement Distance (m)':<34} {dist_init:>12.2f} {dist_opt:>12.2f} {dist_opt - dist_init:>+12.2f}",
        f"{'Avg Pursuit Distance (m)':<34} {init_m['avg_pursuit_distance_m']:>12.2f} {opt_m['avg_pursuit_distance_m']:>12.2f} {opt_m['avg_pursuit_distance_m'] - init_m['avg_pursuit_distance_m']:>+12.2f}",
        f"{'Court Coverage Ratio (%)':<34} {cov_init:>11.2f}% {cov_opt:>11.2f}% {cov_opt - cov_init:>+11.2f}%",
        f"{'Physical Realism Penalty':<34} {init_m['physical_penalty']:>12.2f} {opt_m['physical_penalty']:>12.2f} {opt_m['physical_penalty'] - init_m['physical_penalty']:>+12.2f}",
        f"{'Min Inter-Chaser Spacing (m)':<34} {init_m['min_inter_chaser_dist_m']:>12.2f} {opt_m['min_inter_chaser_dist_m']:>12.2f} {opt_m['min_inter_chaser_dist_m'] - init_m['min_inter_chaser_dist_m']:>+12.2f}",
        "-" * 72,
        "",
        "Optimized Chaser Coordinates (X, Y in meters):",
    ]
    for i, (cx, cy) in enumerate(result.optimized_chasers, start=1):
        lines.append(f"  Chaser C{i}: ({cx:5.2f}, {cy:5.2f})")

    lines.append("")
    lines.append("Defender Coordinates (Fixed Scenario, X, Y in meters):")
    for i, (dx, dy) in enumerate(result.defenders, start=1):
        lines.append(f"  Defender D{i}: ({dx:5.2f}, {dy:5.2f})")
    lines.append("=" * 72)
    return "\n".join(lines)


def print_performance_summary(result: GAResult) -> None:
    """Print the performance comparison report to standard output."""
    print(format_performance_summary(result))


def launch_interactive_ui(
    defenders: np.ndarray,
    num_chasers: int = 9,
    court: Optional[CourtConfig] = None,
    initial_ga_config: Optional[GAConfig] = None,
    fitness_config: Optional[FitnessConfig] = None,
) -> None:
    """
    Launch an interactive Matplotlib dashboard with sliders, selection-method
    radio buttons, and a 'Run GA' button to re-run optimization live.
    """
    if court is None:
        court = CourtConfig()
    if initial_ga_config is None:
        initial_ga_config = GAConfig()
    if fitness_config is None:
        fitness_config = FitnessConfig()

    fig = plt.figure(figsize=(15.5, 8.5), dpi=110)
    fig.canvas.manager.set_window_title(
        "Kho-Kho Strategic Positioning Optimizer (Genetic Algorithm)"
    )

    ax_init = fig.add_axes([0.05, 0.50, 0.42, 0.42])
    ax_opt = fig.add_axes([0.53, 0.50, 0.42, 0.42])
    ax_conv = fig.add_axes([0.06, 0.10, 0.48, 0.30])

    # Controls panel (bottom right)
    ax_pop = fig.add_axes([0.62, 0.34, 0.28, 0.03])
    ax_gen = fig.add_axes([0.62, 0.29, 0.28, 0.03])
    ax_mut = fig.add_axes([0.62, 0.24, 0.28, 0.03])
    ax_cx = fig.add_axes([0.62, 0.19, 0.28, 0.03])
    ax_sel = fig.add_axes([0.62, 0.08, 0.14, 0.09])
    ax_btn = fig.add_axes([0.79, 0.09, 0.12, 0.06])
    ax_status = fig.add_axes([0.58, 0.01, 0.39, 0.05])
    ax_status.axis("off")

    s_pop = Slider(
        ax_pop, "Pop Size", 10, 120, valinit=initial_ga_config.population_size, valstep=5
    )
    s_gen = Slider(
        ax_gen, "Generations", 20, 250, valinit=initial_ga_config.num_generations, valstep=10
    )
    s_mut = Slider(
        ax_mut, "Mutation", 0.01, 0.50, valinit=initial_ga_config.mutation_rate, valstep=0.01
    )
    s_cx = Slider(
        ax_cx, "Crossover", 0.10, 1.00, valinit=initial_ga_config.crossover_rate, valstep=0.05
    )
    radio_sel = RadioButtons(
        ax_sel, ("tournament", "roulette"),
        active=0 if initial_ga_config.selection_method == "tournament" else 1,
    )
    btn_run = Button(ax_btn, "Re-run GA", color="#dbeafe", hovercolor="#93c5fd")

    def render_run(ga_cfg: GAConfig) -> None:
        res = run_genetic_algorithm(
            defenders=defenders,
            num_chasers=num_chasers,
            court=court,
            ga_config=ga_cfg,
            fitness_config=fitness_config,
        )

        draw_khokho_court(
            ax_init,
            court,
            chasers=res.initial_chasers,
            defenders=res.defenders,
            title=(
                f"Initial Arrangement | Fit: {res.initial_metrics['fitness_score']:.2f} | "
                f"Esc: {res.initial_metrics['escape_space_ratio']*100:.1f}%"
            ),
            show_coordinates=True,
        )
        _overlay_escape_zone(ax_init, res.initial_chasers, res.defenders, court)

        draw_khokho_court(
            ax_opt,
            court,
            chasers=res.optimized_chasers,
            defenders=res.defenders,
            title=(
                f"Optimized Arrangement | Fit: {res.final_metrics['fitness_score']:.2f} | "
                f"Esc: {res.final_metrics['escape_space_ratio']*100:.1f}%"
            ),
            show_coordinates=True,
            show_reach_circles=True,
        )
        _overlay_escape_zone(ax_opt, res.optimized_chasers, res.defenders, court)

        ax_conv.clear()
        gens = np.arange(len(res.best_fitness_history))
        ax_conv.plot(gens, res.best_fitness_history, color="#1d4ed8", lw=2, label="Best")
        ax_conv.plot(gens, res.avg_fitness_history, color="#059669", ls="--", lw=1.5, label="Avg")
        ax_conv.set_title("Fitness Score vs. Generations", fontsize=10.5, fontweight="bold")
        ax_conv.set_xlabel("Generation")
        ax_conv.set_ylabel("Fitness Score")
        ax_conv.grid(True, linestyle=":", alpha=0.6)
        ax_conv.legend(loc="lower right", fontsize=8.5)

        ax_status.clear()
        ax_status.axis("off")
        delta = res.final_metrics["fitness_score"] - res.initial_metrics["fitness_score"]
        ax_status.text(
            0.0,
            0.5,
            f"Fitness Gain: {delta:+.2f} | Move Dist: "
            f"{res.initial_metrics['chaser_movement_distance_m']:.2f}m -> "
            f"{res.final_metrics['chaser_movement_distance_m']:.2f}m",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
            va="center",
        )
        fig.canvas.draw_idle()

    def on_run_clicked(_event) -> None:
        cfg = GAConfig(
            population_size=int(s_pop.val),
            num_generations=int(s_gen.val),
            mutation_rate=float(s_mut.val),
            crossover_rate=float(s_cx.val),
            selection_method=str(radio_sel.value_selected),
            random_seed=initial_ga_config.random_seed,
        )
        render_run(cfg)

    btn_run.on_clicked(on_run_clicked)
    render_run(initial_ga_config)
    plt.show()
