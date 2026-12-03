"""
Professional Sports Analytics Visualizations (Dark Theme)
---------------------------------------------------------
Renders broadcast-style 2D Kho-Kho tactical court visuals (turf stripes,
coverage heatmaps, Voronoi defender escape pockets, strategic coverage rings,
player displacement vectors, and distance indicators) plus a 4-panel analytics
comparison suite in Matplotlib dark theme.
"""

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

from court_model import CourtConfig
from fitness import FitnessConfig
from genetic_algorithm import GAResult
from strategy_analyzer import compute_defender_containment, compute_player_movements


DARK_BG = "#0b1120"
PANEL_BG = "#111827"
CARD_EDGE = "#334155"
TURF_DARK = "#0f3d26"
TURF_LIGHT = "#144d30"
LINE_CHALK = "#e2e8f0"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_BLUE = "#3b82f6"
ACCENT_RED = "#f43f5e"
ACCENT_GOLD = "#fbbf24"
ACCENT_GREEN = "#10b981"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "chaser_control",
    [(0.0, "#0f3d2600"), (0.35, "#0284c735"), (0.7, "#06b6d466"), (1.0, "#38bdf899")],
)


def _compute_court_layers(
    chasers: np.ndarray,
    defenders: np.ndarray,
    court: CourtConfig,
    reach_radius: float = 4.5,
    step: float = 0.25,
) -> tuple:
    """Compute fine-resolution coverage heatmap and defender escape mask."""
    xs = np.arange(step / 2.0, court.length, step)
    ys = np.arange(step / 2.0, court.width, step)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack((gx.ravel(), gy.ravel()))

    d_chasers = np.linalg.norm(grid[:, None, :] - chasers[None, :, :], axis=2)
    d_defs = np.linalg.norm(grid[:, None, :] - defenders[None, :, :], axis=2)

    min_c = np.min(d_chasers, axis=1)
    min_d = np.min(d_defs, axis=1)

    # Smooth Gaussian coverage intensity across all chasers
    sigma = reach_radius * 0.62
    heat = np.sum(np.exp(-0.5 * (d_chasers / sigma) ** 2), axis=1)
    heat = np.clip(heat / 1.4, 0.0, 1.0).reshape(gx.shape)

    escape_mask = (min_d < min_c).astype(float).reshape(gx.shape)
    return gx, gy, heat, escape_mask


def _draw_pro_turf_court(
    ax: plt.Axes,
    court: CourtConfig,
    chasers: np.ndarray,
    defenders: np.ndarray,
    title: str,
    subtitle: str,
    reach_radius: float = 4.5,
    show_heatmap: bool = True,
    show_escape: bool = True,
    show_zones: bool = True,
    show_distances: bool = True,
    initial_chasers: Optional[np.ndarray] = None,
    show_vectors: bool = False,
) -> None:
    """Draw a single broadcast-quality dark-mode Kho-Kho tactical board."""
    ax.clear()
    ax.set_facecolor(DARK_BG)

    # Alternating mowed turf stripes
    stripe_xs = np.linspace(0.0, court.length, 10)
    for idx in range(len(stripe_xs) - 1):
        color = TURF_DARK if idx % 2 == 0 else TURF_LIGHT
        ax.add_patch(
            patches.Rectangle(
                (stripe_xs[idx], 0),
                stripe_xs[idx + 1] - stripe_xs[idx],
                court.width,
                linewidth=0,
                facecolor=color,
                zorder=0,
            )
        )

    # Free zones subtle tint
    for fx in (0.0, court.length - court.free_zone_width):
        ax.add_patch(
            patches.Rectangle(
                (fx, 0),
                court.free_zone_width,
                court.width,
                linewidth=1.0,
                edgecolor="#86efac55",
                facecolor="#16653444",
                zorder=1,
            )
        )

    # Fine-grid Heatmap & Voronoi Escape Space
    gx, gy, heat, escape_mask = _compute_court_layers(
        chasers, defenders, court, reach_radius=reach_radius
    )
    if show_heatmap:
        ax.imshow(
            heat,
            extent=(0, court.length, 0, court.width),
            origin="lower",
            cmap=HEATMAP_CMAP,
            vmin=0.0,
            vmax=1.0,
            zorder=2,
            interpolation="bilinear",
        )

    if show_escape:
        ax.contourf(
            gx,
            gy,
            escape_mask,
            levels=[0.5, 1.5],
            colors=["#f43f5e"],
            alpha=0.22,
            zorder=3,
        )
        ax.contour(
            gx,
            gy,
            escape_mask,
            levels=[0.5],
            colors=["#fb7185"],
            linewidths=1.2,
            linestyles="--",
            alpha=0.85,
            zorder=4,
        )

    # Outer chalk border
    ax.add_patch(
        patches.Rectangle(
            (0, 0),
            court.length,
            court.width,
            linewidth=2.2,
            edgecolor=LINE_CHALK,
            facecolor="none",
            zorder=5,
        )
    )

    # Central lane & cross-lanes
    cy = court.width / 2.0
    ax.add_patch(
        patches.Rectangle(
            (court.free_zone_width, cy - court.central_lane_width / 2.0),
            court.length - 2 * court.free_zone_width,
            court.central_lane_width,
            linewidth=1.2,
            edgecolor="#bbf7d0aa",
            facecolor="#22c55e22",
            zorder=5,
        )
    )
    cross_xs = np.linspace(
        court.free_zone_width + 2.2,
        court.length - court.free_zone_width - 2.2,
        court.num_cross_lanes,
    )
    for cx in cross_xs:
        ax.plot([cx, cx], [0, court.width], color="#dcfce744", lw=0.9, ls="--", zorder=4)

    # Poles
    for idx, (px, py) in enumerate(court.poles, start=1):
        ax.scatter(
            [px], [py], s=140, c="#f8fafc", marker="s", edgecolors="#0f172a", lw=1.5, zorder=7
        )
        ax.scatter(
            [px], [py], s=260, c="none", marker="o", edgecolors="#fbbf24", lw=1.1, alpha=0.8, zorder=6
        )

    # Strategic Coverage Zones
    if show_zones:
        for cx, cy_p in chasers:
            ax.add_patch(
                patches.Circle(
                    (cx, cy_p),
                    radius=reach_radius,
                    edgecolor=ACCENT_CYAN,
                    facecolor="none",
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.45,
                    zorder=5,
                )
            )

    # Movement Vectors (Initial -> Optimized)
    if show_vectors and initial_chasers is not None:
        for i in range(len(chasers)):
            x0, y0 = initial_chasers[i]
            x1, y1 = chasers[i]
            moved = float(np.hypot(x1 - x0, y1 - y0))
            if moved >= 0.25:
                ax.scatter(
                    [x0], [y0], s=48, c="none", edgecolors=ACCENT_GOLD, lw=1.2, alpha=0.75, zorder=6
                )
                ax.annotate(
                    "",
                    xy=(x1, y1),
                    xytext=(x0, y0),
                    arrowprops=dict(
                        arrowstyle="->,head_width=0.22,head_length=0.28",
                        color=ACCENT_GOLD,
                        lw=1.35,
                        ls="--",
                        alpha=0.85,
                        shrinkA=4,
                        shrinkB=7,
                    ),
                    zorder=7,
                )

    # Defender-to-Nearest-Chaser Distance Indicators
    if show_distances:
        c_to_d = np.linalg.norm(chasers[:, None, :] - defenders[None, :, :], axis=2)
        for k, (dx, dy) in enumerate(defenders):
            nearest_i = int(np.argmin(c_to_d[:, k]))
            cx, cy_p = chasers[nearest_i]
            dist = float(c_to_d[nearest_i, k])
            ax.plot(
                [dx, cx], [dy, cy_p], color="#fde047", lw=1.4, ls="-.", alpha=0.9, zorder=7
            )
            mx, my = (dx + cx) / 2.0, (dy + cy_p) / 2.0
            vx, vy = cx - dx, cy_p - dy
            norm = float(np.hypot(vx, vy)) or 1.0
            # Offset pill perpendicular to connector so it stays readable
            ox, oy = (-vy / norm) * 0.55, (vx / norm) * 0.55
            ax.text(
                mx + ox,
                my + oy,
                f"{dist:.2f}m",
                fontsize=6.6,
                fontweight="bold",
                color="#0f172a",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#fde047", ec="#0f172a", lw=0.6, alpha=0.94),
                zorder=14,
            )

    # Plot Chasers
    ax.scatter(
        chasers[:, 0],
        chasers[:, 1],
        s=220,
        c=ACCENT_BLUE,
        marker="o",
        edgecolors="#f8fafc",
        linewidths=1.8,
        zorder=10,
        label=f"Chasers ({len(chasers)})",
    )
    for idx, (cx, cy_p) in enumerate(chasers, start=1):
        ax.text(
            cx,
            cy_p,
            f"{idx}",
            color="white",
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=11,
        )
        ax.annotate(
            f"({cx:.1f},{cy_p:.1f})",
            (cx, cy_p),
            textcoords="offset points",
            xytext=(0, 11),
            ha="center",
            fontsize=6.6,
            color="#e0f2fe",
            bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="#38bdf866", lw=0.5, alpha=0.82),
            zorder=11,
        )

    # Plot Defenders
    ax.scatter(
        defenders[:, 0],
        defenders[:, 1],
        s=250,
        c=ACCENT_RED,
        marker="^",
        edgecolors="#f8fafc",
        linewidths=1.8,
        zorder=12,
        label=f"Defenders ({len(defenders)})",
    )
    for idx, (dx, dy) in enumerate(defenders, start=1):
        ax.annotate(
            f"D{idx} ({dx:.1f},{dy:.1f})",
            (dx, dy),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=7.0,
            fontweight="bold",
            color="#ffe4e6",
            bbox=dict(boxstyle="round,pad=0.15", fc="#881337", ec="#fda4af", lw=0.6, alpha=0.90),
            zorder=13,
        )

    # Legend proxies
    legend_handles = [
        patches.Patch(facecolor=ACCENT_BLUE, edgecolor="white", label="Chasers (C1-C9)"),
        patches.Patch(facecolor=ACCENT_RED, edgecolor="white", label="Defenders (D1-D3)"),
    ]
    if show_escape:
        legend_handles.append(
            patches.Patch(facecolor="#f43f5e", alpha=0.45, edgecolor="#fb7185", label="Defender Escape Space")
        )
    if show_vectors and initial_chasers is not None:
        legend_handles.append(
            plt.Line2D([0], [0], color=ACCENT_GOLD, lw=1.5, ls="--", label="Chaser Shift Vector")
        )

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.2,
        facecolor="#0f172aee",
        edgecolor=CARD_EDGE,
        labelcolor=TEXT_PRIMARY,
        framealpha=0.92,
    )

    ax.set_xlim(-0.6, court.length + 0.6)
    ax.set_ylim(-0.7, court.width + 0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Court Length X (meters)", color=TEXT_MUTED, fontsize=8.8)
    ax.set_ylabel("Court Width Y (meters)", color=TEXT_MUTED, fontsize=8.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(CARD_EDGE)

    ax.set_title(
        f"{title}\n{subtitle}",
        color=TEXT_PRIMARY,
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )


def render_pro_court_comparison(
    fig: plt.Figure,
    result: GAResult,
    court: CourtConfig,
    fitness_config: FitnessConfig = FitnessConfig(),
    show_heatmap: bool = True,
    show_escape: bool = True,
    show_zones: bool = True,
    show_vectors: bool = True,
    show_distances: bool = True,
) -> None:
    """Render side-by-side dark sports analytics Kho-Kho court comparison."""
    fig.clear()
    fig.patch.set_facecolor(DARK_BG)

    ax1, ax2 = fig.subplots(1, 2)
    init_m = result.initial_metrics
    opt_m = result.final_metrics

    _draw_pro_turf_court(
        ax1,
        court,
        chasers=result.initial_chasers,
        defenders=result.defenders,
        title="INITIAL FIELD ARRANGEMENT (Gen 0 Best)",
        subtitle=(
            f"Fitness: {init_m['fitness_score']:.2f}  |  "
            f"Escape: {init_m['escape_space_ratio']*100:.1f}% ({init_m['escape_space_area_m2']:.1f} m²)  |  "
            f"Move Dist: {init_m['chaser_movement_distance_m']:.2f} m"
        ),
        reach_radius=fitness_config.reach_radius,
        show_heatmap=show_heatmap,
        show_escape=show_escape,
        show_zones=show_zones,
        show_distances=show_distances,
        show_vectors=False,
    )

    _draw_pro_turf_court(
        ax2,
        court,
        chasers=result.optimized_chasers,
        defenders=result.defenders,
        title=f"GA-OPTIMIZED ARRANGEMENT (Gen {result.generations_completed})",
        subtitle=(
            f"Fitness: {opt_m['fitness_score']:.2f}  |  "
            f"Escape: {opt_m['escape_space_ratio']*100:.1f}% ({opt_m['escape_space_area_m2']:.1f} m²)  |  "
            f"Move Dist: {opt_m['chaser_movement_distance_m']:.2f} m"
        ),
        reach_radius=fitness_config.reach_radius,
        show_heatmap=show_heatmap,
        show_escape=show_escape,
        show_zones=show_zones,
        show_distances=show_distances,
        initial_chasers=result.initial_chasers,
        show_vectors=show_vectors,
    )

    fig.tight_layout(pad=1.6)


def _style_dark_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.grid(True, linestyle=":", color="#334155", alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(CARD_EDGE)


def render_analytics_suite(
    fig: plt.Figure,
    result: GAResult,
    court: CourtConfig,
    fitness_config: FitnessConfig = FitnessConfig(),
) -> None:
    """
    Render the 4-panel dark-theme analytics dashboard:
      1. Best & Average Fitness vs. Generations
      2. Chaser Movement Displacement (C1-C9)
      3. Escape Space & Coverage Comparison
      4. Chaser Movement Distance & Per-Defender Pursuit Comparison
    """
    fig.clear()
    fig.patch.set_facecolor(DARK_BG)
    axes = fig.subplots(2, 2)
    ax_conv, ax_move, ax_esc, ax_dist = axes.ravel()

    # 1. Fitness Convergence
    gens = np.arange(len(result.best_fitness_history))
    best_hist = np.array(result.best_fitness_history)
    avg_hist = np.array(result.avg_fitness_history)

    ax_conv.plot(gens, best_hist, color=ACCENT_CYAN, lw=2.3, label="Best Fitness")
    ax_conv.plot(gens, avg_hist, color=ACCENT_GREEN, lw=1.7, ls="--", label="Average Fitness")
    ax_conv.fill_between(gens, avg_hist, best_hist, color=ACCENT_CYAN, alpha=0.10)
    _style_dark_axis(
        ax_conv,
        "1. Fitness Evolution (Best & Average vs. Generations)",
        "Generation",
        "Fitness Score",
    )
    ax_conv.legend(
        loc="lower right", facecolor=DARK_BG, edgecolor=CARD_EDGE, labelcolor=TEXT_PRIMARY, fontsize=8.5
    )

    # 2. Player Movement Comparison (C1..C9 displacement)
    movements = compute_player_movements(result)
    c_labels = [f"C{m['chaser_id']}" for m in movements]
    c_disps = [m["moved_m"] for m in movements]
    bars = ax_move.bar(c_labels, c_disps, color=ACCENT_GOLD, edgecolor="#fef3c7", lw=0.6, width=0.58)
    _style_dark_axis(
        ax_move,
        "2. Player Movement Displacement (Initial -> Optimized)",
        "Chaser Player",
        "Displacement (meters)",
    )
    max_d = max(c_disps) if c_disps else 1.0
    ax_move.set_ylim(0, max(max_d * 1.25, 1.0))
    for bar, val in zip(bars, c_disps):
        ax_move.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_d * 0.03,
            f"{val:.2f}m",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    # 3. Escape-Space & Court Coverage Comparison
    init_m = result.initial_metrics
    opt_m = result.final_metrics
    categories = ["Escape Space (%)", "Court Coverage (%)"]
    init_vals = [init_m["escape_space_ratio"] * 100.0, init_m["coverage_ratio"] * 100.0]
    opt_vals = [opt_m["escape_space_ratio"] * 100.0, opt_m["coverage_ratio"] * 100.0]

    x = np.arange(len(categories))
    w = 0.34
    b1 = ax_esc.bar(x - w / 2, init_vals, width=w, color="#64748b", label="Initial")
    b2 = ax_esc.bar(x + w / 2, opt_vals, width=w, color=ACCENT_RED, label="Optimized")
    ax_esc.set_xticks(x)
    ax_esc.set_xticklabels(categories)
    ax_esc.set_ylim(0, 108)
    _style_dark_axis(
        ax_esc,
        "3. Escape-Space & Court Coverage Comparison",
        "Spatial Metric",
        "Percentage of Court (%)",
    )
    ax_esc.legend(
        loc="upper left", facecolor=DARK_BG, edgecolor=CARD_EDGE, labelcolor=TEXT_PRIMARY, fontsize=8.5
    )
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_esc.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    # 4. Chaser Movement-Distance & Defender Nearest-Chaser Comparison
    def_cont = compute_defender_containment(result, court, fitness_config)
    d_cats = ["Weighted\nMove Dist", "Avg Pursuit\nDist"] + [
        f"D{d['defender_id']}\nNearest" for d in def_cont
    ]
    d_init = [init_m["chaser_movement_distance_m"], init_m["avg_pursuit_distance_m"]] + [
        d["init_nearest_dist_m"] for d in def_cont
    ]
    d_opt = [opt_m["chaser_movement_distance_m"], opt_m["avg_pursuit_distance_m"]] + [
        d["opt_nearest_dist_m"] for d in def_cont
    ]

    x2 = np.arange(len(d_cats))
    b3 = ax_dist.bar(x2 - w / 2, d_init, width=w, color="#64748b", label="Initial")
    b4 = ax_dist.bar(x2 + w / 2, d_opt, width=w, color=ACCENT_GREEN, label="Optimized")
    ax_dist.set_xticks(x2)
    ax_dist.set_xticklabels(d_cats)
    max_y2 = max(max(d_init), max(d_opt), 1.0)
    ax_dist.set_ylim(0, max_y2 * 1.28)
    _style_dark_axis(
        ax_dist,
        "4. Chaser Movement & Pursuit Distance Comparison",
        "Distance Metric",
        "Distance (meters)",
    )
    ax_dist.legend(
        loc="upper right", facecolor=DARK_BG, edgecolor=CARD_EDGE, labelcolor=TEXT_PRIMARY, fontsize=8.5
    )
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax_dist.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_y2 * 0.03,
            f"{h:.2f}m",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=TEXT_PRIMARY,
            fontweight="bold",
        )

    fig.tight_layout(pad=1.8)
