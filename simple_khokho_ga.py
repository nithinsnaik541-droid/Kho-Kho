"""
Simple Version: Kho-Kho Player Positioning Using a Genetic Algorithm
------------------------------------------------------------------
An easy-to-read, single-file version of the project for classroom demo
and code explanation. Uses only Python, NumPy, and Matplotlib.
"""

import os
import sys
import numpy as np

if "--no-show" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches


# =====================================================================
# 1. COURT SETTINGS (Simplified 2D Kho-Kho Court: 27m x 16m)
# =====================================================================
COURT_LENGTH = 27.0
COURT_WIDTH = 16.0
MARGIN = 0.5          # Keep players 0.5m inside the boundary lines
NUM_CHASERS = 9       # 9 chasers (blue circles)

# Fixed 3 defenders on the court (red triangles)
DEFENDERS = np.array([
    [6.5, 12.5],
    [13.5, 4.0],
    [21.0, 11.5],
], dtype=float)

# Genetic Algorithm Settings (easy to tune!)
POP_SIZE = 40
GENERATIONS = 80
MUTATION_RATE = 0.15
CROSSOVER_RATE = 0.80
SEED = 42


def keep_inside_court(positions):
    """Clamp all (X, Y) coordinates so no player leaves the court."""
    pos = positions.copy()
    pos[:, 0] = np.clip(pos[:, 0], MARGIN, COURT_LENGTH - MARGIN)
    pos[:, 1] = np.clip(pos[:, 1], MARGIN, COURT_WIDTH - MARGIN)
    return pos


def create_random_chasers(rng):
    """Generate 9 random chaser positions inside the court."""
    xs = rng.uniform(MARGIN, COURT_LENGTH - MARGIN, size=NUM_CHASERS)
    ys = rng.uniform(MARGIN, COURT_WIDTH - MARGIN, size=NUM_CHASERS)
    return np.column_stack((xs, ys))


# =====================================================================
# 2. SIMPLE FITNESS FUNCTION (Higher Score = Better Positioning)
# =====================================================================
# Build a simple 1m grid across the court to measure defender escape space
_gx, _gy = np.meshgrid(np.arange(0.5, COURT_LENGTH, 1.0), np.arange(0.5, COURT_WIDTH, 1.0))
COURT_GRID = np.column_stack((_gx.ravel(), _gy.ravel()))


def evaluate_fitness(chasers, defenders):
    """
    Score a chaser arrangement based on 3 simple ideas:
      1. Smaller Defender Escape Space  (areas closer to a defender than any chaser)
      2. Shorter Chaser Move Distance   (nearest chaser distance to each defender)
      3. Physical Realism Penalty       (chaser spacing must be at least 1.8m)
    """
    # Distance from each grid cell to nearest chaser vs nearest defender
    d_grid_chaser = np.min(np.linalg.norm(COURT_GRID[:, None, :] - chasers[None, :, :], axis=2), axis=1)
    d_grid_def = np.min(np.linalg.norm(COURT_GRID[:, None, :] - defenders[None, :, :], axis=2), axis=1)

    escape_ratio = float(np.mean(d_grid_def < d_grid_chaser))  # 0 to 1 (lower is better)

    # Nearest chaser distance to each of the 3 defenders
    d_chaser_def = np.linalg.norm(chasers[:, None, :] - defenders[None, :, :], axis=2)
    avg_pursuit_dist = float(np.mean(np.min(d_chaser_def, axis=0)))  # meters (lower is better)

    # Overlap penalty so chasers do not stack on top of each other or a defender
    penalty = 0.0
    for i in range(len(chasers)):
        for j in range(i + 1, len(chasers)):
            dist = float(np.linalg.norm(chasers[i] - chasers[j]))
            if dist < 1.8:
                penalty += 8.0 * (1.8 - dist) ** 2
        for k in range(len(defenders)):
            dist_cd = float(np.linalg.norm(chasers[i] - defenders[k]))
            if dist_cd < 1.0:
                penalty += 10.0 * (1.0 - dist_cd) ** 2

    # Combined Fitness Score (0 to 100 scale)
    score = 100.0 * (0.55 * (1.0 - escape_ratio) + 0.45 * (1.0 - min(avg_pursuit_dist / 31.38, 1.0))) - penalty
    return score, escape_ratio * 100.0, avg_pursuit_dist


# =====================================================================
# 3. GENETIC ALGORITHM (Initialize -> Select -> Crossover -> Mutate)
# =====================================================================
def tournament_select(population, scores, rng, k=3):
    """Pick k random candidates and return a copy of the best one."""
    picks = rng.choice(len(population), size=k, replace=False)
    best_idx = picks[int(np.argmax(scores[picks]))]
    return population[best_idx].copy()


def crossover(parent1, parent2, rng):
    """Combine two parent arrangements at a random split point."""
    if rng.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()
    cut = int(rng.integers(1, NUM_CHASERS))
    child1 = np.vstack((parent1[:cut], parent2[cut:]))
    child2 = np.vstack((parent2[:cut], parent1[cut:]))
    return keep_inside_court(child1), keep_inside_court(child2)


def mutate(chromosome, rng):
    """Nudge a few chaser coordinates slightly at random."""
    child = chromosome.copy()
    for i in range(NUM_CHASERS):
        if rng.random() < MUTATION_RATE:
            child[i] += rng.normal(0.0, 1.5, size=2)
    return keep_inside_court(child)


def run_ga():
    rng = np.random.default_rng(SEED)

    # Step 1: Create initial random population
    population = [create_random_chasers(rng) for _ in range(POP_SIZE)]
    metrics = [evaluate_fitness(ind, DEFENDERS) for ind in population]
    scores = np.array([m[0] for m in metrics])

    best_idx = int(np.argmax(scores))
    initial_best = population[best_idx].copy()
    initial_stats = metrics[best_idx]

    best_history = [float(scores[best_idx])]
    avg_history = [float(np.mean(scores))]

    # Step 2: Evolve for GENERATIONS
    for _ in range(GENERATIONS):
        # Keep the top 2 arrangements unchanged (Elitism)
        top_indices = np.argsort(scores)[::-1][:2]
        next_pop = [population[int(i)].copy() for i in top_indices]

        while len(next_pop) < POP_SIZE:
            p1 = tournament_select(population, scores, rng)
            p2 = tournament_select(population, scores, rng)
            c1, c2 = crossover(p1, p2, rng)
            next_pop.append(mutate(c1, rng))
            if len(next_pop) < POP_SIZE:
                next_pop.append(mutate(c2, rng))

        population = next_pop
        metrics = [evaluate_fitness(ind, DEFENDERS) for ind in population]
        scores = np.array([m[0] for m in metrics])

        best_history.append(float(np.max(scores)))
        avg_history.append(float(np.mean(scores)))

    final_idx = int(np.argmax(scores))
    optimized_best = population[final_idx].copy()
    final_stats = metrics[final_idx]
    return initial_best, initial_stats, optimized_best, final_stats, best_history, avg_history


# =====================================================================
# 4. SIMPLE GRAPHICAL VISUALIZATION (3 Clean Panels)
# =====================================================================
def draw_court(ax, chasers, defenders, title):
    ax.add_patch(patches.Rectangle((0, 0), COURT_LENGTH, COURT_WIDTH, facecolor="#e9f5db", edgecolor="#1b4332", lw=2))
    ax.add_patch(patches.Rectangle((2.5, 7.7), 22.0, 0.6, facecolor="#cfe1b9", edgecolor="#52b788", lw=1))
    ax.scatter([2.5, 24.5], [8.0, 8.0], s=90, c="#2b2d42", marker="s", label="Poles")

    ax.scatter(chasers[:, 0], chasers[:, 1], s=110, c="#1d4ed8", edgecolors="white", label="Chasers (9)")
    for i, (x, y) in enumerate(chasers, start=1):
        ax.text(x, y + 0.55, f"C{i}", ha="center", fontsize=8, fontweight="bold", color="#1e3a8a")

    ax.scatter(defenders[:, 0], defenders[:, 1], s=140, c="#dc2626", marker="^", edgecolors="white", label="Defenders (3)")
    for i, (x, y) in enumerate(defenders, start=1):
        ax.text(x, y - 0.95, f"D{i}", ha="center", fontsize=8, fontweight="bold", color="#991b1b")

    ax.set_xlim(-0.5, COURT_LENGTH + 0.5)
    ax.set_ylim(-0.5, COURT_WIDTH + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Length (m)")
    ax.set_ylabel("Width (m)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5)


def main():
    init_c, init_s, opt_c, opt_s, best_hist, avg_hist = run_ga()

    print("=== SIMPLE KHO-KHO GA SUMMARY ===")
    print(f"Initial Fitness   : {init_s[0]:.2f} | Escape Space: {init_s[1]:.1f}% | Pursuit Dist: {init_s[2]:.2f} m")
    print(f"Optimized Fitness : {opt_s[0]:.2f} | Escape Space: {opt_s[1]:.1f}% | Pursuit Dist: {opt_s[2]:.2f} m")
    print(f"Fitness Gain      : {opt_s[0] - init_s[0]:+.2f} points")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=120)
    draw_court(axes[0], init_c, DEFENDERS, f"Initial Layout\nFit: {init_s[0]:.2f} | Esc: {init_s[1]:.1f}%")
    draw_court(axes[1], opt_c, DEFENDERS, f"Optimized Layout\nFit: {opt_s[0]:.2f} | Esc: {opt_s[1]:.1f}%")

    axes[2].plot(best_hist, color="#1d4ed8", lw=2, label="Best Fitness")
    axes[2].plot(avg_hist, color="#059669", ls="--", lw=1.5, label="Average Fitness")
    axes[2].set_title("Fitness vs. Generations", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Generation")
    axes[2].set_ylabel("Fitness Score")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "simple_khokho_summary.png")
    fig.savefig(out_path, dpi=140, bbox_inches="tight")

    if "--no-show" in sys.argv:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
