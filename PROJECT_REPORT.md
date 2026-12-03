# Project Report: Optimizing Strategic Play and Field Positioning in Kho-Kho Using Genetic Algorithms

> **Disclaimer:** This project is a **simplified 2D mathematical simulation** designed for an undergraduate engineering Ability Enhancement Course (AEC). It models static tactical positioning snapshots rather than real-time dynamic Kho-Kho gameplay, biomechanics, or full match rules.

---

## 1. Introduction
Kho-Kho is a traditional Indian tag sport known for high agility, rapid direction changes, coordination, and spatial strategy. A chasing team fields 9 chasers (8 sitting/positioned chasers plus an active chaser) against a batch of 3 defenders inside a rectangular court. How chasers distribute themselves across the court directly affects how much safe space defenders have to escape and how far chasers must travel to intercept them.

Finding an effective 2D arrangement of 9 chasers (18 continuous `(x, y)` decision variables) is a multi-objective spatial optimization problem. Traditional trial-and-error positioning relies purely on intuition. In this project, we model a simplified 2D Kho-Kho court and apply a **Genetic Algorithm (GA)**—a nature-inspired evolutionary search technique—to iteratively discover improved chaser arrangements using Python, NumPy, and Matplotlib.

---

## 2. Literature Survey
1. **Evolutionary Computation in Sports Analytics:** Genetic Algorithms (Holland, 1975; Goldberg, 1989) have been widely applied to continuous multi-dimensional layout and positioning problems where gradient information is unavailable or the objective surface is non-convex (such as Voronoi-based spatial coverage).
2. **Voronoi Spatial Dominance in Team Sports:** Researchers in tactical sports analysis (e.g., soccer and basketball pitch-control models) use nearest-player distance partitions (Voronoi diagrams) to quantify the space controlled by attacking versus defending players. Adapting Voronoi dominance to a simplified 2D Kho-Kho court provides a clear geometric measure of defender escape space.
3. **Facility Layout & Multi-Agent Coverage Optimization:** Multi-agent coverage and interception problems combine minimum pursuit distance with dispersion/coverage radii and minimum separation constraints to prevent solutions from collapsing onto a single point.

---

## 3. Problem Definition
Given a simplified 2D rectangular Kho-Kho court of length $L = 27.0\text{ m}$ and width $W = 16.0\text{ m}$ containing $N_d = 3$ defender positions $D = \{D_1, D_2, D_3\}$:
- Determine the optimal 2D coordinates $C = \{C_1, C_2, \dots, C_9\}$ of $N_c = 9$ chasers strictly within court boundaries $[0.5, 26.5] \times [0.5, 15.5]$ meters.
- Maximize tactical effectiveness by **minimizing defender escape space**, **minimizing chaser movement distance**, **maximizing effective court coverage**, and **enforcing realistic physical spacing** so players do not stack unnaturally on identical coordinates.

---

## 4. Objectives
1. Model a simplified 2D Kho-Kho court (`27 m × 16 m`) with boundary enforcement using Python and Matplotlib.
2. Generate valid initial arrangements of chasers and defenders inside the court.
3. Formulate a physically realistic mathematical fitness function combining escape space, pursuit distance, court coverage, and overlap penalties.
4. Implement a configurable Genetic Algorithm supporting initialization, fitness evaluation, selection (Tournament and Roulette-Wheel), crossover, Gaussian mutation, elitist replacement, and convergence termination.
5. Visualize initial vs. optimized arrangements, fitness-vs-generations convergence, and comparative performance metrics.
6. Validate all modules through automated unit and integration tests.

---

## 5. Methodology
1. **Court Discretization:** The continuous `27 m × 16 m` court is sampled using a uniform $0.5\text{ m}$ evaluation grid ($54 \times 32 = 1728$ grid points).
2. **Chromosome Encoding:** Each candidate arrangement is encoded as a $9 \times 2$ floating-point NumPy array representing $(x_i, y_i)$ coordinates of the 9 chasers.
3. **Evolutionary Search:** Starting from a random population of 50 valid arrangements, the GA evaluates each chromosome, preserves the top 2 elite solutions, and creates offspring through parent selection, single-point crossover with boundary blending, and Gaussian coordinate perturbation (`mutation_sigma = 1.5 m`) followed by boundary clamping.
4. **Comparison:** The best arrangement from Generation 0 is compared quantitatively and visually against the final optimized arrangement.

---

## 6. System Architecture
The software follows a modular 6-layer architecture:
1. **`court_model.py` (Module 1):** Court dimensions (`CourtConfig`), coordinate clamping (`clamp_positions`), boundary checks (`are_positions_inside_court`), and court rendering (`draw_khokho_court`).
2. **`position_generator.py` (Module 2):** Random and tactical defender scenarios (`generate_defender_positions`), initial population creation (`generate_initial_population`).
3. **`fitness.py` (Module 3):** Grid construction (`build_court_grid`) and multi-term fitness computation (`evaluate_arrangement`).
4. **`genetic_algorithm.py` (Module 4):** Configurable GA hyperparameters (`GAConfig`), parent selection (`select_parent`), crossover (`crossover_parents`), mutation (`mutate_chromosome`), and evolution loop (`run_genetic_algorithm`).
5. **`visualization.py` (Module 5 & 6):** Side-by-side comparison plots, escape-zone Voronoi shading, convergence curve, bar charts, text summary, and interactive Matplotlib slider dashboard (`launch_interactive_ui`).
6. **`main.py` & `test_simulation.py`:** Command-line/Colab runner and automated test suite.

---

## 7. Genetic Algorithm Explanation (Step by Step)
1. **Initialization:** Generate `population_size` (default 50) random `9 × 2` arrangements inside `[0.5, 26.5] × [0.5, 15.5]`.
2. **Fitness Evaluation:** Compute `fitness_score` for each arrangement using the vectorized grid and pairwise distances.
3. **Selection:** Choose fitter parents using either **Tournament Selection** (pick $k=3$ random candidates, choose the best) or **Roulette-Wheel Selection** (probability proportional to shifted fitness).
4. **Crossover:** With probability `crossover_rate = 0.80`, swap chaser coordinate slices at a random cut point and blend the boundary player position ($\alpha \in [0.35, 0.65]$) to explore intermediate positions.
5. **Mutation:** With probability `mutation_rate = 0.15` per chaser, add Gaussian noise $\mathcal{N}(0, 1.5^2)$ to $(x, y)$ and clamp back inside the court.
6. **Replacement:** Copy `elitism_count = 2` best individuals directly into the next generation and fill the rest with newly created offspring.
7. **Termination:** Stop after `num_generations = 100` or earlier if best fitness does not improve by at least `1e-4` for `25` consecutive generations.

---

## 8. Fitness Function Mathematical Formulation
Over court grid $G = \{g_1, \dots, g_M\}$ ($M = 1728$ points) and court diagonal $L_{\text{diag}} = \sqrt{27^2 + 16^2} \approx 31.38\text{ m}$:

1. **Defender Escape Space Ratio ($E_{\text{esc}} \in [0, 1]$):**
   $$E_{\text{esc}} = \frac{1}{M} \sum_{m=1}^{M} \mathbb{I}\left(\min_{k} \|g_m - D_k\|_2 < \min_{i} \|g_m - C_i\|_2\right)$$
   (Fraction of court area closer to a defender than to any chaser; lower is better for chasers.)

2. **Normalized Chaser Movement Distance ($\hat{D}_{\text{move}} \in [0, 1]$):**
   $$\bar{D}_{\text{pursuit}} = \frac{1}{N_d} \sum_{k=1}^{N_d} \min_{i} \|C_i - D_k\|_2, \quad \bar{D}_{\text{assign}} = \frac{1}{N_c} \sum_{i=1}^{N_c} \min_{k} \|C_i - D_k\|_2$$
   $$D_{\text{move}} = 0.7\,\bar{D}_{\text{pursuit}} + 0.3\,\bar{D}_{\text{assign}}, \quad \hat{D}_{\text{move}} = \frac{D_{\text{move}}}{L_{\text{diag}}}$$

3. **Strategic Court Coverage ($C_{\text{cov}} \in [0, 1]$):**
   $$C_{\text{cov}} = \frac{1}{M} \sum_{m=1}^{M} \mathbb{I}\left(\min_{i} \|g_m - C_i\|_2 \le R_{\text{reach}}\right), \quad R_{\text{reach}} = 4.5\text{ m}$$

4. **Physical Realism Penalty ($P_{\text{real}} \ge 0$):**
   Prevents stacking chasers on identical coordinates or directly on top of defenders:
   $$P_{\text{real}} = 8.0 \sum_{i < j} \max\left(0, 1.8 - \|C_i - C_j\|_2\right)^2 + 10.0 \sum_{i, k} \max\left(0, 1.0 - \|C_i - D_k\|_2\right)^2$$
   (Plus $+100.0$ if any player leaves court boundaries.)

5. **Total Fitness Score:**
   $$F(C) = 100 \times \left[ 0.45(1 - E_{\text{esc}}) + 0.35(1 - \hat{D}_{\text{move}}) + 0.20\,C_{\text{cov}} \right] - P_{\text{real}}$$

---

## 9. Tools and Techniques Used
- **Python 3** — Core programming language.
- **NumPy** — Vectorized Euclidean distance calculations, array operations, and reproducible PRNG (`np.random.default_rng`).
- **Matplotlib** — 2D court rendering, Voronoi escape shading, convergence curves, comparison bar charts, and interactive widget controls.
- **VS Code / Google Colab** — Code editing and execution environments.

---

## 10. Implementation Summary
- `court_model.py`: Court geometry (`27 m × 16 m`), poles at `(2.5, 8.0)` and `(24.5, 8.0)`, central lane, cross-lanes, clamping, and plotting.
- `position_generator.py`: Tactical default defender coordinates `D1=(6.5, 12.5)`, `D2=(13.5, 4.0)`, `D3=(21.0, 11.5)` and uniform random population initialization.
- `fitness.py`: Vectorized grid-based evaluation returning `fitness_score` and all tactical sub-metrics.
- `genetic_algorithm.py`: Complete GA loop with `GAConfig`, `GAResult`, Tournament/Roulette selection, crossover, mutation, and elitism.
- `visualization.py`: Generates 4 PNG outputs (`01_initial_court.png` to `04_performance_comparison.png`) and interactive slider UI.
- `main.py`: CLI and Python API (`run_khokho_optimization`) with parameter validation and error handling.

---

## 11. Testing and Validation
Automated tests in `test_simulation.py` (6/6 passed in 3.496 s):
1. `test_boundary_clamping_and_validation`: Verifies out-of-bounds coordinates are clamped inside `[0.5, 26.5] × [0.5, 15.5]`.
2. `test_position_generation_inside_court`: Confirms all generated populations have shape `(9, 2)` and lie inside the court.
3. `test_fitness_penalizes_unrealistic_stacking`: Confirms stacking all 9 chasers on `D1` triggers a large physical penalty (`> 50`) and scores significantly lower than a realistic spread formation.
4. `test_ga_operators_preserve_boundaries`: Tests both Tournament and Roulette selection, crossover, and mutation keep offspring inside court boundaries.
5. `test_full_ga_improves_fitness_and_is_reproducible`: Confirms identical results with `seed=42`, monotonic best-fitness progression, and positive fitness improvement.
6. `test_visualization_and_summary_generation`: Verifies summary formatting and valid non-empty PNG chart creation.

---

## 12. Results and Discussion
Using default parameters (`population_size=50`, `num_generations=100`, `crossover_rate=0.80`, `mutation_rate=0.15`, `selection_method="tournament"`, `seed=42`):

| Metric | Initial (Best of Gen 0) | Optimized (Gen 100) | Change |
|---|---:|---:|---:|
| **Fitness Score** | 87.61 | 92.62 | **+5.00 (+5.71%)** |
| **Defender Escape Space (%)** | 14.70% | 5.15% | **-9.55%** |
| **Defender Escape Area ($\text{m}^2$)** | 63.50 $\text{m}^2$ | 22.25 $\text{m}^2$ | **-41.25 $\text{m}^2$** |
| **Chaser Movement Distance (m)** | 2.54 m | 1.64 m | **-0.90 m** |
| **Avg Pursuit Distance (m)** | 1.94 m | 1.16 m | **-0.78 m** |
| **Court Coverage Ratio (%)** | 85.30% | 83.80% | -1.50% |
| **Physical Realism Penalty** | 0.00 | 0.00 | 0.00 |
| **Min Inter-Chaser Spacing (m)** | 3.85 m | 2.60 m | -1.25 m |

**Selection Method Comparison (seed=42):**
- **Tournament Selection ($k=3$):** Final Fitness = **92.62** (`+5.00`), Escape Space = **5.15%**, Penalty = **0.00**.
- **Roulette-Wheel Selection:** Final Fitness = **91.53** (`+3.91`), Escape Space = **6.25%**, Penalty = **0.12**.

**Discussion:** Even when compared against the best of 50 random initial arrangements, the GA reduces defender escape space by nearly two-thirds (`63.50 m²` down to `22.25 m²`) and cuts chaser movement distance from `2.54 m` to `1.64 m` while keeping zero overlap violations (`min spacing = 2.60 m >= 1.8 m`). A slight `1.50%` trade-off in raw court coverage (`85.30% -> 83.80%`) occurs because chasers tighten around the three defenders to seal their immediate escape lanes.

---

## 13. Limitations
1. Static snapshot model: Does not simulate continuous running trajectories, player velocities, or turn-taking rules ("Kho" passing and pole-turning mechanics).
2. Equal-speed Voronoi assumption: Escape space assumes chasers and defenders have identical speed from a standstill.
3. Simplified court rules: Does not force 8 chasers to sit strictly in cross-lane squares facing alternating directions before chasing begins.

---

## 14. Conclusion
This project demonstrates that a Genetic Algorithm implemented with Python, NumPy, and Matplotlib can effectively optimize 2D field positioning in a simplified Kho-Kho simulation. By balancing escape-space reduction, chaser movement distance, court coverage, and physical separation penalties, the GA discovers realistic, high-containment chaser formations without manual trial and error.

---

## 15. Future Scope
1. Model dynamic time-step pursuit trajectories, player acceleration, and directional facing constraints.
2. Co-evolve both chaser and defender formations simultaneously (competitive co-evolution).
3. Incorporate official Kho-Kho sitting-block constraints (8 seated chasers along the central lane + 1 active chaser).
4. Compare GA performance against Particle Swarm Optimization (PSO) or Simulated Annealing.

---

## 16. References
1. Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
2. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
3. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
4. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
5. Kho-Kho Federation of India (KKFI) — Standard Court Dimensions and Playing Rules Reference.

---

## 17. Presentation Slide Outline (10 Slides)
1. **Title Slide:** Project Title, Course Name (AEC), Student/Team Details.
2. **Introduction to Kho-Kho & Motivation:** Spatial strategy, chaser-defender positioning challenge.
3. **Problem Definition & Objectives:** Simplified 2D court (`27 m × 16 m`), 9 chasers vs. 3 defenders.
4. **System Architecture:** 6-module workflow diagram (`court_model` -> `position_generator` -> `fitness` -> `genetic_algorithm` -> `visualization`).
5. **Mathematical Model & Fitness Function:** Escape space (Voronoi), movement distance, coverage, and physical realism penalties.
6. **Genetic Algorithm Flowchart:** Initialization -> Evaluation -> Selection -> Crossover -> Mutation -> Elitism -> Termination.
7. **Tools & Implementation Highlights:** Python, NumPy, Matplotlib (VS Code & Colab compatible + interactive sliders).
8. **Experimental Results (Visuals):** Side-by-side Initial vs. Optimized Court & Fitness vs. Generations curve.
9. **Performance Analysis & Validation:** Quantitative metrics table (`+5.71%` fitness, `-41.25 m²` escape space) + 6/6 automated tests passing.
10. **Limitations, Conclusion & Future Scope:** Summary of findings and next steps.

---

## 18. Viva Questions and Answers
1. **Q: What is a Genetic Algorithm and why did you choose it for Kho-Kho positioning?**  
   *A:* A Genetic Algorithm is an evolutionary optimization method inspired by natural selection (selection, crossover, mutation). We chose it because optimizing 18 continuous `(x, y)` coordinates on a non-linear Voronoi fitness surface is difficult for simple calculus/gradient methods, while GA searches globally across many formations simultaneously.
2. **Q: Is this a real-time Kho-Kho game simulation?**  
   *A:* No. It is a simplified 2D mathematical simulation evaluating static tactical positioning snapshots using geometric distances.
3. **Q: How do you prevent the GA from placing all 9 chasers at the exact same spot on top of a defender?**  
   *A:* We include a quadratic **Physical Realism Penalty** ($P_{\text{real}}$) that penalizes chaser-to-chaser distances below `1.8 m` and chaser-to-defender distances below `1.0 m`, plus hard boundary clamping to `[0.5, 26.5] × [0.5, 15.5]`.
4. **Q: How is "Defender Escape Space" calculated mathematically?**  
   *A:* We divide the `27 m × 16 m` court into a `0.5 m` grid (`1728` points) and count the fraction of grid points closer to any defender than to any chaser (Voronoi safe zone).
5. **Q: Why did you include Elitism in your GA?**  
   *A:* Elitism copies the top 2 arrangements unchanged into the next generation so that crossover or mutation never accidentally loses the best solution found so far.
6. **Q: What is the difference between Tournament Selection and Roulette-Wheel Selection?**  
   *A:* Tournament selection picks `k` random individuals and selects the fittest among them, giving steady selection pressure. Roulette-wheel selection assigns selection probability proportional to fitness score. In our test with `seed=42`, Tournament reached `92.62` fitness vs. `91.53` for Roulette.
7. **Q: What happens if `mutation_rate` is too high or too low?**  
   *A:* Too low causes premature convergence to a suboptimal layout; too high turns the GA into random search and disrupts good formations. `0.15` provides balanced exploration.
8. **Q: Why did Court Coverage slightly decrease (`85.30% -> 83.80%`) while Fitness increased?**  
   *A:* Because cutting defender escape space (weight `0.45`) and reducing movement distance (weight `0.35`) carry `80%` combined weight, so chasers pull closer to the 3 defenders rather than staying scattered in empty corners.
