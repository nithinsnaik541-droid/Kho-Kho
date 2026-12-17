# Optimizing Strategic Play and Field Positioning in Kho-Kho Using Genetic Algorithms

A clean, modern Python desktop application and 2D simulation using **Python**, **CustomTkinter**, **Matplotlib**, and **NumPy**.

> **Note:** This is a simplified 2D mathematical simulation (`27 m × 16 m` court, 9 chasers vs. 3 defenders) designed for undergraduate engineering demonstration.

## Main Project Files
- `khokho_optimizer.py` — **Final Desktop App**: clean single-screen dark UI with 4 GA controls, 4 KPI cards, side-by-side Initial vs. Optimized courts, Fitness vs. Generations curve, and Before vs. After comparison bar chart.
- `main.py` — Main launcher (runs `khokho_optimizer.py` by default; supports `--cli --no-show` or `--full-studio`).
- `court_model.py` — Module 1: 2D Kho-Kho court dimensions (`27 m × 16 m`) and boundary clamping.
- `position_generator.py` — Module 2: Random and tactical player position generators.
- `fitness.py` — Module 3: Multi-objective fitness function (escape space, movement distance, coverage, and overlap penalties).
- `genetic_algorithm.py` — Module 4: Genetic Algorithm engine (Tournament/Roulette selection, crossover, mutation, elitism, and convergence).
- `test_simulation.py` — Automated validation test suite (`8/8` tests).
- `PROJECT_REPORT.md` — Complete academic report, slide outline, and viva Q&A.
- `vercel_app/` — Optional web deployment version (Python serverless API + HTML5 Canvas UI).

## How to Run (PowerShell)
```powershell
# Launch the final desktop application
.\.venv\Scripts\python.exe main.py

# Run all automated validation tests
.\.venv\Scripts\python.exe test_simulation.py

# Optional: run headless CLI / Google Colab mode
.\.venv\Scripts\python.exe main.py --cli --no-show
```
