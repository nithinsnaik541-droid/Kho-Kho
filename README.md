# Optimizing Strategic Play and Field Positioning in Kho-Kho Using Genetic Algorithms

A modern sports analytics and AI strategy optimization desktop application built with **Python**, **CustomTkinter**, **Matplotlib**, and **NumPy**.

> **Note:** This is a simplified 2D mathematical simulation (`27 m × 16 m` court, 9 chasers vs. 3 defenders) designed for undergraduate engineering demonstration.

## Project Structure
- `app.py` — Modern dark-themed **CustomTkinter** desktop application with sidebar navigation, live parameter sliders, Start/Stop/Reset controls, 7 KPI metric cards, interactive court layers, analytics suite, and player strategy analysis.
- `pro_visuals.py` — Broadcast-style dark-theme Kho-Kho court renderer (mowed turf stripes, Gaussian coverage heatmap, Voronoi escape zones, reach rings, displacement vectors, distance pills) and 4-panel analytics suite.
- `strategy_analyzer.py` — Data-verified player movement table, per-defender containment breakdown, and exact mathematical fitness gain decomposition.
- `court_model.py` — Module 1: 2D Kho-Kho court geometry (`27 m × 16 m`) and boundary clamping.
- `position_generator.py` — Module 2: Random and tactical player position generators.
- `fitness.py` — Module 3: Multi-objective fitness function with escape space, movement distance, coverage, and physical realism penalties.
- `genetic_algorithm.py` — Module 4: Genetic Algorithm engine (Tournament/Roulette selection, crossover, Gaussian mutation, elitism, convergence, and live progress/stop hooks).
- `visualization.py` — Classic Matplotlib charts & CLI reporting.
- `main.py` — Unified launcher (desktop app by default, or `--cli` / `--no-show` for headless/Colab runs).
- `test_simulation.py` — Automated unit & integration test suite.

## Installation
```bash
pip install -r requirements.txt
```

## How to Run
### Launch Modern Sports Analytics Desktop App
```powershell
.\.venv\Scripts\python.exe main.py
# or directly:
.\.venv\Scripts\python.exe app.py
```

### Run Automated Validation Tests
```powershell
.\.venv\Scripts\python.exe test_simulation.py
```

### Run Headless CLI / Google Colab Mode
```powershell
.\.venv\Scripts\python.exe main.py --cli --no-show
```
