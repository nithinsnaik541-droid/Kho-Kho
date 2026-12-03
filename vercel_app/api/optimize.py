"""
Vercel Python Serverless Function: /api/optimize
------------------------------------------------
Executes the Kho-Kho Genetic Algorithm optimization using NumPy and returns
complete simulation results, court coverage/escape grid layers, convergence
history, and data-grounded strategy analysis as JSON.
"""

from http.server import BaseHTTPRequestHandler
import json
import os
import sys
from typing import Any, Dict

import numpy as np

# Ensure vercel_app root is importable on both Vercel and local dev servers
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.court_model import CourtConfig
from core.position_generator import generate_defender_positions
from core.fitness import FitnessConfig, compute_court_layers_grid
from core.genetic_algorithm import GAConfig, run_genetic_algorithm
from core.strategy_analyzer import (
    compute_defender_containment,
    compute_player_movements,
    decompose_fitness_gain,
    generate_strategy_report,
)


def execute_optimization_payload(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run GA optimization from validated request parameters and build JSON payload."""
    pop_size = int(params.get("population_size", 50))
    num_generations = int(params.get("num_generations", 100))
    mutation_rate = float(params.get("mutation_rate", 0.15))
    crossover_rate = float(params.get("crossover_rate", 0.80))
    selection_method = str(params.get("selection_method", "tournament")).lower()
    random_defenders = bool(params.get("random_defenders", False))

    raw_seed = params.get("seed", 42)
    seed = None if raw_seed in (None, "", "null") else int(raw_seed)

    court = CourtConfig()
    fitness_cfg = FitnessConfig()
    ga_cfg = GAConfig(
        population_size=pop_size,
        num_generations=num_generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        selection_method=selection_method,
        random_seed=seed,
    )
    ga_cfg.validate()

    rng = np.random.default_rng(seed)
    defenders = generate_defender_positions(
        num_defenders=3,
        court=court,
        rng=rng,
        use_default_scenario=not random_defenders,
    )

    result = run_genetic_algorithm(
        defenders=defenders,
        num_chasers=9,
        court=court,
        ga_config=ga_cfg,
        fitness_config=fitness_cfg,
    )

    init_layers = compute_court_layers_grid(
        result.initial_chasers, result.defenders, court, reach_radius=fitness_cfg.reach_radius, step=0.5
    )
    opt_layers = compute_court_layers_grid(
        result.optimized_chasers, result.defenders, court, reach_radius=fitness_cfg.reach_radius, step=0.5
    )

    return {
        "status": "ok",
        "config": {
            "population_size": pop_size,
            "num_generations": num_generations,
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "selection_method": selection_method,
            "seed": seed,
            "random_defenders": random_defenders,
        },
        "court": {
            "length": court.length,
            "width": court.width,
            "free_zone_width": court.free_zone_width,
            "central_lane_width": court.central_lane_width,
            "num_cross_lanes": court.num_cross_lanes,
            "reach_radius": fitness_cfg.reach_radius,
            "poles": [list(p) for p in court.poles],
        },
        "initial_chasers": np.round(result.initial_chasers, 3).tolist(),
        "optimized_chasers": np.round(result.optimized_chasers, 3).tolist(),
        "defenders": np.round(result.defenders, 3).tolist(),
        "initial_metrics": result.initial_metrics,
        "final_metrics": result.final_metrics,
        "best_fitness_history": [round(v, 4) for v in result.best_fitness_history],
        "avg_fitness_history": [round(v, 4) for v in result.avg_fitness_history],
        "generations_completed": result.generations_completed,
        "converged_early": result.converged_early,
        "movements": compute_player_movements(result),
        "defender_containment": compute_defender_containment(result, court, fitness_cfg),
        "fitness_decomposition": decompose_fitness_gain(result, court, fitness_cfg),
        "strategy_report": generate_strategy_report(result, court, fitness_cfg),
        "layers": {
            "nx": init_layers["nx"],
            "ny": init_layers["ny"],
            "init_heat": init_layers["heat"],
            "init_escape": init_layers["escape"],
            "opt_heat": opt_layers["heat"],
            "opt_escape": opt_layers["escape"],
        },
    }


class handler(BaseHTTPRequestHandler):
    """Vercel Serverless Function HTTP handler."""

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_json(204, {})

    def do_GET(self) -> None:
        try:
            payload = execute_optimization_payload({})
            self._send_json(200, payload)
        except Exception as exc:
            self._send_json(400, {"status": "error", "message": str(exc)})

    def do_POST(self) -> None:
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            params = json.loads(raw_body.decode("utf-8") or "{}")
            payload = execute_optimization_payload(params)
            self._send_json(200, payload)
        except Exception as exc:
            self._send_json(400, {"status": "error", "message": str(exc)})
