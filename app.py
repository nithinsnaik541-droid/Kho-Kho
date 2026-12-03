"""
Kho-Kho Strategic AI Desktop Application (CustomTkinter + Matplotlib)
---------------------------------------------------------------------
Modern dark-themed sports analytics and strategy optimization interface for
"Optimizing Strategic Play and Field Positioning in Kho-Kho Using Genetic Algorithms".

Preserves the exact underlying Genetic Algorithm and mathematical fitness
formulation while delivering real-time optimization progress, Start/Stop/Reset
controls, interactive court layers, KPI metric cards, analytical charts, and
data-grounded player strategy analysis.
"""

import os
import threading
from typing import Dict, Optional
import tkinter as tk
from tkinter import messagebox
import numpy as np
import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from court_model import CourtConfig
from position_generator import generate_defender_positions
from fitness import FitnessConfig
from genetic_algorithm import GAConfig, GAResult, run_genetic_algorithm
from pro_visuals import (
    DARK_BG,
    render_analytics_suite,
    render_pro_court_comparison,
)
from strategy_analyzer import compute_player_movements, generate_strategy_report


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class KhoKhoAnalyticsApp(ctk.CTk):
    """Main CustomTkinter desktop window for the Kho-Kho GA Strategy Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Kho-Kho Strategic AI — Field Positioning & GA Optimization Studio")
        self.geometry("1460x880")
        self.minsize(1180, 740)
        self.configure(fg_color="#0b1120")

        self.court = CourtConfig()
        self.fitness_config = FitnessConfig()
        self.current_result: Optional[GAResult] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._is_running = False
        self._closing = False
        self._active_view = "court"
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Default GA parameters
        self.var_pop = tk.IntVar(value=50)
        self.var_gen = tk.IntVar(value=100)
        self.var_mut = tk.DoubleVar(value=0.15)
        self.var_cx = tk.DoubleVar(value=0.80)
        self.var_sel = tk.StringVar(value="Tournament")
        self.var_seed = tk.StringVar(value="42")
        self.var_def_mode = tk.StringVar(value="Default Scenario")

        # Court layer toggles
        self.var_heatmap = tk.BooleanVar(value=True)
        self.var_escape = tk.BooleanVar(value=True)
        self.var_zones = tk.BooleanVar(value=True)
        self.var_vectors = tk.BooleanVar(value=True)
        self.var_distances = tk.BooleanVar(value=True)

        self._build_layout()
        self._run_optimization_async()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main_workspace()

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkScrollableFrame(
            self,
            width=300,
            corner_radius=0,
            fg_color="#111827",
            border_width=1,
            border_color="#1e293b",
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        # Brand Header
        brand_card = ctk.CTkFrame(sidebar, fg_color="#0f172a", corner_radius=12, border_width=1, border_color="#1e293b")
        brand_card.grid(row=0, column=0, padx=14, pady=(14, 10), sticky="ew")

        ctk.CTkLabel(
            brand_card,
            text="KHO-KHO STRATEGY AI",
            font=ctk.CTkFont(family="Segoe UI", size=17, weight="bold"),
            text_color="#38bdf8",
        ).pack(anchor="w", padx=14, pady=(12, 2))

        ctk.CTkLabel(
            brand_card,
            text="2D Field Positioning Optimizer\nGenetic Algorithm Analytics Suite",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color="#94a3b8",
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 12))

        # Navigation Buttons
        nav_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav_frame.grid(row=1, column=0, padx=14, pady=(4, 10), sticky="ew")
        nav_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            nav_frame,
            text="NAVIGATION",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#64748b",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.nav_buttons: Dict[str, ctk.CTkButton] = {}
        nav_items = [
            ("court", "Court Simulator & Dashboard"),
            ("analytics", "Analytics & Graphs"),
            ("strategy", "Player Strategy Analysis"),
        ]
        for idx, (key, label) in enumerate(nav_items, start=1):
            btn = ctk.CTkButton(
                nav_frame,
                text=label,
                height=36,
                corner_radius=8,
                anchor="w",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda k=key: self._switch_view(k),
            )
            btn.grid(row=idx, column=0, pady=3, sticky="ew")
            self.nav_buttons[key] = btn

        self._update_nav_styles()

        # GA Hyperparameters Card
        params = ctk.CTkFrame(sidebar, fg_color="#0f172a", corner_radius=12, border_width=1, border_color="#1e293b")
        params.grid(row=2, column=0, padx=14, pady=6, sticky="ew")
        params.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            params,
            text="GA PARAMETERS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, padx=14, pady=(12, 8), sticky="w")

        row_idx = 1
        self.lbl_pop = self._add_slider(
            params, row_idx, "Population Size", self.var_pop, 10, 150, 28, lambda v: f"{int(round(v))}"
        )
        row_idx += 2
        self.lbl_gen = self._add_slider(
            params, row_idx, "Generations", self.var_gen, 20, 250, 23, lambda v: f"{int(round(v))}"
        )
        row_idx += 2
        self.lbl_mut = self._add_slider(
            params, row_idx, "Mutation Rate", self.var_mut, 0.01, 0.50, 49, lambda v: f"{v:.2f}"
        )
        row_idx += 2
        self.lbl_cx = self._add_slider(
            params, row_idx, "Crossover Rate", self.var_cx, 0.10, 1.00, 18, lambda v: f"{v:.2f}"
        )
        row_idx += 2

        ctk.CTkLabel(
            params, text="Selection Method", font=ctk.CTkFont(size=12), text_color="#cbd5e1"
        ).grid(row=row_idx, column=0, padx=14, pady=(8, 4), sticky="w")
        row_idx += 1

        ctk.CTkSegmentedButton(
            params,
            values=["Tournament", "Roulette"],
            variable=self.var_sel,
            selected_color="#0284c7",
            selected_hover_color="#0369a1",
            unselected_color="#1e293b",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).grid(row=row_idx, column=0, padx=14, pady=(0, 8), sticky="ew")
        row_idx += 1

        # Seed & Scenario row
        seed_row = ctk.CTkFrame(params, fg_color="transparent")
        seed_row.grid(row=row_idx, column=0, padx=14, pady=(4, 12), sticky="ew")
        seed_row.grid_columnconfigure(1, weight=1)
        row_idx += 1

        ctk.CTkLabel(seed_row, text="Seed:", font=ctk.CTkFont(size=12), text_color="#cbd5e1").grid(
            row=0, column=0, padx=(0, 8), sticky="w"
        )
        ctk.CTkEntry(
            seed_row, textvariable=self.var_seed, width=65, height=28, fg_color="#1e293b", border_color="#334155"
        ).grid(row=0, column=1, sticky="w")

        ctk.CTkOptionMenu(
            params,
            values=["Default Scenario", "Random Defenders"],
            variable=self.var_def_mode,
            fg_color="#1e293b",
            button_color="#334155",
            button_hover_color="#475569",
            font=ctk.CTkFont(size=12),
        ).grid(row=row_idx, column=0, padx=14, pady=(0, 14), sticky="ew")

        # Controls Card
        ctrl_card = ctk.CTkFrame(sidebar, fg_color="#0f172a", corner_radius=12, border_width=1, border_color="#1e293b")
        ctrl_card.grid(row=3, column=0, padx=14, pady=(6, 14), sticky="ew")
        ctrl_card.grid_columnconfigure((0, 1), weight=1)

        self.btn_run = ctk.CTkButton(
            ctrl_card,
            text="Run Optimization",
            height=38,
            corner_radius=8,
            fg_color="#10b981",
            hover_color="#059669",
            text_color="#042f2e",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._run_optimization_async,
        )
        self.btn_run.grid(row=0, column=0, columnspan=2, padx=12, pady=(12, 6), sticky="ew")

        self.btn_stop = ctk.CTkButton(
            ctrl_card,
            text="Stop",
            height=32,
            corner_radius=8,
            fg_color="#e11d48",
            hover_color="#be123c",
            font=ctk.CTkFont(size=12, weight="bold"),
            state="disabled",
            command=self._stop_optimization,
        )
        self.btn_stop.grid(row=1, column=0, padx=(12, 4), pady=4, sticky="ew")

        self.btn_reset = ctk.CTkButton(
            ctrl_card,
            text="Reset",
            height=32,
            corner_radius=8,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._reset_defaults,
        )
        self.btn_reset.grid(row=1, column=1, padx=(4, 12), pady=4, sticky="ew")

        self.progress_bar = ctk.CTkProgressBar(
            ctrl_card, height=10, corner_radius=5, progress_color="#38bdf8", fg_color="#1e293b"
        )
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=2, column=0, columnspan=2, padx=12, pady=(10, 4), sticky="ew")

        self.lbl_status = ctk.CTkLabel(
            ctrl_card,
            text="Ready",
            font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
            wraplength=245,
            justify="left",
        )
        self.lbl_status.grid(row=3, column=0, columnspan=2, padx=12, pady=(2, 12), sticky="w")

    def _add_slider(
        self,
        parent: ctk.CTkFrame,
        row: int,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        steps: int,
        formatter,
    ) -> ctk.CTkLabel:
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.grid(row=row, column=0, padx=14, pady=(4, 0), sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(header, text=label, font=ctk.CTkFont(size=12), text_color="#cbd5e1").grid(
            row=0, column=0, sticky="w"
        )
        val_lbl = ctk.CTkLabel(
            header,
            text=formatter(variable.get()),
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#38bdf8",
        )
        val_lbl.grid(row=0, column=1, sticky="e")

        def on_slide(val: float) -> None:
            if isinstance(variable, tk.IntVar):
                variable.set(int(round(val)))
                val_lbl.configure(text=formatter(int(round(val))))
            else:
                rounded = round(float(val), 2)
                variable.set(rounded)
                val_lbl.configure(text=formatter(rounded))

        slider = ctk.CTkSlider(
            parent,
            from_=from_,
            to=to,
            number_of_steps=steps,
            variable=variable,
            command=on_slide,
            progress_color="#0284c7",
            button_color="#38bdf8",
            button_hover_color="#7dd3fc",
        )
        slider.grid(row=row + 1, column=0, padx=14, pady=(2, 4), sticky="ew")
        return val_lbl

    def _build_main_workspace(self) -> None:
        main = ctk.CTkFrame(self, fg_color="#0b1120", corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew", padx=14, pady=12)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=0)
        main.grid_rowconfigure(1, weight=1)

        # Top Header + KPI Cards
        top_area = ctk.CTkFrame(main, fg_color="transparent")
        top_area.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        top_area.grid_columnconfigure(0, weight=1)

        title_bar = ctk.CTkFrame(top_area, fg_color="transparent")
        title_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        title_bar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            title_bar,
            text="Optimizing Strategic Play and Field Positioning in Kho-Kho Using Genetic Algorithms",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color="#f8fafc",
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_bar,
            text="Simplified 2D Mathematical Simulation (27 m × 16 m Court | 9 Chasers vs. 3 Defenders)",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        ).grid(row=1, column=0, sticky="w")

        ctk.CTkButton(
            title_bar,
            text="Export Charts (PNG)",
            height=32,
            width=155,
            corner_radius=8,
            fg_color="#1e293b",
            hover_color="#334155",
            border_width=1,
            border_color="#38bdf8",
            text_color="#e0f2fe",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._export_outputs,
        ).grid(row=0, column=1, rowspan=2, sticky="e")

        # 7 KPI Metric Cards Grid
        cards_frame = ctk.CTkFrame(top_area, fg_color="transparent")
        cards_frame.grid(row=1, column=0, sticky="ew")
        for c in range(7):
            cards_frame.grid_columnconfigure(c, weight=1)

        self.kpi_cards: Dict[str, Dict[str, ctk.CTkLabel]] = {}
        card_specs = [
            ("init_fit", "INITIAL FITNESS", "-", "Gen 0 Best", "#94a3b8"),
            ("opt_fit", "OPTIMIZED FITNESS", "-", "Final Best", "#38bdf8"),
            ("fit_gain", "IMPROVEMENT", "-", "Fitness Gain", "#10b981"),
            ("escape", "ESCAPE SPACE", "-", "Initial -> Opt", "#fb7185"),
            ("move_dist", "MOVE DISTANCE", "-", "Weighted Chaser", "#fbbf24"),
            ("gens", "GENERATIONS", "-", "Executed", "#a78bfa"),
            ("best_summary", "BEST ARRANGEMENT", "-", "Spacing / Cov / Pen", "#34d399"),
        ]
        for idx, (key, title, val, sub, color) in enumerate(card_specs):
            card = ctk.CTkFrame(
                cards_frame,
                fg_color="#111827",
                corner_radius=10,
                border_width=1,
                border_color="#1e293b",
            )
            card.grid(row=0, column=idx, padx=4, sticky="nsew")

            ctk.CTkLabel(
                card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#64748b"
            ).pack(anchor="w", padx=10, pady=(8, 2))
            lbl_val = ctk.CTkLabel(
                card, text=val, font=ctk.CTkFont(size=17, weight="bold"), text_color=color
            )
            lbl_val.pack(anchor="w", padx=10)
            lbl_sub = ctk.CTkLabel(
                card, text=sub, font=ctk.CTkFont(size=10), text_color="#94a3b8"
            )
            lbl_sub.pack(anchor="w", padx=10, pady=(0, 8))
            self.kpi_cards[key] = {"val": lbl_val, "sub": lbl_sub}

        # Stacked View Container
        self.views_container = ctk.CTkFrame(
            main, fg_color="#111827", corner_radius=12, border_width=1, border_color="#1e293b"
        )
        self.views_container.grid(row=1, column=0, sticky="nsew")
        self.views_container.grid_rowconfigure(0, weight=1)
        self.views_container.grid_columnconfigure(0, weight=1)

        self._build_court_view()
        self._build_analytics_view()
        self._build_strategy_view()
        self._switch_view("court")

    def _build_court_view(self) -> None:
        frame = ctk.CTkFrame(self.views_container, fg_color="transparent")
        frame.grid(row=0, column=0, sticky="nsew")
        frame.grid_rowconfigure(1, weight=1)
        frame.grid_columnconfigure(0, weight=1)
        self.view_court = frame

        # Interactive Layer Toggles Bar
        toolbar = ctk.CTkFrame(frame, fg_color="#0f172a", corner_radius=8, border_width=1, border_color="#1e293b")
        toolbar.grid(row=0, column=0, padx=12, pady=(10, 4), sticky="ew")

        ctk.CTkLabel(
            toolbar, text="Court Layers:", font=ctk.CTkFont(size=12, weight="bold"), text_color="#cbd5e1"
        ).pack(side="left", padx=(12, 10), pady=7)

        toggles = [
            ("Coverage Heatmap", self.var_heatmap),
            ("Defender Escape Space", self.var_escape),
            ("Coverage Zones (4.5 m)", self.var_zones),
            ("Movement Vectors", self.var_vectors),
            ("Distance Indicators", self.var_distances),
        ]
        for label, var in toggles:
            ctk.CTkSwitch(
                toolbar,
                text=label,
                variable=var,
                progress_color="#0284c7",
                button_color="#38bdf8",
                font=ctk.CTkFont(size=12),
                command=self._redraw_court_plot,
            ).pack(side="left", padx=10, pady=7)

        self.fig_court = Figure(figsize=(11, 5.4), dpi=100, facecolor=DARK_BG)
        self.canvas_court = FigureCanvasTkAgg(self.fig_court, master=frame)
        self.canvas_court.get_tk_widget().grid(row=1, column=0, padx=10, pady=(4, 10), sticky="nsew")

    def _build_analytics_view(self) -> None:
        frame = ctk.CTkFrame(self.views_container, fg_color="transparent")
        frame.grid(row=0, column=0, sticky="nsew")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)
        self.view_analytics = frame

        self.fig_analytics = Figure(figsize=(11, 6.2), dpi=100, facecolor=DARK_BG)
        self.canvas_analytics = FigureCanvasTkAgg(self.fig_analytics, master=frame)
        self.canvas_analytics.get_tk_widget().grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

    def _build_strategy_view(self) -> None:
        frame = ctk.CTkFrame(self.views_container, fg_color="transparent")
        frame.grid(row=0, column=0, sticky="nsew")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        self.view_strategy = frame

        # Left: Player Movement & Coordinate Table
        left_panel = ctk.CTkFrame(frame, fg_color="#0f172a", corner_radius=10, border_width=1, border_color="#1e293b")
        left_panel.grid(row=0, column=0, padx=(12, 6), pady=12, sticky="nsew")
        left_panel.grid_rowconfigure(1, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            left_panel,
            text="PLAYER POSITIONING & MOVEMENT TABLE",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, padx=14, pady=(12, 6), sticky="w")

        self.table_scroll = ctk.CTkScrollableFrame(left_panel, fg_color="#111827", corner_radius=8)
        self.table_scroll.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")

        # Right: Strategy Explanation Narrative
        right_panel = ctk.CTkFrame(frame, fg_color="#0f172a", corner_radius=10, border_width=1, border_color="#1e293b")
        right_panel.grid(row=0, column=1, padx=(6, 12), pady=12, sticky="nsew")
        right_panel.grid_rowconfigure(1, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right_panel,
            text="DATA-VERIFIED STRATEGY & FITNESS ANALYSIS",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#10b981",
        ).grid(row=0, column=0, padx=14, pady=(12, 6), sticky="w")

        self.strategy_textbox = ctk.CTkTextbox(
            right_panel,
            fg_color="#111827",
            text_color="#e2e8f0",
            font=ctk.CTkFont(family="Consolas", size=12),
            corner_radius=8,
            wrap="word",
        )
        self.strategy_textbox.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")

    # ------------------------------------------------------------------
    # View Switching & Controls
    # ------------------------------------------------------------------
    def _switch_view(self, view_key: str) -> None:
        self._active_view = view_key
        views = {
            "court": self.view_court,
            "analytics": self.view_analytics,
            "strategy": self.view_strategy,
        }
        views[view_key].tkraise()
        self._update_nav_styles()

    def _update_nav_styles(self) -> None:
        for key, btn in self.nav_buttons.items():
            if key == self._active_view:
                btn.configure(fg_color="#0284c7", hover_color="#0369a1", text_color="#ffffff")
            else:
                btn.configure(fg_color="#1e293b", hover_color="#334155", text_color="#cbd5e1")

    def _reset_defaults(self) -> None:
        if self._is_running:
            self._stop_optimization()
        self.var_pop.set(50)
        self.var_gen.set(100)
        self.var_mut.set(0.15)
        self.var_cx.set(0.80)
        self.var_sel.set("Tournament")
        self.var_seed.set("42")
        self.var_def_mode.set("Default Scenario")
        self.lbl_pop.configure(text="50")
        self.lbl_gen.configure(text="100")
        self.lbl_mut.configure(text="0.15")
        self.lbl_cx.configure(text="0.80")
        self._run_optimization_async()

    def _stop_optimization(self) -> None:
        if self._is_running:
            self._stop_event.set()
            self.lbl_status.configure(text="Stopping after current generation...", text_color="#fbbf24")

    def _parse_seed(self) -> Optional[int]:
        raw = self.var_seed.get().strip()
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            raise ValueError("Random seed must be an integer (or leave blank for random).")

    # ------------------------------------------------------------------
    # Threaded GA Execution & Live Progress
    # ------------------------------------------------------------------
    def _run_optimization_async(self) -> None:
        if self._is_running:
            return

        try:
            seed = self._parse_seed()
            ga_cfg = GAConfig(
                population_size=int(self.var_pop.get()),
                num_generations=int(self.var_gen.get()),
                mutation_rate=float(self.var_mut.get()),
                crossover_rate=float(self.var_cx.get()),
                selection_method=self.var_sel.get().lower(),
                random_seed=seed,
            )
            ga_cfg.validate()
        except ValueError as exc:
            messagebox.showerror("Invalid Parameter", str(exc))
            return

        random_defenders = self.var_def_mode.get() == "Random Defenders"
        rng = np.random.default_rng(seed)
        defenders = generate_defender_positions(
            num_defenders=3,
            court=self.court,
            rng=rng,
            use_default_scenario=not random_defenders,
        )

        self._stop_event.clear()
        self._is_running = True
        self.btn_run.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.progress_bar.set(0.0)
        self.lbl_status.configure(text="Initializing population...", text_color="#38bdf8")

        def on_progress(gen: int, total: int, best_s: float, avg_s: float) -> None:
            frac = gen / max(total, 1)
            self._safe_after(self._update_progress_ui, gen, total, frac, best_s, avg_s)

        def worker() -> None:
            try:
                result = run_genetic_algorithm(
                    defenders=defenders,
                    num_chasers=9,
                    court=self.court,
                    ga_config=ga_cfg,
                    fitness_config=self.fitness_config,
                    progress_callback=on_progress,
                    stop_event=self._stop_event,
                )
                self._safe_after(self._on_optimization_complete, result)
            except Exception as exc:
                self._safe_after(self._on_optimization_error, str(exc))

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    def _safe_after(self, fn, *args) -> None:
        if self._closing:
            return
        try:
            self.after(0, fn, *args)
        except tk.TclError:
            pass

    def _on_close(self) -> None:
        self._closing = True
        self._stop_event.set()
        self.destroy()

    def _update_progress_ui(
        self, gen: int, total: int, frac: float, best_s: float, avg_s: float
    ) -> None:
        self.progress_bar.set(frac)
        self.lbl_status.configure(
            text=f"Gen {gen}/{total} | Best: {best_s:.2f} | Avg: {avg_s:.2f}",
            text_color="#38bdf8",
        )

    def _on_optimization_error(self, err_msg: str) -> None:
        self._is_running = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text=f"Error: {err_msg}", text_color="#fb7185")
        messagebox.showerror("Optimization Error", err_msg)

    def _on_optimization_complete(self, result: GAResult) -> None:
        self.current_result = result
        self._is_running = False
        self.btn_run.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.progress_bar.set(1.0)

        if result.stopped_early:
            status_txt = f"Stopped at Gen {result.generations_completed} (Best: {result.final_metrics['fitness_score']:.2f})"
            status_col = "#fbbf24"
        elif result.converged_early:
            status_txt = f"Converged early at Gen {result.generations_completed}"
            status_col = "#10b981"
        else:
            status_txt = f"Completed {result.generations_completed} generations"
            status_col = "#10b981"

        self.lbl_status.configure(text=status_txt, text_color=status_col)
        self._refresh_all_views()

    # ------------------------------------------------------------------
    # Refresh Dashboard, Visuals & Strategy Analysis
    # ------------------------------------------------------------------
    def _refresh_all_views(self) -> None:
        if self.current_result is None:
            return
        self._refresh_kpi_cards()
        self._redraw_court_plot()
        self._redraw_analytics_plot()
        self._refresh_strategy_view()

    def _refresh_kpi_cards(self) -> None:
        res = self.current_result
        init_m = res.initial_metrics
        opt_m = res.final_metrics

        init_f = init_m["fitness_score"]
        opt_f = opt_m["fitness_score"]
        delta_f = opt_f - init_f
        pct_f = (delta_f / abs(init_f) * 100.0) if init_f != 0 else 0.0

        init_esc = init_m["escape_space_ratio"] * 100.0
        opt_esc = opt_m["escape_space_ratio"] * 100.0
        area_delta = opt_m["escape_space_area_m2"] - init_m["escape_space_area_m2"]

        init_d = init_m["chaser_movement_distance_m"]
        opt_d = opt_m["chaser_movement_distance_m"]

        self.kpi_cards["init_fit"]["val"].configure(text=f"{init_f:.2f}")
        self.kpi_cards["opt_fit"]["val"].configure(text=f"{opt_f:.2f}")
        self.kpi_cards["fit_gain"]["val"].configure(text=f"{pct_f:+.2f}%")
        self.kpi_cards["fit_gain"]["sub"].configure(text=f"{delta_f:+.2f} fitness pts")

        self.kpi_cards["escape"]["val"].configure(text=f"{opt_esc:.2f}%")
        self.kpi_cards["escape"]["sub"].configure(
            text=f"From {init_esc:.1f}% ({area_delta:+.1f} m²)"
        )

        self.kpi_cards["move_dist"]["val"].configure(text=f"{opt_d:.2f} m")
        self.kpi_cards["move_dist"]["sub"].configure(
            text=f"From {init_d:.2f} m ({opt_d - init_d:+.2f} m)"
        )

        max_g = int(self.var_gen.get())
        self.kpi_cards["gens"]["val"].configure(text=f"{res.generations_completed}/{max_g}")
        gen_tag = "Stopped" if res.stopped_early else ("Early Converged" if res.converged_early else "Full Run")
        self.kpi_cards["gens"]["sub"].configure(text=gen_tag)

        self.kpi_cards["best_summary"]["val"].configure(
            text=f"{opt_m['coverage_ratio']*100:.1f}% Cov"
        )
        self.kpi_cards["best_summary"]["sub"].configure(
            text=f"MinSp {opt_m['min_inter_chaser_dist_m']:.2f}m | Pen {opt_m['physical_penalty']:.2f}"
        )

    def _redraw_court_plot(self) -> None:
        if self.current_result is None:
            return
        render_pro_court_comparison(
            self.fig_court,
            self.current_result,
            self.court,
            fitness_config=self.fitness_config,
            show_heatmap=self.var_heatmap.get(),
            show_escape=self.var_escape.get(),
            show_zones=self.var_zones.get(),
            show_vectors=self.var_vectors.get(),
            show_distances=self.var_distances.get(),
        )
        self.canvas_court.draw_idle()

    def _redraw_analytics_plot(self) -> None:
        if self.current_result is None:
            return
        render_analytics_suite(
            self.fig_analytics,
            self.current_result,
            self.court,
            fitness_config=self.fitness_config,
        )
        self.canvas_analytics.draw_idle()

    def _refresh_strategy_view(self) -> None:
        res = self.current_result
        for child in self.table_scroll.winfo_children():
            child.destroy()

        headers = ["Player", "Initial (X, Y)", "Optimized (X, Y)", "Moved (m)", "Def Dist (Init -> Opt)"]
        for col, h in enumerate(headers):
            ctk.CTkLabel(
                self.table_scroll,
                text=h,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color="#38bdf8",
            ).grid(row=0, column=col, padx=8, pady=(4, 8), sticky="w")

        movements = compute_player_movements(res)
        for idx, row in enumerate(movements, start=1):
            bg = "#0f172a" if idx % 2 == 1 else "#1e293b"
            vals = [
                f"C{row['chaser_id']}",
                f"({row['init_x']:.2f}, {row['init_y']:.2f})",
                f"({row['opt_x']:.2f}, {row['opt_y']:.2f})",
                f"{row['moved_m']:.2f} m",
                f"{row['init_def_dist_m']:.2f} -> {row['opt_def_dist_m']:.2f} m",
            ]
            for col, text in enumerate(vals):
                lbl = ctk.CTkLabel(
                    self.table_scroll,
                    text=text,
                    fg_color=bg,
                    corner_radius=4,
                    font=ctk.CTkFont(family="Consolas", size=11),
                    text_color="#f8fafc" if col in (0, 3) else "#cbd5e1",
                )
                lbl.grid(row=idx, column=col, padx=4, pady=2, sticky="ew")

        report_text = generate_strategy_report(res, self.court, self.fitness_config)
        self.strategy_textbox.configure(state="normal")
        self.strategy_textbox.delete("1.0", "end")
        self.strategy_textbox.insert("1.0", report_text)
        self.strategy_textbox.configure(state="disabled")

    def _export_outputs(self) -> None:
        if self.current_result is None:
            return
        out_dir = "outputs"
        os.makedirs(out_dir, exist_ok=True)
        court_path = os.path.join(out_dir, "pro_court_comparison.png")
        analytics_path = os.path.join(out_dir, "pro_analytics_suite.png")
        report_path = os.path.join(out_dir, "strategy_analysis_report.txt")

        self.fig_court.savefig(court_path, dpi=160, bbox_inches="tight", facecolor=DARK_BG)
        self.fig_analytics.savefig(analytics_path, dpi=160, bbox_inches="tight", facecolor=DARK_BG)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(generate_strategy_report(self.current_result, self.court, self.fitness_config))

        messagebox.showinfo(
            "Export Successful",
            f"Saved pro visuals & report to '{out_dir}/':\n"
            f"- pro_court_comparison.png\n- pro_analytics_suite.png\n- strategy_analysis_report.txt",
        )


def launch_desktop_app() -> None:
    """Launch the CustomTkinter Kho-Kho Strategic AI desktop application."""
    app = KhoKhoAnalyticsApp()
    app.mainloop()


if __name__ == "__main__":
    launch_desktop_app()
