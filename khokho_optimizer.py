"""
Balanced Kho-Kho Strategic Positioning Optimizer (Goldilocks Edition)
---------------------------------------------------------------------
A clean, modern dark-theme desktop application that balances professional
visual presentation with simple, easy-to-explain code:
  - 4 essential GA controls (Population, Generations, Mutation, Crossover + Selection)
  - 4 clear KPI cards (Initial Fitness, Optimized Fitness, Escape Space, Move Distance)
  - Side-by-side dark-turf Initial vs. Optimized Courts (with Escape Space & Distances)
  - Fitness Evolution curve + Before/After Comparison bar chart
"""

import tkinter as tk
from tkinter import messagebox
import numpy as np
import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.patches as patches

from court_model import CourtConfig
from position_generator import generate_defender_positions
from fitness import FitnessConfig
from genetic_algorithm import GAConfig, GAResult, run_genetic_algorithm


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

BG_MAIN = "#0b1120"
BG_PANEL = "#111827"
BG_CARD = "#0f172a"
TURF_DARK = "#0f3d26"
TURF_LIGHT = "#144d30"


class BalancedKhoKhoApp(ctk.CTk):
    """Clean, single-screen dark sports analytics UI for the Kho-Kho GA."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Kho-Kho Strategic Positioning Optimizer (Genetic Algorithm)")
        self.geometry("1360x820")
        self.minsize(1100, 680)
        self.configure(fg_color=BG_MAIN)

        self.court = CourtConfig()
        self.fitness_cfg = FitnessConfig()
        self.result: GAResult = None

        # 4 core GA parameters
        self.var_pop = tk.IntVar(value=50)
        self.var_gen = tk.IntVar(value=100)
        self.var_mut = tk.DoubleVar(value=0.15)
        self.var_cx = tk.DoubleVar(value=0.80)
        self.var_sel = tk.StringVar(value="Tournament")

        self._build_ui()
        self.run_optimization()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---- Left Sidebar ----
        sidebar = ctk.CTkFrame(self, width=275, corner_radius=0, fg_color=BG_PANEL)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        ctk.CTkLabel(
            sidebar,
            text="KHO-KHO GA STUDIO",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#38bdf8",
        ).pack(anchor="w", padx=18, pady=(18, 2))

        ctk.CTkLabel(
            sidebar,
            text="2D Field Positioning Optimizer",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        ).pack(anchor="w", padx=18, pady=(0, 16))

        self.lbl_pop = self._add_slider(sidebar, "Population Size", self.var_pop, 10, 120, 22, lambda v: f"{int(v)}")
        self.lbl_gen = self._add_slider(sidebar, "Generations", self.var_gen, 20, 200, 18, lambda v: f"{int(v)}")
        self.lbl_mut = self._add_slider(sidebar, "Mutation Rate", self.var_mut, 0.05, 0.40, 35, lambda v: f"{v:.2f}")
        self.lbl_cx = self._add_slider(sidebar, "Crossover Rate", self.var_cx, 0.50, 1.00, 10, lambda v: f"{v:.2f}")

        ctk.CTkLabel(sidebar, text="Selection Method", font=ctk.CTkFont(size=12), text_color="#cbd5e1").pack(
            anchor="w", padx=18, pady=(10, 4)
        )
        ctk.CTkSegmentedButton(
            sidebar,
            values=["Tournament", "Roulette"],
            variable=self.var_sel,
            selected_color="#0284c7",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(fill="x", padx=18, pady=(0, 18))

        ctk.CTkButton(
            sidebar,
            text="Run Optimization",
            height=40,
            fg_color="#10b981",
            hover_color="#059669",
            text_color="#042f2e",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.run_optimization,
        ).pack(fill="x", padx=18, pady=(0, 8))

        ctk.CTkButton(
            sidebar,
            text="Reset Defaults",
            height=34,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.reset_defaults,
        ).pack(fill="x", padx=18, pady=(0, 14))

        self.lbl_status = ctk.CTkLabel(
            sidebar, text="Ready", font=ctk.CTkFont(size=12), text_color="#10b981", justify="left", wraplength=235
        )
        self.lbl_status.pack(anchor="w", padx=18, pady=4)

        # ---- Right Main Area ----
        main = ctk.CTkFrame(self, fg_color=BG_MAIN)
        main.grid(row=0, column=1, sticky="nsew", padx=14, pady=12)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        # 4 KPI Cards Row
        kpi_row = ctk.CTkFrame(main, fg_color="transparent")
        kpi_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        kpi_row.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.kpis = {}
        specs = [
            ("init", "INITIAL FITNESS", "-", "Generation 0 Best", "#94a3b8"),
            ("opt", "OPTIMIZED FITNESS", "-", "Final Best Score", "#38bdf8"),
            ("esc", "DEFENDER ESCAPE SPACE", "-", "Safe Court Area", "#fb7185"),
            ("dist", "CHASER MOVE DISTANCE", "-", "Avg Pursuit & Assign", "#fbbf24"),
        ]
        for col, (key, title, val, sub, color) in enumerate(specs):
            card = ctk.CTkFrame(kpi_row, fg_color=BG_PANEL, corner_radius=10, border_width=1, border_color="#1e293b")
            card.grid(row=0, column=col, padx=5, sticky="nsew")
            ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#64748b").pack(
                anchor="w", padx=12, pady=(8, 2)
            )
            v_lbl = ctk.CTkLabel(card, text=val, font=ctk.CTkFont(size=20, weight="bold"), text_color=color)
            v_lbl.pack(anchor="w", padx=12)
            s_lbl = ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=11), text_color="#94a3b8")
            s_lbl.pack(anchor="w", padx=12, pady=(0, 8))
            self.kpis[key] = (v_lbl, s_lbl)

        # Embedded Matplotlib Figure (Courts + Charts)
        chart_frame = ctk.CTkFrame(main, fg_color=BG_PANEL, corner_radius=12, border_width=1, border_color="#1e293b")
        chart_frame.grid(row=1, column=0, sticky="nsew")
        chart_frame.grid_rowconfigure(0, weight=1)
        chart_frame.grid_columnconfigure(0, weight=1)

        self.fig = Figure(figsize=(11, 6.8), dpi=100, facecolor=BG_MAIN)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

    def _add_slider(self, parent, title, var, mn, mx, steps, fmt):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(6, 0))
        ctk.CTkLabel(row, text=title, font=ctk.CTkFont(size=12), text_color="#cbd5e1").pack(side="left")
        lbl = ctk.CTkLabel(row, text=fmt(var.get()), font=ctk.CTkFont(size=12, weight="bold"), text_color="#38bdf8")
        lbl.pack(side="right")

        def on_change(val):
            v = int(round(val)) if isinstance(var, tk.IntVar) else round(float(val), 2)
            var.set(v)
            lbl.configure(text=fmt(v))

        ctk.CTkSlider(
            parent, from_=mn, to=mx, number_of_steps=steps, variable=var, command=on_change,
            progress_color="#0284c7", button_color="#38bdf8"
        ).pack(fill="x", padx=18, pady=(2, 4))
        return lbl

    def reset_defaults(self) -> None:
        self.var_pop.set(50)
        self.var_gen.set(100)
        self.var_mut.set(0.15)
        self.var_cx.set(0.80)
        self.var_sel.set("Tournament")
        self.lbl_pop.configure(text="50")
        self.lbl_gen.configure(text="100")
        self.lbl_mut.configure(text="0.15")
        self.lbl_cx.configure(text="0.80")
        self.run_optimization()

    def run_optimization(self) -> None:
        try:
            ga_cfg = GAConfig(
                population_size=int(self.var_pop.get()),
                num_generations=int(self.var_gen.get()),
                mutation_rate=float(self.var_mut.get()),
                crossover_rate=float(self.var_cx.get()),
                selection_method=self.var_sel.get().lower(),
                random_seed=42,
            )
            defenders = generate_defender_positions(3, self.court, use_default_scenario=True)
            self.result = run_genetic_algorithm(
                defenders=defenders,
                num_chasers=9,
                court=self.court,
                ga_config=ga_cfg,
                fitness_config=self.fitness_cfg,
            )
            self._update_display()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _update_display(self) -> None:
        res = self.result
        im, fm = res.initial_metrics, res.final_metrics
        gain = fm["fitness_score"] - im["fitness_score"]
        pct = (gain / abs(im["fitness_score"])) * 100.0

        self.kpis["init"][0].configure(text=f"{im['fitness_score']:.2f}")
        self.kpis["opt"][0].configure(text=f"{fm['fitness_score']:.2f} ({pct:+.1f}%)")
        self.kpis["opt"][1].configure(text=f"{gain:+.2f} pts in {res.generations_completed} gens")

        self.kpis["esc"][0].configure(text=f"{fm['escape_space_ratio']*100:.1f}%")
        self.kpis["esc"][1].configure(
            text=f"Down from {im['escape_space_ratio']*100:.1f}% ({fm['escape_space_area_m2'] - im['escape_space_area_m2']:+.1f} m²)"
        )

        self.kpis["dist"][0].configure(text=f"{fm['chaser_movement_distance_m']:.2f} m")
        self.kpis["dist"][1].configure(text=f"Down from {im['chaser_movement_distance_m']:.2f} m")
        self.lbl_status.configure(
            text=f"Done ({res.generations_completed} gens)\nMin spacing: {fm['min_inter_chaser_dist_m']:.2f} m | Penalty: {fm['physical_penalty']:.2f}"
        )

        self._draw_dashboard_plots()

    def _draw_court(self, ax, chasers, defenders, title) -> None:
        ax.set_facecolor(BG_MAIN)
        stripes = np.linspace(0, self.court.length, 10)
        for i in range(9):
            ax.add_patch(
                patches.Rectangle((stripes[i], 0), stripes[i + 1] - stripes[i], self.court.width,
                                  fc=TURF_DARK if i % 2 == 0 else TURF_LIGHT, lw=0, zorder=0)
            )

        # Red Escape Space Shading
        xs = np.arange(0.25, self.court.length, 0.5)
        ys = np.arange(0.25, self.court.width, 0.5)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack((gx.ravel(), gy.ravel()))
        d_c = np.min(np.linalg.norm(grid[:, None, :] - chasers[None, :, :], axis=2), axis=1)
        d_d = np.min(np.linalg.norm(grid[:, None, :] - defenders[None, :, :], axis=2), axis=1)
        esc = (d_d < d_c).astype(float).reshape(gx.shape)
        ax.contourf(gx, gy, esc, levels=[0.5, 1.5], colors=["#f43f5e"], alpha=0.25, zorder=1)

        # Court Border, Central Lane & Poles
        ax.add_patch(patches.Rectangle((0, 0), self.court.length, self.court.width, fc="none", ec="#e2e8f0", lw=1.8, zorder=2))
        ax.add_patch(patches.Rectangle((2.5, 7.7), 22.0, 0.6, fc="#22c55e22", ec="#bbf7d0aa", lw=1.0, zorder=2))
        for px, py in self.court.poles:
            ax.scatter([px], [py], s=95, c="#f8fafc", marker="s", edgecolors="#0f172a", zorder=4)

        # Nearest Chaser -> Defender Distance Lines
        c_to_d = np.linalg.norm(chasers[:, None, :] - defenders[None, :, :], axis=2)
        for k, (dx, dy) in enumerate(defenders):
            ni = int(np.argmin(c_to_d[:, k]))
            cx, cy = chasers[ni]
            ax.plot([dx, cx], [dy, cy], color="#fde047", ls="--", lw=1.2, zorder=3)

        # Players
        ax.scatter(chasers[:, 0], chasers[:, 1], s=170, c="#2563eb", edgecolors="white", lw=1.5, zorder=5, label="Chasers (9)")
        for i, (cx, cy) in enumerate(chasers, start=1):
            ax.text(cx, cy, f"{i}", color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)

        ax.scatter(defenders[:, 0], defenders[:, 1], s=190, c="#f43f5e", marker="^", edgecolors="white", lw=1.5, zorder=7, label="Defenders (3)")
        for i, (dx, dy) in enumerate(defenders, start=1):
            ax.text(dx, dy - 1.05, f"D{i}", color="#ffe4e6", fontsize=8, fontweight="bold", ha="center", zorder=8)

        ax.set_xlim(-0.5, self.court.length + 0.5)
        ax.set_ylim(-0.6, self.court.width + 0.6)
        ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=6)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.legend(loc="upper right", fontsize=7.5, facecolor=BG_CARD, edgecolor="#334155", labelcolor="#f8fafc")

    def _draw_dashboard_plots(self) -> None:
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.22)
        ax_init = self.fig.add_subplot(gs[0, 0])
        ax_opt = self.fig.add_subplot(gs[0, 1])
        ax_conv = self.fig.add_subplot(gs[1, 0])
        ax_bar = self.fig.add_subplot(gs[1, 1])

        res = self.result
        im, fm = res.initial_metrics, res.final_metrics

        self._draw_court(
            ax_init, res.initial_chasers, res.defenders,
            f"Initial Arrangement | Fit: {im['fitness_score']:.2f} | Escape: {im['escape_space_ratio']*100:.1f}%"
        )
        self._draw_court(
            ax_opt, res.optimized_chasers, res.defenders,
            f"Optimized Arrangement | Fit: {fm['fitness_score']:.2f} | Escape: {fm['escape_space_ratio']*100:.1f}%"
        )

        # Fitness Curve
        ax_conv.set_facecolor(BG_CARD)
        gens = np.arange(len(res.best_fitness_history))
        ax_conv.plot(gens, res.best_fitness_history, color="#38bdf8", lw=2.2, label="Best Fitness")
        ax_conv.plot(gens, res.avg_fitness_history, color="#10b981", ls="--", lw=1.6, label="Avg Fitness")
        ax_conv.set_title("Fitness Score vs. Generations", color="#f8fafc", fontsize=10, fontweight="bold")
        ax_conv.set_xlabel("Generation", color="#94a3b8", fontsize=8.5)
        ax_conv.set_ylabel("Fitness", color="#94a3b8", fontsize=8.5)
        ax_conv.tick_params(colors="#94a3b8", labelsize=8)
        ax_conv.grid(True, ls=":", color="#334155")
        ax_conv.legend(loc="lower right", fontsize=8, facecolor=BG_MAIN, edgecolor="#334155", labelcolor="#f8fafc")

        # Initial vs Optimized Comparison Bar Chart
        ax_bar.set_facecolor(BG_CARD)
        labels = ["Escape Space (%)", "Move Dist (m)", "Pursuit Dist (m)"]
        v_init = [im["escape_space_ratio"] * 100, im["chaser_movement_distance_m"], im["avg_pursuit_distance_m"]]
        v_opt = [fm["escape_space_ratio"] * 100, fm["chaser_movement_distance_m"], fm["avg_pursuit_distance_m"]]
        x = np.arange(len(labels))
        b1 = ax_bar.bar(x - 0.17, v_init, width=0.34, color="#64748b", label="Initial")
        b2 = ax_bar.bar(x + 0.17, v_opt, width=0.34, color="#38bdf8", label="Optimized")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, color="#cbd5e1", fontsize=8.5)
        ax_bar.set_ylim(0, max(max(v_init), max(v_opt), 1) * 1.28)
        ax_bar.set_title("Before vs. After Optimization Metrics", color="#f8fafc", fontsize=10, fontweight="bold")
        ax_bar.tick_params(colors="#94a3b8", labelsize=8)
        ax_bar.grid(axis="y", ls=":", color="#334155")
        ax_bar.legend(loc="upper right", fontsize=8, facecolor=BG_MAIN, edgecolor="#334155", labelcolor="#f8fafc")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}",
                        ha="center", va="bottom", color="#f8fafc", fontsize=7.5, fontweight="bold")

        self.fig.subplots_adjust(left=0.05, right=0.98, top=0.94, bottom=0.09)
        self.canvas.draw_idle()


def launch_balanced_app() -> None:
    """Launch the balanced Kho-Kho GA desktop application."""
    app = BalancedKhoKhoApp()
    app.mainloop()


if __name__ == "__main__":
    launch_balanced_app()
