(() => {
  const state = {
    data: null,
    selection: "tournament",
    abortCtrl: null,
    hoverTargets: { init: [], opt: [] },
  };

  const els = {
    pop: document.getElementById("inp-pop"),
    gen: document.getElementById("inp-gen"),
    mut: document.getElementById("inp-mut"),
    cx: document.getElementById("inp-cx"),
    seed: document.getElementById("inp-seed"),
    scenario: document.getElementById("inp-scenario"),
    valPop: document.getElementById("val-pop"),
    valGen: document.getElementById("val-gen"),
    valMut: document.getElementById("val-mut"),
    valCx: document.getElementById("val-cx"),
    btnRun: document.getElementById("btn-run"),
    btnStop: document.getElementById("btn-stop"),
    btnReset: document.getElementById("btn-reset"),
    progressFill: document.getElementById("progress-fill"),
    statusText: document.getElementById("status-text"),
    tglHeatmap: document.getElementById("tgl-heatmap"),
    tglEscape: document.getElementById("tgl-escape"),
    tglZones: document.getElementById("tgl-zones"),
    tglVectors: document.getElementById("tgl-vectors"),
    tglDistances: document.getElementById("tgl-distances"),
    canvasInit: document.getElementById("canvas-init-court"),
    canvasOpt: document.getElementById("canvas-opt-court"),
    tooltip: document.getElementById("court-tooltip"),
  };

  // Navigation switching
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".view-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const viewId = `view-${btn.dataset.view}`;
      document.getElementById(viewId).classList.add("active");
      requestAnimationFrame(() => renderActiveCharts());
    });
  });

  // Parameter readouts
  els.pop.addEventListener("input", () => (els.valPop.textContent = els.pop.value));
  els.gen.addEventListener("input", () => (els.valGen.textContent = els.gen.value));
  els.mut.addEventListener("input", () => (els.valMut.textContent = Number(els.mut.value).toFixed(2)));
  els.cx.addEventListener("input", () => (els.valCx.textContent = Number(els.cx.value).toFixed(2)));

  document.querySelectorAll("#seg-selection .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#seg-selection .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selection = btn.dataset.val;
    });
  });

  // Layer toggles redraw instantly without hitting API
  [els.tglHeatmap, els.tglEscape, els.tglZones, els.tglVectors, els.tglDistances].forEach((cb) => {
    cb.addEventListener("change", () => renderCourts());
  });

  els.btnRun.addEventListener("click", () => runOptimization());
  els.btnStop.addEventListener("click", () => {
    if (state.abortCtrl) {
      state.abortCtrl.abort();
      els.statusText.textContent = "Optimization request cancelled.";
      els.statusText.style.color = "#fbbf24";
    }
  });
  els.btnReset.addEventListener("click", () => {
    els.pop.value = 50;
    els.gen.value = 100;
    els.mut.value = 0.15;
    els.cx.value = 0.80;
    els.seed.value = "42";
    els.scenario.value = "default";
    state.selection = "tournament";
    document.querySelectorAll("#seg-selection .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.val === "tournament");
    });
    els.valPop.textContent = "50";
    els.valGen.textContent = "100";
    els.valMut.textContent = "0.15";
    els.valCx.textContent = "0.80";
    runOptimization();
  });

  document.getElementById("btn-export-png").addEventListener("click", () => {
    if (!state.data) return;
    const link = document.createElement("a");
    link.download = "khokho_optimized_court.png";
    link.href = els.canvasOpt.toDataURL("image/png");
    link.click();
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    if (!state.data) return;
    const blob = new Blob([JSON.stringify(state.data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.download = "khokho_ga_results.json";
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  });

  async function runOptimization() {
    if (state.abortCtrl) state.abortCtrl.abort();
    state.abortCtrl = new AbortController();

    els.btnRun.disabled = true;
    els.btnStop.disabled = false;
    els.progressFill.style.width = "38%";
    els.statusText.textContent = "Running Genetic Algorithm on Python API...";
    els.statusText.style.color = "#38bdf8";

    const payload = {
      population_size: Number(els.pop.value),
      num_generations: Number(els.gen.value),
      mutation_rate: Number(els.mut.value),
      crossover_rate: Number(els.cx.value),
      selection_method: state.selection,
      seed: els.seed.value.trim() === "" ? null : Number(els.seed.value),
      random_defenders: els.scenario.value === "random",
    };

    try {
      const resp = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortCtrl.signal,
      });
      const json = await resp.json();
      if (!resp.ok || json.status !== "ok") {
        throw new Error(json.message || "Optimization failed");
      }
      state.data = json;
      els.progressFill.style.width = "100%";
      els.statusText.textContent = json.converged_early
        ? `Converged early at Gen ${json.generations_completed}`
        : `Completed ${json.generations_completed} generations`;
      els.statusText.style.color = "#10b981";
      updateAllUI();
    } catch (err) {
      if (err.name !== "AbortError") {
        els.progressFill.style.width = "0%";
        els.statusText.textContent = `Error: ${err.message}`;
        els.statusText.style.color = "#fb7185";
      }
    } finally {
      els.btnRun.disabled = false;
      els.btnStop.disabled = true;
      state.abortCtrl = null;
    }
  }

  function updateAllUI() {
    if (!state.data) return;
    updateKPIs();
    renderCourts();
    renderActiveCharts();
    renderStrategyView();
  }

  function updateKPIs() {
    const d = state.data;
    const im = d.initial_metrics;
    const fm = d.final_metrics;
    const deltaF = fm.fitness_score - im.fitness_score;
    const pctF = im.fitness_score !== 0 ? (deltaF / Math.abs(im.fitness_score)) * 100 : 0;

    document.getElementById("kpi-init-fit").textContent = im.fitness_score.toFixed(2);
    document.getElementById("kpi-opt-fit").textContent = fm.fitness_score.toFixed(2);
    document.getElementById("kpi-gain").textContent = `${pctF >= 0 ? "+" : ""}${pctF.toFixed(2)}%`;
    document.getElementById("kpi-gain-sub").textContent = `${deltaF >= 0 ? "+" : ""}${deltaF.toFixed(2)} fitness pts`;

    const escInit = im.escape_space_ratio * 100;
    const escOpt = fm.escape_space_ratio * 100;
    const areaDelta = fm.escape_space_area_m2 - im.escape_space_area_m2;
    document.getElementById("kpi-escape").textContent = `${escOpt.toFixed(2)}%`;
    document.getElementById("kpi-escape-sub").textContent = `From ${escInit.toFixed(1)}% (${areaDelta >= 0 ? "+" : ""}${areaDelta.toFixed(1)} m²)`;

    const dInit = im.chaser_movement_distance_m;
    const dOpt = fm.chaser_movement_distance_m;
    const dDelta = dOpt - dInit;
    document.getElementById("kpi-move").textContent = `${dOpt.toFixed(2)} m`;
    document.getElementById("kpi-move-sub").textContent = `From ${dInit.toFixed(2)} m (${dDelta >= 0 ? "+" : ""}${dDelta.toFixed(2)} m)`;

    document.getElementById("kpi-gens").textContent = `${d.generations_completed}/${d.config.num_generations}`;
    document.getElementById("kpi-gens-sub").textContent = d.converged_early ? "Early Converged" : "Full Run";

    document.getElementById("kpi-best").textContent = `${(fm.coverage_ratio * 100).toFixed(1)}% Cov`;
    document.getElementById("kpi-best-sub").textContent = `MinSp ${fm.min_inter_chaser_dist_m.toFixed(2)}m | Pen ${fm.physical_penalty.toFixed(2)}`;

    document.getElementById("init-court-sub").textContent =
      `Fitness: ${im.fitness_score.toFixed(2)} | Escape: ${escInit.toFixed(1)}% (${im.escape_space_area_m2.toFixed(1)} m²) | Move: ${dInit.toFixed(2)} m`;
    document.getElementById("opt-court-title").textContent = `GA-OPTIMIZED ARRANGEMENT (Gen ${d.generations_completed})`;
    document.getElementById("opt-court-sub").textContent =
      `Fitness: ${fm.fitness_score.toFixed(2)} | Escape: ${escOpt.toFixed(1)}% (${fm.escape_space_area_m2.toFixed(1)} m²) | Move: ${dOpt.toFixed(2)} m`;
  }

  function setupHiDPICanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function renderCourts() {
    if (!state.data) return;
    state.hoverTargets.init = drawSingleCourt(els.canvasInit, {
      chasers: state.data.initial_chasers,
      heat: state.data.layers.init_heat,
      escape: state.data.layers.init_escape,
      showVectors: false,
    });
    state.hoverTargets.opt = drawSingleCourt(els.canvasOpt, {
      chasers: state.data.optimized_chasers,
      heat: state.data.layers.opt_heat,
      escape: state.data.layers.opt_escape,
      showVectors: els.tglVectors.checked,
      initialChasers: state.data.initial_chasers,
    });
  }

  function drawSingleCourt(canvas, opts) {
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const d = state.data;
    const c = d.court;
    const pad = { l: 28, r: 16, t: 16, b: 26 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;
    const scale = Math.min(cw / c.length, ch / c.width);
    const ox = pad.l + (cw - c.length * scale) / 2;
    const oy = pad.t + (ch - c.width * scale) / 2;

    const toPx = (x, y) => [ox + x * scale, oy + (c.width - y) * scale];

    // Background
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    // Mowed turf stripes
    const stripes = 9;
    const sw = (c.length / stripes) * scale;
    for (let i = 0; i < stripes; i++) {
      ctx.fillStyle = i % 2 === 0 ? "#0f3d26" : "#144d30";
      ctx.fillRect(ox + i * sw, oy, sw + 0.6, c.width * scale);
    }

    // Free zones tint
    ctx.fillStyle = "rgba(22, 101, 52, 0.30)";
    ctx.fillRect(ox, oy, c.free_zone_width * scale, c.width * scale);
    ctx.fillRect(ox + (c.length - c.free_zone_width) * scale, oy, c.free_zone_width * scale, c.width * scale);

    // Grid layers: Heatmap & Escape space
    const nx = d.layers.nx;
    const ny = d.layers.ny;
    const cellW = (c.length / nx) * scale;
    const cellH = (c.width / ny) * scale;

    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const idx = iy * nx + ix;
        const px = ox + ix * cellW;
        const py = oy + (ny - 1 - iy) * cellH;
        if (els.tglHeatmap.checked) {
          const val = opts.heat[idx];
          if (val > 0.05) {
            ctx.fillStyle = `rgba(56, 189, 248, ${(val * 0.34).toFixed(3)})`;
            ctx.fillRect(px, py, cellW + 0.5, cellH + 0.5);
          }
        }
        if (els.tglEscape.checked && opts.escape[idx] === 1) {
          ctx.fillStyle = "rgba(244, 63, 94, 0.28)";
          ctx.fillRect(px, py, cellW + 0.5, cellH + 0.5);
        }
      }
    }

    // Cross lanes
    ctx.save();
    ctx.strokeStyle = "rgba(220, 252, 231, 0.25)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    const xStart = c.free_zone_width + 2.2;
    const xEnd = c.length - c.free_zone_width - 2.2;
    for (let i = 0; i < c.num_cross_lanes; i++) {
      const lx = xStart + (i / (c.num_cross_lanes - 1)) * (xEnd - xStart);
      const [px, py1] = toPx(lx, 0);
      const [, py2] = toPx(lx, c.width);
      ctx.beginPath();
      ctx.moveTo(px, py1);
      ctx.lineTo(px, py2);
      ctx.stroke();
    }
    ctx.restore();

    // Central lane
    const [clx1, cly1] = toPx(c.free_zone_width, c.width / 2 + c.central_lane_width / 2);
    ctx.fillStyle = "rgba(34, 197, 94, 0.16)";
    ctx.strokeStyle = "rgba(187, 247, 208, 0.7)";
    ctx.lineWidth = 1.2;
    ctx.fillRect(clx1, cly1, (c.length - 2 * c.free_zone_width) * scale, c.central_lane_width * scale);
    ctx.strokeRect(clx1, cly1, (c.length - 2 * c.free_zone_width) * scale, c.central_lane_width * scale);

    // Outer chalk boundary
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, c.length * scale, c.width * scale);

    // Axis ticks
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px Consolas, monospace";
    ctx.textAlign = "center";
    [0, 5, 10, 15, 20, 25, 27].forEach((xv) => {
      const [px] = toPx(xv, 0);
      ctx.fillText(`${xv}m`, px, oy + c.width * scale + 15);
    });
    ctx.textAlign = "right";
    [0, 4, 8, 12, 16].forEach((yv) => {
      const [, py] = toPx(0, yv);
      ctx.fillText(`${yv}`, ox - 5, py + 3);
    });

    // Poles
    c.poles.forEach(([pxm, pym]) => {
      const [px, py] = toPx(pxm, pym);
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = "#0f172a";
      ctx.fillRect(px - 5, py - 5, 10, 10);
      ctx.strokeRect(px - 5, py - 5, 10, 10);
    });

    // Coverage zones
    if (els.tglZones.checked) {
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      opts.chasers.forEach(([cxm, cym]) => {
        const [px, py] = toPx(cxm, cym);
        ctx.beginPath();
        ctx.arc(px, py, c.reach_radius * scale, 0, Math.PI * 2);
        ctx.stroke();
      });
      ctx.restore();
    }

    // Movement vectors
    if (opts.showVectors && opts.initialChasers) {
      ctx.save();
      opts.chasers.forEach(([x1m, y1m], i) => {
        const [x0m, y0m] = opts.initialChasers[i];
        const moved = Math.hypot(x1m - x0m, y1m - y0m);
        if (moved < 0.25) return;
        const [x0, y0] = toPx(x0m, y0m);
        const [x1, y1] = toPx(x1m, y1m);
        ctx.beginPath();
        ctx.arc(x0, y0, 4.5, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.75)";
        ctx.lineWidth = 1.4;
        ctx.stroke();

        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.setLineDash([]);

        const ang = Math.atan2(y1 - y0, x1 - x0);
        const hx = x1 - Math.cos(ang) * 9;
        const hy = y1 - Math.sin(ang) * 9;
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.moveTo(hx, hy);
        ctx.lineTo(hx - Math.cos(ang - 0.5) * 6, hy - Math.sin(ang - 0.5) * 6);
        ctx.lineTo(hx - Math.cos(ang + 0.5) * 6, hy - Math.sin(ang + 0.5) * 6);
        ctx.closePath();
        ctx.fill();
      });
      ctx.restore();
    }

    // Distance connectors & pills
    if (els.tglDistances.checked) {
      d.defenders.forEach(([dxm, dym]) => {
        let bestIdx = 0;
        let bestDist = Infinity;
        opts.chasers.forEach(([cxm, cym], idx) => {
          const dist = Math.hypot(cxm - dxm, cym - dym);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = idx;
          }
        });
        const [cxm, cym] = opts.chasers[bestIdx];
        const [dx, dy] = toPx(dxm, dym);
        const [cx, cy] = toPx(cxm, cym);

        ctx.save();
        ctx.strokeStyle = "rgba(253, 224, 71, 0.9)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 3, 2, 3]);
        ctx.beginPath();
        ctx.moveTo(dx, dy);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.restore();

        const vx = cx - dx;
        const vy = cy - dy;
        const n = Math.hypot(vx, vy) || 1;
        const mx = (dx + cx) / 2 + (-vy / n) * 12;
        const my = (dy + cy) / 2 + (vx / n) * 12;
        const label = `${bestDist.toFixed(2)}m`;
        ctx.font = "bold 9.5px Consolas, monospace";
        const tw = ctx.measureText(label).width + 8;
        ctx.fillStyle = "#fde047";
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1;
        roundRect(ctx, mx - tw / 2, my - 7.5, tw, 15, 4, true, true);
        ctx.fillStyle = "#0f172a";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, mx, my);
      });
    }

    const targets = [];

    // Chaser markers
    opts.chasers.forEach(([cxm, cym], idx) => {
      const [px, py] = toPx(cxm, cym);
      ctx.beginPath();
      ctx.arc(px, py, 9.5, 0, Math.PI * 2);
      ctx.fillStyle = "#2563eb";
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = "#f8fafc";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 10px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${idx + 1}`, px, py + 0.5);

      const coord = `(${cxm.toFixed(1)},${cym.toFixed(1)})`;
      ctx.font = "9px Consolas, monospace";
      const cw2 = ctx.measureText(coord).width + 6;
      ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
      roundRect(ctx, px - cw2 / 2, py - 24, cw2, 13, 3, true, false);
      ctx.fillStyle = "#e0f2fe";
      ctx.fillText(coord, px, py - 17.5);

      targets.push({
        px,
        py,
        r: 13,
        info: `Chaser C${idx + 1}: (${cxm.toFixed(2)}, ${cym.toFixed(2)}) m`,
      });
    });

    // Defender markers
    d.defenders.forEach(([dxm, dym], idx) => {
      const [px, py] = toPx(dxm, dym);
      ctx.beginPath();
      ctx.moveTo(px, py - 11);
      ctx.lineTo(px + 10.5, py + 8);
      ctx.lineTo(px - 10.5, py + 8);
      ctx.closePath();
      ctx.fillStyle = "#f43f5e";
      ctx.fill();
      ctx.lineWidth = 1.8;
      ctx.strokeStyle = "#f8fafc";
      ctx.stroke();

      const tag = `D${idx + 1} (${dxm.toFixed(1)},${dym.toFixed(1)})`;
      ctx.font = "bold 9.5px Consolas, monospace";
      const tw2 = ctx.measureText(tag).width + 8;
      ctx.fillStyle = "rgba(136, 19, 55, 0.92)";
      ctx.strokeStyle = "rgba(253, 164, 175, 0.85)";
      ctx.lineWidth = 0.8;
      roundRect(ctx, px - tw2 / 2, py + 11, tw2, 14, 4, true, true);
      ctx.fillStyle = "#ffe4e6";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, px, py + 18);

      targets.push({
        px,
        py,
        r: 14,
        info: `Defender D${idx + 1}: (${dxm.toFixed(2)}, ${dym.toFixed(2)}) m`,
      });
    });

    return targets;
  }

  function roundRect(ctx, x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
    if (fill) ctx.fill();
    if (stroke) ctx.stroke();
  }

  // Interactive hover tooltips on both courts
  [
    { el: els.canvasInit, key: "init" },
    { el: els.canvasOpt, key: "opt" },
  ].forEach(({ el, key }) => {
    el.addEventListener("mousemove", (e) => {
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = (state.hoverTargets[key] || []).find(
        (t) => Math.hypot(t.px - mx, t.py - my) <= t.r
      );
      if (hit) {
        els.tooltip.textContent = hit.info;
        els.tooltip.style.left = `${e.clientX + 12}px`;
        els.tooltip.style.top = `${e.clientY + 12}px`;
        els.tooltip.classList.remove("hidden");
      } else {
        els.tooltip.classList.add("hidden");
      }
    });
    el.addEventListener("mouseleave", () => els.tooltip.classList.add("hidden"));
  });

  function renderActiveCharts() {
    if (!state.data) return;
    if (!document.getElementById("view-analytics").classList.contains("active")) return;
    drawConvergenceChart();
    drawDisplacementChart();
    drawEscapeChart();
    drawDistanceChart();
  }

  function drawConvergenceChart() {
    const canvas = document.getElementById("chart-convergence");
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const best = state.data.best_fitness_history;
    const avg = state.data.avg_fitness_history;
    const pad = { l: 46, r: 16, t: 18, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    const allVals = best.concat(avg);
    const minY = Math.floor(Math.min(...allVals) - 2);
    const maxY = Math.ceil(Math.max(...allVals) + 1.5);
    const xPos = (i) => pad.l + (i / Math.max(best.length - 1, 1)) * pw;
    const yPos = (v) => pad.t + ph - ((v - minY) / Math.max(maxY - minY, 1)) * ph;

    // Grid
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10.5px Consolas, monospace";
    for (let t = 0; t <= 4; t++) {
      const val = minY + (t / 4) * (maxY - minY);
      const yy = yPos(val);
      ctx.beginPath();
      ctx.moveTo(pad.l, yy);
      ctx.lineTo(w - pad.r, yy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(val.toFixed(1), pad.l - 6, yy + 3);
    }

    // Shaded band
    ctx.beginPath();
    best.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    for (let i = avg.length - 1; i >= 0; i--) ctx.lineTo(xPos(i), yPos(avg[i]));
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fill();

    // Avg curve
    ctx.save();
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    avg.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();
    ctx.restore();

    // Best curve
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    best.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();

    // X ticks + Legend
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const gi = Math.round(f * (best.length - 1));
      ctx.fillText(`${gi}`, xPos(gi), h - 10);
    });
    drawLegend(ctx, w - 145, h - 68, [
      { color: "#38bdf8", label: "Best Fitness" },
      { color: "#10b981", label: "Avg Fitness" },
    ]);
  }

  function drawDisplacementChart() {
    const canvas = document.getElementById("chart-displacement");
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const items = state.data.movements;
    const labels = items.map((m) => `C${m.chaser_id}`);
    const vals = items.map((m) => m.moved_m);
    drawSimpleBarChart(ctx, w, h, labels, vals, "#fbbf24", "m");
  }

  function drawEscapeChart() {
    const canvas = document.getElementById("chart-escape");
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const im = state.data.initial_metrics;
    const fm = state.data.final_metrics;
    drawGroupedBarChart(
      ctx,
      w,
      h,
      ["Escape Space (%)", "Court Coverage (%)"],
      [im.escape_space_ratio * 100, im.coverage_ratio * 100],
      [fm.escape_space_ratio * 100, fm.coverage_ratio * 100],
      "#64748b",
      "#fb7185",
      "%",
      108
    );
  }

  function drawDistanceChart() {
    const canvas = document.getElementById("chart-distance");
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    const im = state.data.initial_metrics;
    const fm = state.data.final_metrics;
    const defs = state.data.defender_containment;
    const labels = ["Move Dist", "Avg Pursuit"].concat(defs.map((d) => `D${d.defender_id} Near`));
    const vInit = [im.chaser_movement_distance_m, im.avg_pursuit_distance_m].concat(
      defs.map((d) => d.init_nearest_dist_m)
    );
    const vOpt = [fm.chaser_movement_distance_m, fm.avg_pursuit_distance_m].concat(
      defs.map((d) => d.opt_nearest_dist_m)
    );
    drawGroupedBarChart(ctx, w, h, labels, vInit, vOpt, "#64748b", "#10b981", "m", null);
  }

  function drawSimpleBarChart(ctx, w, h, labels, values, color, unit) {
    const pad = { l: 42, r: 14, t: 20, b: 30 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    const maxV = Math.max(...values, 1) * 1.25;
    drawYGrid(ctx, pad, w, ph, maxV, unit);

    const step = pw / labels.length;
    const bw = step * 0.56;
    values.forEach((v, i) => {
      const x = pad.l + i * step + (step - bw) / 2;
      const bh = (v / maxV) * ph;
      const y = pad.t + ph - bh;
      ctx.fillStyle = color;
      ctx.fillRect(x, y, bw, bh);

      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 10px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText(`${v.toFixed(2)}${unit}`, x + bw / 2, y - 5);

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(labels[i], x + bw / 2, h - 10);
    });
  }

  function drawGroupedBarChart(ctx, w, h, labels, v1, v2, c1, c2, unit, fixedMax) {
    const pad = { l: 44, r: 14, t: 22, b: 32 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    const maxV = fixedMax || Math.max(...v1, ...v2, 1) * 1.28;
    drawYGrid(ctx, pad, w, ph, maxV, unit);

    const step = pw / labels.length;
    const bw = Math.min(step * 0.32, 42);
    labels.forEach((lbl, i) => {
      const cx = pad.l + i * step + step / 2;
      [
        { v: v1[i], x: cx - bw - 2, c: c1 },
        { v: v2[i], x: cx + 2, c: c2 },
      ].forEach((b) => {
        const bh = (b.v / maxV) * ph;
        const y = pad.t + ph - bh;
        ctx.fillStyle = b.c;
        ctx.fillRect(b.x, y, bw, bh);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 9.5px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`${b.v.toFixed(unit === "%" ? 1 : 2)}${unit}`, b.x + bw / 2, y - 5);
      });
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "10.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(lbl, cx, h - 10);
    });

    drawLegend(ctx, w - 120, 12, [
      { color: c1, label: "Initial" },
      { color: c2, label: "Optimized" },
    ]);
  }

  function drawYGrid(ctx, pad, w, ph, maxV, unit) {
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px Consolas, monospace";
    for (let t = 0; t <= 4; t++) {
      const v = (t / 4) * maxV;
      const y = pad.t + ph - (v / maxV) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${v.toFixed(unit === "%" ? 0 : 1)}`, pad.l - 6, y + 3);
    }
  }

  function drawLegend(ctx, x, y, items) {
    ctx.fillStyle = "rgba(11, 17, 32, 0.9)";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    roundRect(ctx, x, y, 108, items.length * 18 + 10, 6, true, true);
    items.forEach((it, idx) => {
      const yy = y + 14 + idx * 18;
      ctx.fillStyle = it.color;
      ctx.fillRect(x + 8, yy - 5, 10, 10);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "10.5px Segoe UI, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(it.label, x + 24, yy + 3);
    });
  }

  function renderStrategyView() {
    const d = state.data;
    const tbody = document.getElementById("movement-tbody");
    tbody.innerHTML = d.movements
      .map(
        (m) => `
        <tr>
          <td><strong>C${m.chaser_id}</strong></td>
          <td>(${m.init_x.toFixed(2)}, ${m.init_y.toFixed(2)})</td>
          <td>(${m.opt_x.toFixed(2)}, ${m.opt_y.toFixed(2)})</td>
          <td><strong class="text-gold">${m.moved_m.toFixed(2)} m</strong></td>
          <td>${m.init_def_dist_m.toFixed(2)} &rarr; ${m.opt_def_dist_m.toFixed(2)} m</td>
        </tr>`
      )
      .join("");

    const dec = d.fitness_decomposition;
    const fmt = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} pts`;
    document.getElementById("decomp-cards").innerHTML = `
      <div class="decomp-pill"><span>Escape Contrib</span><strong class="text-green">${fmt(dec.escape_contribution)}</strong></div>
      <div class="decomp-pill"><span>Distance Contrib</span><strong class="text-cyan">${fmt(dec.distance_contribution)}</strong></div>
      <div class="decomp-pill"><span>Coverage Contrib</span><strong class="text-gold">${fmt(dec.coverage_contribution)}</strong></div>
      <div class="decomp-pill"><span>Penalty Effect</span><strong class="text-emerald">${fmt(dec.penalty_contribution)}</strong></div>
    `;
    document.getElementById("strategy-report").textContent = d.strategy_report;
  }

  window.addEventListener("resize", () => {
    renderCourts();
    renderActiveCharts();
  });

  // Initial optimization on page load
  runOptimization();
})();
