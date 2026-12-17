(() => {
  const state = {
    data: null,
    selection: "tournament",
    hoverTargets: { init: [], opt: [] },
  };

  const els = {
    pop: document.getElementById("inp-pop"),
    gen: document.getElementById("inp-gen"),
    mut: document.getElementById("inp-mut"),
    cx: document.getElementById("inp-cx"),
    valPop: document.getElementById("val-pop"),
    valGen: document.getElementById("val-gen"),
    valMut: document.getElementById("val-mut"),
    valCx: document.getElementById("val-cx"),
    btnRun: document.getElementById("btn-run"),
    btnReset: document.getElementById("btn-reset"),
    statusText: document.getElementById("status-text"),
    canvasInit: document.getElementById("canvas-init-court"),
    canvasOpt: document.getElementById("canvas-opt-court"),
    tooltip: document.getElementById("court-tooltip"),
  };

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

  els.btnRun.addEventListener("click", () => runOptimization());
  els.btnReset.addEventListener("click", () => {
    els.pop.value = 50;
    els.gen.value = 100;
    els.mut.value = 0.15;
    els.cx.value = 0.80;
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

  async function runOptimization() {
    els.btnRun.disabled = true;
    els.statusText.textContent = "Running Genetic Algorithm...";
    els.statusText.style.color = "#38bdf8";

    const payload = {
      population_size: Number(els.pop.value),
      num_generations: Number(els.gen.value),
      mutation_rate: Number(els.mut.value),
      crossover_rate: Number(els.cx.value),
      selection_method: state.selection,
      seed: 42,
      random_defenders: false,
    };

    try {
      const resp = await fetch("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await resp.json();
      if (!resp.ok || json.status !== "ok") {
        throw new Error(json.message || "Optimization failed");
      }
      state.data = json;
      const fm = json.final_metrics;
      els.statusText.textContent =
        `Done (${json.generations_completed} gens) | Min spacing: ${fm.min_inter_chaser_dist_m.toFixed(2)} m | Penalty: ${fm.physical_penalty.toFixed(2)}`;
      els.statusText.style.color = "#10b981";
      renderAll();
    } catch (err) {
      els.statusText.textContent = `Error: ${err.message}`;
      els.statusText.style.color = "#fb7185";
    } finally {
      els.btnRun.disabled = false;
    }
  }

  function renderAll() {
    if (!state.data) return;
    updateKPIs();
    renderCourts();
    drawConvergenceChart();
    drawComparisonChart();
  }

  function updateKPIs() {
    const d = state.data;
    const im = d.initial_metrics;
    const fm = d.final_metrics;
    const gain = fm.fitness_score - im.fitness_score;
    const pct = im.fitness_score !== 0 ? (gain / Math.abs(im.fitness_score)) * 100 : 0;

    document.getElementById("kpi-init").textContent = im.fitness_score.toFixed(2);
    document.getElementById("kpi-opt").textContent = `${fm.fitness_score.toFixed(2)} (${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%)`;
    document.getElementById("kpi-opt-sub").textContent = `${gain >= 0 ? "+" : ""}${gain.toFixed(2)} pts in ${d.generations_completed} gens`;

    const escInit = im.escape_space_ratio * 100;
    const escOpt = fm.escape_space_ratio * 100;
    const areaDelta = fm.escape_space_area_m2 - im.escape_space_area_m2;
    document.getElementById("kpi-esc").textContent = `${escOpt.toFixed(1)}%`;
    document.getElementById("kpi-esc-sub").textContent = `Down from ${escInit.toFixed(1)}% (${areaDelta >= 0 ? "+" : ""}${areaDelta.toFixed(1)} m²)`;

    document.getElementById("kpi-dist").textContent = `${fm.chaser_movement_distance_m.toFixed(2)} m`;
    document.getElementById("kpi-dist-sub").textContent = `Down from ${im.chaser_movement_distance_m.toFixed(2)} m`;

    document.getElementById("title-init-court").textContent =
      `Initial Arrangement | Fit: ${im.fitness_score.toFixed(2)} | Escape: ${escInit.toFixed(1)}%`;
    document.getElementById("title-opt-court").textContent =
      `Optimized Arrangement | Fit: ${fm.fitness_score.toFixed(2)} | Escape: ${escOpt.toFixed(1)}%`;
  }

  function setupCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function renderCourts() {
    state.hoverTargets.init = drawCourt(els.canvasInit, state.data.initial_chasers, state.data.layers.init_escape);
    state.hoverTargets.opt = drawCourt(els.canvasOpt, state.data.optimized_chasers, state.data.layers.opt_escape);
  }

  function drawCourt(canvas, chasers, escapeMask) {
    const { ctx, w, h } = setupCanvas(canvas);
    const d = state.data;
    const c = d.court;
    const pad = { l: 26, r: 12, t: 10, b: 22 };
    const cw = w - pad.l - pad.r;
    const ch = h - pad.t - pad.b;
    const scale = Math.min(cw / c.length, ch / c.width);
    const ox = pad.l + (cw - c.length * scale) / 2;
    const oy = pad.t + (ch - c.width * scale) / 2;
    const toPx = (x, y) => [ox + x * scale, oy + (c.width - y) * scale];

    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, w, h);

    // Mowed turf stripes
    const sw = (c.length / 9) * scale;
    for (let i = 0; i < 9; i++) {
      ctx.fillStyle = i % 2 === 0 ? "#0f3d26" : "#144d30";
      ctx.fillRect(ox + i * sw, oy, sw + 0.6, c.width * scale);
    }

    // Red Escape Space Shading
    const nx = d.layers.nx;
    const ny = d.layers.ny;
    const cellW = (c.length / nx) * scale;
    const cellH = (c.width / ny) * scale;
    ctx.fillStyle = "rgba(244, 63, 94, 0.28)";
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        if (escapeMask[iy * nx + ix] === 1) {
          ctx.fillRect(ox + ix * cellW, oy + (ny - 1 - iy) * cellH, cellW + 0.5, cellH + 0.5);
        }
      }
    }

    // Central Lane & Outer Chalk Line
    const [clx, cly] = toPx(c.free_zone_width, c.width / 2 + c.central_lane_width / 2);
    ctx.fillStyle = "rgba(34, 197, 94, 0.16)";
    ctx.strokeStyle = "rgba(187, 247, 208, 0.7)";
    ctx.lineWidth = 1;
    ctx.fillRect(clx, cly, (c.length - 2 * c.free_zone_width) * scale, c.central_lane_width * scale);
    ctx.strokeRect(clx, cly, (c.length - 2 * c.free_zone_width) * scale, c.central_lane_width * scale);

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(ox, oy, c.length * scale, c.width * scale);

    // Axis ticks
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9.5px Consolas, monospace";
    ctx.textAlign = "center";
    [0, 5, 10, 15, 20, 25].forEach((xv) => {
      const [px] = toPx(xv, 0);
      ctx.fillText(`${xv}`, px, oy + c.width * scale + 13);
    });
    ctx.textAlign = "right";
    [0, 4, 8, 12, 16].forEach((yv) => {
      const [, py] = toPx(0, yv);
      ctx.fillText(`${yv}`, ox - 5, py + 3);
    });

    // Poles
    c.poles.forEach(([pxm, pym]) => {
      const [px, py] = toPx(pxm, pym);
      ctx.fillStyle = "#f8fafc";
      ctx.strokeStyle = "#0f172a";
      ctx.fillRect(px - 4.5, py - 4.5, 9, 9);
      ctx.strokeRect(px - 4.5, py - 4.5, 9, 9);
    });

    // Nearest Chaser -> Defender yellow dashed lines
    d.defenders.forEach(([dxm, dym]) => {
      let best = chasers[0];
      let minD = Infinity;
      chasers.forEach((chItem) => {
        const dist = Math.hypot(chItem[0] - dxm, chItem[1] - dym);
        if (dist < minD) {
          minD = dist;
          best = chItem;
        }
      });
      const [dx, dy] = toPx(dxm, dym);
      const [cx, cy] = toPx(best[0], best[1]);
      ctx.save();
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(dx, dy);
      ctx.lineTo(cx, cy);
      ctx.stroke();
      ctx.restore();
    });

    const targets = [];

    // Chasers (numbered circles 1-9)
    chasers.forEach(([cxm, cym], idx) => {
      const [px, py] = toPx(cxm, cym);
      ctx.beginPath();
      ctx.arc(px, py, 8.5, 0, Math.PI * 2);
      ctx.fillStyle = "#2563eb";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#f8fafc";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 9.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${idx + 1}`, px, py + 0.5);
      targets.push({ px, py, r: 12, info: `Chaser C${idx + 1}: (${cxm.toFixed(2)}, ${cym.toFixed(2)}) m` });
    });

    // Defenders (red triangles D1-D3)
    d.defenders.forEach(([dxm, dym], idx) => {
      const [px, py] = toPx(dxm, dym);
      ctx.beginPath();
      ctx.moveTo(px, py - 10);
      ctx.lineTo(px + 9.5, py + 7);
      ctx.lineTo(px - 9.5, py + 7);
      ctx.closePath();
      ctx.fillStyle = "#f43f5e";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "#f8fafc";
      ctx.stroke();

      ctx.fillStyle = "#ffe4e6";
      ctx.font = "bold 9.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`D${idx + 1}`, px, py + 15);
      targets.push({ px, py, r: 13, info: `Defender D${idx + 1}: (${dxm.toFixed(2)}, ${dym.toFixed(2)}) m` });
    });

    // Legend
    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.fillRect(w - 114, 14, 100, 38);
    ctx.strokeRect(w - 114, 14, 100, 38);
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.arc(w - 100, 26, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f43f5e";
    ctx.beginPath();
    ctx.arc(w - 100, 41, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f8fafc";
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Chasers (9)", w - 90, 27);
    ctx.fillText("Defenders (3)", w - 90, 42);

    return targets;
  }

  function drawConvergenceChart() {
    const canvas = document.getElementById("chart-convergence");
    const { ctx, w, h } = setupCanvas(canvas);
    const best = state.data.best_fitness_history;
    const avg = state.data.avg_fitness_history;
    const pad = { l: 44, r: 14, t: 16, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    const all = best.concat(avg);
    const minY = Math.floor(Math.min(...all) - 2);
    const maxY = Math.ceil(Math.max(...all) + 1.5);
    const xPos = (i) => pad.l + (i / Math.max(best.length - 1, 1)) * pw;
    const yPos = (v) => pad.t + ph - ((v - minY) / Math.max(maxY - minY, 1)) * ph;

    ctx.strokeStyle = "#1e293b";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px Consolas, monospace";
    for (let t = 0; t <= 4; t++) {
      const v = minY + (t / 4) * (maxY - minY);
      const y = yPos(v);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(v.toFixed(1), pad.l - 6, y + 3);
    }

    ctx.save();
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    avg.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    best.forEach((v, i) => (i === 0 ? ctx.moveTo(xPos(i), yPos(v)) : ctx.lineTo(xPos(i), yPos(v))));
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const gi = Math.round(f * (best.length - 1));
      ctx.fillText(`${gi}`, xPos(gi), h - 8);
    });

    // Legend
    ctx.fillStyle = "rgba(11, 17, 32, 0.9)";
    ctx.strokeStyle = "#334155";
    ctx.fillRect(w - 118, h - 62, 104, 38);
    ctx.strokeRect(w - 118, h - 62, 104, 38);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(w - 110, h - 50, 10, 3);
    ctx.fillStyle = "#10b981";
    ctx.fillRect(w - 110, h - 35, 10, 3);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Best Fitness", w - 94, h - 46);
    ctx.fillText("Avg Fitness", w - 94, h - 31);
  }

  function drawComparisonChart() {
    const canvas = document.getElementById("chart-comparison");
    const { ctx, w, h } = setupCanvas(canvas);
    const im = state.data.initial_metrics;
    const fm = state.data.final_metrics;
    const labels = ["Escape Space (%)", "Move Dist (m)", "Pursuit Dist (m)"];
    const vInit = [im.escape_space_ratio * 100, im.chaser_movement_distance_m, im.avg_pursuit_distance_m];
    const vOpt = [fm.escape_space_ratio * 100, fm.chaser_movement_distance_m, fm.avg_pursuit_distance_m];

    const pad = { l: 40, r: 14, t: 18, b: 28 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    const maxV = Math.max(...vInit, ...vOpt, 1) * 1.28;
    ctx.strokeStyle = "#1e293b";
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
      ctx.fillText(v.toFixed(1), pad.l - 6, y + 3);
    }

    const step = pw / labels.length;
    const bw = Math.min(step * 0.30, 42);
    labels.forEach((lbl, i) => {
      const cx = pad.l + i * step + step / 2;
      [
        { v: vInit[i], x: cx - bw - 2, c: "#64748b" },
        { v: vOpt[i], x: cx + 2, c: "#38bdf8" },
      ].forEach((b) => {
        const bh = (b.v / maxV) * ph;
        const y = pad.t + ph - bh;
        ctx.fillStyle = b.c;
        ctx.fillRect(b.x, y, bw, bh);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "bold 10px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(b.v.toFixed(2), b.x + bw / 2, y - 5);
      });
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "10.5px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(lbl, cx, h - 8);
    });

    // Legend
    ctx.fillStyle = "rgba(11, 17, 32, 0.9)";
    ctx.strokeStyle = "#334155";
    ctx.fillRect(w - 112, 14, 98, 38);
    ctx.strokeRect(w - 112, 14, 98, 38);
    ctx.fillStyle = "#64748b";
    ctx.fillRect(w - 104, 22, 10, 10);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(w - 104, 36, 10, 10);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Initial", w - 88, 31);
    ctx.fillText("Optimized", w - 88, 45);
  }

  // Hover tooltips
  [
    { el: els.canvasInit, key: "init" },
    { el: els.canvasOpt, key: "opt" },
  ].forEach(({ el, key }) => {
    el.addEventListener("mousemove", (e) => {
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const hit = (state.hoverTargets[key] || []).find((t) => Math.hypot(t.px - mx, t.py - my) <= t.r);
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

  window.addEventListener("resize", () => renderAll());
  runOptimization();
})();
