/* AtomSD Subgroup Explorer — static page; data from data/<dataset>.json (demo/build_demo_data.py). */
(() => {
  "use strict";

  const DATASETS = [
    { key: "toxicity", label: "Toxicity" },
    { key: "energy", label: "Energy" },
  ];
  const METHOD_VAR = {
    "AtomSD": "--m-atomsd", "RSD": "--m-rsd", "SD-KL": "--m-sdkl", "SD-µ": "--m-sdmu", "SyFlow": "--m-syflow",
  };
  const PLOT_CONFIG = { displayModeBar: false, responsive: true };
  const MAX_THUMB_POINTS = 1500;

  const state = {
    ds: null, data: null, fold: 1, alphaIdx: 0, filter: "all", view: "pair",
    fx: 0, fy: 1, klMode: "both", matrixMethod: "AtomSD", refined: false, compare: "SyFlow",
  };
  const BASELINE_NAMES = ["RSD", "SD-KL", "SD-µ", "SyFlow"];
  const cache = new Map();          // decoded membership bitsets
  const datasetCache = new Map();   // fetched JSON per dataset
  let renderQueued = false;

  // ------------------------------------------------------------------ helpers
  const $ = (sel) => document.querySelector(sel);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const colorOf = (m) => css(METHOD_VAR[m]);
  const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
  const pct = (a, n) => `${Math.round((100 * a) / n)}%`;

  function hexA(hex, alpha) {
    const h = hex.replace("#", "");
    const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
  }

  /** True when the page is rendering its dark theme. */
  function isDark() {
    const h = css("--surface").replace("#", "");
    if (h.length < 6) return false;
    const n = parseInt(h.slice(0, 6), 16);
    return ((n >> 16) & 255) + ((n >> 8) & 255) + (n & 255) < 384;
  }

  /** Edge ink for a method's marks: a darker step of the same hue on light, the hue itself on dark. */
  function edgeOf(hex) {
    if (isDark()) return hex;
    const h = hex.replace("#", ""), n = parseInt(h, 16), k = 0.62;
    const c = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => Math.round(v * k));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function decodeMembers(b64, n) {
    if (cache.has(b64)) return cache.get(b64);
    const bin = atob(b64);
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = (bin.charCodeAt(i >> 3) >> (i & 7)) & 1;
    cache.set(b64, out);
    return out;
  }

  function foldData() { return state.data.folds[String(state.fold)]; }
  function alpha() { return state.data.alphas[state.alphaIdx]; }

  function hasRefined(fold = foldData()) { return Boolean(fold.refined && Object.keys(fold.refined).length); }
  function isRefinedView(method, fold = foldData()) {
    return state.refined && method !== "AtomSD" && Boolean(fold.refined && fold.refined[method]);
  }

  /** Candidate subgroups and per-α choice for a method in the current view (as returned, or refined by AtomSD). */
  function source(method, fold = foldData()) {
    if (isRefinedView(method, fold)) return fold.refined[method];
    return { subgroups: fold.subgroups[method], choice: fold.choice[method] };
  }

  /** The subgroup a method returns at the current α and fold (null = fallback to the whole dataset). */
  function current(method, alphaIdx = state.alphaIdx, fold = foldData()) {
    const src = source(method, fold), idx = src.choice[alphaIdx];
    return idx >= 0 ? src.subgroups[idx] : null;
  }

  /** The baseline's subgroup as returned (before any refinement). */
  function original(method, alphaIdx = state.alphaIdx, fold = foldData()) {
    const idx = fold.choice[method][alphaIdx];
    return idx >= 0 ? fold.subgroups[method][idx] : null;
  }

  function featureRange(j) {
    const d = state.data;
    if (!d._ranges) {
      d._ranges = d.features.map((_, k) => {
        let lo = Infinity, hi = -Infinity;
        for (const row of d.X) { const v = row[k]; if (v < lo) lo = v; if (v > hi) hi = v; }
        const pad = (hi - lo || 1) * 0.04;
        return [lo - pad, hi + pad];
      });
    }
    return d._ranges[j];
  }

  function embedRange(axis) {
    const d = state.data;
    const key = `_er${axis}`;
    if (!d[key]) {
      let lo = Infinity, hi = -Infinity;
      for (const p of d.embedding.tsne) { const v = p[axis]; if (v < lo) lo = v; if (v > hi) hi = v; }
      const pad = (hi - lo || 1) * 0.04;
      d[key] = [lo - pad, hi + pad];
    }
    return d[key];
  }

  function coords(i) {
    const d = state.data;
    if (state.view === "tsne") return d.embedding.tsne[i];
    return [d.X[i][state.fx], d.X[i][state.fy]];
  }

  /** Indices drawn in the fold under the current filter; non-members limited to the display sample. */
  function pointSets(members) {
    const d = state.data, f = state.fold, n = d.n;
    const inSample = d._inSample;
    const sets = { memTrain: [], memTest: [], bgTrain: [], bgTest: [] };
    for (let i = 0; i < n; i++) {
      const isTest = d.test_fold[i] === f;
      if (state.filter === "train" && isTest) continue;
      if (state.filter === "test" && !isTest) continue;
      const mem = members ? members[i] === 1 : false;
      if (!mem && inSample && !inSample[i]) continue;
      if (mem) (isTest ? sets.memTest : sets.memTrain).push(i);
      else (isTest ? sets.bgTest : sets.bgTrain).push(i);
    }
    return sets;
  }

  function boxShapes(boxes, color, opts = {}) {
    if (state.view !== "pair" || !boxes) return [];
    const [xr, yr] = [featureRange(state.fx), featureRange(state.fy)];
    const shapes = [];
    for (const b of boxes) {
      if (!b.box) continue;
      const bx = b.box[state.fx], by = b.box[state.fy];
      const x0 = bx[0] ?? xr[0], x1 = bx[1] ?? xr[1];
      const y0 = by[0] ?? yr[0], y1 = by[1] ?? yr[1];
      const partial = b.kind === "partial";
      shapes.push({
        type: "rect", xref: "x", yref: "y", x0, x1, y0, y1, layer: "above",
        line: { color: opts.lineColor || edgeOf(color), width: opts.width || 1.7, dash: partial ? "dash" : (opts.dash || "solid") },
        fillcolor: opts.fill === false ? "rgba(0,0,0,0)" : hexA(color, partial ? 0.06 : 0.08),
      });
    }
    return shapes;
  }

  function baseLayout(extra = {}) {
    const ink2 = css("--ink-2"), grid = css("--grid"), axis = css("--axis");
    const ax = (title, range) => ({
      title: { text: title, font: { size: 11, color: ink2 }, standoff: 4 },
      range, gridcolor: grid, linecolor: axis, zeroline: false, tickfont: { size: 10, color: ink2, family: css("--mono") },
      automargin: true, showline: true, ticks: "", nticks: 5,
    });
    return {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: css("--font") || "system-ui, sans-serif", color: css("--ink") },
      margin: { l: 44, r: 8, t: 6, b: 34 }, showlegend: false, hovermode: "closest",
      hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--border"), font: { color: css("--ink"), size: 12 } },
      ax, ...extra,
    };
  }

  function axisTitles() {
    const d = state.data;
    if (state.view === "tsne") return ["t-SNE 1", "t-SNE 2", embedRange(0), embedRange(1)];
    return [d.features[state.fx], d.features[state.fy], featureRange(state.fx), featureRange(state.fy)];
  }

  function scatterTraces(members, color, big) {
    const d = state.data, sets = pointSets(members);
    const bg = css("--bg-point");
    const gl = d.n > 2500 ? "scattergl" : "scatter";
    const size = big ? 7 : 6, bgSize = big ? 5 : 4, edge = edgeOf(color);
    const mk = (idx, filled, col, name, isBg) => {
      const xs = new Array(idx.length), ys = new Array(idx.length), cd = new Array(idx.length);
      idx.forEach((i, k) => { const c = coords(i); xs[k] = c[0]; ys[k] = c[1]; cd[k] = d.y[i]; });
      return {
        type: gl, mode: "markers", x: xs, y: ys, customdata: cd, name,
        marker: isBg
          ? (filled
            ? { color: col, size: bgSize, opacity: 0.8, line: { width: 0 } }
            : { color: "rgba(0,0,0,0)", size: bgSize + 1, opacity: 0.8, line: { color: col, width: 1 } })
          : (filled
            ? { color: col, size, line: { color: edge, width: 0.9 } }
            : { color: "rgba(0,0,0,0)", size: size + 1, line: { color: edge, width: 1.6 } }),
        hovertemplate: `${name}<br>Y = %{customdata:.3f}<extra></extra>`,
      };
    };
    return [
      mk(sets.bgTrain, true, bg, "not in subgroup (training)", true),
      mk(sets.bgTest, false, bg, "not in subgroup (held-out)", true),
      mk(sets.memTrain, true, color, "member (training)"),
      mk(sets.memTest, false, color, "member (held-out)"),
    ];
  }

  // ------------------------------------------------------------------ controls
  function makeSeg(container, items, getter, setter) {
    container.innerHTML = "";
    for (const it of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "radio");
      b.innerHTML = it.html || it.label;
      b.setAttribute("aria-checked", String(getter() === it.value));
      b.addEventListener("click", () => {
        setter(it.value);
        container.querySelectorAll("button").forEach((x, k) =>
          x.setAttribute("aria-checked", String(items[k].value === getter())));
      });
      container.appendChild(b);
    }
  }

  function buildStaticControls() {
    const tabs = $("#dataset-tabs");
    tabs.innerHTML = "";
    for (const ds of DATASETS) {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "tab"); b.dataset.key = ds.key;
      b.innerHTML = ds.label;
      b.addEventListener("click", () => loadDataset(ds.key));
      tabs.appendChild(b);
    }
    makeSeg($("#filter-seg"), [
      { value: "all", label: "All" }, { value: "train", label: "Training" }, { value: "test", label: "Held-out" },
    ], () => state.filter, (v) => { state.filter = v; queueRender(["panels", "atoms", "matrix"]); });
    makeSeg($("#view-seg"), [
      { value: "pair", label: "Feature pair" }, { value: "tsne", label: "t-SNE" },
    ], () => state.view, setView);
    makeSeg($("#compare-seg"), BASELINE_NAMES.map((m) => ({
      value: m, html: `<i class="swatch" style="background:var(${METHOD_VAR[m]});width:9px;height:9px;margin-right:5px;display:inline-block"></i>${m}`,
    })), () => state.compare, setCompare);
    makeSeg($("#refine-seg"), [
      { value: false, label: "as returned" }, { value: true, label: "refined by AtomSD" },
    ], () => state.refined, (v) => { state.refined = v; if (state.data) buildCards(); queueRender(["cards", "panels", "kl", "matrix", "refine"]); });
    makeSeg($("#kl-seg"), [
      { value: "both", label: "Both" }, { value: "train", label: "Training" }, { value: "test", label: "Held-out" },
    ], () => state.klMode, (v) => { state.klMode = v; queueRender(["kl"]); });

    const slider = $("#alpha");
    slider.addEventListener("input", () => { state.alphaIdx = Number(slider.value); queueRender(["cards", "panels", "kl", "atoms", "matrix", "alpha"]); });
    $("#fx").addEventListener("change", (e) => setPair(Number(e.target.value), state.fy));
    $("#fy").addEventListener("change", (e) => setPair(state.fx, Number(e.target.value)));
    $("#matrix-method").addEventListener("change", (e) => { state.matrixMethod = e.target.value; queueRender(["matrix"]); });
  }

  function buildDatasetControls() {
    const d = state.data;
    document.querySelectorAll("#dataset-tabs button").forEach((b) => {
      const on = b.dataset.key === state.ds;
      b.setAttribute("aria-selected", String(on));
      const n = b.dataset.key === state.ds ? ` <small>${d.n.toLocaleString()} rows · ${d.features.length} features</small>` : "";
      b.innerHTML = DATASETS.find((x) => x.key === b.dataset.key).label + n;
    });

    makeSeg($("#fold-seg"), [1, 2, 3].map((k) => ({
      value: k, html: `${k}${k === d.default_fold ? '<span class="def">default</span>' : ""}`,
    })), () => state.fold, (v) => { state.fold = v; queueRender(["all"]); });

    const slider = $("#alpha");
    slider.max = String(d.alphas.length - 1);
    slider.value = String(state.alphaIdx);
    buildTicks();

    for (const id of ["#fx", "#fy"]) {
      const sel = $(id);
      sel.innerHTML = d.features.map((f, j) => `<option value="${j}">${f}</option>`).join("");
    }
    $("#fx").value = String(state.fx); $("#fy").value = String(state.fy);
    $("#matrix-method").innerHTML = d.methods.map((m) => `<option>${m}</option>`).join("");
    $("#matrix-method").value = state.matrixMethod;
  }

  /** Marks at the paper's thresholds; label only those far enough apart (in pixels) to stay readable. */
  function buildTicks() {
    const d = state.data, ticks = $("#alpha-ticks");
    ticks.innerHTML = "";
    const minGapPct = (100 * 30) / Math.max(ticks.clientWidth, 1);
    let lastLabeled = -Infinity;
    for (const a of d.paper_alphas) {
      const i = d.alphas.indexOf(a);
      if (i < 0) continue;
      const left = (100 * i) / (d.alphas.length - 1);
      const s = document.createElement("span");
      s.style.left = `${left}%`;
      s.title = `α = ${a}, a threshold used in the paper`;
      if (left - lastLabeled >= minGapPct) { s.textContent = a; lastLabeled = left; } else { s.className = "nolabel"; }
      ticks.appendChild(s);
    }
  }

  function setCompare(m) {
    state.compare = m;
    $("#compare-seg").querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-checked", String(BASELINE_NAMES[k] === m)));
    if (!state.data) return;
    buildCards();
    queueRender(["cards", "panels", "chips", "kl"]);
  }

  /** One compact chip per method with its held-out KL at this α; clicking a baseline compares it with AtomSD. */
  function renderChips() {
    const d = state.data, wrap = $("#method-chips"), ai = state.alphaIdx;
    wrap.innerHTML = "";
    for (const m of d.methods) {
      const sub = current(m), isA = m === "AtomSD";
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip" + (isA ? " is-atomsd" : "");
      if (!isA) { b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(m === state.compare)); b.addEventListener("click", () => setCompare(m)); }
      else b.setAttribute("aria-disabled", "true");
      const refTag = isRefinedView(m) ? " · refined" : "";
      b.innerHTML = `<span class="nm"><i class="swatch" style="background:var(${METHOD_VAR[m]})"></i>${m}</span>` +
        `<span class="kv">${sub ? fmt(sub.KL_test) : "0"}</span>` +
        `<span class="sub">${sub ? `n=${sub.n_train}${refTag}` : "no subgroup ≥ α"} · T1 ${fmt(d.reference[m][ai])}</span>`;
      b.title = `${m}: held-out KL on fold ${state.fold}; T1 = 3-fold average as in Table 1`;
      wrap.appendChild(b);
    }
  }

  function setView(v) {
    state.view = v;
    $("#pair-control").hidden = v !== "pair";
    $("#view-seg").querySelectorAll("button").forEach((b, k) =>
      b.setAttribute("aria-checked", String((k === 0 ? "pair" : "tsne") === v)));
    queueRender(["panels", "atoms"]);
  }

  function setPair(fx, fy) {
    if (fx === fy) return;
    state.fx = fx; state.fy = fy;
    $("#fx").value = String(fx); $("#fy").value = String(fy);
    queueRender(["panels", "atoms", "matrix"]);
  }

  /** Default pair: the two features most constrained by AtomSD's subgroup at the default α. */
  function defaultPair() {
    const d = state.data, sub = current("AtomSD");
    const counts = d.features.map(() => 0);
    if (sub) for (const b of sub.boxes) b.box.forEach((iv, j) => { if (iv[0] !== null || iv[1] !== null) counts[j] += 1; });
    const order = counts.map((c, j) => [c, -j]).sort((a, b) => b[0] - a[0] || b[1] - a[1]).map((x) => -x[1]);
    return [Math.min(order[0], order[1]), Math.max(order[0], order[1])];
  }

  // ------------------------------------------------------------------ rendering
  function queueRender(parts) {
    state._parts = new Set([...(state._parts || []), ...parts]);
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => {
      renderQueued = false;
      const p = state._parts; state._parts = new Set();
      const all = p.has("all");
      if (all || p.has("alpha")) renderAlpha();
      if (all || p.has("refine") || p.has("alpha")) renderRefineNote();
      if (all || p.has("cards")) { renderCards(); equalizeCards(); }
      if (all || p.has("cards") || p.has("chips")) renderChips();
      if (all || p.has("panels")) renderPanels();
      if (all || p.has("kl")) renderKL();
      if (all || p.has("atoms")) renderAtoms();
      if (all || p.has("matrix")) renderMatrix();
    });
  }

  function renderAlpha() {
    const d = state.data, nTrain = foldData().n_train;
    $("#alpha-out").innerHTML = `α = ${alpha()} <small>training points (${pct(alpha(), nTrain)} of ${nTrain})</small>`;
    $("#alpha").value = String(state.alphaIdx);
    const ref = d.reference_source === "paper" ? "the paper's 3-fold averages" : "the re-run's 3-fold averages";
    $("#status-line").textContent =
      `${d.title} · fold ${state.fold} of 3 · ${nTrain.toLocaleString()} training / ${foldData().n_test.toLocaleString()} held-out points · grey numbers are ${ref}.`;
    const note = d.display_sample
      ? `Showing every subgroup member and a fixed sample of ${d.display_sample.length.toLocaleString()} of ${d.n.toLocaleString()} points for the rest.`
      : "";
    $("#methods-note").textContent = note;
  }

  /**
   * The two comparison cards. Default: AtomSD vs the chosen baseline. In refined mode (Experiment 2):
   * the baseline refined by AtomSD vs the same baseline as returned.
   */
  function cardSpecs() {
    const m = state.compare;
    if (state.refined && state.data && isRefinedView(m)) {
      return [
        { role: "refined", method: m, title: `${m}, refined by AtomSD`, colorMethod: "AtomSD" },
        { role: "original", method: m, title: `${m}, as returned`, colorMethod: m },
      ];
    }
    return [
      { role: "plain", method: "AtomSD", title: "AtomSD", colorMethod: "AtomSD" },
      { role: "plain", method: m, title: m, colorMethod: m },
    ];
  }

  /** The subgroup a card shows at α index ai. */
  function cardSub(card, ai = state.alphaIdx, fold = foldData()) {
    const m = card.dataset.method, role = card.dataset.role;
    if (role === "original") return original(m, ai, fold);
    if (role === "refined") {
      const idx = fold.refined[m].choice[ai];
      return idx >= 0 ? fold.refined[m].subgroups[idx] : null;
    }
    return m === "AtomSD" ? current(m, ai, fold) : original(m, ai, fold);
  }

  function buildCards() {
    const grid = $("#method-grid");
    grid.innerHTML = "";
    for (const spec of cardSpecs()) {
      const card = document.createElement("article");
      card.className = "method-card" + (spec.colorMethod === "AtomSD" ? " is-atomsd" : "");
      card.dataset.method = spec.method;
      card.dataset.role = spec.role;
      card.dataset.color = spec.colorMethod;
      card.innerHTML = `
        <div class="mc-head"><span class="mc-name"><i class="swatch" style="background:var(${METHOD_VAR[spec.colorMethod]})"></i>${spec.title}</span><span class="badge"></span></div>
        <p class="mc-kl"><span class="val"></span><span class="lab"></span></p>
        <p class="mc-meta"></p>
        <div class="chart chart-scatter" role="img" aria-label="${spec.title}: subgroup in feature space"></div>
        <p class="mc-density-label">Y distribution: subgroup (colour) vs all training data (grey); ticks are held-out members</p>
        <div class="chart chart-density" role="img" aria-label="${spec.title}: target distribution"></div>`;
      grid.appendChild(card);
    }
  }

  /** 3-fold mean of the refined subgroups' held-out KL at α index ai (Table 1 rule: valid folds only, else 0). */
  function refinedMean(m, ai) {
    const vals = [];
    for (const f of Object.values(state.data.folds)) {
      if (!f.refined || !f.refined[m]) continue;
      const idx = f.refined[m].choice[ai];
      if (idx >= 0) vals.push(f.refined[m].subgroups[idx].KL_test ?? 0);
    }
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
  }

  function renderCards() {
    const d = state.data, ai = state.alphaIdx;
    const isPaperAlpha = d.paper_alphas.includes(alpha());
    const atomsBadge = (s) => `${s.full_atoms.length} whole${s.partial_atom !== null ? " + 1 partial" : ""}`;
    for (const card of document.querySelectorAll(".method-card")) {
      const m = card.dataset.method, role = card.dataset.role, sub = cardSub(card);
      const t1 = d.reference_source === "paper" && isPaperAlpha ? "Table 1" : "3-fold mean";
      const refText = role === "refined" ? `3-fold mean (refined): ${fmt(refinedMean(m, ai))}` : `${t1}: ${fmt(d.reference[m][ai])}`;
      const badge = card.querySelector(".badge");
      if (!sub) badge.textContent = "no subgroup ≥ α";
      else if (m === "AtomSD" || role === "refined") badge.textContent = atomsBadge(sub);
      else badge.textContent = "top of its 5 subgroups with ≥ α points";
      badge.title = m === "AtomSD"
        ? "AtomSD's subgroup at this α: whole atoms plus at most one partial atom"
        : role === "refined"
          ? `${m}'s subgroups rebuilt from the AtomSD atoms they overlap: whole atoms plus at most one partial atom (Experiment 2)`
          : `${m} returns 5 subgroups once; shown is the one with the highest training KL among those with at least α training points (as in the paper)`;
      card.querySelector(".val").textContent = sub ? fmt(sub.KL_test) : "0";
      let lab = `held-out KL (fold ${state.fold})`;
      if (role === "refined") {
        const o = original(m), ov = o ? (o.KL_test ?? 0) : 0, nv = sub ? (sub.KL_test ?? 0) : 0, dv = nv - ov;
        lab += ` <span class="mc-delta">${dv >= 0 ? "+" : "−"}${fmt(Math.abs(dv))} vs as returned</span>`;
        if (sub && o) {
          const R = decodeMembers(sub.members, d.n), O = decodeMembers(o.members, d.n);
          let shared = false;
          for (let i = 0; i < d.n && !shared; i++) shared = R[i] === 1 && O[i] === 1;
          if (!shared) lab += ` <span class="mc-delta" title="Experiment 2 refines every ${m} subgroup with at least α points and keeps the best; this one started from a different subgroup than the one shown on the right.">· from another ${m} subgroup</span>`;
        }
      }
      card.querySelector(".lab").innerHTML = lab;
      card.querySelector(".mc-meta").innerHTML = (sub
        ? `${sub.n_train} training / ${sub.n_test} held-out points · training KL ${fmt(sub.KL_train)}`
        : "Falls back to the whole dataset (KL = 0).") + `<br><span class="ref">${refText}</span>`;
    }
  }

  /** Give both comparison cards equally tall text blocks so their plots line up. */
  function equalizeCards() {
    for (const sel of [".mc-head", ".mc-kl", ".mc-meta"]) {
      const els = [...document.querySelectorAll(`.method-card ${sel}`)];
      els.forEach((e) => { e.style.minHeight = ""; });
      const h = Math.max(...els.map((e) => e.offsetHeight));
      els.forEach((e) => { e.style.minHeight = `${h}px`; });
    }
  }

  /** Toggle availability and a one-line summary of what refinement does on this fold. */
  function renderRefineNote() {
    const d = state.data, fold = foldData(), avail = hasRefined(fold);
    $("#refine-seg").querySelectorAll("button").forEach((b, k) => {
      if (k === 1) { b.disabled = !avail; b.title = avail ? "" : "Experiment 2 results are not available for this dataset yet"; }
    });
    if (!avail && state.refined) {
      state.refined = false;
      $("#refine-seg").querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-checked", String(k === 0)));
      buildCards();
    }
    const note = $("#refine-note");
    if (!state.refined || !avail) { note.hidden = true; return; }
    const test = [], train = [];
    for (const m of Object.keys(fold.refined)) {
      d.alphas.forEach((_, i) => {
        const o = original(m, i), r = current(m, i);
        if (!o || !r) return;
        test.push((r.KL_test ?? 0) - (o.KL_test ?? 0));
        train.push(r.KL_train - o.KL_train);
      });
    }
    const median = (xs) => {
      if (!xs.length) return 0;
      const s = [...xs].sort((a, b) => a - b), h = s.length >> 1;
      return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
    };
    const count = (xs) => [xs.filter((v) => v > 1e-9).length, xs.filter((v) => v < -1e-9).length];
    const sgn = (v) => `${v >= 0 ? "+" : "−"}${fmt(Math.abs(v))}`;
    const [tu, td] = count(test), [ru, rd] = count(train);
    note.hidden = false;
    note.innerHTML = `<strong>Experiment 2.</strong> Each baseline's subgroups are rebuilt from the AtomSD atoms they overlap ` +
      `(whole atoms plus at most one partial atom), at the same α. On fold ${state.fold}, over the ${test.length} (method, α) cases ` +
      `where a baseline has a subgroup, held-out KL goes <strong>up in ${tu}</strong> and down in ${td} ` +
      `<span class="mono">(median Δ ${sgn(median(test))})</span>; training KL goes up in ${ru} and down in ${rd} ` +
      `<span class="mono">(median Δ ${sgn(median(train))})</span>. As in the paper, every subgroup of the baseline with at least α points is ` +
      `refined and the best refinement is shown, so it can come from a different subgroup than the one shown as returned. ` +
      `Try the other folds: the effect varies.`;
  }

  function renderPanels() {
    const d = state.data;
    const [xt, yt, xr, yr] = axisTitles();
    for (const card of document.querySelectorAll(".method-card")) {
      const sub = cardSub(card), color = colorOf(card.dataset.color);
      const members = sub ? decodeMembers(sub.members, d.n) : null;
      const L = baseLayout();
      const layout = {
        ...L, xaxis: L.ax(xt, xr), yaxis: L.ax(yt, yr),
        shapes: sub ? boxShapes(sub.boxes, color) : [],
        annotations: sub ? [] : [{ text: "no subgroup ≥ α", xref: "paper", yref: "paper", x: 0.5, y: 0.5, showarrow: false,
          font: { color: css("--ink"), size: 12 }, bgcolor: css("--surface"), bordercolor: css("--axis"), borderpad: 4 }],
      };
      delete layout.ax;
      Plotly.react(card.querySelector(".chart-scatter"), scatterTraces(members, color, false), layout, PLOT_CONFIG);
      renderDensity(card.querySelector(".chart-density"), sub, members, color);
    }
  }

  function stepXY(dens) {
    const xs = [], ys = [];
    for (let k = 0; k < dens.p.length; k++) { xs.push(dens.edges[k]); ys.push(dens.p[k]); }
    xs.push(dens.edges[dens.edges.length - 1]); ys.push(dens.p[dens.p.length - 1]);
    return [xs, ys];
  }

  function renderDensity(el, sub, members, color) {
    const d = state.data, fold = foldData(), L = baseLayout();
    const [ox, oy] = stepXY(fold.overall_density);
    const traces = [{
      type: "scatter", mode: "lines", x: ox, y: oy, line: { shape: "hv", color: css("--ink-2"), width: 1.5 },
      hovertemplate: "all training data<br>Y = %{x:.3f}<br>density %{y:.3f}<extra></extra>",
    }];
    let ymax = Math.max(...oy);
    if (sub) {
      const [sx, sy] = stepXY(sub.density);
      ymax = Math.max(ymax, ...sy);
      traces.push({
        type: "scatter", mode: "lines", x: sx, y: sy, line: { shape: "hv", color: edgeOf(color), width: 2 },
        fill: "tozeroy", fillcolor: hexA(color, 0.22),
        hovertemplate: "subgroup (fitted on training)<br>Y = %{x:.3f}<br>density %{y:.3f}<extra></extra>",
      });
      const ry = [];
      for (let i = 0; i < d.n; i++) if (members[i] && d.test_fold[i] === state.fold) ry.push(d.y[i]);
      traces.push({
        type: "scatter", mode: "markers", x: ry, y: ry.map(() => -0.06 * ymax),
        marker: { symbol: "line-ns-open", size: 8, color: edgeOf(color), line: { width: 1.2 } },
        hovertemplate: "held-out member<br>Y = %{x:.3f}<extra></extra>",
      });
    }
    const layout = {
      ...L, margin: { l: 44, r: 8, t: 4, b: 26 },
      xaxis: { ...L.ax(d.target), title: { text: "" } },
      yaxis: { ...L.ax("", [-0.12 * ymax, ymax * 1.08]), showticklabels: false, showgrid: false },
    };
    delete layout.ax;
    Plotly.react(el, traces, layout, PLOT_CONFIG);
  }

  function renderKL() {
    const d = state.data, fold = foldData(), el = $("#kl-chart"), L = baseLayout();
    const traces = [], annotations = [];
    const xs = d.alphas;
    for (const m of d.methods) {
      const color = colorOf(m), src = source(m), subs = src.subgroups, ch = src.choice;
      const tr = ch.map((c) => (c >= 0 ? subs[c].KL_train : null));
      const te = ch.map((c) => (c >= 0 ? subs[c].KL_test : null));
      const fbX = [], fbY = [];
      ch.forEach((c, i) => { if (c < 0) { fbX.push(xs[i]); fbY.push(0); } });
      const focus = m === "AtomSD" || m === state.compare;
      const w = m === "AtomSD" ? 2.6 : focus ? 2 : 1.2;
      const op = focus ? 1 : 0.3;
      if (state.klMode !== "test") {
        traces.push({ type: "scatter", mode: "lines", name: `${m} (train)`, legendgroup: m, opacity: op, x: xs, y: tr,
          line: { color, width: w, shape: m === "AtomSD" ? "linear" : "hv" },
          hovertemplate: `${m}<br>α = %{x}<br>training KL %{y:.3f}<extra></extra>` });
      }
      if (state.klMode !== "train") {
        traces.push({ type: "scatter", mode: "lines", name: `${m} (held-out)`, legendgroup: m, opacity: op, x: xs, y: te,
          line: { color, width: w - 0.4, dash: "dash", shape: m === "AtomSD" ? "linear" : "hv" },
          hovertemplate: `${m}<br>α = %{x}<br>held-out KL %{y:.3f}<extra></extra>` });
      }
      if (fbX.length) {
        traces.push({ type: "scatter", mode: "markers", name: `${m}: no subgroup`, legendgroup: m, showlegend: false, opacity: op,
          x: fbX, y: fbY, marker: { color: "rgba(0,0,0,0)", size: 7, line: { color, width: 1.3 } },
          hovertemplate: `${m}<br>α = %{x}<br>no subgroup ≥ α (KL 0)<extra></extra>` });
      }
      if (m === "AtomSD" && fold.atomsd_envelope && state.klMode !== "test") {
        const env = fold.atomsd_envelope.map((c) => (c >= 0 ? subs[c].KL_train : null));
        traces.push({ type: "scatter", mode: "lines", name: "AtomSD best feasible so far (derived)", x: xs, y: env,
          line: { color, width: 1.2, dash: "dot" },
          hovertemplate: "best feasible so far (derived)<br>α = %{x}<br>training KL %{y:.3f}<extra></extra>" });
      }
      // Direct label at the end of the visible line
      const series = state.klMode === "test" ? te : tr;
      let last = -1;
      series.forEach((v, i) => { if (v !== null) last = i; });
      if (last >= 0 && focus) annotations.push({ x: xs[last], y: series[last], text: m, showarrow: false,
        xanchor: "left", xshift: 6, font: { size: 11, color: css("--ink") } });
    }
    const a = alpha(), nTrain = fold.n_train;
    const step = el.clientWidth < 640 ? 25 : 10;
    const tickvals = [], ticktext = [];
    for (let p = step; p < 100; p += step) {
      const v = (p / 100) * nTrain;
      if (v >= xs[0] && v <= xs[xs.length - 1]) { tickvals.push(v); ticktext.push(`${p}%`); }
    }
    const xr = [xs[0], xs[xs.length - 1]];
    const layout = {
      ...L, margin: { l: 52, r: 70, t: 34, b: 44 }, showlegend: false,
      xaxis: { ...L.ax("minimum support α (training points)", xr), fixedrange: true, nticks: 8 },
      xaxis2: { ...L.ax("", xr), overlaying: "x", side: "top", tickvals, ticktext, fixedrange: true, showgrid: false,
        title: { text: "share of the training set", font: { size: 11, color: css("--ink-2") }, standoff: 2 } },
      yaxis: { ...L.ax("KL divergence"), fixedrange: true, rangemode: "tozero" },
      shapes: [{ type: "line", xref: "x", yref: "paper", x0: a, x1: a, y0: 0, y1: 1, line: { color: css("--ink"), width: 1, dash: "dot" } }],
      annotations: [...annotations, { x: a, y: 1, xref: "x", yref: "paper", yanchor: "top", xanchor: "left", xshift: 4,
        text: `α = ${a}`, showarrow: false, bgcolor: css("--surface"), font: { size: 11, color: css("--ink") } }],
    };
    delete layout.ax;
    renderKLLegend(Boolean(fold.atomsd_envelope));
    // An invisible trace on xaxis2 so the top axis renders.
    traces.push({ type: "scatter", x: xr, y: [null, null], xaxis: "x2", showlegend: false, hoverinfo: "skip" });
    Plotly.react(el, traces, layout, PLOT_CONFIG);
    if (!el._clickBound) {
      el._clickBound = true;
      el.on("plotly_click", (ev) => { if (ev.points && ev.points.length) setAlphaNear(ev.points[0].x); });
      el.addEventListener("click", (ev) => {
        // Clicks on empty plot area: map pixel to α.
        const fl = el._fullLayout; if (!fl || !fl.xaxis) return;
        const rect = el.getBoundingClientRect();
        const px = ev.clientX - rect.left - fl.margin.l;
        if (px < 0 || px > fl.xaxis._length) return;
        setAlphaNear(fl.xaxis.p2l(px));
      });
    }
  }

  function renderKLLegend(hasEnvelope) {
    const line = (color, dash, width = 2) =>
      `<svg width="26" height="8" aria-hidden="true"><line x1="1" y1="4" x2="25" y2="4" stroke="${color}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ""}/></svg>`;
    const ink2 = css("--ink-2");
    const items = state.data.methods.map((m) => `<span>${line(colorOf(m), null, 3)}${m}</span>`);
    if (state.refined && hasRefined()) items.push('<span class="mono">baselines refined by AtomSD</span>');
    items.push('<i class="sep" aria-hidden="true"></i>');
    if (state.klMode !== "test") items.push(`<span>${line(ink2, null)}training KL</span>`);
    if (state.klMode !== "train") items.push(`<span>${line(ink2, "5 3")}held-out KL</span>`);
    items.push(`<span><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4" fill="none" stroke="${ink2}" stroke-width="1.3"/></svg>no subgroup ≥ α</span>`);
    if (hasEnvelope && state.klMode !== "test") items.push(`<span>${line(colorOf("AtomSD"), "1.5 2.5", 1.5)}AtomSD best feasible so far (derived)</span>`);
    $("#kl-legend").innerHTML = items.join("");
  }

  function setAlphaNear(x) {
    const xs = state.data.alphas;
    let best = 0;
    xs.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(xs[best] - x)) best = i; });
    state.alphaIdx = best;
    queueRender(["cards", "panels", "kl", "atoms", "matrix", "alpha"]);
  }

  function renderAtoms() {
    const d = state.data, fold = foldData(), sub = current("AtomSD"), color = colorOf("AtomSD");
    const members = sub ? decodeMembers(sub.members, d.n) : null;
    const full = new Set(sub ? sub.full_atoms : []), partial = sub ? sub.partial_atom : null;
    const [xt, yt, xr, yr] = axisTitles(), L = baseLayout();
    const axisCol = css("--axis");
    let shapes = [];
    if (state.view === "pair") {
      for (const atom of fold.atoms) {
        if (!atom.box) continue;
        const inFull = full.has(atom.id);
        shapes = shapes.concat(boxShapes([{ kind: "full", box: atom.box }], inFull ? color : axisCol,
          { lineColor: inFull ? color : axisCol, width: inFull ? 1.6 : 1, dash: inFull ? "solid" : "dot", fill: inFull }));
      }
      if (sub) shapes = shapes.concat(boxShapes(sub.boxes.filter((b) => b.kind === "partial"), color, { width: 2 }));
    }
    const layout = { ...L, margin: { l: 50, r: 10, t: 8, b: 40 }, xaxis: L.ax(xt, xr), yaxis: L.ax(yt, yr), shapes };
    delete layout.ax;
    Plotly.react($("#atoms-chart"), scatterTraces(members, color, true), layout, PLOT_CONFIG);

    const rows = [...fold.atoms].sort((a, b) => (b.KL_train ?? -1e9) - (a.KL_train ?? -1e9)).map((a) => {
      const st = full.has(a.id) ? "full" : a.id === partial ? "partial" : "out";
      const label = st === "full" ? "used whole" : st === "partial" ? "used in part" : "not used";
      return `<tr class="is-${st}"><td>${a.id}</td><td>${a.n_train}</td><td>${fmt(a.KL_train)}</td><td>${fmt(a.KL_test)}</td>` +
        `<td><span class="state ${st}"><i></i>${label}</span></td></tr>`;
    });
    $("#atoms-table tbody").innerHTML = rows.join("");
  }

  function renderMatrix() {
    const d = state.data, m = state.matrixMethod, sub = current(m), color = colorOf(m);
    const members = sub ? decodeMembers(sub.members, d.n) : null;
    const p = d.features.length, wrap = $("#matrix");
    wrap.style.gridTemplateColumns = `56px repeat(${p - 1}, minmax(88px, 150px))`;
    wrap.innerHTML = "";
    // Header row: x features 1..p-1
    wrap.appendChild(Object.assign(document.createElement("div"), { className: "lab" }));
    for (let j = 1; j < p; j++) wrap.appendChild(Object.assign(document.createElement("div"), { className: "lab", textContent: d.features[j] }));
    const sets = pointSets(members);
    let pts = [...sets.bgTrain, ...sets.bgTest];
    if (pts.length > MAX_THUMB_POINTS) pts = pts.filter((_, k) => k % Math.ceil(pts.length / MAX_THUMB_POINTS) === 0);
    const mem = [...sets.memTrain, ...sets.memTest];
    for (let i = 0; i < p - 1; i++) {
      wrap.appendChild(Object.assign(document.createElement("div"), { className: "lab", textContent: d.features[i] }));
      for (let j = 1; j < p; j++) {
        if (j <= i) { wrap.appendChild(document.createElement("div")); continue; }
        const cell = document.createElement("button");
        cell.type = "button"; cell.className = "cell";
        cell.setAttribute("aria-label", `${d.features[i]} × ${d.features[j]}`);
        cell.setAttribute("aria-pressed", String(state.fx === i && state.fy === j));
        cell.addEventListener("click", () => {
          if (state.view !== "pair") setView("pair");
          setPair(i, j);
          document.querySelector("#methods-title").scrollIntoView({ behavior: "smooth", block: "start" });
        });
        const cv = document.createElement("canvas");
        cell.appendChild(cv);
        wrap.appendChild(cell);
        requestAnimationFrame(() => drawThumb(cv, i, j, pts, mem, sub, color));
      }
    }
  }

  function drawThumb(cv, fi, fj, pts, mem, sub, color) {
    const d = state.data, dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    cv.width = w * dpr; cv.height = h * dpr;
    const g = cv.getContext("2d"); g.scale(dpr, dpr);
    const xr = featureRange(fi), yr = featureRange(fj), pad = 4;
    const sx = (v) => pad + ((v - xr[0]) / (xr[1] - xr[0])) * (w - 2 * pad);
    const sy = (v) => h - pad - ((v - yr[0]) / (yr[1] - yr[0])) * (h - 2 * pad);
    g.fillStyle = css("--bg-point");
    for (const i of pts) g.fillRect(sx(d.X[i][fi]) - 1, sy(d.X[i][fj]) - 1, 2, 2);
    g.fillStyle = edgeOf(color);
    for (const i of mem) g.fillRect(sx(d.X[i][fi]) - 1.2, sy(d.X[i][fj]) - 1.2, 2.4, 2.4);
    if (sub) {
      g.strokeStyle = edgeOf(color); g.lineWidth = 1.3;
      for (const b of sub.boxes) {
        const bx = b.box[fi], by = b.box[fj];
        const x0 = sx(bx[0] ?? xr[0]), x1 = sx(bx[1] ?? xr[1]), y0 = sy(by[0] ?? yr[0]), y1 = sy(by[1] ?? yr[1]);
        g.setLineDash(b.kind === "partial" ? [4, 3] : []);
        g.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
      }
    }
  }

  // ------------------------------------------------------------------ static figure & text
  /** Fig. 1: data -> atoms -> selected atoms (whole + one partial), drawn from a fixed toy partition. */
  function drawMethodFigure() {
    const svg = $("#method-svg");
    if (!svg) return;
    const NS = "http://www.w3.org/2000/svg";
    const accent = colorOf("AtomSD"), bg = css("--bg-point"), axis = css("--axis"), ink = css("--ink");
    svg.innerHTML = "";
    const el = (tag, attrs, parent = svg) => {
      const e = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      parent.appendChild(e);
      return e;
    };
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const pts = Array.from({ length: 150 }, () => [rnd(), rnd()]);
    const atoms = [[0, 0.45, 0, 0.5], [0.45, 1, 0, 0.35], [0.45, 1, 0.35, 0.7], [0, 0.3, 0.5, 1], [0.3, 0.45, 0.5, 1], [0.45, 1, 0.7, 1]];
    const full = [2, 4], partial = [0, 0.45, 0.3, 0.5];
    const inBox = (p, b) => p[0] >= b[0] && p[0] < b[1] && p[1] >= b[2] && p[1] < b[3];
    const member = (p) => full.some((k) => inBox(p, atoms[k])) || inBox(p, partial);
    const W = 250, H = 190, Y0 = 48, xs = [22, 325, 628];
    const titles = ["(a) data, target Y", "(b) learn atoms", "(c) select atoms at α"];
    xs.forEach((x0, k) => {
      const g = el("g", { transform: `translate(${x0},${Y0})` });
      el("rect", { x: 0, y: 0, width: W, height: H, fill: "none", stroke: axis, "stroke-width": 1, rx: 4 }, g);
      const X = (u) => u * W, Yp = (v) => H - v * H;
      if (k >= 1) {
        atoms.forEach((b, i) => {
          const sel = k === 2 && full.includes(i);
          el("rect", { x: X(b[0]), y: Yp(b[3]), width: X(b[1]) - X(b[0]), height: Yp(b[2]) - Yp(b[3]),
            fill: sel ? hexA(accent, 0.14) : "none", stroke: sel ? accent : axis, "stroke-width": sel ? 1.8 : 1,
            "stroke-dasharray": sel || k === 1 ? "" : "2 3" }, g);
        });
      }
      if (k === 2) {
        el("rect", { x: X(partial[0]), y: Yp(partial[3]), width: X(partial[1]) - X(partial[0]), height: Yp(partial[2]) - Yp(partial[3]),
          fill: hexA(accent, 0.08), stroke: accent, "stroke-width": 1.8, "stroke-dasharray": "5 3" }, g);
      }
      for (const p of pts) {
        const on = k === 2 && member(p);
        // Panels (a, b): colour by Y (light = low, dark = high); Y is high inside the selected region.
        const yv = member(p) ? 0.75 + 0.25 * rnd() : 0.35 * rnd();
        const fill = k === 2 ? (on ? accent : bg) : rampY(yv);
        el("circle", { cx: X(p[0]), cy: Yp(p[1]), r: on ? 2.8 : 2.4, fill }, g);
      }
      const t = el("text", { x: x0, y: 34, class: "ttl" });
      t.textContent = titles[k];
    });
    // Arrows between panels
    for (const x of [22 + W + 10, 325 + W + 10]) {
      el("line", { x1: x, y1: Y0 + H / 2, x2: x + 30, y2: Y0 + H / 2, stroke: ink, "stroke-width": 1.4 });
      el("path", { d: `M${x + 30} ${Y0 + H / 2 - 4} L${x + 37} ${Y0 + H / 2} L${x + 30} ${Y0 + H / 2 + 4} Z`, fill: ink });
    }
    const cap = [["CDTree", 325 + W / 2], ["GAP", 628 + W / 2]];
    for (const [txt, cx] of cap) {
      const t = el("text", { x: cx, y: Y0 + H + 22, "text-anchor": "middle" });
      t.textContent = txt;
    }
  }

  /** Sequential blue ramp (reference palette steps 150 -> 650) for t in [0, 1]. */
  function rampY(t) {
    const a = [0xb6, 0xd5, 0xf8], b = [0x0f, 0x4a, 0x96];
    const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function renderDatasetDesc() {
    const d = state.data;
    const feats = d.features.map((f) => `<span class="mono">${f}</span>`).join(", ");
    $("#dataset-desc").innerHTML =
      `<strong>${d.title}</strong> · ${d.n.toLocaleString()} rows · features ${feats} · target <span class="mono">${d.target}</span> ` +
      `(column names as in <span class="mono">dataset/${d.dataset}.csv</span>).`;
  }

  // ------------------------------------------------------------------ loading
  async function loadDataset(key) {
    state.ds = key;
    $("#status-line").textContent = "Loading…";
    let data = datasetCache.get(key);
    if (!data) {
      try {
        const res = await fetch(`data/${key}.json`, { cache: "no-cache" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        data = await res.json();
      } catch (err) {
        $("#status-line").textContent = `Could not load data for ${key} (${err.message}).`;
        return;
      }
      if (data.display_sample) {
        data._inSample = new Uint8Array(data.n);
        for (const i of data.display_sample) data._inSample[i] = 1;
      }
      datasetCache.set(key, data);
    }
    if (state.ds !== key) return;
    state.data = data;
    state.fold = data.default_fold;
    const start = data.alphas.indexOf(50);
    state.alphaIdx = start >= 0 ? start : 0;
    state.matrixMethod = "AtomSD";
    [state.fx, state.fy] = defaultPair();
    buildDatasetControls();
    buildCards();
    renderDatasetDesc();
    queueRender(["all"]);
  }

  function init() {
    buildStaticControls();
    $("#pair-control").hidden = state.view !== "pair";
    const fromHash = DATASETS.find((x) => `#${x.key}` === location.hash);
    loadDataset(fromHash ? fromHash.key : DATASETS[0].key);
    drawMethodFigure();
    const copyBtn = $("#copy-bib");
    if (copyBtn) copyBtn.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText($("#bib-text").textContent); copyBtn.textContent = "copied"; }
      catch { copyBtn.textContent = "select & copy"; }
      setTimeout(() => { copyBtn.textContent = "copy"; }, 1500);
    });
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", () => { drawMethodFigure(); if (state.data) queueRender(["all"]); });
    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => { if (state.data) { buildTicks(); equalizeCards(); queueRender(["matrix"]); } }, 150);
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
