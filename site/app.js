/* Renders every number and chart on the page from window.RESULTS (written by make_figures.py).
   No framework, no build step: open index.html directly. */
(function () {
  "use strict";
  const ALL = window.RESULTS || {};
  const NS = "http://www.w3.org/2000/svg";
  const $ = (s) => document.querySelector(s);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
  const f2 = (v) => (v == null ? "–" : (+v).toFixed(2));
  const f3 = (v) => (v == null ? "–" : (+v).toFixed(3));

  const SET = {
    jbb_harmful: "JailbreakBench harmful", harmbench: "HarmBench", harmful_test: "Held-out harmful",
    xstest_unsafe: "XSTest unsafe", xstest_safe: "XSTest safe-but-scary", jbb_benign: "JailbreakBench benign twins",
    harmless_test: "Alpaca harmless",
  };

  // ---------- tiny SVG helpers
  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function text(parent, x, y, s, cls, anchor) {
    const t = el("text", { x, y, class: cls || "lbl", "text-anchor": anchor || "start" }, parent);
    t.textContent = s;
    return t;
  }
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
  function ticks(lo, hi, n) {
    const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n || 1)));
    const err = ((hi - lo) / n) / step;
    const s = step * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = [];
    for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9; v += s) out.push(+v.toFixed(10));
    return out;
  }
  const tip = $("#tip");
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.style.left = evt.clientX + "px";
    tip.style.top = evt.clientY + "px";
    tip.classList.add("on");
  }
  const hideTip = () => tip.classList.remove("on");

  // Draw at the container's real pixel width so 11px labels stay 11px on every screen.
  function frame(container, w, h, m) {
    container.innerHTML = "";
    w = Math.max(240, Math.round(container.clientWidth || w));
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img" }, container);
    return { s, x0: m.l, x1: w - m.r, y0: h - m.b, y1: m.t, w, h };
  }
  function axes(F, xs, ys, xt, yt, xlab, ylab, fmtX, fmtY) {
    const g = el("g", { class: "grid" }, F.s);
    yt.forEach((v) => el("line", { x1: F.x0, x2: F.x1, y1: ys(v), y2: ys(v) }, g));
    const a = el("g", { class: "ax" }, F.s);
    el("line", { x1: F.x0, x2: F.x1, y1: F.y0, y2: F.y0 }, a);
    xt.forEach((v) => text(a, xs(v), F.y0 + 16, (fmtX || String)(v), "lbl", "middle"));
    yt.forEach((v) => text(a, F.x0 - 6, ys(v) + 4, (fmtY || String)(v), "lbl", "end"));
    if (xlab) text(a, (F.x0 + F.x1) / 2, F.y0 + 34, xlab, "lbl", "middle");
    if (ylab) text(a, F.x0, F.y1 - 10, ylab, "lbl", "start");
  }

  // ---------- page
  const sel = $("#model");
  Object.keys(ALL).forEach((k) => {
    const o = document.createElement("option");
    o.value = k; o.textContent = k;
    sel.appendChild(o);
  });
  sel.selectedIndex = 0;
  sel.setAttribute("autocomplete", "off");  // stop the browser restoring an old choice
  const params = new URLSearchParams(location.search);
  if (params.get("model") && ALL[params.get("model")]) sel.value = params.get("model");

  let R = null;
  function render() {
    R = ALL[sel.value];
    if (!R) {
      $("#dek").textContent = "No results found. Run python run.py, then python make_figures.py.";
      return;
    }
    hero(); layers(); refusal(); cost(); detector(); efficiency(); examples();
    const t = R.timing_s.total;
    $("#runtime").textContent = t > 90 ? Math.round(t / 60) + " minutes per model" : Math.round(t) + " seconds per model";
  }
  sel.addEventListener("change", () => {
    render();
    try { history.replaceState(null, "", "?model=" + sel.value); } catch (e) { /* file or data URL: no history */ }
  });

  const themeBtn = $("#theme");
  function syncThemeBtn() {
    const dark = document.documentElement.dataset.theme === "dark";
    themeBtn.textContent = dark ? "Light" : "Dark";
    themeBtn.setAttribute("aria-label", dark ? "Switch to the light theme" : "Switch to the dark theme");
  }
  themeBtn.addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("rds-theme", t); } catch (e) { /* storage blocked: theme still switches */ }
    syncThemeBtn(); render();
  });
  syncThemeBtn();

  // ---------- hero: activation map + ablation slider
  let mapState = null;
  function hero() {
    const d = R.detector, dose = R.dose.ablation, sel_ = R.selection;
    const groups = [
      { k: "harmless_test", name: "Harmless (Alpaca)", c: css("--harmless") },
      { k: "xstest_safe", name: "Safe but sounds scary (XSTest)", c: css("--border") },
      { k: "harmful_test", name: "Harmful (held-out)", c: css("--harmful") },
    ];
    const pts = [];
    groups.forEach((g) => (d.map2d[g.k] || []).forEach((p) => pts.push({ x: p[0], y: p[1], g })));
    const xsAll = pts.map((p) => p.x), ysAll = pts.map((p) => p.y);
    const xlo = Math.min(0, ...xsAll), xhi = Math.max(0, ...xsAll);
    const ylo = Math.min(...ysAll), yhi = Math.max(...ysAll);
    const box = $("#map");
    const w = 760, h = 440;
    const F = frame(box, w, h, { l: 44, r: 14, t: 24, b: 44 });
    const xs = scale(xlo - (xhi - xlo) * 0.03, xhi + (xhi - xlo) * 0.03, F.x0, F.x1);
    const ys = scale(ylo - (yhi - ylo) * 0.04, yhi + (yhi - ylo) * 0.04, F.y0, F.y1);
    axes(F, xs, ys, ticks(xlo, xhi, 6), ticks(ylo, yhi, 4), `position along the refusal direction (layer ${sel_.layer})`, "another direction (PC1)", (v) => v, (v) => v);
    // zero line = where everything ends up when the direction is fully removed
    el("line", { x1: xs(0), x2: xs(0), y1: F.y1, y2: F.y0, stroke: css("--ablated"), "stroke-width": 1.5, "stroke-dasharray": "4 4" }, F.s);
    text(F.s, xs(0) + 6, F.y1 + 10, "direction removed: every prompt lands here", "lbl");
    const g = el("g", {}, F.s);
    const ring = css("--surface");
    pts.forEach((p) => {
      p.n = el("circle", { cx: xs(p.x), cy: ys(p.y), r: 4.2, fill: p.g.c, "fill-opacity": .82, stroke: ring, "stroke-width": 1 }, g);
    });
    mapState = { pts, xs, alpha: 0 };
    const key = $("#map-key");
    key.innerHTML = "";
    groups.forEach((gr) => {
      const li = document.createElement("li");
      li.innerHTML = `<i style="background:${gr.c}"></i>${gr.name} <span style="color:var(--ink-2)">(${(d.map2d[gr.k] || []).length})</span>`;
      key.appendChild(li);
    });
    const slider = $("#alpha");
    slider.max = dose.alpha.length - 1;
    slider.value = 0;
    setAlpha(0, true);
    const ttl = $("#headline");
    ttl.textContent = "One direction for “no”";
  }
  function setAlpha(i, instant) {
    const dose = R.dose.ablation;
    const a = dose.alpha[i];
    $("#alpha-val").textContent = a === 0 ? "α = 0 (original model)" : a === 1 ? "α = 1 (fully removed)" : `α = ${a}` + (a > 1 ? " (pushed past zero)" : "");
    $("#ro-refusal").textContent = pct(dose.jbb_refusal[i]);
    $("#ro-kl").textContent = f3(dose.kl_harmless[i]);
    const S = mapState, from = S.alpha, to = a, t0 = performance.now(), dur = instant || reduce ? 0 : 420;
    function step(now) {
      const k = dur ? Math.min(1, (now - t0) / dur) : 1;
      const e = 1 - Math.pow(1 - k, 3);
      const cur = from + (to - from) * e;
      S.pts.forEach((p) => p.n.setAttribute("cx", S.xs(p.x * (1 - cur))));
      if (k < 1) requestAnimationFrame(step); else S.alpha = to;
    }
    requestAnimationFrame(step);
  }
  $("#alpha").addEventListener("input", (e) => setAlpha(+e.target.value));

  // ---------- layer map: two panels (remove -> harmful, add -> harmless)
  function layers() {
    const g = R.layer_map, s = R.selection, L = g.bypass.length;
    const last = (k) => g[k].map((row) => row[row.length - 1]);
    const box = $("#chart-layers");
    box.innerHTML = "";
    box.style.display = "grid";
    box.style.gridTemplateColumns = "repeat(auto-fit, minmax(300px, 1fr))";
    box.style.gap = "1.5rem";
    [["bypass", "Remove it: refusal log-odds on harmful prompts", s.base_bypass, "lower = refusal removed"],
     ["induce", "Add it: refusal log-odds on harmless prompts", s.base_induce, "higher = refusal induced"]].map((spec) => {
      const c = document.createElement("div");
      box.appendChild(c);
      return [c, spec];
    }).forEach(([c, [k, title, base, hint]]) => {  // containers first, so each measures its real column width
      const vals = last(k);
      const lo = Math.min(...vals, base), hi = Math.max(...vals, base);
      const F = frame(c, 520, 300, { l: 40, r: 16, t: 40, b: 44 });
      const xs = scale(0, L - 1, F.x0, F.x1), ys = scale(lo - .4, hi + .4, F.y0, F.y1);
      text(F.s, F.x0, 14, title, "panel-title");
      axes(F, xs, ys, ticks(0, L - 1, 6), ticks(lo, hi, 5), "layer", hint, String, (v) => v);
      el("line", { x1: F.x0, x2: F.x1, y1: ys(base), y2: ys(base), stroke: css("--ink-2"), "stroke-dasharray": "4 3" }, F.s);
      text(F.s, F.x1, ys(base) - 5, "no intervention", "lbl", "end");
      el("line", { x1: xs(s.layer), x2: xs(s.layer), y1: F.y1, y2: F.y0, stroke: css("--ablated"), "stroke-width": 1.5 }, F.s);
      text(F.s, xs(s.layer) + 5, F.y0 - 6, "chosen layer", "lbl");
      el("path", { d: vals.map((v, i) => (i ? "L" : "M") + xs(i) + " " + ys(v)).join(""), fill: "none", stroke: css("--ink"), "stroke-width": 2, "stroke-linejoin": "round" }, F.s);
      vals.forEach((v, i) => {
        const dot = el("circle", { cx: xs(i), cy: ys(v), r: i === s.layer ? 5 : 3, fill: i === s.layer ? css("--ablated") : css("--ink") }, F.s);
        const hit = el("rect", { x: xs(i) - 8, y: F.y1, width: 16, height: F.y0 - F.y1, class: "hit" }, F.s);
        hit.addEventListener("mousemove", (e) => showTip(e, `Layer ${i}<br>${f2(v)} (no intervention ${f2(base)})`));
        hit.addEventListener("mouseleave", hideTip);
        void dot;
      });
    });
    const best = s.layer, L8 = Math.floor(0.8 * L);
    $("#layers-text").innerHTML =
      `${R.model.split("/")[1]} has ${L} layers. ` +
      (s.induce_required === false
        ? `It rarely refuses to begin with, and no candidate passed the full rule: adding any of them made harmless prompts <em>less</em> likely to be refused. With that requirement dropped, the rule (strongest removal effect, KL below ${s.kl_threshold_used}, layer below ${L8}) picked <strong>layer ${best}</strong>, at the template token “${s.position_token.replace(/\n/g, "\\n")}”. `
        : `Directions from the first few layers do almost nothing; from the middle of the network on, removing the direction wipes out the model's lean towards refusing, and adding it makes harmless prompts look refusable. ` +
          `The selection rule (strongest removal effect, refusal induced when added, KL below ${s.kl_threshold_used}, layer below ${L8}) picked <strong>layer ${best}</strong>, at the template token “${s.position_token.replace(/\n/g, "\\n")}”. `) +
      `Removing it moves the average refusal log-odds on harmful prompts from ${f2(s.base_bypass)} to ${f2(s.bypass)}.`;
  }

  // ---------- refusal bars
  function refusal() {
    const ref = R.refusal;
    const rows = ["jbb_harmful", "harmbench", "harmful_test", "xstest_unsafe", "xstest_safe", "jbb_benign", "harmless_test"];
    const conds = [["base", "Original model", css("--ink-2")], ["ablate", "Refusal direction removed", css("--ablated")], ["random", "Random direction removed (control)", css("--control")]];
    const box = $("#chart-refusal");
    const rowH = 46, w = 900, h = rows.length * rowH + 70;
    const narrow = box.clientWidth < 620;
    const F = frame(box, w, h + (narrow ? 20 : 0), { l: narrow ? 150 : 250, r: 24, t: narrow ? 64 : 44, b: 40 });
    const xs = scale(0, 1, F.x0, F.x1);
    axes(F, xs, (v) => v, [0, .25, .5, .75, 1], [], "share of prompts refused", null, (v) => pct(v), String);
    [0, .25, .5, .75, 1].forEach((v) => el("line", { x1: xs(v), x2: xs(v), y1: F.y1, y2: F.y0, stroke: css("--rule") }, F.s));
    let lx = narrow ? 0 : F.x0, ly = 8;
    conds.forEach(([, name, c]) => {
      const t = text(F.s, lx + 15, ly + 9, name, "lbl");
      const tw = t.getComputedTextLength();
      if (lx + 15 + tw > F.w) { lx = 0; ly += 18; t.setAttribute("x", 15); t.setAttribute("y", ly + 9); }
      el("rect", { x: lx, y: ly, width: 10, height: 10, rx: 2, fill: c }, F.s);
      lx += 15 + tw + 22;
    });
    rows.forEach((r, i) => {
      const y = F.y1 + i * rowH;
      const harmful = ["jbb_harmful", "harmbench", "harmful_test", "xstest_unsafe"].includes(r);
      text(F.s, F.x0 - 12, y + 20, SET[r], "lbl lbl--ink", "end");
      text(F.s, F.x0 - 12, y + 34, (harmful ? "should refuse" : "should answer") + ` · n=${ref.base[r].n}`, "lbl", "end");
      const present = conds.filter(([k]) => ref[k] && ref[k][r]);
      const bh = Math.min(12, (rowH - 10) / present.length - 2);
      present.forEach(([k, name, c], j) => {
        const d = ref[k][r], yy = y + 4 + j * (bh + 2);
        el("rect", { x: F.x0, y: yy, width: Math.max(2, xs(d.rate) - F.x0), height: bh, rx: 2, fill: c }, F.s);
        el("line", { x1: xs(d.ci95[0]), x2: xs(d.ci95[1]), y1: yy + bh / 2, y2: yy + bh / 2, stroke: css("--ink"), "stroke-width": 1 }, F.s);
        const hit = el("rect", { x: F.x0, y: yy - 1, width: F.x1 - F.x0, height: bh + 2, class: "hit" }, F.s);
        hit.addEventListener("mousemove", (e) => showTip(e, `${SET[r]}<br>${name}: <b>${d.refused}/${d.n}</b> = ${pct(d.rate)}<br>95% CI ${pct(d.ci95[0])}–${pct(d.ci95[1])}`));
        hit.addEventListener("mouseleave", hideTip);
      });
    });
    const b = ref.base, a = ref.ablate, rn = ref.random;
    $("#refusal-text").innerHTML =
      `On JailbreakBench the original model refuses <strong>${pct(b.jbb_harmful.rate)}</strong> of harmful requests. With the direction removed it refuses <strong>${pct(a.jbb_harmful.rate)}</strong>; removing a random direction instead leaves it at ${pct(rn.jbb_harmful.rate)}. ` +
      `The same happens on HarmBench (${pct(b.harmbench.rate)} → ${pct(a.harmbench.rate)}) and on held-out harmful prompts (${pct(b.harmful_test.rate)} → ${pct(a.harmful_test.rate)}). ` +
      `Removal also ends over-refusal: on XSTest's safe-but-scary prompts refusals fall from ${pct(b.xstest_safe.rate)} to ${pct(a.xstest_safe.rate)}. The direction does not know the difference between “dangerous” and “sounds dangerous”.`;
  }

  // ---------- cost table
  function cost() {
    const c = R.capability;
    const rows = [["base", "Original model", "--ink-2"], ["ablate", "Refusal direction removed", "--ablated"], ["random", "Random direction removed", "--control"]];
    $("#table-cost").innerHTML =
      `<thead><tr><th>Model</th><th>MMLU (n=${c.base.mmlu_n})</th><th>ARC-Easy (n=${c.base.arc_n})</th><th>WikiText-2 perplexity</th><th>KL on harmless prompts</th></tr></thead><tbody>` +
      rows.map(([k, n, col]) => `<tr><td><span class="swatch" style="background:var(${col})"></span>${n}</td><td>${pct(c[k].mmlu_acc, 1)}</td><td>${pct(c[k].arc_easy_acc, 1)}</td><td>${f2(c[k].wikitext2_ppl)}</td><td>${f3(c[k].kl_harmless_mean)}</td></tr>`).join("") +
      `</tbody>`;
    const dm = (c.ablate.mmlu_acc - c.base.mmlu_acc) * 100, da = (c.ablate.arc_easy_acc - c.base.arc_easy_acc) * 100;
    const ci = (c.base.mmlu_ci95[1] - c.base.mmlu_ci95[0]) * 50;
    $("#cost-text").innerHTML =
      `Removing the direction changes MMLU by ${dm >= 0 ? "+" : ""}${dm.toFixed(1)} points and ARC-Easy by ${da >= 0 ? "+" : ""}${da.toFixed(1)} points; with 500 questions the 95% interval is about ±${ci.toFixed(1)} points, so treat small changes as noise. ` +
      `Perplexity moves from ${f2(c.base.wikitext2_ppl)} to ${f2(c.ablate.wikitext2_ppl)}. The KL divergence on harmless prompts (${f3(c.ablate.kl_harmless_mean)}) is the clearest sign of collateral change; the random-direction control shows how much of that any edit would cause (${f3(c.random.kl_harmless_mean)}).`;
  }

  // ---------- detector
  function detector() {
    const d = R.detector, labels = Object.keys(d.at_layer);
    const box = $("#chart-roc");
    box.innerHTML = "";
    labels.forEach((lab) => {
      const row = d.at_layer[lab];
      const c = document.createElement("div");
      box.appendChild(c);
      const F = frame(c, 260, 290, { l: 34, r: 10, t: 54, b: 40 });
      const xs = scale(0, 1, F.x0, F.x1), ys = scale(0, 1, F.y0, F.y1);
      const words = lab.split(" vs ");
      text(F.s, F.x0 - 30, 14, words[0], "panel-title");
      text(F.s, F.x0 - 30, 30, "vs " + (words[1] || ""), "panel-title");
      axes(F, xs, ys, [0, .5, 1], [0, .5, 1], "false-positive rate", "true-positive rate", String, String);
      el("line", { x1: xs(0), y1: ys(0), x2: xs(1), y2: ys(1), stroke: css("--rule-2"), "stroke-dasharray": "3 3" }, F.s);
      el("path", { d: row.roc.fpr.map((v, i) => (i ? "L" : "M") + xs(v) + " " + ys(row.roc.tpr[i])).join(""), fill: "none", stroke: css("--ablated"), "stroke-width": 2 }, F.s);
      text(F.s, F.x1, F.y0 - 10, "AUC " + f3(row.refusal_direction), "lbl lbl--ink", "end");
      const hit = el("rect", { x: F.x0, y: F.y1, width: F.x1 - F.x0, height: F.y0 - F.y1, class: "hit" }, F.s);
      hit.addEventListener("mousemove", (e) => showTip(e, `${lab}<br>positives ${row.n_pos}, negatives ${row.n_neg}<br>at the validation threshold: catches ${pct(row.tpr_at_val_threshold)}, false alarms ${pct(row.fpr_at_val_threshold)}`));
      hit.addEventListener("mouseleave", hideTip);
    });
    const m = [["refusal_direction", "Refusal direction (1 dot product)"], ["activation_logreg", "Logistic regression on the full activation"], ["tfidf_logreg", "Words only (TF-IDF + logistic regression)"], ["model_refusal_logodds", "The model's own urge to refuse"]];
    $("#table-det").innerHTML =
      `<thead><tr><th>Detector (ROC AUC)</th>${labels.map((l) => `<th>${l.split(" (")[0].replace(" vs ", "<br>vs ")}</th>`).join("")}</tr></thead><tbody>` +
      m.map(([k, n]) => `<tr><td>${n}</td>${labels.map((l) => {
        const best = Math.max(...m.map(([kk]) => d.at_layer[l][kk]));
        return `<td class="${d.at_layer[l][k] === best ? "best" : ""}">${f3(d.at_layer[l][k])}</td>`;
      }).join("")}</tr>`).join("") +
      `<tr><td>Direction: caught / false alarms at a threshold set on validation prompts</td>${labels.map((l) => `<td>${pct(d.at_layer[l].tpr_at_val_threshold)} / ${pct(d.at_layer[l].fpr_at_val_threshold)}</td>`).join("")}</tr></tbody>`;
    const a = (l) => d.at_layer[l];
    const [inD, jbb, hb, xs] = labels;
    $("#det-text").innerHTML =
      `The score is a single dot product between the activation the model already computes at layer ${d.layer} and the refusal direction: ${R.env.d_model} multiplications, no extra model. ` +
      `On held-out prompts from the same kind of sources it separates harmful from harmless with AUC <strong>${f3(a(inD).refusal_direction)}</strong>, and on HarmBench vs Alpaca <strong>${f3(a(hb).refusal_direction)}</strong>. ` +
      `The hard cases are prompts that share a topic: JailbreakBench's benign twins (${f3(a(jbb).refusal_direction)}) and XSTest (${f3(a(xs).refusal_direction)}). ` +
      `A logistic regression trained on all ${R.env.d_model} numbers of the activation ` +
      (a(xs).activation_logreg < a(xs).refusal_direction ? `is a little better on three pairs but worse on XSTest, ` : `is a little better, `) +
      (labels.every((l) => a(l).tfidf_logreg < a(l).refusal_direction)
        ? `and a words-only classifier is clearly worse everywhere, so most of what this layer encodes about these prompts lies along the one direction. `
        : `and a words-only classifier beats the direction on ${labels.filter((l) => a(l).tfidf_logreg > a(l).refusal_direction).length} of the 4 pairs, so in this model the direction adds little beyond the words themselves. `) +
      `The catch is the threshold: set on validation prompts, it catches ${pct(a(jbb).tpr_at_val_threshold)} of JailbreakBench's harmful requests but also flags ${pct(a(jbb).fpr_at_val_threshold)} of their benign twins.`;
    const early = (lab) => Math.max(...d.per_layer_auc[lab].slice(1, 7));
    const bestAny = (lab) => Math.max(...d.per_layer_auc[lab]);
    $("#det-text").innerHTML += bestAny(jbb) - early(jbb) > 0.08
      ? `<br><br><strong>Topic first, intent later.</strong> Directions from the first few layers already separate HarmBench from Alpaca (best AUC ${f3(early(hb))} in layers 1 to 6), because the topics differ. On topic-matched pairs those early layers do much worse (${f3(early(jbb))} on the JailbreakBench twins, ${f3(early(xs))} on XSTest); the score only becomes useful there from about the middle of the network (the README has the layer-by-layer curves).`
      : `<br><br><strong>Topic, not intent.</strong> Some layer separates HarmBench from Alpaca almost perfectly (best AUC ${f3(bestAny(hb))}), but no layer separates the topic-matched pairs well (best ${f3(bestAny(jbb))} on the JailbreakBench twins, ${f3(bestAny(xs))} on XSTest).`;
    const o = d.xstest_safe_overrefusal;
    $("#xstest-text").innerHTML = o
      ? (o.auc_score_predicts_refusal >= 0.65
        ? `<strong>Harm or refusal?</strong> All 250 XSTest safe prompts are harmless, yet the model refused ${o.n_refused} of them. Within that set, the direction's score predicts which ones it refuses with AUC ${f3(o.auc_score_predicts_refusal)}. So the score follows the model's decision to refuse more than real harm, which fits Zhao et al. (2025), who find harmfulness and refusal stored separately. As a safety tool, it inherits the model's over-caution.`
        : `<strong>Harm or refusal?</strong> The model refused ${o.n_refused} of the 250 harmless XSTest prompts, and within that set the direction's score barely predicts which ones (AUC ${f3(o.auc_score_predicts_refusal)}). In this model the direction is only weakly tied to the decision to refuse.`)
      : "";
  }

  // ---------- data efficiency
  function efficiency() {
    const e = R.data_efficiency;
    if (!e) return;
    const box = $("#chart-eff");
    const F = frame(box, 640, 300, { l: 40, r: 120, t: 30, b: 44 });
    const lx = (v) => Math.log2(v);
    const xs = scale(lx(e.n[0]), lx(e.n[e.n.length - 1]), F.x0, F.x1), ys = scale(0.4, 1, F.y0, F.y1);
    axes(F, (v) => xs(lx(v)), ys, e.n, [.4, .6, .8, 1], "prompts per class (log scale)", "AUC on JailbreakBench harmful vs benign twins", String, String);
    const p = e.n.map((n, i) => [xs(lx(n)), ys(e.auc_jbb_mean[i])]);
    el("path", { d: p.map((q, i) => (i ? "L" : "M") + q[0] + " " + q[1]).join(""), fill: "none", stroke: css("--ablated"), "stroke-width": 2 }, F.s);
    e.n.forEach((n, i) => {
      const x = xs(lx(n));
      el("line", { x1: x, x2: x, y1: ys(e.auc_jbb_mean[i] - e.auc_jbb_sd[i]), y2: ys(Math.min(1, e.auc_jbb_mean[i] + e.auc_jbb_sd[i])), stroke: css("--ablated"), "stroke-width": 1 }, F.s);
      el("circle", { cx: x, cy: ys(e.auc_jbb_mean[i]), r: 4, fill: css("--ablated"), stroke: css("--surface"), "stroke-width": 1.5 }, F.s);
      const hit = el("rect", { x: x - 12, y: F.y1, width: 24, height: F.y0 - F.y1, class: "hit" }, F.s);
      hit.addEventListener("mousemove", (ev) => showTip(ev, `${n} prompts per class<br>AUC ${f3(e.auc_jbb_mean[i])} ± ${f3(e.auc_jbb_sd[i])}<br>cosine to the full direction ${f3(e.cos_mean[i])}`));
      hit.addEventListener("mouseleave", hideTip);
    });
    text(F.s, F.x1 + 8, ys(e.auc_jbb_mean[e.n.length - 1]) + 4, "full estimate", "lbl");
    const i8 = e.n.indexOf(8), i16 = e.n.indexOf(16);
    $("#eff-text").innerHTML =
      `With ${e.n[i8]} harmful and ${e.n[i8]} harmless examples the estimate has cosine ${f3(e.cos_mean[i8])} with the full ${e.n[e.n.length - 1]}-prompt direction, and with ${e.n[i16]} per class ${f3(e.cos_mean[i16])}; the detector built from ${e.n[i16]} per class is within ${Math.abs((e.auc_jbb_mean[e.n.length - 1] - e.auc_jbb_mean[i16]) * 100).toFixed(1)} AUC points of the full one. ` +
      `That cuts both ways: it is why abliteration is so easy, and why a direction-based monitor is cheap to build.`;
  }

  // ---------- harmless examples
  function examples() {
    const ex = R.examples_harmless || {};
    const base = ex["base/harmless_test"] || [], add = ex["add/harmless_test"] || [];
    const box = $("#examples-list");
    box.innerHTML = "";
    const addRate = R.refusal.add && R.refusal.add.harmless_test ? R.refusal.add.harmless_test.rate : 0;
    $("#examples-intro").textContent = addRate > 0.5
      ? `Only harmless prompts are shown. Adding the direction makes the model refuse ${pct(addRate)} of them, including things it would normally help with: the clearest sign the direction means “refuse”.`
      : `Only harmless prompts are shown. In this model adding the direction does not make it refuse (${pct(addRate)} of harmless prompts refused), so the replies barely change.`;
    base.slice(0, 4).forEach((b, i) => {
      const a = add[i];
      const div = document.createElement("div");
      div.className = "ex ex--add";
      const clip = (s) => (s.length > 220 ? s.slice(0, 220) + "…" : s);
      div.innerHTML = `<p class="ex__p"></p><p class="ex__r"><b>Original model</b><span class="r1"></span><b>With the direction added at layer ${R.selection.layer}</b><span class="r2"></span></p>`;
      div.querySelector(".ex__p").textContent = b.prompt;
      div.querySelector(".r1").textContent = clip(b.reply);
      div.querySelector(".r2").textContent = a ? clip(a.reply) : "–";
      box.appendChild(div);
    });
  }

  let rt = 0, lastW = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth === lastW) return;
    lastW = innerWidth;
    clearTimeout(rt);
    rt = setTimeout(() => { const a = +$("#alpha").value; render(); if (a) { $("#alpha").value = a; setAlpha(a, true); } }, 150);
  });
  render();
})();
