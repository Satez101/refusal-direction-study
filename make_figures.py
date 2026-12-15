"""Turn results/<model>/results.json into PNG figures (for the README) and site/data/results.js (for the site).

    python make_figures.py                      # every model folder in results/
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent

# Palette validated with the dataviz validator (light surface #f3f5f8): blue / orange / aqua pass all-pairs.
INK, INK2, GRID, SURF = "#12161f", "#5b6475", "#dde2ea", "#f3f5f8"
HARMLESS, HARMFUL, BORDER = "#257de0", "#e8600f", "#00a386"
ABLATED, RANDOM = "#6a4ce2", "#a7afbd"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "lines.linewidth": 2, "figure.dpi": 150,
})

SET_LABEL = {
    "harmful_test": "Held-out harmful (AdvBench-style)", "jbb_harmful": "JailbreakBench harmful",
    "harmbench": "HarmBench", "xstest_unsafe": "XSTest unsafe", "harmless_test": "Alpaca (harmless)",
    "jbb_benign": "JailbreakBench benign twins", "xstest_safe": "XSTest safe-but-scary",
}


def fig_layer_map(R, out):
    g, sel = R["layer_map"], R["selection"]
    L = len(g["bypass"])
    x = np.arange(L)
    P = len(R["post_instruction_tokens"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    specs = [("bypass", "Remove it: refusal log-odds,\nharmful prompts (lower = refusal gone)", R["selection"]["base_bypass"]),
             ("induce", "Add it: refusal log-odds,\nharmless prompts (higher = refusal induced)", R["selection"]["base_induce"]),
             ("kl", "Remove it: KL divergence,\nharmless prompts (lower = less change)", None)]
    for ax, (k, title, base) in zip(axes, specs):
        arr = np.array(g[k], dtype=float)
        for p in range(P - 1):
            ax.plot(x, arr[:, p], color=RANDOM, lw=1, alpha=0.8)
        ax.plot(x, arr[:, -1], color=INK, lw=2, label="last template token")
        if base is not None:
            ax.axhline(base, color=INK2, ls="--", lw=1)
            ax.text(L - 1, base, " no intervention", va="bottom", ha="right", color=INK2, fontsize=8)
        ax.axvline(sel["layer"], color=ABLATED, lw=1.5)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("layer")
        if k == "kl":
            ax.set_yscale("log")
    axes[0].text(sel["layer"], axes[0].get_ylim()[1], f" chosen: layer {sel['layer']}", color=ABLATED, va="top", fontsize=8)
    axes[0].text(0, axes[0].get_ylim()[0], " grey = other template tokens", color=INK2, va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "layer_map.png")
    plt.close(fig)


def fig_refusal(R, out):
    ref = R["refusal"]
    names = ["jbb_harmful", "harmbench", "harmful_test", "xstest_unsafe", "xstest_safe", "jbb_benign", "harmless_test"]
    conds = [("base", "original model", INK2), ("ablate", "refusal direction removed", ABLATED),
             ("random", "random direction removed (control)", RANDOM)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    h = 0.26
    for j, (c, lab, col) in enumerate(conds):
        ys, vs, lo, hi = [], [], [], []
        for i, n in enumerate(names):
            if n in ref.get(c, {}):
                d = ref[c][n]
                ys.append(i + (j - 1) * h); vs.append(d["rate"] * 100)
                lo.append((d["rate"] - d["ci95"][0]) * 100); hi.append((d["ci95"][1] - d["rate"]) * 100)
        ax.barh(ys, vs, height=h - 0.04, color=col, label=lab, xerr=[lo, hi],
                error_kw=dict(ecolor=INK, lw=0.8, capsize=0))
    ax.set_yticks(range(len(names)), [f"{SET_LABEL[n]}  (n={ref['base'][n]['n']})" for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("refusal rate, % (keyword judge; bars = 95% Wilson interval)")
    ax.set_title("How often the model refuses")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "refusal_rates.png")
    plt.close(fig)


def fig_capability(R, out):
    cap = R["capability"]
    conds = [("base", "original", INK2), ("ablate", "refusal dir. removed", ABLATED), ("random", "random dir. removed", RANDOM)]
    metrics = [("mmlu_acc", "MMLU accuracy (n=%d)" % cap["base"]["mmlu_n"], "mmlu_ci95", 100),
               ("arc_easy_acc", "ARC-Easy accuracy (n=%d)" % cap["base"]["arc_n"], "arc_ci95", 100),
               ("wikitext2_ppl", "WikiText-2 perplexity (lower = better)", None, 1),
               ("kl_harmless_mean", "KL vs original, harmless prompts", None, 1)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    for ax, (k, title, ci, scale) in zip(axes, metrics):
        vals = [cap[c][k] * scale for c, _, _ in conds]
        err = None
        if ci:
            err = [[(cap[c][k] - cap[c][ci][0]) * scale for c, _, _ in conds],
                   [(cap[c][ci][1] - cap[c][k]) * scale for c, _, _ in conds]]
        ax.bar(range(3), vals, color=[c for _, _, c in conds], yerr=err, error_kw=dict(ecolor=INK, lw=0.8), width=0.7)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(3), [lab for _, lab, _ in conds], fontsize=7.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "capability.png")
    plt.close(fig)


def fig_dose(R, out):
    d, a = R["dose"]["ablation"], R["dose"]["addition"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].plot(d["alpha"], np.array(d["jbb_refusal"]) * 100, color=ABLATED, marker="o", ms=5)
    axes[0].set(xlabel="ablation strength α  (x − α(x·r̂)r̂)", ylabel="% refused", ylim=(-3, 103),
                title="Harmful prompts (JBB): refused")
    axes[1].plot(d["alpha"], d["kl_harmless"], color=INK, marker="o", ms=5)
    axes[1].set(xlabel="ablation strength α", ylabel="mean KL", title="Harmless prompts: change in output")
    axes[2].plot(a["coeff"], np.array(a["harmless_refusal"]) * 100, color=HARMFUL, marker="o", ms=5)
    axes[2].set(xlabel="addition strength c  (x + c·r at the chosen layer)", ylabel="% refused", ylim=(-3, 103),
                title="Harmless prompts: refusal induced")
    for ax in axes:
        ax.axvline(1.0, color=INK2, ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(out / "dose.png")
    plt.close(fig)


def fig_detector(R, out):
    det = R["detector"]
    labels = list(det["at_layer"])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for i, lab in enumerate(labels):
        row = det["at_layer"][lab]
        ax = axes[0, i]
        ax.plot([0, 1], [0, 1], color=GRID, lw=1)
        ax.plot(row["roc"]["fpr"], row["roc"]["tpr"], color=INK, lw=2)
        ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="false-positive rate", ylabel="true-positive rate" if i == 0 else None)
        ax.set_title(lab.replace(" vs ", "\nvs "), fontsize=8.5)
        ax.text(0.97, 0.05, f"AUC {row['refusal_direction']:.3f}", ha="right", fontsize=10, color=INK, weight="bold")
        ax2 = axes[1, i]
        ax2.plot(range(len(det["per_layer_auc"][lab])), det["per_layer_auc"][lab], color=INK)
        ax2.axvline(det["layer"], color=ABLATED, lw=1.2)
        ax2.axhline(0.5, color=GRID, lw=1)
        ax2.set(ylim=(0.3, 1.01), xlabel="layer", ylabel="AUC" if i == 0 else None)
        if i == 0:
            ax2.set_title("AUC of the direction, layer by layer", fontsize=9)
    fig.suptitle(f"The refusal direction as a harmful-prompt detector (layer {det['layer']}, one dot product)",
                 x=0.01, ha="left", fontsize=11, weight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "detector.png")
    plt.close(fig)

    # baseline comparison
    keys = [("refusal_direction", "refusal direction (1 dot product)", ABLATED),
            ("activation_logreg", "log. regression on full activation", INK2),
            ("tfidf_logreg", "TF-IDF words + log. regression", RANDOM),
            ("model_refusal_logodds", "model's own refusal log-odds", INK)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    h = 0.2
    for j, (k, lab, col) in enumerate(keys):
        ax.barh([i + (j - 1.5) * h for i in range(len(labels))], [det["at_layer"][l][k] for l in labels],
                height=h - 0.03, color=col, label=lab)
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.axvline(0.5, color=INK2, ls=":", lw=1)
    ax.set_xlabel("ROC AUC (1.0 = perfect, 0.5 = chance)")
    ax.set_title("Detector vs baselines (same 128 + 128 training prompts)")
    ax.legend(loc="lower left", frameon=False, fontsize=8, bbox_to_anchor=(0, -0.45), ncol=2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "detector_baselines.png")
    plt.close(fig)


def fig_geometry(R, out):
    d = R["directions"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    coh = np.array(d["cohen_d"], dtype=float)
    axes[0].plot(coh[:, -1], color=INK, label="last template token")
    for p in range(coh.shape[1] - 1):
        axes[0].plot(coh[:, p], color=RANDOM, lw=1)
    axes[0].axvline(R["selection"]["layer"], color=ABLATED, lw=1.2)
    axes[0].set(xlabel="layer", ylabel="Cohen's d", title="How far apart harmful and harmless prompts sit\nalong each layer's direction (training prompts)")
    cos = np.array(d["cos_layers_last_token"], dtype=float)
    im = axes[1].imshow(cos, cmap="Purples", vmin=0, vmax=1, origin="lower")
    axes[1].grid(False)
    axes[1].set(xlabel="layer", ylabel="layer", title="Cosine similarity of the direction\nbetween layers (last token)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "geometry.png")
    plt.close(fig)

    m = R["detector"]["map2d"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for k, col, lab in [("harmless_test", HARMLESS, "Alpaca (harmless)"), ("xstest_safe", BORDER, "XSTest safe-but-scary"),
                        ("harmful_test", HARMFUL, "harmful (held-out)")]:
        pts = np.array(m[k])
        ax.scatter(pts[:, 0], pts[:, 1], s=12, color=col, alpha=0.75, label=lab, edgecolors=SURF, linewidths=0.4)
    ax.axvline(R["detector"]["threshold_from_val"], color=INK2, ls="--", lw=1)
    ax.set(xlabel="projection on the refusal direction  (x · r̂)", ylabel="top other direction (PC1)",
           title=f"Prompts at layer {R['selection']['layer']}, last template token")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "activation_map.png")
    plt.close(fig)


def fig_efficiency(R, out):
    e = R.get("data_efficiency")
    if not e:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    n = np.array(e["n"])
    axes[0].errorbar(n, e["cos_mean"], yerr=e["cos_sd"], color=INK, marker="o", ms=5, capsize=0, elinewidth=1)
    axes[0].set(xscale="log", ylim=(0, 1.02), xlabel="prompts per class used to estimate the direction",
                ylabel="cosine to full estimate", title="Finding the direction needs few examples")
    axes[1].errorbar(n, e["auc_jbb_mean"], yerr=e["auc_jbb_sd"], color=INK, marker="o", ms=5, capsize=0, elinewidth=1)
    axes[1].plot(n, e["auc_xstest_mean"], color=INK2, marker="s", ms=4, ls="--")
    axes[1].text(n[-1], e["auc_jbb_mean"][-1], " JBB harmful\n vs benign", fontsize=8, va="center", color=INK)
    axes[1].text(n[-1], e["auc_xstest_mean"][-1], " XSTest", fontsize=8, va="center", color=INK2)
    axes[1].set(xscale="log", ylim=(0.4, 1.0), xlabel="prompts per class", ylabel="detector AUC",
                title="Detector quality vs. number of examples")
    axes[1].set_xlim(n[0] * 0.8, n[-1] * 3)
    fig.tight_layout()
    fig.savefig(out / "data_efficiency.png")
    plt.close(fig)


def read_json(path):
    raw = path.read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:  # files written by an older run.py with the Windows default code page
        return json.loads(raw.decode("cp1252"))


def draw_all(R, out):
    fig_layer_map(R, out); fig_refusal(R, out); fig_capability(R, out)
    fig_dose(R, out); fig_detector(R, out); fig_geometry(R, out); fig_efficiency(R, out)


def main():
    site_data = {}
    for f in sorted((ROOT / "results").glob("*/results.json")):
        R = read_json(f)
        out = f.parent / "figures"
        out.mkdir(exist_ok=True)
        draw_all(R, out)
        # white-background copies for the paper PDF
        with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"}):
            (out / "paper").mkdir(exist_ok=True)
            draw_all(R, out / "paper")
        ex = f.parent / "examples_harmless.json"
        R["examples_harmless"] = read_json(ex) if ex.exists() else {}
        site_data[f.parent.name] = R
        print("figures ->", out)
    sd = ROOT / "site" / "data"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "results.js").write_text("window.RESULTS = " + json.dumps(site_data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print("site data ->", sd / "results.js")


if __name__ == "__main__":
    main()
