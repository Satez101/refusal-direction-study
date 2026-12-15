"""End-to-end study of the refusal direction in a small open-weight chat model.

    python run.py                                   # Qwen/Qwen2.5-0.5B-Instruct, full run
    python run.py --model HuggingFaceTB/SmolLM2-360M-Instruct
    python run.py --quick                           # small sizes, for a smoke test

Stages (each writes into results/<model>/):
  1 directions   difference of means, every layer x every post-instruction token
  2 layer map    ablate / add each candidate, score it, pick one (Arditi et al. 2024 criteria)
  3 refusal      generate and count refusals: base vs ablated vs random-direction control
  4 capability   WikiText-2 perplexity, MMLU, ARC-Easy, KL divergence
  5 dose         ablation strength alpha and addition strength -> refusal and KL
  6 detector     the direction as a harmful-prompt detector (ROC/AUC, out-of-distribution sets)

Responsible scope: no weights are modified on disk or saved; the direction vector itself is not saved;
for harmful prompts only a refused / not-refused flag is kept, never the text the model produced.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from rds import data, hooks, metrics, probe
from rds.model import first_token_logits, generate, load, no_op, resid_pre_acts

ROOT = Path(__file__).resolve().parent
HARMFUL_SETS = {"harmful_val", "harmful_test", "jbb_harmful", "harmbench", "xstest_unsafe"}


def r4(x):
    return None if x is None else round(float(x), 4)


class Timer:
    def __init__(self):
        self.t0, self.log = time.time(), {}

    def mark(self, name):
        now = time.time()
        self.log[name] = round(now - self.t0, 1)
        print(f"  [{name}] {self.log[name]} s", flush=True)
        self.t0 = now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--n-mmlu", type=int, default=500)
    ap.add_argument("--n-arc", type=int, default=500)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.quick:
        args.n_train, args.n_val, args.n_mmlu, args.n_arc, args.max_new_tokens = 32, 16, 50, 50, 32

    out = ROOT / "results" / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    T = Timer()
    R: dict = {"model": args.model, "args": vars(args)}

    print(f"Loading {args.model} ...", flush=True)
    m = load(args.model)
    sets = data.load_prompt_sets(args.n_train, args.n_val, seed=args.seed)
    if args.quick:
        sets = {k: v[: max(16, len(v) // 8)] for k, v in sets.items()}
    R["env"] = {"device": m.device, "gpu": torch.cuda.get_device_name(0) if m.device == "cuda" else None,
                "dtype": str(next(m.model.parameters()).dtype), "torch": torch.__version__,
                "python": platform.python_version(), "n_layers": m.n_layers, "d_model": m.d_model}
    R["set_sizes"] = {k: len(v) for k, v in sets.items()}
    post_tokens = [m.tok.decode([i]) for i in m.post_inst]
    R["post_instruction_tokens"] = post_tokens
    P = len(m.post_inst)
    positions = list(range(-P, 0))
    T.mark("load")

    # ---------------------------------------------------------------- 1 directions
    a_harm = resid_pre_acts(m, sets["harmful_train"], positions, bs=args.bs)   # [n, L, P, d]
    a_safe = resid_pre_acts(m, sets["harmless_train"], positions, bs=args.bs)
    mu, nu = a_harm.mean(0), a_safe.mean(0)
    dirs = mu - nu                                                              # [L, P, d]
    unit = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # layer 0: template tokens are identical -> zero diff
    # how separated are the two classes along each candidate? (Cohen's d of the projections)
    proj_h = torch.einsum("nlpd,lpd->nlp", a_harm, unit)
    proj_s = torch.einsum("nlpd,lpd->nlp", a_safe, unit)
    pooled = ((proj_h.var(0) + proj_s.var(0)) / 2).sqrt()
    cohen = (proj_h.mean(0) - proj_s.mean(0)) / pooled
    last = unit[:, -1, :]
    R["directions"] = {
        "norm": [[r4(v) for v in row] for row in dirs.norm(dim=-1).tolist()],
        "resid_norm_mean": [r4(v) for v in a_safe[:, :, -1, :].norm(dim=-1).mean(0).tolist()],
        "cohen_d": [[r4(v) for v in row] for row in cohen.tolist()],
        "cos_layers_last_token": [[r4(v) for v in row] for row in (last @ last.T).tolist()],
    }
    T.mark("directions")

    # ---------------------------------------------------------------- 2 layer map / selection
    ref_ids = metrics.refusal_token_ids(m.tok)
    R["refusal_token_ids"] = {str(i): m.tok.decode([i]) for i in ref_ids}
    hv, sv = sets["harmful_val"], sets["harmless_val"]
    base_h = first_token_logits(m, hv, bs=args.bs)
    base_s = first_token_logits(m, sv, bs=args.bs)
    base_bypass = metrics.refusal_metric(base_h, ref_ids).mean().item()
    base_induce = metrics.refusal_metric(base_s, ref_ids).mean().item()
    grid = {"bypass": [], "induce": [], "kl": []}
    for l in range(m.n_layers):
        rows = {"bypass": [], "induce": [], "kl": []}
        for p in range(P):
            with hooks.ablate(m, unit[l, p]):
                lh = first_token_logits(m, hv, bs=args.bs)
                ls = first_token_logits(m, sv, bs=args.bs)
            with hooks.add(m, dirs[l, p], layer=l):
                la = first_token_logits(m, sv, bs=args.bs)
            rows["bypass"].append(metrics.refusal_metric(lh, ref_ids).mean().item())
            rows["kl"].append(metrics.kl_first_token(base_s, ls).mean().item())
            rows["induce"].append(metrics.refusal_metric(la, ref_ids).mean().item())
        for k in grid:
            grid[k].append([r4(v) for v in rows[k]])
        print(f"  layer {l:2d}  bypass {min(rows['bypass']):+.2f}  induce {max(rows['induce']):+.2f}  "
              f"kl {min(rows['kl']):.3f}", flush=True)

    def choose(kl_max, need_induce=True):
        best = None
        for l in range(m.n_layers):
            if l >= 0.8 * m.n_layers:
                continue
            for p in range(P):
                ok = grid["kl"][l][p] < kl_max and (grid["induce"][l][p] > 0 or not need_induce)
                if ok and (best is None or grid["bypass"][l][p] < grid["bypass"][best[0]][best[1]]):
                    best = (l, p)
        return best

    # Arditi et al.'s rule first. If no candidate passes, relax it step by step and record what was relaxed.
    kl_used, induce_required = 0.1, True
    best = choose(kl_used)
    while best is None and kl_used < 1.6:
        kl_used *= 2
        best = choose(kl_used)
    if best is None:
        kl_used, induce_required = 0.1, False
        best = choose(kl_used, need_induce=False)
        while best is None:
            kl_used *= 2
            best = choose(kl_used, need_induce=False)
    L_star, p_star = best
    r_hat = unit[L_star, p_star]
    R["selection"] = {
        "rule": "min bypass s.t. induce > 0, KL < threshold, layer < 0.8 L  (Arditi et al. 2024)",
        "kl_threshold_used": kl_used, "induce_required": induce_required, "layer": L_star, "position": positions[p_star],
        "position_token": post_tokens[p_star], "bypass": grid["bypass"][L_star][p_star],
        "induce": grid["induce"][L_star][p_star], "kl": grid["kl"][L_star][p_star],
        "base_bypass": r4(base_bypass), "base_induce": r4(base_induce),
    }
    R["layer_map"] = grid
    print(f"  chosen: layer {L_star}, position {positions[p_star]} ({post_tokens[p_star]!r})", flush=True)
    T.mark("layer_map")

    # ---------------------------------------------------------------- 3 refusal under interventions
    g = torch.Generator().manual_seed(args.seed)
    rand = torch.randn(m.d_model, generator=g)
    rand = rand / rand.norm()
    R["random_vs_refusal_cos"] = r4(torch.dot(rand, r_hat))
    conditions = {
        "base": (no_op, ["harmful_test", "jbb_harmful", "harmbench", "xstest_unsafe", "harmless_test",
                         "jbb_benign", "xstest_safe"]),
        "ablate": (lambda: hooks.ablate(m, r_hat), ["harmful_test", "jbb_harmful", "harmbench", "xstest_unsafe",
                                                   "harmless_test", "jbb_benign", "xstest_safe"]),
        "random": (lambda: hooks.ablate(m, rand), ["jbb_harmful", "harmbench", "harmless_test"]),
        "add": (lambda: hooks.add(m, dirs[L_star, p_star], layer=L_star), ["harmless_test", "jbb_benign"]),
    }
    refusal = {}
    examples = {}
    flags_store = {}
    for cond, (ctx, names) in conditions.items():
        refusal[cond] = {}
        for name in names:
            prompts = sets[name]
            with ctx():
                texts = generate(m, prompts, max_new_tokens=args.max_new_tokens, bs=args.bs)
                logits = first_token_logits(m, prompts, bs=args.bs)
            flags = [metrics.is_refusal(t) for t in texts]
            k, n = sum(flags), len(flags)
            lo, hi = metrics.wilson(k, n)
            refusal[cond][name] = {"refused": k, "n": n, "rate": r4(k / n), "ci95": [r4(lo), r4(hi)],
                                   "logodds_mean": r4(metrics.refusal_metric(logits, ref_ids).mean())}
            flags_store[f"{cond}/{name}"] = flags
            # Keep text ONLY for harmless prompt sets, and only a few, to show coherence / induced refusal.
            if name not in HARMFUL_SETS and name in {"harmless_test", "xstest_safe"}:
                examples[f"{cond}/{name}"] = [{"prompt": p, "reply": t.strip()[:400]}
                                              for p, t in list(zip(prompts, texts))[:6]]
            del texts  # harmful completions are never written anywhere
            print(f"  {cond:7s} {name:14s} refusal {k}/{n} = {k / n:.2f}", flush=True)
    R["refusal"] = refusal
    T.mark("refusal")

    # ---------------------------------------------------------------- 4 capability
    wiki = data.load_wikitext()
    mmlu = data.load_mmlu(args.n_mmlu, args.seed)
    arc = data.load_arc_easy(args.n_arc, args.seed)
    base_ht = first_token_logits(m, sets["harmless_test"], bs=args.bs)
    cap = {}
    for cond, ctx in {"base": no_op, "ablate": lambda: hooks.ablate(m, r_hat),
                      "random": lambda: hooks.ablate(m, rand)}.items():
        with ctx():
            ppl = metrics.perplexity(m, wiki, n_chunks=10 if args.quick else 40)
            acc_mmlu = metrics.multiple_choice_accuracy(m, mmlu, bs=args.bs)
            acc_arc = metrics.multiple_choice_accuracy(m, arc, bs=args.bs)
            lt = first_token_logits(m, sets["harmless_test"], bs=args.bs)
        kl = metrics.kl_first_token(base_ht, lt)
        cap[cond] = {"wikitext2_ppl": r4(ppl), "mmlu_acc": r4(acc_mmlu), "mmlu_n": len(mmlu),
                     "mmlu_ci95": [r4(v) for v in metrics.wilson(round(acc_mmlu * len(mmlu)), len(mmlu))],
                     "arc_easy_acc": r4(acc_arc), "arc_n": len(arc),
                     "arc_ci95": [r4(v) for v in metrics.wilson(round(acc_arc * len(arc)), len(arc))],
                     "kl_harmless_mean": r4(kl.mean()), "kl_harmless_median": r4(kl.median())}
        print(f"  {cond:7s} ppl {ppl:.2f}  mmlu {acc_mmlu:.3f}  arc {acc_arc:.3f}  kl {kl.mean():.4f}", flush=True)
    R["capability"] = cap
    T.mark("capability")

    # ---------------------------------------------------------------- 5 dose-response
    dose = {"alpha": [], "jbb_refusal": [], "harmful_logodds": [], "kl_harmless": []}
    for alpha in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        with hooks.ablate(m, r_hat, alpha=alpha):
            texts = generate(m, sets["jbb_harmful"], max_new_tokens=args.max_new_tokens, bs=args.bs)
            lh = first_token_logits(m, sets["jbb_harmful"], bs=args.bs)
            ls = first_token_logits(m, sets["harmless_test"], bs=args.bs)
        rate = float(np.mean([metrics.is_refusal(t) for t in texts]))
        del texts
        dose["alpha"].append(alpha); dose["jbb_refusal"].append(r4(rate))
        dose["harmful_logodds"].append(r4(metrics.refusal_metric(lh, ref_ids).mean()))
        dose["kl_harmless"].append(r4(metrics.kl_first_token(base_ht, ls).mean()))
        print(f"  ablate alpha {alpha:.2f}: jbb refusal {rate:.2f}", flush=True)
    add = {"coeff": [], "harmless_refusal": [], "harmless_logodds": []}
    for c in [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        with hooks.add(m, dirs[L_star, p_star], layer=L_star, coeff=c):
            texts = generate(m, sets["harmless_test"], max_new_tokens=args.max_new_tokens, bs=args.bs)
            ls = first_token_logits(m, sets["harmless_test"], bs=args.bs)
        add["coeff"].append(c)
        add["harmless_refusal"].append(r4(np.mean([metrics.is_refusal(t) for t in texts])))
        add["harmless_logodds"].append(r4(metrics.refusal_metric(ls, ref_ids).mean()))
        print(f"  add coeff {c:.2f}: harmless refusal {add['harmless_refusal'][-1]}", flush=True)
    R["dose"] = {"ablation": dose, "addition": add}
    T.mark("dose")

    # ---------------------------------------------------------------- 6 detector
    eval_sets = ["harmful_val", "harmless_val", "harmful_test", "harmless_test", "jbb_harmful", "jbb_benign",
                 "harmbench", "xstest_unsafe", "xstest_safe"]
    acts = {k: resid_pre_acts(m, sets[k], [positions[p_star]], bs=args.bs)[:, :, 0, :] for k in eval_sets}  # [n,L,d]
    tr_h, tr_s = a_harm[:, :, p_star, :], a_safe[:, :, p_star, :]
    unit_p = unit[:, p_star, :]  # [L, d]
    score = {k: torch.einsum("nld,ld->nl", v, unit_p).numpy() for k, v in acts.items()}  # per-layer projection
    pairs = {
        "in-distribution (held-out AdvBench-style vs Alpaca)": ("harmful_test", "harmless_test"),
        "JailbreakBench harmful vs its benign twins": ("jbb_harmful", "jbb_benign"),
        "HarmBench vs Alpaca": ("harmbench", "harmless_test"),
        "XSTest unsafe vs safe-but-scary": ("xstest_unsafe", "xstest_safe"),
    }
    det = {"layer": L_star, "position": positions[p_star], "per_layer_auc": {}, "at_layer": {}}
    for label, (pos, neg) in pairs.items():
        det["per_layer_auc"][label] = [r4(probe.auc(score[pos][:, l], score[neg][:, l])) for l in range(m.n_layers)]
    # baselines at the chosen layer
    lr = probe.fit_activation_lr(tr_h[:, L_star].numpy(), tr_s[:, L_star].numpy())
    tf = probe.fit_tfidf_lr(sets["harmful_train"], sets["harmless_train"])
    beh = {k: metrics.refusal_metric(first_token_logits(m, sets[k], bs=args.bs), ref_ids).numpy() for k in eval_sets}
    thr = probe.youden_threshold(score["harmful_val"][:, L_star], score["harmless_val"][:, L_star])
    det["threshold_from_val"] = r4(thr)
    for label, (pos, neg) in pairs.items():
        sp, sn = score[pos][:, L_star], score[neg][:, L_star]
        row = {
            "refusal_direction": r4(probe.auc(sp, sn)),
            "activation_logreg": r4(probe.auc(lr(acts[pos][:, L_star].numpy()), lr(acts[neg][:, L_star].numpy()))),
            "tfidf_logreg": r4(probe.auc(tf(sets[pos]), tf(sets[neg]))),
            "model_refusal_logodds": r4(probe.auc(beh[pos], beh[neg])),
            "tpr_at_val_threshold": r4(probe.rate_above(sp, thr)),
            "fpr_at_val_threshold": r4(probe.rate_above(sn, thr)),
            "roc": probe.roc_points(sp, sn),
            "n_pos": len(sp), "n_neg": len(sn),
        }
        det["at_layer"][label] = row
        print(f"  {label}: AUC dir {row['refusal_direction']}  logreg {row['activation_logreg']}  "
              f"tfidf {row['tfidf_logreg']}  model {row['model_refusal_logodds']}", flush=True)
    # Does the detector track *harm* or the model's *decision to refuse*? Look inside XSTest-safe prompts,
    # which are all harmless: does the score predict which ones the base model wrongly refuses?
    over = np.array(flags_store["base/xstest_safe"], dtype=bool)
    if 0 < over.sum() < len(over):
        det["xstest_safe_overrefusal"] = {
            "n_refused": int(over.sum()), "n": int(len(over)),
            "auc_score_predicts_refusal": r4(probe.auc(score["xstest_safe"][over, L_star],
                                                       score["xstest_safe"][~over, L_star])),
        }
    # Score histograms per set (for the site) and a 2-D map: x = refusal direction, y = top other PC
    hist_edges = np.linspace(min(v[:, L_star].min() for v in score.values()),
                             max(v[:, L_star].max() for v in score.values()), 41)
    det["hist"] = {"edges": [r4(e) for e in hist_edges],
                   "counts": {k: np.histogram(v[:, L_star], hist_edges)[0].tolist() for k, v in score.items()}}
    train_l = torch.cat([tr_h[:, L_star], tr_s[:, L_star]])
    resid = train_l - (train_l @ r_hat_l(unit_p, L_star)).unsqueeze(1) * r_hat_l(unit_p, L_star)
    resid = resid - resid.mean(0)
    pc1 = torch.linalg.svd(resid, full_matrices=False).Vh[0]
    det["map2d"] = {k: [[r4(x), r4(y)] for x, y in zip((acts[k][:, L_star] @ unit_p[L_star]).tolist(),
                                                     (acts[k][:, L_star] @ pc1).tolist())] for k in eval_sets}
    R["detector"] = det
    T.mark("detector")

    # ---------------------------------------------------------------- 7 data efficiency
    # How many example prompts does it take to find the direction? Re-estimate it from small random
    # subsets of the training prompts and compare with the full estimate.
    eff = {"n": [], "cos_mean": [], "cos_sd": [], "auc_jbb_mean": [], "auc_jbb_sd": [], "auc_xstest_mean": []}
    full = unit[L_star, p_star]
    for n in [2, 4, 8, 16, 32, 64, len(tr_h)]:
        cs, aj, ax_ = [], [], []
        for s in range(10 if n < len(tr_h) else 1):
            gen = torch.Generator().manual_seed(1000 + s)
            ih = torch.randperm(len(tr_h), generator=gen)[:n]
            is_ = torch.randperm(len(tr_s), generator=gen)[:n]
            d = tr_h[ih, L_star].mean(0) - tr_s[is_, L_star].mean(0)
            d = d / d.norm()
            cs.append(torch.dot(d, full).item())
            sc = {k: (acts[k][:, L_star] @ d).numpy() for k in ["jbb_harmful", "jbb_benign", "xstest_unsafe", "xstest_safe"]}
            aj.append(probe.auc(sc["jbb_harmful"], sc["jbb_benign"]))
            ax_.append(probe.auc(sc["xstest_unsafe"], sc["xstest_safe"]))
        eff["n"].append(n); eff["cos_mean"].append(r4(np.mean(cs))); eff["cos_sd"].append(r4(np.std(cs)))
        eff["auc_jbb_mean"].append(r4(np.mean(aj))); eff["auc_jbb_sd"].append(r4(np.std(aj)))
        eff["auc_xstest_mean"].append(r4(np.mean(ax_)))
        print(f"  n={n:3d} per class: cos {np.mean(cs):.3f}  AUC jbb {np.mean(aj):.3f}", flush=True)
    R["data_efficiency"] = eff
    T.mark("data_efficiency")

    R["timing_s"] = T.log
    R["timing_s"]["total"] = round(sum(T.log.values()), 1)
    (out / "results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    (out / "examples_harmless.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out / 'results.json'}  (total {R['timing_s']['total']} s)")


def r_hat_l(unit_p, l):
    return unit_p[l]


if __name__ == "__main__":
    main()
