"""Tables, quoted numbers and figures for the final method (log-det score, distinct pools)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import itertools
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.level_a_debiased_dpp import load_seed_means, summarize
from analysis.plots import METHOD_COLORS, _configure_style, _save_figure
from analysis.stats import holm_bonferroni

REPO = Path(__file__).resolve().parent.parent
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "stl10": "STL-10"}
SHORT = {"cifar10": "c10", "cifar100": "c100", "stl10": "stl"}
SEEDS = (0, 1, 2)
METHODS = {"bpso": "BPSO-CNPM", "random_k": "Random-K", "topk": "Top-K$^{a}$",
           "simclr": "SimCLR", "dcl": "DCL", "hcl": "HCL"}
BASELINES = ["random_k", "topk", "simclr", "dcl", "hcl"]
METRICS = {"lp": 1, "lp5": 1, "knn": 1, "fnr": -1}
KEYS: dict[str, str] = {}


def put(key, value, digits=2):
    text = str(value) if isinstance(value, (int, str)) else f"{value:.{digits}f}"
    if KEYS.setdefault(key, text) != text:
        raise ValueError(f"Conflicting value for {key}")


def exact_wilcoxon(diffs):
    d = [round(x, 9) for x in diffs if abs(x) > 1e-9]
    if not d:
        return 1.0
    size = sorted(map(abs, d))
    rank = [size.index(abs(x)) + (size.count(abs(x)) + 1) / 2 for x in d]
    plus, total = sum(r for r, x in zip(rank, d) if x > 0), sum(rank)
    stat = min(plus, total - plus)
    sums = (sum(r for r, s in zip(rank, signs) if s) for signs in itertools.product((0, 1), repeat=len(d)))
    return min(1.0, 2 * sum(w <= stat + 1e-9 for w in sums) / 2 ** len(d))


def pm(values, digits=2):
    return f"{st.fmean(values):.{digits}f} $\\pm$ {st.stdev(values):.{digits}f}"


def ptext(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def table(name, label, caption, spec, head, body, note="", sep="3pt"):
    lines = [f"\\newcommand{{\\{name}}}{{%", "\\begin{table}[t]", "\\centering", "\\footnotesize",
             f"\\setlength{{\\tabcolsep}}{{{sep}}}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}", "\\toprule",
             head + " \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular*}"]
    if note:
        lines += ["", "\\smallskip", f"\\raggedright\\footnotesize {note}"]
    return "\n".join([*lines, "\\end{table}}", ""])


def load_run(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    last = rows[-1]
    if [r["epoch"] for r in rows] != list(range(1, last["total_epochs"] + 1)):
        raise ValueError(f"{path}: incomplete run")
    return {"rows": rows, "last": last, "lp": last["linear_probe_top1"], "lp5": last["linear_probe_top5"],
            "knn": last["knn_top1"], "fnr": 100 * last["fnr_selected"], "hard": last["mean_hardness"],
            "vram": max(r["peak_vram_mb"] for r in rows), "sec": st.fmean(r["sec_per_epoch"] for r in rows)}


def load_level_b(final_dir):
    runs = {}
    for path in sorted(final_dir.glob("*/*.jsonl")):
        run = load_run(path)
        cfg, variant = run["last"]["config"], path.parent.name
        expected = {"dcl": {"tau_plus": 0.01}, "hcl": {"tau_plus": 0.01}, "random_k": {"neg_weight": 16.0}}.get(
            variant, {"objective": "debiased_dpp", "pool_mode": "distinct", "neg_weight": 16.0, "lambda_div": 0.05, "cos_fn": 0.7})
        if cfg["val_split"] is not False or any(cfg[k] != v for k, v in expected.items()):
            raise ValueError(f"{path}: unexpected configuration")
        runs[run["last"]["dataset"], variant, run["last"]["seed"]] = run
    if len(runs) != 48:
        raise ValueError(f"Expected 48 final runs, found {len(runs)}")
    for d, s in itertools.product(DATASETS, SEEDS):
        for name, method in [("simclr", "simclr"), ("topk", "topk"), ("first", "bpso_cnpm"), ("random_w1", "random_k")] + \
                ([("dcl", "dcl"), ("hcl", "hcl")] if d == "cifar100" else []):
            runs[d, name, s] = load_run(REPO / f"logs/level_b/{d}_{method}_seed{s}.jsonl")
    return runs


def level_b(runs):
    out = []
    def cell(d, m, k):
        return [runs[d, m, s][k] for s in SEEDS]
    def pairs(other, k):
        return [runs[d, "bpso", s][k] - runs[d, other, s][k] for d in DATASETS for s in SEEDS]

    for d in DATASETS:
        for m in ("bpso", "abc", "swarm_off", "first", "random_w1", *BASELINES):
            for k, digits in (("lp", 2), ("lp5", 2), ("knn", 2), ("fnr", 2), ("hard", 3), ("sec", 1), ("vram", 0)):
                put(f"{k}.{m}.{SHORT[d]}", st.fmean(cell(d, m, k)), digits)
        for m in ("abc", "swarm_off", "first", *BASELINES):
            gap = round(st.fmean(cell(d, "bpso", "lp")), 2) - round(st.fmean(cell(d, m, "lp")), 2)
            put(f"gap.{m}.{SHORT[d]}", gap)
            put(f"absgap.{m}.{SHORT[d]}", abs(gap))
        put(f"secdiff.{SHORT[d]}", st.fmean(cell(d, "bpso", "sec")) - st.fmean(cell(d, "random_k", "sec")), 1)

    body = []
    for i, (d, label) in enumerate(DATASETS.items()):
        body += ["\\midrule"] * bool(i) + [f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\"]
        for m, name in METHODS.items():
            body.append(" & ".join([name, "32" if m in ("bpso", "random_k", "topk") else "510",
                                    *(pm(cell(d, m, k)) for k in ("lp", "lp5", "knn", "fnr")),
                                    f"{st.fmean(cell(d, m, 'vram')):.0f}", pm(cell(d, m, "sec"), 1)]) + " \\\\")
    out.append(table("finalTableMain", "tab:rq2_levelb",
        "End-to-end ResNet-18 training, mean $\\pm$ sample standard deviation over three seeds. LP@1 and LP@5 are linear-probe "
        "top-1 and top-5 accuracy, and kNN@1 uses $k=200$, all in percent. FNR is the percentage of selected negatives that share the anchor's class. "
        "VRAM is peak allocated GPU memory in MiB. s/ep is wall-clock seconds per epoch; the runs come from different Kaggle sessions, "
        "so it is only a rough guide (Section~\\ref{subsec:rq4}).",
        "lrrrrrrr", "Method & Neg. & LP@1 & LP@5 & kNN@1 & FNR & VRAM & s/ep", body,
        "$^{a}$ Top-K was trained without the loss weight $\\omega_{neg}=16$ that BPSO-CNPM and Random-K use.", "2.5pt"))

    results = {}
    for k, sign in METRICS.items():
        raw = [exact_wilcoxon(pairs(m, k)) for m in BASELINES]
        for m, p, h in zip(BASELINES, raw, holm_bonferroni(raw)):
            d = [sign * x for x in pairs(m, k)]
            wins, losses, avg = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d), st.fmean(d)
            results[m, k] = ("+" if avg > 0 else "-") if h < 0.05 else "=", p, h, wins, losses
            put(f"mean.{m}.{k}", st.fmean(pairs(m, k)))
            put(f"absmean.{m}.{k}", abs(st.fmean(pairs(m, k))))
            put(f"p.{m}.{k}", ptext(p)); put(f"holm.{m}.{k}", ptext(h)); put(f"wins.{m}.{k}", wins); put(f"losses.{m}.{k}", losses)
    body = [" & ".join([METHODS[m]] + [f"${results[m, k][0]}$ ({results[m, k][3]}/{results[m, k][4]}; {ptext(results[m, k][2])})" for k in METRICS]) + " \\\\"
            for m in BASELINES]
    counts = ["/".join(str(sum(results[m, k][0] == s for m in BASELINES)) for s in "+=-") for k in METRICS]
    body += ["\\midrule", "Win/Tie/Loss & " + " & ".join(counts) + " \\\\"]
    out.append(table("finalTableWTL", "tab:wtl_levelb",
        "BPSO-CNPM against each baseline in training. Each test pairs the nine runs that share a dataset and a seed and uses the exact two-sided "
        "Wilcoxon signed-rank test with Holm correction over the five baselines. A cell gives the outcome at corrected $p<0.05$ (win, tie or loss), then "
        "pairs won and lost, then the corrected $p$. Pairs with equal values count for neither side. For FNR, lower is better.",
        "lrrrr", "BPSO-CNPM vs. & LP@1 & LP@5 & kNN@1 & FNR", body, "$^{a}$ Trained without the loss weight; see Table~\\ref{tab:rq2_levelb}."))

    names = {"bpso": "(d) Full BPSO-CNPM", "random_k": "(a) Random-K, same loss weight", "swarm_off": "(b) No swarm: greedy start only",
             "abc": "(c) Shorter swarm + ABC swaps", "first": "(e) First version of the method"}
    ablation = {m: exact_wilcoxon(pairs(m, "lp")) for m in ("random_k", "swarm_off", "abc", "first")}
    holm = dict(zip(("swarm_off", "abc"), holm_bonferroni([ablation["swarm_off"], ablation["abc"]])))
    body = []
    for m in ("random_k", "swarm_off", "abc", "bpso", "first"):
        d = pairs(m, "lp") if m != "bpso" else []
        extra = ["ref.", "ref."] if m == "bpso" else [f"${st.fmean(d):+.2f}$ ({sum(x > 1e-9 for x in d)}/{sum(x < -1e-9 for x in d)})", ptext(ablation[m])]
        if m in holm:
            put(f"mean.{m}.lp", st.fmean(d)); put(f"p.{m}.lp", ptext(ablation[m])); put(f"holm.{m}.lp", ptext(holm[m]))
            put(f"mean.{m}.knn", st.fmean(pairs(m, "knn"))); put(f"p.{m}.knn", ptext(exact_wilcoxon(pairs(m, "knn"))))
            put(f"wins.{m}.lp", sum(x > 1e-9 for x in d)); put(f"losses.{m}.lp", sum(x < -1e-9 for x in d))
        if m == "first":
            put("mean.first.lp", st.fmean(d)); put("wins.first.lp", sum(x > 0 for x in d))
        body.append(" & ".join([names[m], *(pm(cell(ds, m, "lp")) for ds in DATASETS), *extra]) + " \\\\")
        if m == "bpso":
            body.append("\\midrule")
    out.append(table("finalTableAblation", "tab:ablation_final",
        "What the parts of the final method add in training: LP@1, mean $\\pm$ standard deviation over three seeds. "
        "The last two columns compare the full method with each row over the nine dataset and seed pairs: mean difference in points, "
        "pairs won and lost, and the uncorrected exact Wilcoxon $p$. Row (e) differs from row (d) in the score, the pool and the loss weight together.",
        "lrrrrr", "Variant & CIFAR-10 & CIFAR-100 & STL-10 & Full $-$ row & $p$", body))

    comp = [("simclr", "(a) Standard SimCLR", "simclr"), ("no_fn", "(b) No FN mask or penalty (O2)", "bpso_cnpm_no_fn"),
            ("no_repair", "(c) No exact $K$ repair (O1)", "bpso_cnpm_no_repair"), ("first", "(d) Full first version", "bpso_cnpm")]
    c = {n: [load_run(REPO / f"logs/level_b/cifar100_{f}_seed{s}.jsonl") for s in SEEDS] for n, _, f in comp}
    body = []
    for n, label, _ in comp:
        d = [a["lp"] - b["lp"] for a, b in zip(c["first"], c[n])]
        body.append(" & ".join([label, *(pm([r[k] for r in c[n]]) for k in ("lp", "lp5", "knn", "fnr")),
                                "ref." if n == "first" else f"{exact_wilcoxon(d):.2f} ({sum(x > 0 for x in d)}/{sum(x < 0 for x in d)})"]) + " \\\\")
        put(f"comp.lp.{n}", st.fmean(r["lp"] for r in c[n])); put(f"comp.fnr.{n}", st.fmean(r["fnr"] for r in c[n]))
    out.append(table("finalTableComponents", "tab:ablation_train",
        "Component ablation in training on CIFAR-100, three seeds, run with the \\textit{first version} of the method (Appendix~\\ref{app:first_version}), not the final one. "
        "Rows (b) and (c) each remove one component. The last column gives the exact Wilcoxon $p$ on LP@1 against row (d), with pairs won and lost by row (d). "
        "Three pairs cannot give $p$ below 0.25.",
        "lrrrrr", "Variant & LP@1 & LP@5 & kNN@1 & FNR & $p$ (W/L)", body))
    return out


def pilot():
    rows = [("First score, strided pool, $\\omega_{neg}=1$", "first_w1", "bpso_cnpm"),
            ("First score, strided pool, $\\omega_{neg}=4$", "first_w4", "bpso_cnpm"),
            ("First score, strided pool, $\\omega_{neg}=8$", "first_w8", "bpso_cnpm"),
            ("First score, strided pool, $\\omega_{neg}=16$", "first_w16", "bpso_cnpm"),
            ("First score, distinct pool, $\\omega_{neg}=16$", "first_distinct_w16", "bpso_cnpm"), None,
            ("Log-det score, $\\lambda_{div}=0.05$, $\\cos\\theta_{fn}=0.5$", "logdet_l005_c05", "bpso_cnpm"),
            ("Log-det score, $\\lambda_{div}=0.5$, $\\cos\\theta_{fn}=0.7$", "logdet_l05_c07", "bpso_cnpm"),
            ("Log-det score, $\\lambda_{div}=0.05$, $\\cos\\theta_{fn}=0.7$ (chosen)", "logdet_l005_c07", "bpso_cnpm"),
            ("\\quad with ABC swaps", "logdet_abc", "bpso_cnpm"), ("\\quad without the swarm", "logdet_swarm_off", "bpso_cnpm"), None,
            ("Random-K, $\\omega_{neg}=16$", "random_k_w16", "random_k"), ("SimCLR", "first_w1", "simclr"), ("DCL", "first_w1", "dcl")]
    body = []
    for row in rows:
        if row is None:
            body.append("\\midrule")
            continue
        label, folder, method = row
        run = load_run(REPO / f"logs/pilot/{folder}/cifar100_{method}_seed0.jsonl")
        if run["last"]["config"]["val_split"] is not True:
            raise ValueError(f"{folder}: pilots must use the validation split")
        put(f"pilot.{folder}.{method}", run["lp"])
        body.append(f"{label} & {run['lp']:.2f} & {run['knn']:.2f} \\\\")
    for m in ("dcl", "hcl"):
        put(f"pilot10.{m}", load_run(REPO / f"logs/pilot/cifar10_tau_plus_001/cifar10_{m}_seed0.jsonl")["lp"])
    return [table("finalTablePilot", "tab:pilot",
        "Validation runs used to choose the final settings: CIFAR-100, seed 0, 100 epochs, scored on 5,000 training images held out from training. "
        "The test set was not used. One seed per row, so differences of a few tenths should not be read as real.",
        "lrr", "Setting & LP@1 & kNN@1", body)]


def level_a(folder):
    logs = sorted(folder.glob("*.jsonl.gz"))
    rows = summarize(load_seed_means(logs))
    data = {((r["dataset"], r["epoch"]), r["pool_size"], r["method"]): r for r in rows}
    cases = [("cifar100", 10), ("cifar100", 50), ("cifar100", 100), ("stl10", 10), ("stl10", 50)]
    order = [("bpso_cnpm", "BPSO-CNPM"), ("simulated_annealing", "Simulated annealing"), ("swarm_off", "Greedy start (first swarm)"),
             ("topk", "Top-K"), ("binary_ga", "Binary GA"), ("random_k", "Random search"), ("vanilla_bpso", "Vanilla BPSO")]
    def outcome(r):
        return "=" if r["p_holm"] >= 0.05 else "+" if r["bpso_minus_method"] < 0 else "-"
    out = []
    body = []
    for m, label in order:
        cells, signs = [], []
        for c in cases:
            r = data[c, 128, m]
            key = f"{SHORT[c[0]]}e{c[1]}"
            put(f"la.{m}.{key}", -r["fitness_mean"], 3)
            sd = 0.0 if r["fitness_std"] < 5e-7 else r["fitness_std"]
            text = f"{-r['fitness_mean']:.3f}"
            if m != "bpso_cnpm":
                signs.append(outcome(r))
                text += {"+": "", "=": "$^{=}$", "-": "$^{-}$"}[signs[-1]]
            best = max(-data[c, 128, x]["fitness_mean"] for x, _ in order)
            cells.append(f"\\textbf{{{text}}}" if -r["fitness_mean"] == best else text)
        body.append(" & ".join([label, *cells, "ref." if m == "bpso_cnpm" else "/".join(str(signs.count(s)) for s in "+=-")]) + " \\\\")
        if m != "bpso_cnpm":
            put(f"la.wtl.{m}", "/".join(str(signs.count(s)) for s in "+=-"))
    for c in cases:
        b, g = data[c, 128, "bpso_cnpm"]["fitness_mean"], data[c, 128, "swarm_off"]["fitness_mean"]
        put(f"la.gain.{SHORT[c[0]]}e{c[1]}", 100 * (g - b) / abs(g), 1)
    put("la.maxstd", max(data[c, 128, "bpso_cnpm"]["fitness_std"] for c in cases), 4)
    put("la.maxp", ptext(max(data[c, 128, m]["p_holm"] for c in cases for m, _ in order[2:])))
    out.append(table("finalTableLevelA", "tab:rq1_detail",
        "Search quality in the training setting ($P=128$, $K=32$): mean score $F$ of \\eqref{eq:score} over 30 seeds and 50 anchors; higher is better and bold marks the best. "
        "Every stochastic method gets 1,000 evaluations. W/T/L counts the five snapshots in which BPSO-CNPM is better, not significantly different, or worse "
        "(paired Wilcoxon, Holm-corrected, $p<0.05$). In the cells, $^{=}$ marks no significant difference from BPSO-CNPM and $^{-}$ marks a method that beats it.",
        "lrrrrrr", " & \\multicolumn{3}{c}{CIFAR-100, epoch} & \\multicolumn{2}{c}{STL-10, epoch} & \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\nOptimizer & 10 & 50 & 100 & 10 & 50 & W/T/L", body))

    hit = defaultdict(list)
    anchor_scores = defaultdict(lambda: defaultdict(dict))
    fnr, shared, early = defaultdict(list), [], defaultdict(list)
    curves = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    finals = defaultdict(dict)
    for path in logs:
        picks = {}
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                small, m = r["config"]["pool_size"] == 24, r["method"]
                case = (r["dataset"], r["snapshot_epoch"])
                if small:
                    hit[r["dataset"], m].append((r["optimality_gap"], r["optimality_gap"] < 1e-9))
                    continue
                fnr[case, m].append(100 * r["fnr_selected"])
                anchor_scores[case][m][r["seed"], r["anchor_index"]] = -r["fitness"]
                if m in ("bpso_cnpm", "window_topk"):
                    picks[m, r["seed"], r["anchor_index"]] = set(r["selected_pool_positions"])
                for e in r["convergence"]:
                    curves[case][m][e["evaluations"]].append((r["seed"], -e["best_fitness"]))
                    if m == "bpso_cnpm" and e["evaluations"] in (20, 320):
                        early[case, e["evaluations"]].append(-e["best_fitness"])
        both = [len(v & picks["window_topk", *k[1:]]) for k, v in picks.items() if k[0] == "bpso_cnpm"]
        if both:
            shared.append(st.fmean(both))
    put("la.sharedmin", min(shared), 1); put("la.sharedmax", max(shared), 1)
    gains = [100 * (st.fmean(early[c, 320]) / st.fmean(early[c, 20]) - 1) for c in cases]
    put("la.early.min", min(gains), 1); put("la.early.max", max(gains), 1)
    for c in cases:
        for m in ("bpso_cnpm", "window_topk", "random_k", "simulated_annealing"):
            put(f"la.fnr.{m}.{SHORT[c[0]]}e{c[1]}", st.fmean(fnr[c, m]))
    body = []
    for m, label in order:
        if m == "swarm_off":
            m = "window_topk"
            label = "Greedy start"
        cells = []
        for d in ("cifar100", "stl10"):
            g, h = zip(*hit[d, m])
            cells += [f"{100 * st.fmean(g):.3f}", f"{100 * st.fmean(h):.1f}"]
            put(f"small.gap.{m}.{SHORT[d]}", 100 * st.fmean(g), 3); put(f"small.hit.{m}.{SHORT[d]}", 100 * st.fmean(h), 1)
        signs = [outcome(data[c, 24, m]) for c in cases] if m != "bpso_cnpm" else []
        body.append(" & ".join([label, *cells, "/".join(str(signs.count(s)) for s in "+=-") if signs else "ref."]) + " \\\\")
    out.append(table("finalTableSmall", "tab:rq1_small",
        "Distance to the true optimum on small pools ($P=24$, $K=4$), where all $\\binom{24}{4}=10{,}626$ subsets can be scored. "
        "Gap is the mean relative distance to the best subset, and Hit is the share of searches that find it, over 30 seeds, 50 anchors and all snapshots of a dataset. "
        "W/T/L as in Table~\\ref{tab:rq1_detail}.",
        "lrrrrr", " & \\multicolumn{2}{c}{CIFAR-100} & \\multicolumn{2}{c}{STL-10} & \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nOptimizer & Gap (\\%) & Hit (\\%) & Gap (\\%) & Hit (\\%) & W/T/L", body))
    body = []
    for i, (case, title) in enumerate(((("cifar100", 100), "CIFAR-100, epoch 100"), (("stl10", 50), "STL-10, epoch 50"))):
        body += ["\\midrule"] * bool(i) + [f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
        known = defaultdict(lambda: float("-inf"))
        for scores in anchor_scores[case].values():
            for (_, anchor), value in scores.items():
                known[anchor] = max(known[anchor], value)
        for m, label in order:
            m, label = ("window_topk", "Greedy start") if m == "swarm_off" else (m, label)
            scores = anchor_scores[case][m]
            means = [st.fmean(v for (s, _), v in scores.items() if s == seed) for seed in range(30)]
            finals[case][m] = means
            gap = 100 * st.fmean((known[a] - v) / known[a] for (_, a), v in scores.items())
            put(f"la.refgap.{m}.{SHORT[case[0]]}", gap)
            body.append(" & ".join([label, f"{st.fmean(means):.4f} $\\pm$ {st.stdev(means):.4f}", f"{max(means):.4f}", f"{gap:.2f}",
                                    "ref." if m == "bpso_cnpm" else ptext(data[case, 128, m]["p_holm"])]) + " \\\\")
    out.append(table("finalTableStats", "tab:rq1_stats",
        "Statistics of the final score over 30 independent runs at $P=128$ and $K=32$; higher is better. Best is the best of the 30 run means. "
        "Gap is the mean distance to the best solution that any method found for the same anchor, which is not a proven optimum. "
        "$p$ is the Holm-corrected paired Wilcoxon test against BPSO-CNPM.",
        "lrrrr", "Optimizer & Mean $\\pm$ std & Best & Gap (\\%) & $p$", body))
    return out, curves, finals


def plot_search(curves, finals, out_dir):
    fig, grid = plt.subplots(2, 2, figsize=(8.6, 5.9), height_ratios=(1.25, 1))
    axes = grid[0]
    labels = [("bpso_cnpm", "BPSO-CNPM"), ("simulated_annealing", "Simulated annealing"), ("binary_ga", "Binary GA"),
              ("window_topk", "Greedy start"), ("random_k", "Random search"), ("vanilla_bpso", "Vanilla BPSO")]
    for ax, case, title in zip(axes, (("cifar100", 100), ("stl10", 50)), ("CIFAR-100, epoch 100", "STL-10, epoch 50")):
        for m, label in labels:
            xs, ys, es = [], [], []
            for x, values in sorted(curves[case][m].items()):
                seeds = defaultdict(list)
                for s, v in values:
                    seeds[s].append(v)
                means = [st.fmean(v) for v in seeds.values()]
                xs.append(x); ys.append(st.fmean(means)); es.append(st.stdev(means))
            if m == "window_topk":
                ax.axhline(ys[0], color="black", ls="--", lw=1.1, label=label)
                continue
            y, e = np.array(ys), np.array(es)
            ax.plot(xs, y, color=METHOD_COLORS[m], lw=2.0 if m == "bpso_cnpm" else 1.3, label=label)
            ax.fill_between(xs, y - e, y + e, color=METHOD_COLORS[m], alpha=0.18, lw=0)
        ax.set_title(title); ax.set_xlabel("Score evaluations per anchor"); ax.set_xlim(0, 1000); ax.grid(alpha=0.25)
    axes[0].set_ylabel("Best score $F$ (higher is better)")
    boxes = [("bpso_cnpm", "BPSO-CNPM"), ("simulated_annealing", "Simulated\nannealing"), ("binary_ga", "Binary\nGA"),
             ("window_topk", "Greedy\nstart"), ("topk", "Top-K")]
    for ax, case in zip(grid[1], (("cifar100", 100), ("stl10", 50))):
        drawn = ax.boxplot([finals[case][m] for m, _ in boxes], patch_artist=True, widths=0.55,
                           medianprops={"color": "black"}, flierprops={"markersize": 3})
        for patch, (m, _) in zip(drawn["boxes"], boxes):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(boxes) + 1), [label for _, label in boxes])
        ax.grid(axis="y", alpha=0.25)
    grid[1][0].set_ylabel("Final score $F$ per seed")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=6, frameon=False, fontsize=8, columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save_figure(fig, out_dir, "f2_search_final")


def plot_training(runs, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.4))
    names = {"bpso": "bpso_cnpm"}
    for col, (d, title) in enumerate(DATASETS.items()):
        for ax, key, ylabel, scale in ((axes[0, col], "linear_probe_top1", "Linear probe top-1 (%)", 1), (axes[1, col], "fnr_selected", "False negatives (%)", 100)):
            for m in ("simclr", "dcl", "hcl", "topk", "random_k", "bpso"):
                series = [{r["epoch"]: scale * r[key] for r in runs[d, m, s]["rows"] if r.get(key) is not None and r["epoch"] % 10 == 0} for s in SEEDS]
                xs = sorted(series[0])
                a = np.array([[q[x] for x in xs] for q in series])
                color = METHOD_COLORS[names.get(m, m)]
                ax.plot(xs, a.mean(0), color=color, lw=2.0 if m == "bpso" else 1.2, marker="o", ms=2.5, label=METHODS[m].replace("$^{a}$", ""))
                ax.fill_between(xs, a.mean(0) - a.std(0, ddof=1), a.mean(0) + a.std(0, ddof=1), color=color, alpha=0.14, lw=0)
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel(ylabel)
        axes[0, col].set_title(title); axes[1, col].set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save_figure(fig, out_dir, "f4_training_final")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir", type=Path, default=REPO / "logs/final")
    parser.add_argument("--level-a-dir", type=Path, default=REPO / "logs/level_a/debiased_dpp")
    parser.add_argument("--output", type=Path, default=REPO / "results/paper/08_final_results.tex")
    parser.add_argument("--figures", type=Path, default=REPO / "figures")
    args = parser.parse_args()
    runs = load_level_b(args.final_dir)
    tables, curves, finals = level_a(args.level_a_dir)
    tables += level_b(runs) + pilot()
    lines = ["% GENERATED by analysis/final_results.py. Do not edit by hand.", "\\makeatletter",
             "\\newcommand{\\fin}[1]{\\ifcsname fin@#1\\endcsname\\csname fin@#1\\endcsname\\else\\errmessage{Unknown result #1}\\fi}"]
    lines += [f"\\@namedef{{fin@{k}}}{{{v}}}" for k, v in KEYS.items()] + ["\\makeatother", ""]
    args.output.write_text("\n".join(lines) + "\n" + "\n".join(tables))
    _configure_style()
    for path in plot_search(curves, finals, args.figures) + plot_training(runs, args.figures):
        print("wrote", path)
    print(f"wrote {len(tables)} tables and {len(KEYS)} numbers to {args.output}")


if __name__ == "__main__":
    main()
