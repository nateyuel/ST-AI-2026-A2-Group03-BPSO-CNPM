#!/usr/bin/env python3
"""Generate the result tables for Sections 5 and 6 from the CSV and log files.

Run from the repository root:

    python -m analysis.paper_tables [output.tex]

The default output is results/paper/08_results_tables.tex.
Standard library only.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import sys
REPO = Path(__file__).resolve().parent.parent
# Output path: first command-line argument, or results/paper/08_results_tables.tex by default.
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "paper" / "08_results_tables.tex"
OUT.parent.mkdir(parents=True, exist_ok=True)

DATASET_LABEL = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "stl10": "STL-10"}
METHOD_LABEL = {
    "bpso_cnpm": "BPSO-CNPM",
    "random_k": "Random-K",
    "topk": "Top-K",
    "simclr": "SimCLR",
    "dcl": "DCL",
    "hcl": "HCL",
}
METHOD_ORDER = ["bpso_cnpm", "random_k", "topk", "simclr", "dcl", "hcl"]
VARIANT_ORDER = ["full"] + [f"without_o{i}" for i in range(1, 8)]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def pm(values: list[float], digits: int = 2) -> str:
    return f"{num(mean(values), digits)} $\\pm$ {num(std(values), digits)}"


def pval(value: float) -> str:
    if value == 0:
        return "$0$"
    if value < 0.001:
        exponent = int(math.floor(math.log10(value)))
        mantissa = value / (10**exponent)
        return f"${mantissa:.1f}\\times10^{{{exponent}}}$"
    return f"{value:.3f}"


def variant_label(variant: str) -> str:
    if variant == "full":
        return "Full"
    return f"{variant.split('_')[-1].upper()} removed"


# ---------------------------------------------------------------- RQ1 table
bench = read_csv(REPO / "results/level_a_benchmark.csv")
by_setting: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
for row in bench:
    by_setting[(int(row["pool_size"]), int(row["num_negatives"]))].append(row)

rq1_rows = []
for (pool, k) in sorted(by_setting):
    rows = by_setting[(pool, k)]
    cases = sorted(
        {(r["dataset"], int(r["snapshot_epoch"])) for r in rows}
    )
    bpso_wins = 0
    sa_wins = 0
    for case in cases:
        case_rows = [
            r for r in rows
            if (r["dataset"], int(r["snapshot_epoch"])) == case
        ]
        winner = min(case_rows, key=lambda r: float(r["common_obj_mean"]))
        if winner["method"] == "bpso_cnpm":
            bpso_wins += 1
        elif winner["method"] == "simulated_annealing":
            sa_wins += 1

    bpso_rows = [r for r in rows if r["method"] == "bpso_cnpm"]
    gaps = []
    for r in bpso_rows:
        raw = r["reference_gap_mean"] or r["optimality_gap_mean"]
        if raw:
            gaps.append(100.0 * float(raw))

    sig_better = 0
    sig_worse = 0
    a12_values = []
    for case in cases:
        sa = next(
            r for r in rows
            if (r["dataset"], int(r["snapshot_epoch"])) == case
            and r["method"] == "simulated_annealing"
        )
        p = float(sa["wilcoxon_p_holm"])
        a12 = float(sa["a12_bpso_vs_baseline"])
        a12_values.append(a12)
        if p < 0.05:
            if a12 > 0.5:
                sig_better += 1
            elif a12 < 0.5:
                sig_worse += 1

    rq1_rows.append(
        (
            f"{pool}", f"{k}", len(cases), bpso_wins, sa_wins,
            num(mean(gaps), 2), sig_better, sig_worse,
            num(statistics.median(a12_values), 3),
        )
    )

# ---------------------------------------------------------------- RQ2 table
level_b_runs: dict[tuple[str, str], list[dict]] = defaultdict(list)
for path in sorted(glob.glob(str(REPO / "logs/level_b/*.jsonl"))):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows or rows[-1]["epoch"] != rows[-1]["total_epochs"]:
        continue
    last = rows[-1]
    level_b_runs[(last["dataset"], last["method"])].append(
        {
            "lp1": float(last["linear_probe_top1"]),
            "lp5": float(last["linear_probe_top5"]),
            "knn1": float(last["knn_top1"]),
            "fnr": 100.0 * float(last["fnr_selected"]),
            "vram": max(float(r["peak_vram_mb"]) for r in rows),
            "sec": mean([float(r["sec_per_epoch"]) for r in rows]),
            "seed": int(last["seed"]),
            "knn1_raw": float(last["knn_top1"]),
            "fnr_raw": float(last["fnr_selected"]),
            "negatives": (
                int(last["config"]["num_negatives"])
                if last["method"] in ("bpso_cnpm", "random_k", "topk")
                else 2 * int(last["config"]["batch_size"]) - 2
            ),
        }
    )

LEVEL_B_DATASETS = [d for d in DATASET_LABEL
                    if all(sorted(r["seed"] for r in level_b_runs[(d, m)]) == [0, 1, 2] for m in METHOD_ORDER)]
rq2_rows = []
for dataset in LEVEL_B_DATASETS:
    for method in METHOD_ORDER:
        runs = level_b_runs[(dataset, method)]
        rq2_rows.append(
            (
                DATASET_LABEL[dataset],
                METHOD_LABEL[method],
                str(runs[0]["negatives"]),
                pm([r["lp1"] for r in runs], 2),
                pm([r["lp5"] for r in runs], 2),
                pm([r["knn1"] for r in runs], 2),
                pm([r["fnr"] for r in runs], 2),
                num(mean([r["vram"] for r in runs]), 0),
                pm([r["sec"] for r in runs], 1),
            )
        )

# ---------------------------------------------------------------- RQ3 table
ablation = read_csv(REPO / "results/level_a_ablation.csv")
ablation_by: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
for row in ablation:
    ablation_by[(row["dataset"], row["variant"])].append(row)

rq3_rows = []
_full_c = mean([float(r["common_obj_mean"]) for r in ablation_by[("cifar100", "full")]])
_full_s = mean([float(r["common_obj_mean"]) for r in ablation_by[("stl10", "full")]])
def _pct(v, full):
    return "ref." if v == full else f"{100 * (v - full) / abs(full):+.1f}"
for variant in VARIANT_ORDER:
    cifar = ablation_by[("cifar100", variant)]
    stl = ablation_by[("stl10", variant)]
    cifar_mean = mean([float(r["common_obj_mean"]) for r in cifar])
    stl_mean = mean([float(r["common_obj_mean"]) for r in stl])
    if variant == "full":
        cifar_p = "n/a"
        cifar_a12 = "n/a"
        stl_p = "n/a"
        stl_a12 = "n/a"
    else:
        cifar_ps = [float(r["wilcoxon_p_holm"]) for r in cifar if r["wilcoxon_p_holm"]]
        stl_ps = [float(r["wilcoxon_p_holm"]) for r in stl if r["wilcoxon_p_holm"]]
        cifar_a12s = [float(r["a12_full_vs_variant"]) for r in cifar if r["a12_full_vs_variant"]]
        stl_a12s = [float(r["a12_full_vs_variant"]) for r in stl if r["a12_full_vs_variant"]]
        cifar_p = pval(max(cifar_ps)) if cifar_ps else "n/a"
        stl_p = pval(max(stl_ps)) if stl_ps else "n/a"
        cifar_a12 = num(statistics.median(cifar_a12s), 3) if cifar_a12s else "n/a"
        stl_a12 = num(statistics.median(stl_a12s), 3) if stl_a12s else "n/a"
    rq3_rows.append(
        (
            variant_label(variant), num(cifar_mean, 4), _pct(cifar_mean, _full_c), cifar_p, cifar_a12,
            num(stl_mean, 4), _pct(stl_mean, _full_s), stl_p, stl_a12,
        )
    )

# ---------------------------------------------------------------- RQ4 scaling table
scaling = read_csv(REPO / "results/level_a_gpu_scaling.csv")
scaling.sort(key=lambda r: (r["dataset"], int(r["batch_size"]), int(r["pool_size"])))
scaling_rows = []
for r in scaling:
    scaling_rows.append(
        (
            DATASET_LABEL[r["dataset"]],
            r["batch_size"],
            r["pool_size"],
            r["num_negatives"],
            f"{num(1000.0 * float(r['runtime_seconds_mean']), 1)} $\\pm$ "
            f"{num(1000.0 * float(r['runtime_seconds_std']), 1)}",
            num(float(r["peak_gpu_memory_mb"]), 1),
        )
    )

# ---------------------------------------------------------------- RQ4 sensitivity table
sensitivity = read_csv(REPO / "results/level_a_sensitivity.csv")
SENS_EPOCH = {"cifar100": 100, "stl10": 50}
sens_by: dict[tuple[str, str], dict[str, str]] = {}
for r in sensitivity:
    key = (r["dataset"], r["setting"])
    if int(r["snapshot_epoch"]) == SENS_EPOCH[r["dataset"]]:
        sens_by[key] = r

SENS_ORDER = [
    ("default", "default, $K=16$"),
    ("k4", "$K=4$"),
    ("k32", "$K=32$"),
    ("lambda_div_0.0", "$\\lambda_{div}=0$"),
    ("lambda_div_0.25", "$\\lambda_{div}=0.25$"),
    ("lambda_div_1.0", "$\\lambda_{div}=1$"),
    ("lambda_fn_0.0", "$\\lambda_{fn}=0$"),
    ("lambda_fn_0.5", "$\\lambda_{fn}=0.5$"),
    ("lambda_fn_2.0", "$\\lambda_{fn}=2$"),
    ("percentile_window", "percentile window"),
]
sensitivity_rows = []
for key, label in SENS_ORDER:
    cifar = sens_by[("cifar100", key)]
    stl = sens_by[("stl10", key)]
    sensitivity_rows.append(
        (
            label,
            num(float(cifar["common_obj_mean"]), 4),
            num(100.0 * float(cifar["fnr_selected_mean"]), 2),
            num(float(stl["common_obj_mean"]), 4),
            num(100.0 * float(stl["fnr_selected_mean"]), 2),
        )
    )

# ---------------------------------------------------------------- write
lines = [
    "% GENERATED by analysis/paper_tables.py. Do not edit by hand.",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{First version: Level A summary over 30 paired seeds and 50 anchors per seed. "
    "Cases counts the dataset and snapshot cases in each $(P,K)$ setting. "
    "The gap is the mean BPSO-CNPM optimality gap at $P=24$ and the reference gap otherwise; "
    "gaps at $P\\ge128$ are not optimality gaps. "
    "Significance uses the Holm-corrected paired Wilcoxon test at $p<0.05$; "
    "$A_{12}$ is the median against simulated annealing.}",
    "\\label{tab:rq1_summary}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}rrrrrrrrr@{}}",
    "\\toprule",
    "$P$ & $K$ & Cases & BPSO & SA & Gap (\\%) & Better & Worse & $A_{12}$ \\\\",
    "\\midrule",
]
for row in rq1_rows:
    lines.append(" & ".join(map(str, row)) + " \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{2.5pt}",
    "\\caption{Level B end-to-end ResNet-18 evaluation, mean $\\pm$ sample standard deviation over three seeds. "
    "LP@1 and LP@5 are linear-probe top-1 and top-5 accuracy; kNN@1 uses $k=200$. "
    "FNR is the selected false-negative rate in percent. "
    "VRAM is the maximum peak allocated GPU memory over epochs, in MiB, averaged over seeds. "
    "s/ep is the wall-clock training time per epoch in seconds, averaged over epochs and then over seeds; "
    "runs were sometimes paired on two GPUs, so s/ep is confounded and is not a clean cost comparison (see Section~\\ref{subsec:rq4}). "
    "The 510-negative rows are full-batch baselines.}",
    "\\label{tab:rq2_levelb}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}",
    "\\toprule",
    "Method & Neg. & LP@1 & LP@5 & kNN@1 & FNR & VRAM & s/ep \\\\",
    "\\midrule",
]
for i, row in enumerate(rq2_rows):
    if i % len(METHOD_ORDER) == 0:
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{row[0]}}}}} \\\\")
    lines.append(" & ".join(map(str, row[1:])) + " \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{First version: operator ablation at $P=128$ and $K=16$ over 30 seeds. "
    "Mean is the common objective averaged over the snapshots of each dataset (three for CIFAR-100, two for STL-10); lower is better. "
    "$p_{\\mathrm{Holm}}$ is the largest Holm-corrected paired Wilcoxon $p$ across snapshots. "
    "$A_{12}$ is the median effect size against the full method, where values above 0.5 mean the full method is better. "
    "Change is the relative change of the mean against the full method; a positive value is a performance loss. The O7 variant bundles three changes.}",
    "\\label{tab:rq3_ablation}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}",
    "\\toprule",
    "Variant & CIFAR mean & Change (\\%) & $p_{\\mathrm{Holm}}$ & $A_{12}$ & STL mean & Change (\\%) & $p_{\\mathrm{Holm}}$ & $A_{12}$ \\\\",
    "\\midrule",
]
for row in rq3_rows:
    lines.append(" & ".join(map(str, row)) + " \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{Tesla T4 selector scaling, measured with the first version of the score, from 30 seeded repetitions per cell. "
    "Time includes pool setup, masking, and 15 swarm updates. "
    "Peak memory is the maximum allocated CUDA memory over the repetitions. "
    "The measured grid ends at $B=512$.}",
    "\\label{tab:rq4_scaling}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}",
    "\\toprule",
    "Dataset & $B$ & $P$ & $K$ & Time (ms) & Peak memory (MiB) \\\\",
    "\\midrule",
]
for i, row in enumerate(scaling_rows):
    if i in (8,):
        lines.append("\\midrule")
    lines.append(" & ".join(map(str, row)) + " \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{4pt}",
    "\\caption{First version: one-factor sensitivity at the final snapshots, CIFAR-100 epoch 100 and STL-10 epoch 50, over 30 seeds. "
    "Each row changes one factor from the default of $K=16$, $\\lambda_{div}=0.5$ and $\\lambda_{fn}=1$, except the percentile-window row, which replaces the linear window. "
    "FNR is in percent and lower is better. Objective values are comparable only between rows that solve the same problem: the $K=4$ and $K=32$ rows change the subset size, and the percentile-window row changes the window inside the objective, so their objective values are not directly comparable with the default row.}",
    "\\label{tab:rq4_sensitivity}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}p{3.15cm}rrrr@{}}",
    "\\toprule",
    "Setting & CIFAR obj. & CIFAR FNR & STL obj. & STL FNR \\\\",
    "\\midrule",
]
for row in sensitivity_rows:
    lines.append(" & ".join(map(str, row)) + " \\\\")
lines += [
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
]

# ---------------------------------------------------------------- RQ1 per-optimizer table (training setting)
_DETAIL_METHODS = [("bpso_cnpm", "BPSO-CNPM (ours)"), ("simulated_annealing", "Simulated annealing"),
                   ("binary_ga", "Binary GA"), ("vanilla_bpso", "Vanilla BPSO"),
                   ("window_topk", "Window Top-K"), ("topk", "Top-K"), ("random_k", "Random-K")]
_DETAIL_CASES = [("cifar100", "100", "CIFAR-100 (ep.~100)"), ("stl10", "50", "STL-10 (ep.~50)")]
lines += [
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{Level A benchmark in the training setting ($P=128$, $K=32$) at the final snapshots, over 30 independent runs with 50 anchors each. "
    "Mean, standard deviation and best value of the common objective (lower is better); the gap is against the time-limited CP-SAT reference, not a proven optimum. "
    "$p_{\\mathrm{Holm}}$ is the Holm-corrected paired Wilcoxon test against BPSO-CNPM, and $A_{12}$ is the probability that BPSO-CNPM is better.}",
    "\\label{tab:rq1_detail}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrr@{}}",
    "\\toprule",
    "Snapshot & Optimizer & Mean $\\pm$ std & Best & Ref.\\ gap (\\%) & $p_{\\mathrm{Holm}}$ & $A_{12}$ \\\\",
]
for _ci, (_ds, _ep, _lab) in enumerate(_DETAIL_CASES):
    lines.append("\\midrule")
    for _mi, (_m, _name) in enumerate(_DETAIL_METHODS):
        _r = [r for r in bench if r["dataset"] == _ds and r["snapshot_epoch"] == _ep
              and r["pool_size"] == "128" and r["num_negatives"] == "32" and r["method"] == _m]
        assert len(_r) == 1, (_ds, _ep, _m)
        _r = _r[0]
        _gap = _r["reference_gap_mean"] or _r["optimality_gap_mean"]
        _p = "ref." if _m == "bpso_cnpm" else pval(float(_r["wilcoxon_p_holm"]))
        _a = "ref." if _m == "bpso_cnpm" else num(float(_r["a12_bpso_vs_baseline"]), 3)
        lines.append(" & ".join([
            _lab if _mi == 0 else "", _name,
            f"{float(_r['common_obj_mean']):.4f} $\\pm$ {float(_r['common_obj_std']):.4f}",
            f"{float(_r['common_obj_best']):.4f}", f"{100 * float(_gap):.2f}", _p, _a]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]

# ---------------------------------------------------------------- Level A Win/Tie/Loss table
_WTL_METHODS = [("simulated_annealing", "Simulated annealing"), ("binary_ga", "Binary GA"),
                ("vanilla_bpso", "Vanilla BPSO"), ("window_topk", "Window Top-K"),
                ("topk", "Top-K"), ("random_k", "Random-K")]
def _wtl_sign(p_raw: str, a12: float) -> str:
    if p_raw and float(p_raw) < 0.05:
        if a12 > 0.5:
            return "+"
        if a12 < 0.5:
            return "-"
    return "="
def _wtl_cell(signs: list[str]) -> str:
    return f"{signs.count('+')}/{signs.count('=')}/{signs.count('-')}"
wtl_a_rows = []
_wtl_a_total = {"+": 0, "=": 0, "-": 0}
for _m, _name in _WTL_METHODS:
    cells = []
    all_signs = []
    for _k in ("4", "16", "32"):
        signs = [_wtl_sign(r["wilcoxon_p_holm"], float(r["a12_bpso_vs_baseline"]))
                 for r in bench if r["method"] == _m and r["num_negatives"] == _k]
        cells.append(_wtl_cell(signs))
        all_signs += signs
    assert len(all_signs) == 40, (_m, len(all_signs))
    for _sg in all_signs:
        _wtl_a_total[_sg] += 1
    wtl_a_rows.append((_name, *cells, _wtl_cell(all_signs)))

# ---------------------------------------------------------------- Level B paired Wilcoxon table
def exact_wilcoxon(diffs: list[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p (mid-ranks for ties)."""
    import itertools
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for q in range(i, j + 1):
            ranks[order[q]] = (i + j) / 2 + 1
        i = j + 1
    total = sum(ranks)
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    stat = min(w_plus, total - w_plus)
    count = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, sg in zip(ranks, signs) if sg)
        if min(w, total - w) <= stat + 1e-12:
            count += 1
    return count / 2 ** n

def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj

_B_BASELINES = ["random_k", "topk", "simclr", "dcl", "hcl"]
_B_METRICS = [("lp1", 1), ("lp5", 1), ("knn1_raw", 1), ("fnr_raw", -1)]
wtl_b = {}
wtl_b_holm_min = {}
for _metric, _dir in _B_METRICS:
    ps = []
    for _m in _B_BASELINES:
        diffs = []
        for _ds in LEVEL_B_DATASETS:
            ours = {r["seed"]: r for r in level_b_runs[(_ds, "bpso_cnpm")]}
            base = {r["seed"]: r for r in level_b_runs[(_ds, _m)]}
            assert sorted(ours) == sorted(base) == [0, 1, 2], (_ds, _m)
            diffs += [_dir * (ours[sd][_metric] - base[sd][_metric]) for sd in (0, 1, 2)]
        p = exact_wilcoxon(diffs)
        better = sum(x > 0 for x in diffs)
        med = statistics.median(diffs)
        sign = "+" if p < 0.05 and med > 0 else "-" if p < 0.05 and med < 0 else "="
        wtl_b[(_m, _metric)] = (sign, p, better)
        ps.append(p)
    wtl_b_holm_min[_metric] = min(holm(ps))
    for _m, _adj in zip(_B_BASELINES, holm(ps)):
        wtl_b[(_m, _metric)] += (_adj,)
_n_pairs = 3 * len(LEVEL_B_DATASETS)
_WORD = {2: "two", 3: "three", 6: "six", 9: "nine"}
_holm_survivors = sum(v[3] < 0.05 for v in wtl_b.values())
wtl_b_rows = []
for _m in _B_BASELINES:
    row = [METHOD_LABEL[_m]]
    for _metric, _ in _B_METRICS:
        sign, p, better, adj = wtl_b[(_m, _metric)]
        dagger = "^{\\dagger}" if adj < 0.05 else ""
        cell = f"${'-' if sign == '-' else sign}{dagger}$" if dagger or sign == "-" else sign
        row.append(f"{cell} ({num(p, 3)}; {better}/{_n_pairs})")
    wtl_b_rows.append(row)
_wtl_b_counts = ["+/=/$-$"]
for _metric, _ in _B_METRICS:
    signs = [wtl_b[(_m, _metric)][0] for _m in _B_BASELINES]
    _wtl_b_counts.append(_wtl_cell(signs))
_holm_floor = min(wtl_b_holm_min.values())

# ---------------------------------------------------------------- four-row core ablation
_rand = {ds: [r for r in bench if r["dataset"] == ds and r["setting"] == "p128_k16"
              and r["method"] == "random_k"] for ds in ("cifar100", "stl10")}
def _core_cells(rows, p_col, a_col, ref=False):
    objv = mean([float(r["common_obj_mean"]) for r in rows])
    fnr = mean([100 * float(r["fnr_selected_mean"]) for r in rows])
    hard = mean([float(r["mean_hardness_mean"]) for r in rows])
    if ref:
        return [num(objv, 4), num(fnr, 2), num(hard, 3), "ref.", "ref."]
    return [num(objv, 4), num(fnr, 2), num(hard, 3),
            pval(max(float(r[p_col]) for r in rows)),
            num(statistics.median(float(r[a_col]) for r in rows), 3)]
core_rows = []
for _label, _src in [("(a) Random search (Random-K)", "rand"),
                     ("(b) No FN penalty (O2)", "without_o2"),
                     ("(c) No exact $K$ repair (O1)", "without_o1"),
                     ("(d) Full BPSO-CNPM", "full")]:
    for _ds in ("cifar100", "stl10"):
        assert len(_rand[_ds]) == len(ablation_by[(_ds, "full")])
    if _src == "rand":
        cells = _core_cells(_rand["cifar100"], "wilcoxon_p_holm", "a12_bpso_vs_baseline") + \
                _core_cells(_rand["stl10"], "wilcoxon_p_holm", "a12_bpso_vs_baseline")
    else:
        cells = _core_cells(ablation_by[("cifar100", _src)], "wilcoxon_p_holm", "a12_full_vs_variant", _src == "full") + \
                _core_cells(ablation_by[("stl10", _src)], "wilcoxon_p_holm", "a12_full_vs_variant", _src == "full")
    core_rows.append([_label] + cells)

lines += [
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{4pt}",
    "\\caption{First version: Level A Win/Tie/Loss (+/=/$-$) of BPSO-CNPM against each baseline over the 40 cases "
    "(five snapshots from the two datasets times eight $(P,K)$ settings), each with 30 paired seeds. "
    "A case is a win when the Holm-corrected paired Wilcoxon signed-rank test gives $p<0.05$ and $A_{12}>0.5$, "
    "a loss when $p<0.05$ and $A_{12}<0.5$, and a tie otherwise. "
    "The $K$ columns split the 40 cases by subset size (15, 15, and 10 cases).}",
    "\\label{tab:wtl_levela}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrr@{}}",
    "\\toprule",
    "BPSO-CNPM vs. & $K=4$ & $K=16$ & $K=32$ & All 40 cases \\\\",
    "\\midrule",
]
for row in wtl_a_rows:
    lines.append(" & ".join(row).replace("/", "/") + " \\\\")
lines += [
    "\\midrule",
    f"Total & & & & {_wtl_a_total['+']}/{_wtl_a_total['=']}/{_wtl_a_total['-']} \\\\",
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{3pt}",
    f"\\caption{{Level B Win/Tie/Loss of BPSO-CNPM against each baseline. Each test pairs the {_WORD[_n_pairs]} runs that share a dataset and a seed "
    f"({_WORD[len(LEVEL_B_DATASETS)]} datasets times seeds 0, 1, and 2) and uses the exact two-sided Wilcoxon signed-rank test. "
    f"Each cell gives the outcome at $p<0.05$, the exact $p$, and the number of the {_WORD[_n_pairs]} pairs in which BPSO-CNPM is better. "
    f"FNR counts lower as better. With {_WORD[_n_pairs]} pairs the smallest attainable $p$ is {num(2 / 2 ** _n_pairs, 3)}. "
    + (f"A dagger marks the {_holm_survivors} outcomes that stay below 0.05 after Holm correction over the five baselines.}}"
       if _holm_survivors else
       f"After Holm correction over the five baselines, the smallest adjusted $p$ is {num(_holm_floor, 3)}, so no Level B difference is significant after correction.}}"),
    "\\label{tab:wtl_levelb}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrr@{}}",
    "\\toprule",
    "BPSO-CNPM vs. & LP@1 & LP@5 & kNN@1 & FNR \\\\",
    "\\midrule",
]
for row in wtl_b_rows:
    lines.append(" & ".join(row) + " \\\\")
lines += [
    "\\midrule",
    " & ".join(_wtl_b_counts) + " \\\\",
    "\\bottomrule",
    "\\end{tabular*}",
    "\\end{table}",
    "",
    "\\begin{table}[t]",
    "\\centering",
    "\\footnotesize",
    "\\setlength{\\tabcolsep}{1.4pt}",
    "\\caption{First version: core component ablation on frozen embeddings at $P=128$ and $K=16$, 30 paired seeds, averaged over the snapshots of each dataset. "
    "Row (a) is the Random-K baseline of the 40-case benchmark: under the same budget of 1,000 evaluations it draws uniformly random $K$-subsets of the masked pool and keeps the best, so it uses the hard mask but no guided search. "
    "Standard SimCLR has no selection step, so unguided random search is its closest counterpart on frozen embeddings; Table~\\ref{tab:ablation_train} compares SimCLR in training. "
    "Rows (b) and (c) remove one operator from the full method: (b) the false-negative (FN) mask and penalty, and (c) the exact $K$ repair, which is replaced by Bernoulli updates with a cardinality penalty. Obj. is the common objective (lower is better), FNR is the selected false-negative rate in percent, "
    "and Hard. is the mean similarity of the selected negatives. $p_{\\mathrm{Holm}}$ is the largest Holm-corrected paired Wilcoxon $p$ across snapshots, corrected within the benchmark for row (a) and within Table~\\ref{tab:rq3_ablation} for the others, "
    "and $A_{12}$ is the median probability that the full method is better.}",
    "\\label{tab:ablation_core}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrr@{}}",
    "\\toprule",
    " & \\multicolumn{5}{c}{CIFAR-100} & \\multicolumn{5}{c}{STL-10} \\\\",
    "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
    "Variant & Obj. & FNR & Hard. & $p_{\\mathrm{Holm}}$ & $A_{12}$ & Obj. & FNR & Hard. & $p_{\\mathrm{Holm}}$ & $A_{12}$ \\\\",
    "\\midrule",
]
for row in core_rows:
    lines.append(" & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]

# ---------------------------------------------------------------- training-level ablation (CIFAR-100)
_TRAIN_ROWS = [("simclr", "(a) Standard SimCLR"),
               ("bpso_cnpm_no_fn", "(b) No FN penalty (O2)"),
               ("bpso_cnpm_no_repair", "(c) No exact $K$ repair (O1)"),
               ("bpso_cnpm", "(d) Full BPSO-CNPM")]
_train_runs = {m: {r["seed"]: r for r in level_b_runs[("cifar100", m)]} for m, _ in _TRAIN_ROWS}
HAS_TRAIN_ABLATION = all(sorted(v) == [0, 1, 2] for v in _train_runs.values())
if HAS_TRAIN_ABLATION:
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{Component ablation in end-to-end training on CIFAR-100 (ResNet-18, 100 epochs, seeds 0, 1, and 2), mean $\\pm$ sample standard deviation. "
        "Row (a) uses all 510 negatives; rows (b) and (c) remove one operator from the full method and keep $K=32$. "
        "The last column compares each row with the full method on LP@1: the exact two-sided Wilcoxon signed-rank $p$ over the three seed pairs and the number of pairs in which the full method is better. "
        "With three pairs the smallest attainable $p$ is 0.25, so these tests cannot reach 0.05; Table~\\ref{tab:ablation_core} tests the same two components with 30 seeds, on the search objective rather than on accuracy.}",
        "\\label{tab:ablation_train}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}",
        "\\toprule",
        "Variant & LP@1 & LP@5 & kNN@1 & FNR & vs.\\ full (LP@1) \\\\",
        "\\midrule",
    ]
    _full = _train_runs["bpso_cnpm"]
    for _m, _label in _TRAIN_ROWS:
        _runs = [_train_runs[_m][sd] for sd in (0, 1, 2)]
        if _m == "bpso_cnpm":
            _vs = "ref."
        else:
            _d = [_full[sd]["lp1"] - _train_runs[_m][sd]["lp1"] for sd in (0, 1, 2)]
            _vs = f"$p={num(exact_wilcoxon(_d), 2)}$; {sum(x > 0 for x in _d)}/3"
        lines.append(" & ".join([_label, pm([r["lp1"] for r in _runs]), pm([r["lp5"] for r in _runs]),
                                 pm([r["knn1"] for r in _runs]), pm([r["fnr"] for r in _runs]), _vs]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]

# Wrap each table in a command so the results text can place it next to the
# subsection that discusses it, instead of all tables floating at the start.
import re as _re
_text = "\n".join(lines) + "\n"
_names = {"tab:rq1_summary": "resultsTableRQOne", "tab:rq2_levelb": "resultsTableRQTwo",
          "tab:rq3_ablation": "resultsTableRQThree", "tab:rq4_scaling": "resultsTableRQFourScaling",
          "tab:rq4_sensitivity": "resultsTableRQFourSensitivity", "tab:rq1_detail": "resultsTableRQOneDetail",
          "tab:wtl_levela": "resultsTableWTLLevelA", "tab:wtl_levelb": "resultsTableWTLLevelB",
          "tab:ablation_core": "resultsTableAblationCore", "tab:ablation_train": "resultsTableAblationTrain"}
def _wrap(m):
    block = m.group(0)
    label = _re.search(r"\\label\{(tab:[a-z0-9_]+)\}", block).group(1)
    return "\\newcommand{\\%s}{%%\n%s}" % (_names[label], block)
_wrapped = _re.sub(r"\\begin\{table\}.*?\\end\{table\}", _wrap, _text, flags=_re.S)
_expected = 9 + HAS_TRAIN_ABLATION
assert _wrapped.count("\\newcommand") == _expected, f"expected {_expected} wrapped tables"
OUT.write_text(_wrapped, encoding="utf-8")
print(f"wrote {_expected} tables to {OUT} (Level B datasets: {', '.join(LEVEL_B_DATASETS)})")
