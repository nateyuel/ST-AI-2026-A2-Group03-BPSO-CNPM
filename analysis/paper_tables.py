#!/usr/bin/env python3
"""Generate the result tables for Sections 5 and 6 from the CSV and log files.

Run from the Assignment 2 working folder:

    python3 -I analysis/paper_tables.py

The output is Overleaf_Group03_Project/sections/08_results_tables.tex.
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

DATASET_LABEL = {"cifar100": "CIFAR-100", "stl10": "STL-10"}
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
            "negatives": (
                int(last["config"]["num_negatives"])
                if last["method"] in ("bpso_cnpm", "random_k", "topk")
                else 2 * int(last["config"]["batch_size"]) - 2
            ),
        }
    )

rq2_rows = []
for dataset in ("cifar100", "stl10"):
    for method in METHOD_ORDER:
        runs = level_b_runs[(dataset, method)]
        rq2_rows.append(
            (
                DATASET_LABEL[dataset],
                METHOD_LABEL[method],
                str(len(runs)),
                str(runs[0]["negatives"]),
                pm([r["lp1"] for r in runs], 2),
                pm([r["lp5"] for r in runs], 2),
                pm([r["knn1"] for r in runs], 2),
                pm([r["fnr"] for r in runs], 2),
                pm([r["vram"] for r in runs], 1),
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
    "\\caption{Level A summary over 30 paired seeds and 50 anchors per seed. "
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
    "VRAM is the maximum peak allocated GPU memory over epochs, in MiB. "
    "The 510-negative rows are full-batch baselines.}",
    "\\label{tab:rq2_levelb}",
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}",
    "\\toprule",
    "Dataset & Method & $n$ & Neg. & LP@1 & LP@5 & kNN@1 & FNR & VRAM \\\\",
    "\\midrule",
]
for i, row in enumerate(rq2_rows):
    if i in (6,):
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
    "\\setlength{\\tabcolsep}{3pt}",
    "\\caption{Operator ablation at $P=128$ and $K=16$ over 30 seeds. "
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
    "\\caption{Tesla T4 selector scaling from 30 seeded repetitions per cell. "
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
    "\\caption{One-factor sensitivity at the final snapshots, CIFAR-100 epoch 100 and STL-10 epoch 50, over 30 seeds. "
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

# Wrap each table in a command so the results text can place it next to the
# subsection that discusses it, instead of all tables floating at the start.
import re as _re
_text = "\n".join(lines) + "\n"
_names = {"tab:rq1_summary": "resultsTableRQOne", "tab:rq2_levelb": "resultsTableRQTwo",
          "tab:rq3_ablation": "resultsTableRQThree", "tab:rq4_scaling": "resultsTableRQFourScaling",
          "tab:rq4_sensitivity": "resultsTableRQFourSensitivity", "tab:rq1_detail": "resultsTableRQOneDetail"}
def _wrap(m):
    block = m.group(0)
    label = _re.search(r"\\label\{(tab:[a-z0-9_]+)\}", block).group(1)
    return "\\newcommand{\\%s}{%%\n%s}" % (_names[label], block)
_wrapped = _re.sub(r"\\begin\{table\}.*?\\end\{table\}", _wrap, _text, flags=_re.S)
assert _wrapped.count("\\newcommand") == 6, "expected six wrapped tables"
OUT.write_text(_wrapped, encoding="utf-8")
print(f"wrote 6 tables to {OUT}")
