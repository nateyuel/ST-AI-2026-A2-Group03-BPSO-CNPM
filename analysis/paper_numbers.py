#!/usr/bin/env python3
"""Write LaTeX macros for every result number quoted in the Introduction and Abstract.

Run from the Assignment 2 working folder:

    python -m analysis.paper_numbers

It reads the code repository's logs and writes
Overleaf_Group03_Project/sections/00_numbers.tex. Standard library only.
Re-run it whenever new runs are pushed, then recompile the paper.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import sys
REPO = Path(__file__).resolve().parent.parent
# Output path: first command-line argument, or results/paper/00_numbers.tex by default.
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "paper" / "00_numbers.tex"
OUT.parent.mkdir(parents=True, exist_ok=True)

MACROS: list[tuple[str, str, str]] = []  # (name, value, source)
WARNINGS: list[str] = []

METHODS = {  # log name -> macro prefix
    "bpso_cnpm": "bpso",
    "random_k": "rand",
    "topk": "topk",
    "simclr": "simclr",
    "dcl": "dcl",
    "hcl": "hcl",
}
DATASETS = {"cifar10": "CifarTen", "cifar100": "Cifar", "stl10": "Stl"}  # log name -> macro infix
TARGET_SEEDS = 3


def add(name: str, value, source: str) -> None:
    """Record one macro. A missing value becomes a dash so the paper still compiles."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro names must be letters only: {name}")
    text = "--" if value is None else str(value)
    MACROS.append((name, text, source))


def fmt(x, digits: int):
    return None if x is None else f"{x:.{digits}f}"


def diff(a, b):
    """Difference of the two values as printed (rounded to 2 decimals), so the paper's numbers add up."""
    return None if a is None or b is None else round(a, 2) - round(b, 2)


def read_config(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([a-z_]+):\s*(\S+)\s*$", line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


# ---------------------------------------------------------------- Level B
finished: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
for path in sorted(glob.glob(str(REPO / "logs/level_b/*.jsonl"))):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    last = rows[-1]
    if last["epoch"] != last["total_epochs"]:
        WARNINGS.append(f"unfinished run ignored: {Path(path).name}")
        continue
    # A collapsed epoch is one whose training loss sits at ln(33), the value for 32 identical negatives.
    last["collapsed_epochs"] = sum(abs(r["train_loss"] - math.log(33)) < 0.01 for r in rows)
    finished[(last["dataset"], last["method"])][last["seed"]] = last

level_b: dict[tuple[str, str], dict] = {}
for dset, dname in DATASETS.items():
    for method, pre in METHODS.items():
        recs = finished.get((dset, method), {})
        seeds = sorted(recs)
        n = len(seeds)
        lp = [recs[s]["linear_probe_top1"] for s in seeds]
        knn = [recs[s]["knn_top1"] for s in seeds]
        fnr = [recs[s]["fnr_selected"] for s in seeds]
        hard = [recs[s]["mean_hardness"] for s in seeds if recs[s].get("mean_hardness") is not None]
        collapse = [recs[s]["collapsed_epochs"] for s in seeds]
        stats = {
            "n": n,
            "seeds": seeds,
            "lp": statistics.fmean(lp) if n else None,
            "lp_sd": statistics.stdev(lp) if n > 1 else None,
            "knn": statistics.fmean(knn) if n else None,
            "fnr": statistics.fmean(fnr) if n else None,
        }
        level_b[(dset, method)] = stats
        src = f"logs/level_b, {dset} {method}, seeds {seeds}"
        add(f"{pre}{dname}Seeds", n, src)
        add(f"{pre}{dname}LP", fmt(stats["lp"], 2), src + ", mean linear probe top-1")
        add(f"{pre}{dname}LPsd", fmt(stats["lp_sd"], 2), src + ", sample std of linear probe top-1")
        add(f"{pre}{dname}kNN", fmt(stats["knn"], 2), src + ", mean kNN top-1")
        add(f"{pre}{dname}FNR", fmt(stats["fnr"], 3), src + ", mean false-negative rate")
        add(f"{pre}{dname}HardLate", fmt(statistics.fmean(hard), 3) if hard else None,
            src + ", mean cosine similarity of selected negatives at the final epoch")
        add(f"{pre}{dname}CollapseMin", min(collapse) if collapse else None,
            src + ", fewest collapsed epochs (loss at ln 33) over seeds")
        add(f"{pre}{dname}CollapseMax", max(collapse) if collapse else None,
            src + ", most collapsed epochs (loss at ln 33) over seeds")
        if n < TARGET_SEEDS:
            WARNINGS.append(f"{dset} {method}: {n} finished seed(s) {seeds}, target is {TARGET_SEEDS}")

for dset, dname in DATASETS.items():
    bpso = level_b[(dset, "bpso_cnpm")]
    rand = level_b[(dset, "random_k")]
    topk = level_b[(dset, "topk")]
    simclr = level_b[(dset, "simclr")]
    dcl = level_b[(dset, "dcl")]
    hcl = level_b[(dset, "hcl")]
    src = "derived from the Level B means above"
    add(f"gapRand{dname}LP", fmt(diff(bpso["lp"], rand["lp"]), 2), src + ", BPSO minus Random-K")
    add(f"gapTopk{dname}LP", fmt(diff(bpso["lp"], topk["lp"]), 2), src + ", BPSO minus Top-K")
    add(f"deficitSimclr{dname}LP", fmt(diff(simclr["lp"], bpso["lp"]), 2), src + ", SimCLR minus BPSO")
    add(f"deficitDcl{dname}LP", fmt(diff(dcl["lp"], bpso["lp"]), 2), src + ", DCL minus BPSO")
    add(f"deficitHcl{dname}LP", fmt(diff(hcl["lp"], bpso["lp"]), 2), src + ", HCL minus BPSO")
    add(f"aheadSimclr{dname}LP", fmt(diff(bpso["lp"], simclr["lp"]), 2), src + ", BPSO minus SimCLR (negative: BPSO behind)")
    add(f"aheadDcl{dname}LP", fmt(diff(bpso["lp"], dcl["lp"]), 2), src + ", BPSO minus DCL (positive: BPSO ahead)")
    add(f"aheadHcl{dname}LP", fmt(diff(bpso["lp"], hcl["lp"]), 2), src + ", BPSO minus HCL (positive: BPSO ahead)")
    ratio = None if not topk["fnr"] or not bpso["fnr"] else topk["fnr"] / bpso["fnr"]
    add(f"fnrRatioTopk{dname}", fmt(ratio, 1), src + ", Top-K FNR divided by BPSO FNR")

# ---------------------------------------------------------------- collapsed Top-K seed and training ablation
def final(dset, method, metric):
    recs = finished[(dset, method)]
    return [recs[s][metric] for s in sorted(recs)]

src = "logs/level_b, cifar10 topk"
worst = min(range(3), key=lambda s: final("cifar10", "topk", "linear_probe_top1")[s])
kept = [s for s in range(3) if s != worst]
add("topkCifarTenWorstLP", fmt(final("cifar10", "topk", "linear_probe_top1")[worst], 2), src + f", seed {worst}, linear probe top-1")
add("gapTopkCifarTenKeptLP", fmt(statistics.fmean(final("cifar10", "bpso_cnpm", "linear_probe_top1")[s]
    - final("cifar10", "topk", "linear_probe_top1")[s] for s in kept), 2), src + f", BPSO minus Top-K over seeds {kept}")
for method, pre in (("bpso_cnpm_no_fn", "noFn"), ("bpso_cnpm_no_repair", "noRepair")):
    src = f"logs/level_b, cifar100 {method}, seeds 0 to 2"
    add(f"{pre}CifarLP", fmt(statistics.fmean(final("cifar100", method, "linear_probe_top1")), 2), src + ", mean linear probe top-1")
    add(f"{pre}CifarFNRPct", fmt(100 * statistics.fmean(final("cifar100", method, "fnr_selected")), 2), src + ", mean false-negative rate in percent")
    add(f"{pre}CifarCollapseMax", max(final("cifar100", method, "collapsed_epochs")), src + ", most collapsed epochs over seeds")
add("fullCifarFNRPct", fmt(100 * statistics.fmean(final("cifar100", "bpso_cnpm", "fnr_selected")), 2),
    "logs/level_b, cifar100 bpso_cnpm, mean false-negative rate in percent")

# ---------------------------------------------------------------- Level A
bench_path = REPO / "logs/level_a/full_20261204/benchmark_summary.csv"
bench = list(csv.DictReader(open(bench_path, encoding="utf-8")))
cases: dict[tuple, list[dict]] = defaultdict(list)
for r in bench:
    key = (r["dataset"], int(r["snapshot_epoch"]), int(r["pool_size"]), int(r["num_negatives"]))
    cases[key].append(r)

if len(cases) != 40:
    WARNINGS.append(f"expected 40 Level A cases, found {len(cases)}")

winner: dict[tuple, str] = {}
for key, rs in cases.items():
    best = min(rs, key=lambda r: float(r["common_objective_fitness_mean"]))
    winner[key] = best["method"]
    mismatch = [r["method"] for r in rs
                if abs(float(r["common_objective_fitness_mean"]) - float(r["fitness_mean"])) > 1e-9]
    if mismatch:
        WARNINGS.append(f"common objective differs from fitness_mean in case {key}: {mismatch}")

src_a = "logs/level_a/full_20261204/benchmark_summary.csv"
add("levelAcases", len(cases), src_a + ", distinct (dataset, snapshot, P, K) cases")
add("levelAbpsoWins", sum(w == "bpso_cnpm" for w in winner.values()), src_a + ", lowest common objective")
add("levelAsaWins", sum(w == "simulated_annealing" for w in winner.values()), src_a + ", lowest common objective")

for K, name in [(4, "Four"), (16, "Sixteen"), (32, "ThirtyTwo")]:
    keys = [k for k in winner if k[3] == K]
    add(f"levelAk{name}Total", len(keys), src_a + f", cases with K={K}")
    add(f"levelAk{name}BpsoWins", sum(winner[k] == "bpso_cnpm" for k in keys), src_a + f", BPSO wins with K={K}")

late = [k for k in winner if k[3] == 16 and k[2] > 24 and k[1] >= 50]
early = [k for k in winner if k[3] == 16 and k[2] > 24 and k[1] == 10]
add("levelAsixteenLateTotal", len(late), src_a + ", K=16, P>24, snapshots at epoch 50 and 100")
add("levelAsixteenLateBpsoWins", sum(winner[k] == "bpso_cnpm" for k in late), src_a + ", same cases")
add("levelAsixteenEarlyTotal", len(early), src_a + ", K=16, P>24, epoch-10 snapshots")
add("levelAsixteenEarlySAWins", sum(winner[k] == "simulated_annealing" for k in early), src_a + ", same cases")

for P, K, name in [(24, 4, "Four"), (24, 16, "Sixteen")]:
    vals = [float(r["reference_gap_mean"]) for k, rs in cases.items() if k[2] == P and k[3] == K
            for r in rs if r["method"] == "bpso_cnpm"]
    gap = 100 * statistics.fmean(vals) if vals else None
    add(f"levelAgapSmallPK{name.lower()}", fmt(gap, 2),
        src_a + f", BPSO mean gap to exact optimum (percent), P=24, K={K}, {len(vals)} snapshots")

# ---------------------------------------------------------------- GPU scaling
scale_path = REPO / "logs/level_a/gpu_scaling/scaling_summary.csv"
for r in csv.DictReader(open(scale_path, encoding="utf-8")):
    if r["dataset"] != "cifar100" or r["pool_size"] != "128" or r["num_negatives"] != "32":
        continue
    if r["batch_size"] == "256":
        add("gpuMsBatchTwoFiftySix", fmt(float(r["runtime_seconds_mean"]) * 1000, 1),
            "logs/level_a/gpu_scaling, B=256, P=128, K=32, Tesla T4, mean over 30 repetitions")
        add("gpuMemBatchTwoFiftySix", fmt(float(r["peak_gpu_memory_mb"]), 0),
            "logs/level_a/gpu_scaling, B=256, P=128, K=32, peak allocated CUDA memory in MiB")
    if r["batch_size"] == "512":
        add("gpuMsBatchFiveTwelve", fmt(float(r["runtime_seconds_mean"]) * 1000, 1),
            "logs/level_a/gpu_scaling, B=512, P=128, K=32, Tesla T4, mean over 30 repetitions")

# ---------------------------------------------------------------- config constants
cfg = read_config(REPO / "configs/level_b_cifar100.yaml")
batch = int(cfg["batch_size"])
pool = int(cfg["pool_size"])
negs = int(cfg["num_negatives"])
add("kNeg", negs, "configs/level_b_cifar100.yaml, num_negatives")
add("poolSize", pool, "configs/level_b_cifar100.yaml, pool_size")
add("batchSize", batch, "configs/level_b_cifar100.yaml, batch_size")
candidates = 2 * batch - 2
add("candidatesPerAnchor", candidates, "2B minus 2 candidates per anchor, B = batch_size")
add("negRatio", round(candidates / negs), "candidates divided by K, rounded")

# ---------------------------------------------------------------- Level B per-epoch claims
epoch_values: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(
    lambda: defaultdict(list)
)
for path in sorted(glob.glob(str(REPO / "logs/level_b/*.jsonl"))):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows or rows[-1]["epoch"] != rows[-1]["total_epochs"]:
        continue
    for r in rows:
        key = (r["dataset"], r["method"], int(r["epoch"]))
        if r.get("linear_probe_top1") is not None:
            epoch_values[key]["lp"].append(float(r["linear_probe_top1"]))
        if r.get("fnr_selected") is not None:
            epoch_values[key]["fnr"].append(float(r["fnr_selected"]))


def epoch_mean(dataset: str, method: str, epoch: int, metric: str, scale: float = 1.0, digits: int = 2):
    vals = epoch_values[(dataset, method, epoch)][metric]
    return None if not vals else statistics.fmean(vals) * scale


add("topkCifarLPTen", fmt(epoch_mean("cifar100", "topk", 10, "lp"), 2),
    "logs/level_b, cifar100 topk, mean over seeds 0 to 2 at epoch 10, linear probe top-1")
add("topkCifarLPThirty", fmt(epoch_mean("cifar100", "topk", 30, "lp"), 2),
    "logs/level_b, cifar100 topk, mean over seeds 0 to 2 at epoch 30, linear probe top-1")
add("bpsoCifarLPTen", fmt(epoch_mean("cifar100", "bpso_cnpm", 10, "lp"), 2),
    "logs/level_b, cifar100 bpso_cnpm, mean over seeds 0 to 2 at epoch 10, linear probe top-1")
add("simclrCifarLPTen", fmt(epoch_mean("cifar100", "simclr", 10, "lp"), 2),
    "logs/level_b, cifar100 simclr, mean over seeds 0 to 2 at epoch 10, linear probe top-1")
add("topkCifarFNRTenPct", fmt(epoch_mean("cifar100", "topk", 10, "fnr", 100.0), 2),
    "logs/level_b, cifar100 topk, mean over seeds 0 to 2 at epoch 10, false-negative rate in percent")
add("topkCifarFNRHundredPct", fmt(epoch_mean("cifar100", "topk", 100, "fnr", 100.0), 2),
    "logs/level_b, cifar100 topk, mean over seeds 0 to 2 at epoch 100, false-negative rate in percent")
add("bpsoStlFNRTenPct", fmt(epoch_mean("stl10", "bpso_cnpm", 10, "fnr", 100.0), 2),
    "logs/level_b, stl10 bpso_cnpm, mean over seeds 0 to 2 at epoch 10, false-negative rate in percent")
add("bpsoStlFNRFiftyPct", fmt(epoch_mean("stl10", "bpso_cnpm", 50, "fnr", 100.0), 2),
    "logs/level_b, stl10 bpso_cnpm, mean over seeds 0 to 2 at epoch 50, false-negative rate in percent")
add("topkStlFNRTenPct", fmt(epoch_mean("stl10", "topk", 10, "fnr", 100.0), 2),
    "logs/level_b, stl10 topk, mean over seeds 0 to 2 at epoch 10, false-negative rate in percent")
add("topkStlFNRFiftyPct", fmt(epoch_mean("stl10", "topk", 50, "fnr", 100.0), 2),
    "logs/level_b, stl10 topk, mean over seeds 0 to 2 at epoch 50, false-negative rate in percent")

# ---------------------------------------------------------------- RQ4 scaling claims
gpu_rows = list(csv.DictReader(open(REPO / "results/level_a_gpu_scaling.csv", encoding="utf-8")))


def gpu_value(batch_size: int, pool_size: int, column: str, scale: float = 1.0):
    for r in gpu_rows:
        if (
            r["dataset"] == "cifar100"
            and int(r["batch_size"]) == batch_size
            and int(r["pool_size"]) == pool_size
            and int(r["num_negatives"]) == (4 if pool_size == 24 else 32)
        ):
            return float(r[column]) * scale
    return None


add("gpuMsBatchOneTwentyEightPoolOneTwentyEight",
    fmt(gpu_value(128, 128, "runtime_seconds_mean", 1000.0), 1),
    "results/level_a_gpu_scaling.csv, B=128, P=128, K=32, Tesla T4, mean runtime in ms")
add("gpuMemBatchOneTwentyEightPoolOneTwentyEight",
    fmt(gpu_value(128, 128, "peak_gpu_memory_mb"), 1),
    "results/level_a_gpu_scaling.csv, B=128, P=128, K=32, peak allocated GPU memory in MiB")
add("gpuMemBatchFiveTwelvePoolOneTwentyEight",
    fmt(gpu_value(512, 128, "peak_gpu_memory_mb"), 1),
    "results/level_a_gpu_scaling.csv, B=512, P=128, K=32, peak allocated GPU memory in MiB")
add("gpuMsBatchFiveTwelvePoolTwentyFour",
    fmt(gpu_value(512, 24, "runtime_seconds_mean", 1000.0), 1),
    "results/level_a_gpu_scaling.csv, B=512, P=24, K=4, Tesla T4, mean runtime in ms")
add("gpuMemBatchFiveTwelvePoolTwentyFour",
    fmt(gpu_value(512, 24, "peak_gpu_memory_mb"), 1),
    "results/level_a_gpu_scaling.csv, B=512, P=24, K=4, peak allocated GPU memory in MiB")
add("gpuMsBatchFiveTwelvePoolFiveTwelve",
    fmt(gpu_value(512, 512, "runtime_seconds_mean", 1000.0), 1),
    "results/level_a_gpu_scaling.csv, B=512, P=512, K=32, Tesla T4, mean runtime in ms")
add("gpuMemBatchFiveTwelvePoolFiveTwelve",
    fmt(gpu_value(512, 512, "peak_gpu_memory_mb"), 1),
    "results/level_a_gpu_scaling.csv, B=512, P=512, K=32, peak allocated GPU memory in MiB")

# ---------------------------------------------------------------- sensitivity claims at final snapshots
sens_rows = list(csv.DictReader(open(REPO / "results/level_a_sensitivity.csv", encoding="utf-8")))
SENS_EPOCH = {"cifar100": 100, "stl10": 50}


def sens_value(dataset: str, setting: str, column: str, scale: float = 1.0):
    for r in sens_rows:
        if (
            r["dataset"] == dataset
            and int(r["snapshot_epoch"]) == SENS_EPOCH[dataset]
            and r["setting"] == setting
        ):
            return float(r[column]) * scale
    return None


for dset, dname in [("cifar100", "Cifar"), ("stl10", "Stl")]:
    add(f"sens{dname}DefaultObj", fmt(sens_value(dset, "default", "common_obj_mean"), 4),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, default setting, mean common objective")
    add(f"sens{dname}PercentileObj", fmt(sens_value(dset, "percentile_window", "common_obj_mean"), 4),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, percentile window, mean common objective")
    add(f"sens{dname}DefaultFNRPct", fmt(sens_value(dset, "default", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, default setting, false-negative rate in percent")
    add(f"sens{dname}PercentileFNRPct", fmt(sens_value(dset, "percentile_window", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, percentile window, false-negative rate in percent")
    add(f"sens{dname}KFourFNRPct", fmt(sens_value(dset, "k4", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, K=4, false-negative rate in percent")
    add(f"sens{dname}KThirtyTwoFNRPct", fmt(sens_value(dset, "k32", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, K=32, false-negative rate in percent")
    add(f"sens{dname}LambdaFnZeroFNRPct", fmt(sens_value(dset, "lambda_fn_0.0", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, lambda_fn=0, false-negative rate in percent")
    add(f"sens{dname}LambdaFnTwoFNRPct", fmt(sens_value(dset, "lambda_fn_2.0", "fnr_selected_mean", 100.0), 2),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, lambda_fn=2, false-negative rate in percent")
    add(f"sens{dname}DefaultHard", fmt(sens_value(dset, "default", "mean_hardness_mean"), 3),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, default setting, mean similarity of selected negatives")
    add(f"sens{dname}PercentileHard", fmt(sens_value(dset, "percentile_window", "mean_hardness_mean"), 3),
        f"results/level_a_sensitivity.csv, {dset} epoch {SENS_EPOCH[dset]}, percentile window, mean similarity of selected negatives")

# ---------------------------------------------------------------- selector overhead per epoch
_TRAIN_SIZE = {"cifar100": 50000, "stl10": 105000}
_overhead = {}
for r in csv.DictReader(open(scale_path, encoding="utf-8")):
    if r["pool_size"] == "128" and r["num_negatives"] == "32" and r["batch_size"] == "256":
        batches = _TRAIN_SIZE[r["dataset"]] // 256
        _overhead[r["dataset"]] = (batches, float(r["runtime_seconds_mean"]) * batches,
                                   float(r["runtime_seconds_mean"]) * 1000)
_simclr_sec = {}
for _ds in ("cifar100", "stl10"):
    _vals = []
    for _path in sorted(glob.glob(str(REPO / f"logs/level_b/{_ds}_simclr_seed*.jsonl"))):
        _rows = [json.loads(l) for l in open(_path, encoding="utf-8") if l.strip()]
        _vals.append(statistics.fmean(float(x["sec_per_epoch"]) for x in _rows))
    _simclr_sec[_ds] = statistics.fmean(_vals)
for _ds, _name in (("cifar100", "Cifar"), ("stl10", "Stl")):
    _b, _sec, _ms = _overhead[_ds]
    add(f"selBatches{_name}", str(_b), f"{_ds}: {_TRAIN_SIZE[_ds]} training images // B=256, drop_last=True")
    add(f"selMs{_name}", fmt(_ms, 1), f"logs/level_a/gpu_scaling, {_ds}, B=256, P=128, K=32, ms per selector call")
    add(f"selOverhead{_name}", fmt(_sec, 1), f"selector ms per call x batches per epoch, {_ds}, seconds")
    add(f"selOverheadPct{_name}", fmt(100 * _sec / _simclr_sec[_ds], 0),
        f"selector seconds per epoch as a percentage of the mean SimCLR seconds per epoch, {_ds}")

_sec_ten = {}
for _m in ("bpso_cnpm", "simclr"):
    _sec_ten[_m] = statistics.fmean(
        statistics.fmean(float(json.loads(l)["sec_per_epoch"]) for l in open(p, encoding="utf-8") if l.strip())
        for p in sorted(glob.glob(str(REPO / f"logs/level_b/cifar10_{_m}_seed*.jsonl"))))
add("secGapCifarTen", fmt(_sec_ten["bpso_cnpm"] - _sec_ten["simclr"], 1),
    "logs/level_b, cifar10, mean seconds per epoch, BPSO minus SimCLR")

# ---------------------------------------------------------------- write file
lines = [
    "% GENERATED by analysis/paper_numbers.py. Do not edit by hand; re-run the script.",
    "% Every number quoted in the Introduction and Abstract is one of these macros.",
    "",
]
for name, value, source in MACROS:
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}% {source}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

print(f"wrote {len(MACROS)} macros to {OUT}")
if WARNINGS:
    print("WARNINGS:")
    for w in WARNINGS:
        print("  -", w)
else:
    print("no warnings")
