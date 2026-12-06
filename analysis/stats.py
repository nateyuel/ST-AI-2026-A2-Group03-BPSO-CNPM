"""Statistical analysis for Level A (RQ1, RQ3, RQ4) and Level B (RQ2) experiments."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci95(
    values: Sequence[float],
    rng: np.random.Generator,
    n_boot: int = 10_000,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute 95% percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None, None
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_values(
    values: Sequence[Optional[float]],
    higher_is_better: bool,
    rng: np.random.Generator,
    n_boot: int = 10_000,
) -> Dict[str, Optional[float]]:
    """Return mean, sample std (ddof=1), best, median, and 95% bootstrap CI."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "mean": None,
            "std": None,
            "best": None,
            "median": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    arr = np.asarray(clean, dtype=np.float64)
    ci_lo, ci_hi = bootstrap_ci95(arr, rng=rng, n_boot=n_boot)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else None,
        "best": float(arr.max() if higher_is_better else arr.min()),
        "median": float(np.median(arr)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }


def paired_wilcoxon(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank test handling zero-differences safely."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    if np.allclose(diff, 0.0, atol=1e-15, rtol=0.0):
        return 1.0
    try:
        res = scipy_stats.wilcoxon(xa, ya, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        return 1.0 if np.isnan(p) else p
    except ValueError:
        return 1.0


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def vargha_delaney_a12(
    x: Sequence[float],
    y: Sequence[float],
    lower_is_better: bool = True,
) -> float:
    """Compute Vargha & Delaney A12 effect size; A12 > 0.5 means x outperforms y."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if lower_is_better:
        wins = (xa[:, None] < ya[None, :]).sum()
    else:
        wins = (xa[:, None] > ya[None, :]).sum()
    ties = (xa[:, None] == ya[None, :]).sum()
    return float((wins + 0.5 * ties) / (xa.size * ya.size))


def load_study_seed_means(study_dir: Path) -> List[Dict[str, Any]]:
    """Load a Level A study via study_manifest.json and average the 50 anchors per seed."""
    manifest = _read_json(study_dir / "study_manifest.json")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Study {study_dir} is not marked complete.")

    seed_records: List[Dict[str, Any]] = []
    for completed in manifest["completed_cases"]:
        gz_path = study_dir / "cases" / completed["case_id"] / "results.jsonl.gz"
        grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                grouped[(row["method"], row["variant"], int(row["seed"]))].append(row)

        for (method, variant, seed), anchor_rows in sorted(grouped.items()):
            first = anchor_rows[0]
            ref_type = first.get("reference_type")
            rec: Dict[str, Any] = {
                "case_id": completed["case_id"],
                "dataset": first["dataset"],
                "snapshot_epoch": int(first["snapshot_epoch"]),
                "setting": first["setting"],
                "pool_size": int(first["config"]["pool_size"]),
                "num_negatives": int(first["config"]["num_negatives"]),
                "method": method,
                "variant": variant,
                "seed": seed,
                "anchors_per_seed": len(anchor_rows),
                "reference_type": ref_type,
                "batch_runtime_seconds": float(first["search_seconds_for_anchor_batch"]),
            }
            for metric in ("common_objective_fitness", "fitness", "fnr_selected", "mean_hardness"):
                vals = [r[metric] for r in anchor_rows if r.get(metric) is not None]
                rec[metric] = float(np.mean(vals)) if vals else None

            if ref_type == "exhaustive":
                opt_vals = [r["optimality_gap"] for r in anchor_rows if r.get("optimality_gap") is not None]
                rec["optimality_gap"] = float(np.mean(opt_vals)) if opt_vals else None
                rec["reference_gap"] = None
            elif ref_type in ("cp_sat", "best_observed"):
                ref_vals = [r["reference_gap"] for r in anchor_rows if r.get("reference_gap") is not None]
                rec["optimality_gap"] = None
                rec["reference_gap"] = float(np.mean(ref_vals)) if ref_vals else None
            else:
                rec["optimality_gap"] = None
                rec["reference_gap"] = None

            seed_records.append(rec)
    return seed_records


def _add_stat_columns(
    out: Dict[str, Any],
    prefix: str,
    stats_dict: Dict[str, Optional[float]],
) -> None:
    for k, v in stats_dict.items():
        out[f"{prefix}_{k}"] = v


def analyze_rq1_benchmark(level_a_dir: Path, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """RQ1: Per-seed benchmark statistics + paired Wilcoxon/Holm/A12 vs bpso_cnpm."""
    records = load_study_seed_means(level_a_dir / "benchmark")
    blocks: Dict[Tuple[str, int, str], Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in records:
        block_key = (rec["dataset"], rec["snapshot_epoch"], rec["setting"])
        blocks[block_key][rec["method"]][rec["seed"]] = rec

    rows: List[Dict[str, Any]] = []
    for (dataset, epoch, setting), by_method in sorted(blocks.items()):
        bpso_by_seed = by_method["bpso_cnpm"]
        seeds = sorted(bpso_by_seed.keys())
        baselines = sorted(m for m in by_method if m != "bpso_cnpm")

        p_raw_common: List[float] = []
        p_raw_fitness: List[float] = []
        a12_common: Dict[str, float] = {}
        a12_fitness: Dict[str, float] = {}

        bpso_common = [bpso_by_seed[s]["common_objective_fitness"] for s in seeds]
        bpso_fit = [bpso_by_seed[s]["fitness"] for s in seeds]

        for base in baselines:
            base_by_seed = by_method[base]
            base_common = [base_by_seed[s]["common_objective_fitness"] for s in seeds]
            base_fit = [base_by_seed[s]["fitness"] for s in seeds]
            p_raw_common.append(paired_wilcoxon(bpso_common, base_common))
            p_raw_fitness.append(paired_wilcoxon(bpso_fit, base_fit))
            a12_common[base] = vargha_delaney_a12(bpso_common, base_common, lower_is_better=True)
            a12_fitness[base] = vargha_delaney_a12(bpso_fit, base_fit, lower_is_better=True)

        p_holm_common = dict(zip(baselines, holm_bonferroni(p_raw_common)))
        p_holm_fitness = dict(zip(baselines, holm_bonferroni(p_raw_fitness)))
        p_raw_common_map = dict(zip(baselines, p_raw_common))
        p_raw_fitness_map = dict(zip(baselines, p_raw_fitness))

        ordered_methods = ["bpso_cnpm"] + baselines
        for method in ordered_methods:
            m_recs = [by_method[method][s] for s in seeds]
            sample = m_recs[0]
            row: Dict[str, Any] = {
                "dataset": dataset,
                "snapshot_epoch": epoch,
                "setting": setting,
                "pool_size": sample["pool_size"],
                "num_negatives": sample["num_negatives"],
                "method": method,
                "n_seeds": len(m_recs),
                "anchors_per_seed": sample["anchors_per_seed"],
                "reference_type": sample["reference_type"],
            }
            _add_stat_columns(
                row, "common_obj",
                summarize_values([r["common_objective_fitness"] for r in m_recs], False, rng),
            )
            _add_stat_columns(
                row, "fitness",
                summarize_values([r["fitness"] for r in m_recs], False, rng),
            )
            _add_stat_columns(
                row, "fnr_selected",
                summarize_values([r["fnr_selected"] for r in m_recs], False, rng),
            )
            _add_stat_columns(
                row, "mean_hardness",
                summarize_values([r["mean_hardness"] for r in m_recs], True, rng),
            )
            _add_stat_columns(
                row, "optimality_gap",
                summarize_values([r["optimality_gap"] for r in m_recs], False, rng),
            )
            _add_stat_columns(
                row, "reference_gap",
                summarize_values([r["reference_gap"] for r in m_recs], False, rng),
            )
            rt = [r["batch_runtime_seconds"] for r in m_recs]
            row["batch_runtime_seconds_mean"] = float(np.mean(rt))
            row["batch_runtime_seconds_std"] = float(np.std(rt, ddof=1)) if len(rt) > 1 else None

            if method == "bpso_cnpm":
                row["wilcoxon_p_raw"] = None
                row["wilcoxon_p_holm"] = None
                row["a12_bpso_vs_baseline"] = None
                row["raw_fitness_wilcoxon_p_raw"] = None
                row["raw_fitness_wilcoxon_p_holm"] = None
                row["raw_fitness_a12_bpso_vs_baseline"] = None
            else:
                row["wilcoxon_p_raw"] = p_raw_common_map[method]
                row["wilcoxon_p_holm"] = p_holm_common[method]
                row["a12_bpso_vs_baseline"] = a12_common[method]
                row["raw_fitness_wilcoxon_p_raw"] = p_raw_fitness_map[method]
                row["raw_fitness_wilcoxon_p_holm"] = p_holm_fitness[method]
                row["raw_fitness_a12_bpso_vs_baseline"] = a12_fitness[method]

            rows.append(row)
    return rows


def analyze_rq3_ablation(level_a_dir: Path, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """RQ3: Ablation statistics + paired Wilcoxon/Holm/A12 comparing full vs without_o1..o7."""
    records = load_study_seed_means(level_a_dir / "ablation")
    blocks: Dict[Tuple[str, int], Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in records:
        blocks[(rec["dataset"], rec["snapshot_epoch"])][rec["variant"]][rec["seed"]] = rec

    rows: List[Dict[str, Any]] = []
    for (dataset, epoch), by_variant in sorted(blocks.items()):
        full_by_seed = by_variant["full"]
        seeds = sorted(full_by_seed.keys())
        ablations = [f"without_o{i}" for i in range(1, 8) if f"without_o{i}" in by_variant]

        full_common = [full_by_seed[s]["common_objective_fitness"] for s in seeds]
        full_fit = [full_by_seed[s]["fitness"] for s in seeds]

        p_raw_common, p_raw_fit = [], []
        a12_common, a12_fit = {}, {}
        for var in ablations:
            v_common = [by_variant[var][s]["common_objective_fitness"] for s in seeds]
            v_fit = [by_variant[var][s]["fitness"] for s in seeds]
            p_raw_common.append(paired_wilcoxon(full_common, v_common))
            p_raw_fit.append(paired_wilcoxon(full_fit, v_fit))
            a12_common[var] = vargha_delaney_a12(full_common, v_common, lower_is_better=True)
            a12_fit[var] = vargha_delaney_a12(full_fit, v_fit, lower_is_better=True)

        p_holm_common = dict(zip(ablations, holm_bonferroni(p_raw_common)))
        p_holm_fit = dict(zip(ablations, holm_bonferroni(p_raw_fit)))
        p_raw_common_map = dict(zip(ablations, p_raw_common))
        p_raw_fit_map = dict(zip(ablations, p_raw_fit))

        for variant in ["full"] + ablations:
            v_recs = [by_variant[variant][s] for s in seeds]
            sample = v_recs[0]
            row: Dict[str, Any] = {
                "dataset": dataset,
                "snapshot_epoch": epoch,
                "pool_size": sample["pool_size"],
                "num_negatives": sample["num_negatives"],
                "variant": variant,
                "n_seeds": len(v_recs),
                "anchors_per_seed": sample["anchors_per_seed"],
            }
            _add_stat_columns(
                row, "common_obj",
                summarize_values([r["common_objective_fitness"] for r in v_recs], False, rng),
            )
            _add_stat_columns(
                row, "fitness",
                summarize_values([r["fitness"] for r in v_recs], False, rng),
            )
            _add_stat_columns(
                row, "fnr_selected",
                summarize_values([r["fnr_selected"] for r in v_recs], False, rng),
            )
            _add_stat_columns(
                row, "mean_hardness",
                summarize_values([r["mean_hardness"] for r in v_recs], True, rng),
            )
            rt = [r["batch_runtime_seconds"] for r in v_recs]
            row["batch_runtime_seconds_mean"] = float(np.mean(rt))
            row["batch_runtime_seconds_std"] = float(np.std(rt, ddof=1)) if len(rt) > 1 else None

            if variant == "full":
                row["wilcoxon_p_raw"] = None
                row["wilcoxon_p_holm"] = None
                row["a12_full_vs_variant"] = None
                row["raw_fitness_wilcoxon_p_raw"] = None
                row["raw_fitness_wilcoxon_p_holm"] = None
                row["raw_fitness_a12_full_vs_variant"] = None
            else:
                row["wilcoxon_p_raw"] = p_raw_common_map[variant]
                row["wilcoxon_p_holm"] = p_holm_common[variant]
                row["a12_full_vs_variant"] = a12_common[variant]
                row["raw_fitness_wilcoxon_p_raw"] = p_raw_fit_map[variant]
                row["raw_fitness_wilcoxon_p_holm"] = p_holm_fit[variant]
                row["raw_fitness_a12_full_vs_variant"] = a12_fit[variant]

            rows.append(row)
    return rows


def analyze_rq4_sensitivity(level_a_dir: Path, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """RQ4: Parameter sensitivity statistics across all 10 settings."""
    records = load_study_seed_means(level_a_dir / "sensitivity")
    grouped: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(rec["dataset"], rec["snapshot_epoch"], rec["setting"])].append(rec)

    rows: List[Dict[str, Any]] = []
    for (dataset, epoch, setting), recs in sorted(grouped.items()):
        recs = sorted(recs, key=lambda r: r["seed"])
        sample = recs[0]
        row: Dict[str, Any] = {
            "dataset": dataset,
            "snapshot_epoch": epoch,
            "setting": setting,
            "pool_size": sample["pool_size"],
            "num_negatives": sample["num_negatives"],
            "n_seeds": len(recs),
            "anchors_per_seed": sample["anchors_per_seed"],
        }
        _add_stat_columns(
            row, "common_obj",
            summarize_values([r["common_objective_fitness"] for r in recs], False, rng),
        )
        _add_stat_columns(
            row, "fitness",
            summarize_values([r["fitness"] for r in recs], False, rng),
        )
        _add_stat_columns(
            row, "fnr_selected",
            summarize_values([r["fnr_selected"] for r in recs], False, rng),
        )
        _add_stat_columns(
            row, "mean_hardness",
            summarize_values([r["mean_hardness"] for r in recs], True, rng),
        )
        rt = [r["batch_runtime_seconds"] for r in recs]
        row["batch_runtime_seconds_mean"] = float(np.mean(rt))
        row["batch_runtime_seconds_std"] = float(np.std(rt, ddof=1)) if len(rt) > 1 else None
        rows.append(row)
    return rows


def analyze_scaling(scaling_dir: Path, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """RQ4: Summarize scaling runs from cases/*/seed*.json (keeps CPU and GPU separate)."""
    manifest = _read_json(scaling_dir / "study_manifest.json")
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Scaling study {scaling_dir} is not marked complete.")

    grouped: Dict[Tuple[str, int, int, int, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for p in sorted(scaling_dir.glob("cases/*/seed*.json")):
        rec = _read_json(p)
        key = (
            rec["dataset"],
            int(rec["batch_size"]),
            int(rec["pool_size"]),
            int(rec["num_negatives"]),
            rec["device"],
            rec.get("gpu_name") or "cpu",
        )
        grouped[key].append(rec)

    rows: List[Dict[str, Any]] = []
    for (dataset, batch_size, pool_size, num_negatives, device, gpu_name), recs in sorted(grouped.items()):
        rt_stats = summarize_values([r["runtime_seconds"] for r in recs], False, rng)
        gpu_mem = [r["peak_gpu_memory_mb"] for r in recs if r.get("peak_gpu_memory_mb") is not None]
        cpu_rss = [r["process_peak_rss_mb"] for r in recs if r.get("process_peak_rss_mb") is not None]
        rows.append(
            {
                "dataset": dataset,
                "batch_size": batch_size,
                "pool_size": pool_size,
                "num_negatives": num_negatives,
                "device": device,
                "gpu_name": gpu_name,
                "repetitions": len(recs),
                "runtime_seconds_mean": rt_stats["mean"],
                "runtime_seconds_std": rt_stats["std"],
                "runtime_seconds_median": rt_stats["median"],
                "runtime_seconds_ci95_low": rt_stats["ci95_low"],
                "runtime_seconds_ci95_high": rt_stats["ci95_high"],
                "peak_gpu_memory_mb": float(max(gpu_mem)) if (device != "cpu" and gpu_mem) else None,
                "process_peak_rss_mb": float(max(cpu_rss)) if (device == "cpu" and cpu_rss) else None,
            }
        )
    return rows


def analyze_rq2_level_b(level_b_dir: Path) -> List[Dict[str, Any]]:
    """RQ2: Summarize completed Level B runs across seeds (mean and std only, no p-values)."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(level_b_dir.glob("*.jsonl")):
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        if not records:
            continue
        last = records[-1]
        if int(last.get("epoch", -1)) != int(last.get("total_epochs", -2)):
            continue

        sec_vals = [float(r["sec_per_epoch"]) for r in records if r.get("sec_per_epoch") is not None]
        vram_vals = [float(r["peak_vram_mb"]) for r in records if r.get("peak_vram_mb") is not None]
        run_summary = {
            "dataset": last["dataset"],
            "method": last["method"],
            "seed": int(last["seed"]),
            "linear_probe_top1": last.get("linear_probe_top1"),
            "linear_probe_top5": last.get("linear_probe_top5"),
            "knn_top1": last.get("knn_top1"),
            "knn_top5": last.get("knn_top5"),
            "train_loss": last.get("train_loss"),
            "fnr_selected": last.get("fnr_selected"),
            "mean_hardness": last.get("mean_hardness"),
            "sec_per_epoch": float(np.mean(sec_vals)) if sec_vals else None,
            "peak_vram_mb": float(np.max(vram_vals)) if vram_vals else None,
        }
        grouped[(last["dataset"], last["method"])].append(run_summary)

    metrics = (
        "linear_probe_top1",
        "linear_probe_top5",
        "knn_top1",
        "knn_top5",
        "train_loss",
        "fnr_selected",
        "mean_hardness",
        "sec_per_epoch",
        "peak_vram_mb",
    )
    rows: List[Dict[str, Any]] = []
    for (dataset, method), runs in sorted(grouped.items()):
        runs = sorted(runs, key=lambda r: r["seed"])
        row: Dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "n_seeds": len(runs),
            "seeds_present": ",".join(str(r["seed"]) for r in runs),
        }
        for metric in metrics:
            vals = [float(r[metric]) for r in runs if r.get(metric) is not None]
            row[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        rows.append(row)
    return rows


def run_all(
    level_a_dir: Path,
    gpu_scaling_dir: Path,
    level_b_dir: Path,
    out_dir: Path,
) -> Dict[str, Path]:
    """Run all statistical summaries and write CSV tables to out_dir."""
    rng = np.random.default_rng(2026)
    outputs: Dict[str, Path] = {}

    tables = {
        "level_a_benchmark.csv": analyze_rq1_benchmark(level_a_dir, rng),
        "level_a_ablation.csv": analyze_rq3_ablation(level_a_dir, rng),
        "level_a_sensitivity.csv": analyze_rq4_sensitivity(level_a_dir, rng),
        "level_a_gpu_scaling.csv": analyze_scaling(gpu_scaling_dir, rng),
        "level_a_cpu_scaling.csv": analyze_scaling(level_a_dir / "scaling", rng),
        "level_b_summary.csv": analyze_rq2_level_b(level_b_dir),
    }
    for filename, rows in tables.items():
        out_path = out_dir / filename
        _write_csv(out_path, rows)
        outputs[filename] = out_path
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level-a-dir", type=Path, default=Path("logs/level_a/full_20261204"))
    parser.add_argument("--gpu-scaling-dir", type=Path, default=Path("logs/level_a/gpu_scaling"))
    parser.add_argument("--level-b-dir", type=Path, default=Path("logs/level_b"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_all(args.level_a_dir, args.gpu_scaling_dir, args.level_b_dir, args.out_dir)
    for name, path in outputs.items():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
