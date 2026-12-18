"""Publication-quality SVG and PDF figure generation for Level A and Level B."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "bpso_cnpm": "BPSO-CNPM (Ours)",
    "simulated_annealing": "Simulated Annealing",
    "binary_ga": "Binary GA",
    "vanilla_bpso": "Vanilla BPSO",
    "window_topk": "Window Top-K",
    "topk": "Top-K",
    "random_k": "Random-K",
    "simclr": "SimCLR",
    "dcl": "DCL",
    "hcl": "HCL",
}

METHOD_COLORS = {
    "bpso_cnpm": "#1f77b4",
    "simulated_annealing": "#d62728",
    "binary_ga": "#2ca02c",
    "vanilla_bpso": "#9467bd",
    "window_topk": "#8c564b",
    "topk": "#ff7f0e",
    "random_k": "#7f7f7f",
    "simclr": "#17becf",
    "dcl": "#e377c2",
    "hcl": "#bcbd22",
}

ABLATION_LABELS = {
    "full": "Full",
    "without_o1": "-O1 (Repair)",
    "without_o2": "-O2 (Collision)",
    "without_o3": "-O3 (Curriculum)",
    "without_o4": "-O4 (Inertia)",
    "without_o5": "-O5 (Swap Mut.)",
    "without_o6": "-O6 (Seeding)",
    "without_o7": "-O7 (Strided/LR)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for ext in ("svg", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, format=ext, bbox_inches="tight")
        saved.append(path)
    plt.close(fig)
    return saved


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _find_case_gz(study_dir: Path, dataset: str, epoch: int, setting: str) -> Path:
    manifest = _read_json(study_dir / "study_manifest.json")
    expected_snap = f"{dataset}_simclr_seed0_ep{epoch:03d}.pt"
    for completed in manifest["completed_cases"]:
        case = completed["case"]
        if expected_snap in case["snapshot"] and case["setting"] == setting:
            return study_dir / "cases" / completed["case_id"] / "results.jsonl.gz"
    raise FileNotFoundError(f"Case not found: {dataset}, ep={epoch}, setting={setting}")


def plot_f2_convergence(level_a_dir: Path, out_dir: Path) -> List[Path]:
    """F2: Mean convergence curves +/- 1 std over 30 seeds (p128_k16, epoch 50)."""
    eval_grid = np.arange(20, 1001, 20, dtype=np.int32)
    datasets = [("cifar100", "CIFAR-100 (ep 50, P=128, K=16)"), ("stl10", "STL-10 (ep 50, P=128, K=16)")]
    method_order = [
        "bpso_cnpm", "simulated_annealing", "binary_ga",
        "vanilla_bpso", "window_topk", "topk", "random_k",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
    for ax, (dataset, title) in zip(axes, datasets):
        gz_path = _find_case_gz(level_a_dir / "benchmark", dataset, 50, "p128_k16")
        per_method_seed: Dict[str, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                conv = row["convergence"]
                if len(conv) == 1:
                    curve = np.full(len(eval_grid), float(conv[0]["best_fitness"]), dtype=np.float64)
                else:
                    evals = np.array([int(pt["evaluations"]) for pt in conv], dtype=np.int32)
                    fits = np.array([float(pt["best_fitness"]) for pt in conv], dtype=np.float64)
                    idx = np.clip(np.searchsorted(evals, eval_grid, side="right") - 1, 0, len(fits) - 1)
                    curve = fits[idx]
                per_method_seed[row["method"]][int(row["seed"])].append(curve)

        for method in method_order:
            if method not in per_method_seed:
                continue
            seed_curves = np.stack(
                [np.mean(per_method_seed[method][s], axis=0) for s in sorted(per_method_seed[method])],
                axis=0,
            )
            mean_c = seed_curves.mean(axis=0)
            std_c = seed_curves.std(axis=0, ddof=1)
            color = METHOD_COLORS[method]
            ls = "--" if method in ("topk", "window_topk") else "-"
            lw = 2.0 if method == "bpso_cnpm" else 1.3
            ax.plot(eval_grid, mean_c, label=METHOD_LABELS[method], color=color, linestyle=ls, linewidth=lw)
            if method not in ("topk", "window_topk"):
                ax.fill_between(eval_grid, mean_c - std_c, mean_c + std_c, color=color, alpha=0.14)

        ax.set_title(title)
        ax.set_xlabel("Fitness Evaluations")
        ax.set_ylabel("Best Fitness (Mean ± Std)")
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save_figure(fig, out_dir, "f2_convergence")


def _load_seed_common_fitness(gz_path: Path, key_field: str) -> Dict[str, List[float]]:
    grouped: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            grouped[row[key_field]][int(row["seed"])].append(float(row["common_objective_fitness"]))
    return {
        k: [float(np.mean(by_seed[s])) for s in sorted(by_seed)]
        for k, by_seed in grouped.items()
    }


def plot_f3_fitness_boxplots(level_a_dir: Path, out_dir: Path) -> List[Path]:
    """F3: Final per-seed common_objective_fitness boxplots for 7 optimizers and O1-O7 ablations."""
    bench_order = [
        "bpso_cnpm", "simulated_annealing", "binary_ga",
        "vanilla_bpso", "window_topk", "topk", "random_k",
    ]
    abl_order = ["full"] + [f"without_o{i}" for i in range(1, 8)]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    datasets = [("cifar100", "CIFAR-100"), ("stl10", "STL-10")]

    for col, (dataset, dlabel) in enumerate(datasets):
        bench_gz = _find_case_gz(level_a_dir / "benchmark", dataset, 50, "p128_k16")
        bench_data = _load_seed_common_fitness(bench_gz, "method")
        ax_top = axes[0, col]
        vals = [bench_data[m] for m in bench_order]
        bp = ax_top.boxplot(vals, patch_artist=True, tick_labels=[METHOD_LABELS[m] for m in bench_order])
        for patch, m in zip(bp["boxes"], bench_order):
            patch.set_facecolor(METHOD_COLORS[m])
            patch.set_alpha(0.65)
        ax_top.set_title(f"{dlabel} Optimizers (ep 50, P=128, K=16)")
        ax_top.set_ylabel("Common Objective Fitness")
        ax_top.tick_params(axis="x", rotation=25)
        ax_top.grid(True, axis="y", alpha=0.25)

        ax_bot = axes[1, col]
        abl_vals: List[List[float]] = []
        for var in abl_order:
            abl_gz = _find_case_gz(level_a_dir / "ablation", dataset, 50, var)
            abl_map = _load_seed_common_fitness(abl_gz, "variant")
            abl_vals.append(abl_map[var])
        bp2 = ax_bot.boxplot(abl_vals, patch_artist=True, tick_labels=[ABLATION_LABELS[v] for v in abl_order])
        for idx, patch in enumerate(bp2["boxes"]):
            patch.set_facecolor("#1f77b4" if idx == 0 else "#ff7f0e")
            patch.set_alpha(0.65)
        ax_bot.set_title(f"{dlabel} Ablation O1–O7 (ep 50, P=128, K=16)")
        ax_bot.set_ylabel("Common Objective Fitness")
        ax_bot.tick_params(axis="x", rotation=25)
        ax_bot.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    return _save_figure(fig, out_dir, "f3_fitness_boxplots")


def plot_f4_level_b_curves(level_b_dir: Path, out_dir: Path) -> List[Path]:
    """F4: Level B linear_probe_top1 and fnr_selected over epochs (mean +/- 1 std)."""
    runs: Dict[str, Dict[str, Dict[int, Dict[int, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    fnr_runs: Dict[str, Dict[str, Dict[int, Dict[int, float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )

    for path in sorted(level_b_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        if not recs:
            continue
        last = recs[-1]
        if int(last.get("epoch", -1)) != int(last.get("total_epochs", -2)):
            continue
        ds, method, seed = last["dataset"], last["method"], int(last["seed"])
        for r in recs:
            ep = int(r["epoch"])
            if r.get("linear_probe_top1") is not None:
                runs[ds][method][seed][ep] = float(r["linear_probe_top1"])
            if r.get("fnr_selected") is not None:
                fnr_runs[ds][method][seed][ep] = float(r["fnr_selected"])

    method_order = ["bpso_cnpm", "simclr", "hcl", "dcl", "topk", "random_k"]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2))

    for col, (ds, dlabel) in enumerate([("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("stl10", "STL-10")]):
        for row_idx, (source, ylabel, title_suffix) in enumerate(
            [
                (runs[ds], "Linear Probe Top-1 (%)", "linear probe"),
                (fnr_runs[ds], "False-Negative Rate", "selected FNR"),
            ]
        ):
            ax = axes[row_idx, col]
            for method in method_order:
                if method not in source:
                    continue
                seed_maps = source[method]
                common_epochs = sorted(set.intersection(*(set(m.keys()) for m in seed_maps.values())))
                if not common_epochs:
                    continue
                arr = np.array([[seed_maps[s][ep] for ep in common_epochs] for s in sorted(seed_maps)])
                mean_v = arr.mean(axis=0)
                std_v = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean_v)
                color = METHOD_COLORS.get(method, "#333333")
                lw = 2.0 if method == "bpso_cnpm" else 1.4
                ax.plot(common_epochs, mean_v, marker="o", markersize=3, label=METHOD_LABELS.get(method, method), color=color, linewidth=lw)
                if arr.shape[0] > 1:
                    ax.fill_between(common_epochs, mean_v - std_v, mean_v + std_v, color=color, alpha=0.14)

            ax.set_title(f"{dlabel}: {title_suffix}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save_figure(fig, out_dir, "f4_level_b_curves")


def plot_f5_gpu_scaling(gpu_scaling_dir: Path, out_dir: Path) -> List[Path]:
    """F5: Tesla T4 runtime (ms) and peak GPU memory (MiB) vs batch size B and pool size P."""
    summary_path = gpu_scaling_dir / "scaling_summary.csv"
    with summary_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    pool_colors = {24: "#2ca02c", 128: "#1f77b4", 512: "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)

    for col, (ds, dlabel) in enumerate([("cifar100", "CIFAR-100 (ep 100)"), ("stl10", "STL-10 (ep 50)")]):
        ds_rows = [r for r in rows if r["dataset"] == ds]
        pools = sorted({int(r["pool_size"]) for r in ds_rows})

        ax_rt = axes[0, col]
        ax_mem = axes[1, col]
        for pool in pools:
            sub = sorted([r for r in ds_rows if int(r["pool_size"]) == pool], key=lambda r: int(r["batch_size"]))
            batches = [int(r["batch_size"]) for r in sub]
            rt_ms = [float(r["runtime_seconds_mean"]) * 1000.0 for r in sub]
            rt_std_ms = [float(r["runtime_seconds_std"]) * 1000.0 for r in sub]
            mem_mib = [float(r["peak_gpu_memory_mb"]) for r in sub]
            k_val = int(sub[0]["num_negatives"])
            lbl = f"P={pool} (K={k_val})"
            color = pool_colors[pool]

            ax_rt.errorbar(batches, rt_ms, yerr=rt_std_ms, marker="o", capsize=3, label=lbl, color=color, linewidth=1.6)
            ax_mem.plot(batches, mem_mib, marker="s", label=lbl, color=color, linewidth=1.6)

        ax_rt.set_title(f"{dlabel} — Tesla T4 Selector Runtime")
        ax_rt.set_ylabel("Runtime (ms, Mean ± Std)")
        ax_rt.grid(True, alpha=0.25)

        ax_mem.set_title(f"{dlabel} — Peak Allocated GPU Memory")
        ax_mem.set_xlabel("Batch Size B (2B Anchors)")
        ax_mem.set_ylabel("Peak GPU Memory (MiB)")
        ax_mem.set_xticks([64, 128, 256, 512])
        ax_mem.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save_figure(fig, out_dir, "f5_gpu_scaling")


def generate_all(
    level_a_dir: Path,
    gpu_scaling_dir: Path,
    level_b_dir: Path,
    out_dir: Path,
) -> List[Path]:
    """Generate all vector figures F2-F5 into out_dir."""
    _configure_style()
    saved: List[Path] = []
    saved.extend(plot_f2_convergence(level_a_dir, out_dir))
    saved.extend(plot_f3_fitness_boxplots(level_a_dir, out_dir))
    saved.extend(plot_f4_level_b_curves(level_b_dir, out_dir))
    saved.extend(plot_f5_gpu_scaling(gpu_scaling_dir, out_dir))
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level-a-dir", type=Path, default=Path("logs/level_a/full_20261204"))
    parser.add_argument("--gpu-scaling-dir", type=Path, default=Path("logs/level_a/gpu_scaling"))
    parser.add_argument("--level-b-dir", type=Path, default=Path("logs/level_b"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    saved = generate_all(args.level_a_dir, args.gpu_scaling_dir, args.level_b_dir, args.out_dir)
    for path in saved:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
