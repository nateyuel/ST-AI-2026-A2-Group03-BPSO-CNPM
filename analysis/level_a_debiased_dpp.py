"""Paired 30-seed statistics for the Level A runs with the log-det objective."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from analysis.stats import _write_csv, holm_bonferroni, paired_wilcoxon, vargha_delaney_a12

REFERENCE = "bpso_cnpm"


def load_seed_means(paths):
    """Average anchors per seed; swarm_off is the best of the first swarm."""
    values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen = set()
    for path in paths:
        with (gzip.open if str(path).endswith(".gz") else open)(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                cfg = row["config"]
                if cfg["objective"] != "debiased_dpp":
                    raise ValueError(f"{path}: not a log-det objective run.")
                case = (row["dataset"], row["snapshot_epoch"], cfg["pool_size"], cfg["num_negatives"])
                key = (case, row["method"], row["seed"], row["anchor_index"])
                if key in seen:
                    raise ValueError(f"Duplicate row {key}")
                seen.add(key)
                cell = values[case][row["method"]]
                cell["fitness", row["seed"]].append(row["fitness"])
                cell["fnr", row["seed"]].append(row["fnr_selected"])
                if row["optimality_gap"] is not None:
                    cell["gap", row["seed"]].append(row["optimality_gap"])
                if row["method"] == REFERENCE:
                    first = row["convergence"][0]
                    if first["evaluations"] != cfg["swarm_size"]:
                        raise ValueError("First record must be the initial swarm.")
                    values[case]["swarm_off"]["fitness", row["seed"]].append(first["best_fitness"])
    return values


def summarize(values):
    rows = []
    for case, methods in sorted(values.items()):
        def series(method, metric):
            cell = methods[method]
            seeds = sorted(s for m, s in cell if m == metric)
            return seeds, [float(np.mean(cell[metric, s])) for s in seeds]

        seeds, reference = series(REFERENCE, "fitness")
        others = [m for m in methods if m != REFERENCE]
        tests = {}
        for method in others:
            other_seeds, other = series(method, "fitness")
            if other_seeds != seeds:
                raise ValueError(f"{case} {method}: seeds are not paired.")
            # Remove rounding noise so equal selections count as ties.
            x, y = np.round(reference, 10), np.round(other, 10)
            tests[method] = (paired_wilcoxon(x, y), int((x < y).sum()), int((x > y).sum()), vargha_delaney_a12(x, y))
        adjusted = dict(zip(others, holm_bonferroni([tests[m][0] for m in others])))
        for method in [REFERENCE, *others]:
            fit, fnr, gap = (series(method, m)[1] for m in ("fitness", "fnr", "gap"))
            row = dict(zip(("dataset", "epoch", "pool_size", "num_negatives"), case), method=method, seeds=len(fit),
                       fitness_mean=np.mean(fit), fitness_std=np.std(fit, ddof=1) if len(fit) > 1 else None,
                       fnr_mean=np.mean(fnr) if fnr else None, optimality_gap_mean=np.mean(gap) if gap else None)
            if method in tests:
                p, wins, losses, a12 = tests[method]
                row.update(bpso_minus_method=np.mean(reference) - np.mean(fit), bpso_seed_wins=wins,
                           bpso_seed_losses=losses, a12=a12, p_raw=p, p_holm=adjusted[method])
            else:
                row.update(bpso_minus_method=None, bpso_seed_wins=None, bpso_seed_losses=None, a12=None, p_raw=None, p_holm=None)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(load_seed_means(args.logs))
    _write_csv(args.output, rows)
    for r in rows:
        extra = "" if r["p_holm"] is None else f" W/L {r['bpso_seed_wins']}/{r['bpso_seed_losses']} p_holm={r['p_holm']:.2g}"
        print(f"{r['dataset']} ep{r['epoch']} P{r['pool_size']} K{r['num_negatives']} {r['method']:20s} {r['fitness_mean']:.4f}{extra}")


if __name__ == "__main__":
    main()
