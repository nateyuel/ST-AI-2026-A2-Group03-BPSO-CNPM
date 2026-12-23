"""C8: explicit dataset/seed pairing, exact tests, and bounded-memory intervals.

Input is an explicit run manifest, never a recursive search that mixes versions.
The overall estimate averages fixed datasets and is not a pooled Wilcoxon test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import yaml


def exact_signed_rank(differences):
    """Exact conditional sign-flip distribution, including tied absolute ranks.

Zero differences (after rounding to 12 decimals in metric units) are omitted.
Dynamic programming uses O(n²) memory rather than enumerating 2**n sign patterns.
Symmetry and independence of paired differences remain inferential assumptions.
"""
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 1 or not d.size or not np.isfinite(d).all():
        raise ValueError("Provide a finite nonempty vector of paired differences")
    d = np.round(d, 12)
    d = d[d != 0]
    n = len(d)
    if n > 200:
        raise ValueError("Exact test is bounded to 200 nonzero pairs")
    if not n:
        return {"p_value": 1.0, "rank_biserial": 0.0, "nonzero_pairs": 0, "minimum_p": 1.0}
    weights = np.rint(2 * rankdata(np.abs(d), method="average")).astype(int)
    total = int(weights.sum())
    plus = int(weights[d > 0].sum())
    probabilities = np.zeros(total + 1)
    probabilities[0] = 1.0
    reached = 0
    for weight in weights:
        old = probabilities[:reached+1].copy() * 0.5
        probabilities[:reached+1] = old
        probabilities[weight:weight+reached+1] += old
        reached += weight
    p = min(1.0, float(2 * probabilities[:min(plus, total-plus)+1].sum()))
    return {"p_value": p, "rank_biserial": (2 * plus-total)/total,
            "nonzero_pairs": n, "minimum_p": 2.0 ** (1-n)}


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out.tolist()


def bootstrap_means(d, rng, repetitions, chunk_size=256):
    """Only store one vector of bootstrap means and a bounded index chunk."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError("Expected finite paired differences")
    if type(repetitions) is not int or repetitions < 200 or chunk_size < 1:
        raise ValueError("Use at least 200 bootstrap repetitions and a positive chunk size")
    out = np.empty(repetitions)
    for start in range(0, repetitions, chunk_size):
        count = min(chunk_size, repetitions-start)
        out[start:start+count] = d[rng.integers(0, len(d), (count, len(d)))].mean(axis=1)
    return out


def load_complete_run(path, spec, metric):
    """Stream a log, validating identity/epochs/configuration without storing epochs."""
    previous = 0
    identity = None
    expected_method = spec.get("logged_method", spec["method"])
    digest = hashlib.sha256()
    last = None
    with Path(path).open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            if row["epoch"] != previous + 1:
                raise ValueError(f"{path}: missing, repeated or out-of-order epoch")
            current = (row["dataset"], row["method"], row["seed"], row["total_epochs"], row["git_commit"],
                       json.dumps(row["config"], sort_keys=True))
            if identity is None:
                identity = current
            if current != identity:
                raise ValueError(f"{path}: run identity/configuration changes within log")
            if current[:3] != (spec["dataset"], expected_method, spec["seed"]):
                raise ValueError(f"{path}: run does not match manifest identity")
            for key, value in spec.get("expected_config", {}).items():
                if row["config"].get(key) != value:
                    raise ValueError(f"{path}: unexpected configuration {key}")
            previous = row["epoch"]
            last = row
    if last is None or previous != last["total_epochs"]:
        raise ValueError(f"{path}: incomplete run")
    value = float(last[metric])
    if not np.isfinite(value):
        raise ValueError(f"{path}: nonfinite metric")
    if metric.startswith(("linear_probe", "knn")) and not 0 <= value <= 100:
        raise ValueError(f"{path}: accuracy outside [0,100]")
    return value, {"path": str(path), "sha256": digest.hexdigest(),
                   "git_commit": last["git_commit"], "total_epochs": previous, "config": last["config"]}


def analyze(manifest, base_dir=Path(".")):
    datasets = manifest["datasets"]
    seeds = manifest["seeds"]
    reference = manifest["reference_method"]
    baselines = manifest["baselines"]
    metric = manifest.get("metric", "linear_probe_top1")
    repetitions = manifest.get("bootstrap_repetitions", 10000)
    if (not datasets or len(set(datasets)) != len(datasets) or not seeds or
            len(set(seeds)) != len(seeds) or not baselines or len(set(baselines)) != len(baselines)
            or reference in baselines):
        raise ValueError("Specify unique datasets, seeds and baselines distinct from the reference")
    if any(type(s) is not int or s < 0 for s in seeds) or len(seeds) < 2:
        raise ValueError("At least two distinct nonnegative integer seeds are required")
    mode = manifest.get("overall_resampling", "within_dataset")
    if mode not in ("within_dataset", "aligned_seeds"):
        raise ValueError("Unknown overall_resampling mode")
    expected = {(d, m, s) for d in datasets for m in [reference, *baselines] for s in seeds}
    values, provenance, seen_paths = {}, [], set()
    allowed_commits = manifest.get("allowed_commits")
    if "runs" in manifest and "run_patterns" in manifest:
        raise ValueError("Use runs or run_patterns, not both")
    specs = manifest.get("runs")
    if specs is None:
        specs = [{**pattern, "dataset": dataset, "seed": seed,
                  "path": pattern["path"].format(dataset=dataset, seed=seed)}
                 for pattern in manifest["run_patterns"] for dataset in datasets for seed in seeds]
    for spec in specs:
        key = (spec["dataset"], spec["method"], spec["seed"])
        path = (Path(base_dir)/spec["path"]).resolve()
        if key not in expected or key in values or path in seen_paths:
            raise ValueError(f"Unexpected or duplicate run: {key}")
        value, source = load_complete_run(path, spec, metric)
        if allowed_commits is not None and source["git_commit"] not in allowed_commits:
            raise ValueError(f"{path}: commit not allowed by manifest")
        values[key] = value
        seen_paths.add(path)
        provenance.append({"dataset": key[0], "method": key[1], "seed": key[2], **source})
    missing = expected - values.keys()
    if missing:
        raise ValueError(f"Incomplete paired matrix: {sorted(missing)}")
    # The protocol should specify invariant fields; methods may legitimately tune others.
    for dataset in datasets:
        block = [r for r in provenance if r["dataset"] == dataset]
        for field in ["total_epochs", *manifest.get("matched_config_fields", ["batch_size", "val_split"])]:
            items = [r[field] if field == "total_epochs" else r["config"][field] for r in block]
            if any(v != items[0] for v in items[1:]):
                raise ValueError(f"Unmatched protocol field {field} for {dataset}")
    direction = 1 if manifest.get("higher_is_better", True) else -1
    rng = np.random.default_rng(manifest.get("bootstrap_seed", 0))
    rows, diffs = [], {}
    for dataset in datasets:
        family = []
        for baseline in baselines:
            d = np.array([direction * (values[dataset, reference, s] - values[dataset, baseline, s]) for s in seeds])
            diffs[dataset, baseline] = d
            boot = bootstrap_means(d, rng, repetitions)
            row = {"dataset": dataset, "baseline": baseline, "n_pairs": len(d), "seeds": seeds,
                   "paired_differences": d.tolist(), "mean_difference": float(d.mean()),
                   "ci95_percentile": np.quantile(boot, [0.025, 0.975]).tolist(),
                   **exact_signed_rank(d)}
            family.append(row)
        for row, adjusted in zip(family, holm([r["p_value"] for r in family])):
            row["p_holm"] = adjusted
            row["holm_family"] = f"{dataset}:{metric}:all_manifest_baselines"
        rows.extend(family)
    overall = []
    for baseline in baselines:
        matrix = np.stack([diffs[d, baseline] for d in datasets])
        if mode == "aligned_seeds":
            boot = bootstrap_means(matrix.mean(axis=0), rng, repetitions)
        else:
            boot = np.zeros(repetitions)
            for d in matrix:
                boot += bootstrap_means(d, rng, repetitions)/len(datasets)
        overall.append({"baseline": baseline, "fixed_datasets": datasets,
                        "mean_difference": float(matrix.mean()),
                        "ci95_percentile": np.quantile(boot, [0.025, 0.975]).tolist(),
                        "resampling": mode, "p_value": None})
    notes = ["Positive differences and rank-biserial effects favor the reference.",
             "Intervals are paired percentile-bootstrap estimates; few seeds limit precision.",
             "Overall intervals condition on these datasets, not a population of new datasets.",
             "Within-dataset resampling assumes independence across dataset strata; aligned_seeds preserves seed-block dependence.",
             "Exact signed-rank sign flips omit zeros after rounding to 12 decimal places; tied ranks are retained.",
             "Holm adjustment is per dataset over the declared baselines for this one metric; change the declared family before analysis if broader claims require it."]
    if len(seeds) <= 5:
        notes.append("At most five pairs cannot reach p<0.05 with this exact two-sided test, even before Holm correction.")
    commits = sorted({r["git_commit"] for r in provenance})
    if len(commits) > 1:
        notes.append("Mixed source commits: compatibility and protocol equivalence require a separate provenance/C9 audit.")
    return {"metric": metric, "reference_method": reference, "manifest": manifest,
            "per_dataset": rows, "overall": overall, "notes": notes, "provenance": provenance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = analyze(yaml.safe_load(args.manifest.read_text()), args.manifest.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
