"""C6: bounded CPU whole-batch greedy/swarm screen on frozen embeddings.

The batch contains B image pairs; each anchor's pool contains all 2B-2 views.
This is deliberately different from the training 'distinct image' pool.
Geometry is cached in small anchor chunks. Each anchor has its own RNG stream,
so changing chunk size changes neither the selected subsets nor the scores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import functools
import json
from pathlib import Path
import time

import torch
import yaml

from cnpm.engine.bpso_cnpm import BPSOConfig, search_pool
from cnpm.engine.fitness import collision_scores, debiased_dpp_fitness, hard_mask
from cnpm.engine.operators import greedy_window_seed
from experiments.level_a import digest, load_snapshot, source_provenance


def whole_batch_pools(two_b, anchors):
    """Allocate only requested rows, excluding the anchor and its other view."""
    if two_b < 4 or two_b % 2:
        raise ValueError("two_b must be even and at least 4")
    if anchors.ndim != 1 or (anchors < 0).any() or (anchors >= two_b).any():
        raise ValueError("Invalid anchors")
    indices = torch.arange(two_b)
    allowed = (indices[None] != anchors[:, None]) & (indices[None] != ((anchors + two_b // 2) % two_b)[:, None])
    return indices.expand(len(anchors), -1)[allowed].reshape(len(anchors), two_b - 2)


@torch.no_grad()
def screen_batch(z, labels, config):
    """Yield one paired record per anchor/K/seed, without retaining search history."""
    batch_size = config["batch_size"]
    if z.ndim != 2 or len(z) != 2 * batch_size or labels.shape != (len(z),):
        raise ValueError("Expected two views and one label per embedding")
    anchors = config["anchors"]
    chunk_size = config.get("anchor_chunk_size", 2)
    seeds = config["seeds"]
    ks = config["num_negatives"]
    if not 1 <= anchors <= batch_size or chunk_size < 1:
        raise ValueError("Invalid anchor count or chunk size")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Provide unique nonnegative integer seeds")
    if not ks or len(set(ks)) != len(ks) or any(type(k) is not int or not 1 <= k <= len(z)-2 for k in ks):
        raise ValueError("K must be unique and between 1 and 2B-2")
    settings = config.get("bpso", {})
    if any(k in settings for k in ("pool_size", "num_negatives", "pool_mode")):
        raise ValueError("Pool size and K are controlled by the whole-batch screen")
    base = BPSOConfig(**{**settings, "pool_size": len(z)-2, "num_negatives": ks[0], "pool_mode": "strided"})
    if base.objective != "debiased_dpp" or base.abc_cycles:
        raise ValueError("C6 requires the final debiased_dpp objective with ABC disabled")
    if base.swarm_size < 1 or base.num_iters < 0 or not 1 <= base.knn_k <= base.pool_size:
        raise ValueError("Invalid swarm or kNN settings")
    if base.tau <= 0 or base.dpp_eps <= 0 or base.lambda_div < 0:
        raise ValueError("Invalid objective settings")

    for start in range(0, anchors, chunk_size):
        anchor_ids = torch.arange(start, min(start + chunk_size, anchors))
        setup_start = time.perf_counter()
        pools = whole_batch_pools(len(z), anchor_ids)
        candidates = z[pools]
        similarities = torch.einsum("ad,apd->ap", z[anchor_ids], candidates)
        collisions = collision_scores(z, pools, base.knn_k, anchor_ids)
        gram = candidates @ candidates.transpose(1, 2)
        setup_seconds = (time.perf_counter() - setup_start) / len(anchor_ids)
        for k in ks:
            cfg = BPSOConfig(**{**asdict(base), "num_negatives": k})
            masks = hard_mask(similarities, collisions, cfg.delta, cfg.delta_sim, k)
            for local, anchor in enumerate(anchor_ids.tolist()):
                S, C = similarities[local:local+1], collisions[local:local+1]
                Z, G, mask = candidates[local:local+1], gram[local:local+1], masks[local:local+1]
                distances = (S > cfg.cos_fn).to(S.dtype)
                objective = functools.partial(debiased_dpp_fitness, S=S, gram=G, K=k,
                                              tau=cfg.tau, cos_fn=cfg.cos_fn,
                                              lambda_div=cfg.lambda_div, eps=cfg.dpp_eps)
                begin = time.perf_counter()
                greedy = greedy_window_seed(S, distances, mask, k)
                greedy_value = objective(greedy[:, None])[0].item()
                greedy_seconds = time.perf_counter() - begin
                for seed in seeds:
                    generator = torch.Generator().manual_seed(seed * 1000003 + anchor)
                    evaluations = 0

                    def counted(x):
                        nonlocal evaluations
                        evaluations += x.shape[0] * x.shape[1]
                        return objective(x)

                    begin = time.perf_counter()
                    best, values, _, _ = search_pool(S, Z, C, distances, mask, cfg, generator,
                                                     objective=counted)
                    seconds = time.perf_counter() - begin
                    value = values.item()
                    if not torch.isfinite(values).all() or value > greedy_value + 1e-8:
                        raise RuntimeError("Swarm must retain the feasible greedy initialization")
                    chosen = best[0].bool()
                    if chosen.sum().item() != k or (chosen & mask[0]).any():
                        raise RuntimeError("Invalid selected subset")
                    original_mask = (C > cfg.delta) | (S > cfg.delta_sim)
                    yield {"anchor": anchor, "seed": seed, "K": k, "P": len(z)-2,
                           "greedy_fitness": greedy_value, "swarm_fitness": value,
                           "fitness_reduction": greedy_value - value,
                           "greedy_seconds": greedy_seconds, "swarm_seconds": seconds,
                           "geometry_seconds_per_anchor": setup_seconds,
                           "evaluations_including_final": evaluations,
                           "mask_relaxed": bool((original_mask & ~mask).any()),
                           "allowed_candidates": int((~mask).sum()),
                           "greedy_fnr": float((labels[pools[local][greedy[0].bool()]] == labels[anchor]).double().mean()),
                           "swarm_fnr": float((labels[pools[local][chosen]] == labels[anchor]).double().mean()),
                           "swarm_indices": pools[local][chosen].tolist() if config.get("store_indices", False) else None}


def run(config, output):
    output = Path(output)
    manifest_path = output.with_suffix(".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite a screen or its manifest")
    threads = config.get("cpu_threads", 2)
    if type(threads) is not int or threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    snapshots = config["snapshots"]
    if not snapshots or len(set(snapshots)) != len(snapshots):
        raise ValueError("Provide unique snapshots")
    threshold = config.get("screen_threshold", 0.10)
    scale_floor = config.get("score_scale_floor", 1.0)
    if not 0 < threshold < 1 or not scale_floor > 0:
        raise ValueError("Invalid practical screen threshold/normalization")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "config": config, **source_provenance(),
                "torch": torch.__version__, "device": "cpu", "dtype": "float64",
                "pool_unit": "all negative views in a fixed sampled batch",
                "score_note": "Minimized negative log-det objective; positive reduction favors swarm.",
                "screen_note": "mean(f_greedy-f_swarm) / max(mean(abs(f_greedy)), score_scale_floor); exploratory, not a significance test.",
                "snapshots": [], "rows": 0, "screen": []}

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    save()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with output.open("x") as stream:
            for snapshot in snapshots:
                state, all_z, all_labels = load_snapshot(snapshot)
                n = len(all_z) // 2
                b = config["batch_size"]
                if type(b) is not int or not 2 <= b <= n:
                    raise ValueError("batch_size exceeds available snapshot images")
                generator = torch.Generator().manual_seed(config.get("instance_seed", 0))
                images = torch.randperm(n, generator=generator)[:b]
                view_ids = torch.cat((images, images+n))
                z, labels = all_z[view_ids], all_labels[view_ids]
                del all_z, all_labels, state
                manifest["snapshots"].append({"path": str(snapshot), "sha256": digest(snapshot),
                                              "batch_image_indices": images.tolist()})
                totals = {}
                for record in screen_batch(z, labels, config):
                    record["snapshot"] = str(snapshot)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    manifest["rows"] += 1
                    sums = totals.setdefault(record["K"], [0, 0.0, 0.0])
                    sums[0] += 1
                    sums[1] += record["fitness_reduction"]
                    sums[2] += abs(record["greedy_fitness"])
                for k, (count, gain, scale) in totals.items():
                    normalized = (gain/count) / max(scale/count, scale_floor)
                    manifest["screen"].append({"snapshot": str(snapshot), "K": k,
                        "normalized_gain": normalized, "passes_practical_screen": normalized >= threshold})
                stream.flush()
                save()
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        torch.set_num_threads(previous_threads)
        save()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text()), args.output)
