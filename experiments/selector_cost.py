"""Time and peak GPU memory of each negative selector with the final score."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
from experiments.level_a import digest, load_snapshot, source_provenance

FINAL = dict(objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05, cos_fn=0.7,
             tau=0.2, swarm_size=20, num_iters=15)
METHODS = ("bpso", "greedy", "topk", "random_k")


def cases(batch_sizes, pools):
    return [(b, p, k) for b in batch_sizes for p, k in pools if p <= b - 1]


def batch_embeddings(state, b, device):
    if b > len(state["z1"]):
        raise ValueError(f"Snapshot has fewer than {b} images.")
    return torch.cat((state["z1"][:b], state["z2"][:b])).float().to(device)


def simple_selector(method, z, k):
    a = z.shape[0]
    idx = torch.arange(a, device=z.device)
    scores = torch.matmul(z, z.T) if method == "topk" else torch.rand((a, a), device=z.device)
    scores[idx, idx] = -1e9
    scores[idx, (idx + a // 2) % a] = -1e9
    return scores.topk(k, dim=1).indices


def make_call(method, z, p, k, epoch, total):
    if method in ("topk", "random_k"):
        return lambda: simple_selector(method, z, k), None
    cfg = BPSOConfig(**{**FINAL, "pool_size": p, "num_negatives": k,
                        "num_iters": 0 if method == "greedy" else FINAL["num_iters"]})
    return lambda: select_negatives(z, epoch, total, cfg)[0], cfg


def check(selected, a, k):
    anchor = torch.arange(a, device=selected.device)[:, None]
    assert selected.shape == (a, k)
    assert not (selected == anchor).any() and not (selected == (anchor + a // 2) % a).any()


def measure(fn, a, k, warmup, reps, device):
    for _ in range(warmup):
        check(fn(), a, k)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(reps):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return times, torch.cuda.max_memory_allocated(device) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", nargs="+", required=True)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1024, 512, 256])
    parser.add_argument("--pools", nargs="+", default=["24:4", "128:32", "255:32", "511:32"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--out", default="logs/revision/selector_cost")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("The cost study must run on a GPU.")
    device = torch.device("cuda:0")
    pools = [tuple(int(x) for x in s.split(":")) for s in args.pools]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    provenance = {k: v for k, v in source_provenance().items() if k != "source_files"}
    rows = []
    raw = open(out / "raw.jsonl", "w", encoding="utf-8")
    for path in args.snapshots:
        state, _, _ = load_snapshot(path)
        total = 100 if state["dataset"] == "cifar100" else 50
        for b, p, k in cases(args.batch_sizes, pools):
            z = batch_embeddings(state, b, device)
            for method in args.methods:
                torch.manual_seed(0)
                fn, cfg = make_call(method, z, p, k, state["epoch"], total)
                times, peak = measure(fn, 2 * b, k, args.warmup, args.reps, device)
                row = dict(dataset=state["dataset"], snapshot_epoch=state["epoch"], batch_size=b,
                           anchors=2 * b, pool_size=p if cfg else 2 * b - 2, num_negatives=k,
                           method=method, reps=args.reps, warmup=args.warmup,
                           ms_mean=1000 * statistics.mean(times), ms_std=1000 * statistics.stdev(times),
                           ms_max=1000 * max(times), peak_gpu_mib=peak)
                rows.append(row)
                print(json.dumps(row), flush=True)
                raw.write(json.dumps({**row, "times_s": times, "config": asdict(cfg) if cfg else None,
                                      "snapshot": Path(path).name, "snapshot_sha256": digest(path),
                                      "gpu_name": torch.cuda.get_device_name(device),
                                      "torch_version": torch.__version__, **provenance}) + "\n")
                raw.flush()
            del z
            torch.cuda.empty_cache()
    raw.close()
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"done: {len(rows)} rows in {out}")


if __name__ == "__main__":
    main()
