"""Write the frozen final-run settings and the revision variants as YAML files."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

OURS = dict(neg_weight=16.0, objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05, cos_fn=0.7)
VARIANTS = {
    "bpso": ("bpso_cnpm", OURS),
    "swarm_off": ("bpso_cnpm", {**OURS, "swarm_iters": 0}),
    "abc": ("bpso_cnpm", {**OURS, "swarm_iters": 7, "abc_cycles": 4}),
    "random_k": ("random_k", dict(neg_weight=16.0)),
    "topk_w16": ("topk", dict(neg_weight=16.0)),
    "simclr": ("simclr", {}),
    "dcl": ("dcl", dict(tau_plus=0.01)),
    "hcl": ("hcl", dict(tau_plus=0.01)),
}
DATASETS = ("cifar10", "cifar100", "stl10")
LONG_RUNS = {"cifar100": (200, ("simclr", "dcl", "bpso"))}


def build(dataset: str, variant: str, epochs: int | None = None) -> dict:
    _, extra = VARIANTS[variant]
    cfg = yaml.safe_load(Path(f"configs/level_b_{dataset}.yaml").read_text())
    if cfg["val_split"] is not False:
        raise ValueError("Revision runs must use the full training set.")
    tag = variant if epochs is None else f"{variant}_ep{epochs}"
    cfg.update(extra, snapshot_epochs=[], ckpt_every=0,
               log_dir=f"logs/revision/{tag}", ckpt_dir=f"checkpoints_revision/{tag}")
    if epochs is not None:
        cfg["epochs"] = epochs
    return cfg


def all_configs() -> dict[str, dict]:
    out = {f"{v}_{d}.yaml": build(d, v) for d in DATASETS for v in VARIANTS}
    for dataset, (epochs, variants) in LONG_RUNS.items():
        out.update({f"{v}_ep{epochs}_{dataset}.yaml": build(dataset, v, epochs) for v in variants})
    return out


def method_of(filename: str) -> str:
    return VARIANTS[next(v for v in sorted(VARIANTS, key=len, reverse=True) if filename.startswith(v + "_"))][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="configs/revision")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, cfg in all_configs().items():
        (out / name).write_text(yaml.safe_dump(cfg, sort_keys=True))
    print(f"wrote {len(all_configs())} configs to {out}")
