"""C9 probes and explicit regeneration from the earlier final-run Git commit.

Normal tests read the committed JSON fixture; they never update it from current code.
Regeneration runs historical sources in an isolated temporary directory, not a checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REFERENCE = "917f6b78cb6e98ee558f35a499a3b08e922ef674"
ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/c9_final_reference.json"
SOURCES = (
    "cnpm/__init__.py", "cnpm/engine/__init__.py", "cnpm/ssl/__init__.py",
    "cnpm/engine/fitness.py", "cnpm/engine/operators.py",
    "cnpm/engine/bpso_cnpm.py", "cnpm/ssl/losses.py",
)


def collect_probes():
    import inspect
    from dataclasses import asdict
    import torch
    from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
    from cnpm.ssl.losses import ContrastiveLoss

    small = dict(pool_size=7, num_negatives=3, swarm_size=4, num_iters=6,
                 knn_k=3, stagnation_q=1)
    final = dict(objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05)
    cases = [(m, {}, {}) for m in ("simclr", "random_k", "topk", "dcl", "hcl")]
    cases += [(m, {}, {"neg_weight": 16.0}) for m in ("random_k", "topk")]
    cases += [(m, {}, {}) for m in ("bpso_cnpm", "bpso_cnpm_no_fn", "bpso_cnpm_no_repair")]
    cases += [("bpso_cnpm", c, {"neg_weight": 16.0}) for c in (
        final, {**final, "num_iters": 0, "swarm_size": 1},
        {**final, "abc_cycles": 2}, {**final, "delta": -1.0},
    )]
    cases += [(m, {}, {"tau_plus": 0.1}) for m in ("dcl", "hcl")]
    generator = torch.Generator().manual_seed(731)
    base = torch.nn.functional.normalize(torch.randn(16, 12, generator=generator), dim=-1)
    labels = torch.arange(8) % 3
    probes = []
    for i, (method, overrides, kwargs) in enumerate(cases):
        cfg = BPSOConfig(**{**small, **overrides})
        selection = None
        # A separate replay checks actual engine indices without changing loss RNG.
        if method.startswith("bpso"):
            torch.manual_seed(991)
            selected, _ = select_negatives(
                base, 3, 10, cfg, fn_aware=method != "bpso_cnpm_no_fn",
                repair_enabled=method != "bpso_cnpm_no_repair")
            selection = selected.tolist()
        torch.manual_seed(991)
        z = base.clone().requires_grad_()
        criterion = ContrastiveLoss(method, num_negatives=3, bpso_cfg=cfg, **kwargs)
        loss, metrics = criterion(z[:8], z[8:], labels=labels, epoch=3, total_epochs=10)
        loss.backward()
        probes.append({"name": f"{i:02d}_{method}", "loss": loss.item(),
                       "gradient": z.grad.tolist(), "metrics": metrics,
                       "selected": selection,
                       "rng_after": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()})
    defaults = {k: p.default for k, p in inspect.signature(ContrastiveLoss).parameters.items()
                if p.default is not inspect.Parameter.empty}
    return {"torch_version": torch.__version__, "bpso_defaults": asdict(BPSOConfig()),
            "loss_defaults": defaults, "probes": probes}


def freeze_reference(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite reference {output}")
    hashes = {}
    with tempfile.TemporaryDirectory(prefix="bpso-c9-reference-") as directory:
        for name in SOURCES:
            data = subprocess.check_output(["git", "show", f"{REFERENCE}:{name}"], cwd=ROOT)
            destination = Path(directory) / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        env = {**os.environ, "PYTHONPATH": directory, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        raw = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--probe"],
                                      cwd=directory, env=env, text=True)
    payload = {"reference_commit": REFERENCE, "source_sha256": hashes,
               "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "reference": json.loads(raw)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--freeze-reference", type=Path)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(collect_probes(), allow_nan=False))
    else:
        freeze_reference(args.freeze_reference)
