"""Unit tests for C5: mask_off switch and E6 one-factor CIFAR-100 YAML configs."""

from __future__ import annotations

from pathlib import Path
import yaml

import torch

from cnpm.engine import bpso_cnpm as bpso_mod
from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
from cnpm.engine.fitness import build_distinct_pools, build_strided_pools


def test_mask_off_true_disables_hard_mask_but_preserves_cos_fn_and_lambda_div(monkeypatch):
    captured = {}
    orig_search_pool = bpso_mod.search_pool

    def spy_search_pool(similarities, candidates, collisions, distances, mask, cfg, *args, **kwargs):
        captured["mask"] = mask.clone()
        captured["cos_fn"] = cfg.cos_fn
        captured["lambda_div"] = cfg.lambda_div
        captured["lambda_fn"] = cfg.lambda_fn
        return orig_search_pool(similarities, candidates, collisions, distances, mask, cfg, *args, **kwargs)

    monkeypatch.setattr(bpso_mod, "search_pool", spy_search_pool)

    # Clustered embeddings that would trigger hard_mask when mask_off=False
    g = torch.Generator().manual_seed(7)
    z = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.05, 0.0]] * 8 + [[0.0, 1.0, 0.05]] * 8)
        + 0.02 * torch.randn(16, 3, generator=g),
        dim=-1,
    )
    cfg = BPSOConfig(
        pool_size=6, num_negatives=3, swarm_size=4, num_iters=4, knn_k=3, stagnation_q=1,
        objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05, cos_fn=0.7, mask_off=True,
    )
    torch.manual_seed(123)
    selected, stats = select_negatives(z, 3, 10, cfg, fn_aware=True)
    assert selected.shape == (16, 3)
    assert not bool(captured["mask"].any())
    assert captured["cos_fn"] == 0.7
    assert captured["lambda_div"] == 0.05
    assert captured["lambda_fn"] == 1.0
    assert stats["mask_relaxed_anchor_fraction"] == 0.0


def test_mask_off_false_matches_default_behavior_identically():
    g = torch.Generator().manual_seed(99)
    z = torch.nn.functional.normalize(torch.randn(16, 10, generator=g), dim=-1)
    cfg_default = BPSOConfig(
        pool_size=6, num_negatives=3, swarm_size=4, num_iters=5, knn_k=3, stagnation_q=1,
        objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05, cos_fn=0.7,
    )
    cfg_explicit = BPSOConfig(
        pool_size=6, num_negatives=3, swarm_size=4, num_iters=5, knn_k=3, stagnation_q=1,
        objective="debiased_dpp", pool_mode="distinct", lambda_div=0.05, cos_fn=0.7, mask_off=False,
    )
    torch.manual_seed(555)
    sel_a, stats_a = select_negatives(z, 4, 10, cfg_default)
    rng_a = torch.get_rng_state()

    torch.manual_seed(555)
    sel_b, stats_b = select_negatives(z, 4, 10, cfg_explicit)
    rng_b = torch.get_rng_state()

    assert torch.equal(sel_a, sel_b)
    assert stats_a == stats_b
    assert torch.equal(rng_a, rng_b)


def test_all_10_e6_configs_load_with_valid_one_factor_diffs():
    expected = {
        "e6_cifar100_weight1.yaml": {"neg_weight": 1.0},
        "e6_cifar100_weight4.yaml": {"neg_weight": 4.0},
        "e6_cifar100_mask_off.yaml": {"mask_off": True},
        "e6_cifar100_ldiv0.yaml": {"lambda_div": 0.0},
        "e6_cifar100_p128_k8.yaml": {"num_negatives": 8},
        "e6_cifar100_p128_k16.yaml": {"num_negatives": 16},
        "e6_cifar100_p128_k64.yaml": {"num_negatives": 64},
        "e6_cifar100_p256_k32.yaml": {"pool_size": 255, "num_negatives": 32},
        "e6_cifar100_p256_k128.yaml": {"pool_size": 255, "num_negatives": 128},
        "e6_cifar100_p256_k128_swarm.yaml": {"pool_size": 255, "num_negatives": 128, "swarm_iters": 15},
    }
    base = {
        "dataset": "cifar100", "pool_size": 128, "num_negatives": 32, "neg_weight": 16.0,
        "objective": "debiased_dpp", "pool_mode": "distinct", "lambda_div": 0.05,
        "cos_fn": 0.7, "mask_off": False, "swarm_iters": 0, "val_split": False,
        "snapshot_epochs": [], "ckpt_every": 0,
    }
    configs_dir = Path("configs")
    for filename, overrides in expected.items():
        cfg = yaml.safe_load((configs_dir / filename).read_text(encoding="utf-8"))
        stem = filename.removesuffix(".yaml")
        assert cfg["log_dir"] == f"logs/e6/{stem}"
        assert cfg["ckpt_dir"] == f"checkpoints_e6/{stem}"
        for k, v in base.items():
            assert cfg[k] == overrides.get(k, v), f"{filename}: mismatch on {k}"
        # Verify the configured pool and budget are actually constructible at batch_size.
        gen = torch.Generator().manual_seed(0)
        pool_fn = build_distinct_pools if cfg["pool_mode"] == "distinct" else build_strided_pools
        pool = pool_fn(2 * cfg["batch_size"], cfg["pool_size"], gen, "cpu")
        assert pool.shape == (2 * cfg["batch_size"], cfg["pool_size"])
        assert 1 <= cfg["num_negatives"] <= cfg["pool_size"]


def test_e3_dcl_selected_configs_cover_all_three_datasets():
    expected = {
        "e3_dcl_selected_base.yaml": ("cifar100", 100, 10),
        "e3_dcl_selected_cifar10.yaml": ("cifar10", 100, 10),
        "e3_dcl_selected_stl10.yaml": ("stl10", 50, 5),
    }
    configs_dir = Path("configs")
    for filename, (dataset, epochs, warmup) in expected.items():
        cfg = yaml.safe_load((configs_dir / filename).read_text(encoding="utf-8"))
        assert cfg["dataset"] == dataset
        assert cfg["epochs"] == epochs
        assert cfg["warmup_epochs"] == warmup
        assert cfg["tau_plus"] == 0.01
        assert cfg["neg_weight"] == 16.0
        assert cfg["objective"] == "debiased_dpp"
        assert cfg["pool_mode"] == "distinct"
        assert cfg["pool_size"] == 128
        assert cfg["num_negatives"] == 32
        assert cfg["lambda_div"] == 0.05
        assert cfg["cos_fn"] == 0.7
        assert cfg["mask_off"] is False
        assert cfg["val_split"] is False
        assert cfg["snapshot_epochs"] == []
        assert cfg["ckpt_every"] == 0
