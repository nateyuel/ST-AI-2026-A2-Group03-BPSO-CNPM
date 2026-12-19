"""Tests for the collision-filtered InfoNCE + log-det objective and distinct pools."""

from dataclasses import replace
from itertools import combinations
import math

import pytest
import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
from cnpm.engine.fitness import build_distinct_pools, debiased_dpp_fitness
from cnpm.ssl.losses import ContrastiveLoss


def _unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(*shape, generator=g), dim=-1)


def _cfg(**kw):
    base = dict(pool_size=7, num_negatives=3, swarm_size=8, num_iters=15, knn_k=3,
                objective="debiased_dpp", pool_mode="distinct", delta=1.0, delta_sim=1.0)
    return BPSOConfig(**{**base, **kw})


def test_fitness_matches_direct_formula():
    A, M, P, K, tau, cut, lam = 3, 4, 9, 4, 0.2, 0.2, 0.5
    anchors, Zc = _unit(A, 6), _unit(A, P, 6, seed=1)
    S = torch.einsum("ad,apd->ap", anchors, Zc)
    idx = torch.rand(A, M, P, generator=torch.Generator().manual_seed(2)).topk(K, dim=-1).indices
    X = torch.zeros(A, M, P).scatter_(-1, idx, 1.0)
    f, _ = debiased_dpp_fitness(X, S, Zc @ Zc.transpose(1, 2), K, tau, cut, lam)
    for a in range(A):
        for m in range(M):
            E = Zc[a][idx[a, m]].double()
            s = S[a][idx[a, m]].double()
            score = sum(math.exp(v / tau) for v in s.tolist() if v <= cut) / K
            score += lam * torch.logdet(E @ E.T + 1e-3 * torch.eye(K, dtype=torch.double)).item()
            assert f[a, m].item() == pytest.approx(-score, rel=1e-4, abs=1e-4)


def test_duplicate_negatives_score_worse():
    Zc = torch.eye(4)[[0, 0, 1]].unsqueeze(0)
    X = torch.tensor([[[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]])
    f, _ = debiased_dpp_fitness(X, torch.zeros(1, 3), Zc @ Zc.transpose(1, 2), 2, 0.2, 0.7, 0.5)
    assert torch.isfinite(f).all() and f[0, 0] > f[0, 1]


def test_wrong_cardinality_is_rejected():
    X = torch.tensor([[[1.0, 1.0, 1.0]]])
    with pytest.raises(ValueError):
        debiased_dpp_fitness(X, torch.zeros(1, 3), torch.eye(3).unsqueeze(0), 2, 0.2, 0.7, 0.5)


def test_distinct_pools_hold_different_images_and_reach_every_candidate():
    B, P = 256, 128
    g = torch.Generator().manual_seed(0)
    reached = torch.zeros(2 * B, 2 * B, dtype=torch.bool)
    for _ in range(100):
        pool = build_distinct_pools(2 * B, P, g, "cpu")
        images = (pool % B).sort(dim=1).values
        assert pool.shape == (2 * B, P) and (images[:, 1:] != images[:, :-1]).all()
        assert (pool % B != (torch.arange(2 * B) % B).unsqueeze(1)).all()
        reached.scatter_(1, pool, True)
    assert (reached.sum(dim=1) == 2 * B - 2).all()
    with pytest.raises(ValueError):
        build_distinct_pools(16, 8, g, "cpu")


def test_search_finds_near_optimal_subsets():
    # P = B - 1 makes every pool hold all other images, so enumeration is exact up to views.
    z, cfg = _unit(16, 12, seed=19), _cfg()
    torch.manual_seed(5)
    pool = build_distinct_pools(16, 7, torch.default_generator, "cpu")
    torch.manual_seed(5)
    selected, stats = select_negatives(z, 1, 10, cfg)

    combos = torch.tensor(list(combinations(range(7), 3)))
    X = torch.zeros(len(combos), 7).scatter_(1, combos, 1.0).expand(16, -1, -1)
    Zc = z[pool]
    S = torch.einsum("ad,apd->ap", z, Zc)
    f, _ = debiased_dpp_fitness(X, S, Zc @ Zc.transpose(1, 2), 3, cfg.tau, cfg.cos_fn, cfg.lambda_div)
    chosen = (pool.unsqueeze(2) == selected.unsqueeze(1)).any(2).float().unsqueeze(1)
    got, _ = debiased_dpp_fitness(chosen, S, Zc @ Zc.transpose(1, 2), 3, cfg.tau, cfg.cos_fn, cfg.lambda_div)
    assert stats["mean_fitness"] == pytest.approx(got.mean().item(), abs=1e-4)
    best, random_mean = f.min(dim=1).values, f.mean(dim=1)
    assert (got[:, 0] >= best - 1e-4).all()
    assert (got[:, 0] - best).mean() < 0.1 * (random_mean - best).mean()


def test_cutoff_avoids_likely_false_negatives_and_ablation_removes_it():
    base = _unit(32, 16, seed=3)
    z = torch.nn.functional.normalize(base + 1.2 * _unit(1, 16, seed=4), dim=-1)
    cfg = _cfg(pool_size=15, cos_fn=0.6)
    torch.manual_seed(1)
    _, with_cut = select_negatives(z, 1, 10, cfg)
    torch.manual_seed(1)
    selected, _ = select_negatives(z, 1, 10, cfg, fn_aware=False)
    over = (torch.einsum("ad,akd->ak", z, z[selected]) > 0.6).float().mean().item()
    assert over > with_cut["over_cutoff_fraction"]


def test_objective_trains_and_repairless_variant_is_rejected():
    z = _unit(16, 12, seed=19).requires_grad_()
    loss, stats = ContrastiveLoss("bpso_cnpm", num_negatives=3, bpso_cfg=_cfg(), neg_weight=16)(
        z[:8], z[8:], epoch=1, total_epochs=10)
    loss.backward()
    assert math.isfinite(loss.item()) and z.grad.abs().sum() > 0
    assert all(math.isfinite(v) for v in stats.values() if v is not None)
    with pytest.raises(ValueError):
        select_negatives(z.detach(), 1, 10, _cfg(), repair_enabled=False)


@pytest.mark.parametrize("change", [{"objective": "x"}, {"pool_mode": "x"}, {"tau": 0.0}, {"dpp_eps": 0.0}, {"abc_cycles": -1}])
def test_invalid_options_fail(change):
    with pytest.raises(ValueError):
        select_negatives(_unit(16, 12), 1, 10, replace(_cfg(), **change))


def test_config_options_reach_the_search(monkeypatch):
    import cnpm.ssl.train as train

    class Reached(Exception):
        pass

    seen = {}
    def capture(**kw):
        seen.update(kw)
        raise Reached
    monkeypatch.setattr(train, "ContrastiveLoss", capture)
    monkeypatch.setattr(train, "get_ssl_loader", lambda **kw: [])
    monkeypatch.setattr(train, "get_probe_loaders", lambda **kw: (None, None, None, 100))
    config = dict(dataset="cifar100", tau=0.3, objective="debiased_dpp", pool_mode="distinct",
                  cos_fn=0.6, dpp_eps=0.01, lambda_div=0.05, neg_weight=16, abc_cycles=4)
    with pytest.raises(Reached):
        train.train_level_b(config, "bpso_cnpm", 0)
    cfg = seen["bpso_cfg"]
    assert (cfg.objective, cfg.pool_mode, cfg.tau, cfg.cos_fn, cfg.dpp_eps, cfg.lambda_div, cfg.abc_cycles) == (
        "debiased_dpp", "distinct", 0.3, 0.6, 0.01, 0.05, 4)
    assert seen["neg_weight"] == 16
