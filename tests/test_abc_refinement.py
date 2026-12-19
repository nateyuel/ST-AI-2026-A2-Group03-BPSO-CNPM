"""Tests for the Artificial Bee Colony 1-swap refinement."""

from dataclasses import replace

import pytest
import torch

import cnpm.engine.bpso_cnpm as engine
from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
from cnpm.engine.operators import abc_swap


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


def _clustered(n=128, d=32):
    return torch.nn.functional.normalize(
        torch.randn(n, 8, generator=_gen(1)) @ torch.randn(8, d, generator=_gen(2)), dim=-1)


def _cfg(**kw):
    base = dict(pool_size=60, num_negatives=12, swarm_size=10, num_iters=5, knn_k=5,
                objective="debiased_dpp", pool_mode="distinct", lambda_div=0.5)
    return BPSOConfig(**{**base, **kw})


def test_swap_changes_one_pair_and_respects_the_mask():
    A, M, P, K = 6, 5, 20, 4
    mask = torch.zeros(A, P, dtype=torch.bool)
    mask[:, 15:] = True
    order = torch.rand(2, A, M, 15, generator=_gen()).topk(K, dim=-1).indices
    X, partner = torch.zeros(2, A, M, P).scatter_(-1, order, 1.0)
    gram = torch.eye(P).expand(A, P, P)
    out = abc_swap(X, partner, gram, mask, _gen(3))
    assert (out.sum(-1) == K).all() and ((out != X).sum(-1) == 2).all()
    assert not out[..., 15:].any()
    entered = (out > X)
    offered = (partner > X).any(-1)
    assert (partner[entered].view(A, M)[offered] == 1).all()


def test_fallback_candidates_are_never_masked():
    mask = torch.zeros(1, 10, dtype=torch.bool)
    mask[:, 4:] = True
    X = torch.tensor([1.0, 1, 1] + [0] * 7).expand(1, 100, 10)
    out = abc_swap(X, X, torch.eye(10)[None], mask, _gen())
    assert (out[..., 3] == 1).all() and not out[..., 4:].any()


def test_redundant_negatives_leave_first():
    gram = torch.eye(6)
    gram[0, 1] = gram[1, 0] = 1.0
    X = torch.tensor([1.0, 1, 1, 1, 0, 0]).expand(1, 400, 6)
    out = abc_swap(X, torch.zeros_like(X), gram[None], torch.zeros(1, 6, dtype=torch.bool), _gen())
    left = (X > out).float().mean(dim=1)[0]
    assert left[:2].sum() > 0.9


def test_full_pool_leaves_the_source_unchanged():
    X = torch.ones(1, 2, 4)
    out = abc_swap(X, X, torch.eye(4)[None], torch.zeros(1, 4, dtype=torch.bool), _gen())
    assert torch.equal(out, X)


@pytest.mark.parametrize("objective", ["windowed", "debiased_dpp"])
def test_refinement_never_hurts_and_usually_helps(objective):
    z = _clustered()
    cfg = _cfg(objective=objective)
    torch.manual_seed(4)
    _, plain = select_negatives(z, 5, 10, cfg)
    torch.manual_seed(4)
    selected, refined = select_negatives(z, 5, 10, replace(cfg, abc_cycles=4))
    assert refined["mean_fitness"] < plain["mean_fitness"]
    assert all(len(set(row)) == cfg.num_negatives for row in selected.tolist())


def test_hybrid_matches_the_plain_evaluation_budget(monkeypatch):
    counts = []
    original = engine.debiased_dpp_fitness
    def counted(X, *args, **kw):
        counts.append(X.shape[1])
        return original(X, *args, **kw)
    monkeypatch.setattr(engine, "debiased_dpp_fitness", counted)
    totals = []
    for iters, cycles in ((15, 0), (7, 4)):
        counts.clear()
        select_negatives(_clustered(), 5, 10, _cfg(num_iters=iters, abc_cycles=cycles, stagnation_q=100))
        totals.append(sum(counts))
    assert totals[0] == totals[1]


def test_refinement_requires_repair():
    with pytest.raises(ValueError):
        select_negatives(_clustered(), 5, 10, _cfg(objective="windowed", abc_cycles=1), repair_enabled=False)


def test_budgeted_search_rejects_refinement():
    S = torch.zeros(1, 60)
    with pytest.raises(ValueError, match="budgeted"):
        engine.search_pool(S, torch.zeros(1, 60, 4), S, S, S.bool(), _cfg(abc_cycles=1), _gen(), evaluation_budget=100)
