"""Contract test for the end-to-end BPSO-CNPM negative selector."""

from __future__ import annotations

import time
import math
from dataclasses import replace

import pytest
import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives


def test_select_negatives_contract() -> None:
    B, d = 256, 128
    two_b = 2 * B
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(two_b, d), dim=-1)

    start = time.perf_counter()
    selected, stats = select_negatives(
        z, epoch=1, total_epochs=100, cfg=BPSOConfig()
    )
    elapsed = time.perf_counter() - start

    assert selected.shape == (two_b, 32)
    assert selected.dtype == torch.long
    assert torch.all(selected >= 0) and torch.all(selected < two_b)
    assert isinstance(stats, dict)
    assert elapsed < 20.0

    idx = torch.arange(two_b)
    positives = (idx + B) % two_b
    for i in range(two_b):
        row = selected[i]
        unique = torch.unique(row)
        assert unique.numel() == 32
        assert i not in unique
        assert positives[i] not in unique


def _small_problem():
    generator = torch.Generator().manual_seed(19)
    z = torch.nn.functional.normalize(torch.randn(16, 12, generator=generator), dim=-1)
    cfg = BPSOConfig(pool_size=10, num_negatives=3, swarm_size=4, num_iters=6, knn_k=3, stagnation_q=1)
    return z, cfg


def test_seed_and_checkpoint_rng_reproduce_search():
    z, cfg = _small_problem()
    torch.manual_seed(42)
    before = torch.get_rng_state().clone()
    first, first_stats = select_negatives(z, 1, 10, cfg)
    after = torch.get_rng_state().clone()
    assert not torch.equal(before, after)
    torch.set_rng_state(before)
    repeated, repeated_stats = select_negatives(z, 1, 10, cfg)
    assert torch.equal(first, repeated)
    assert first_stats == repeated_stats
    assert torch.equal(after, torch.get_rng_state())

    next_result, next_stats = select_negatives(z, 2, 10, cfg)
    torch.set_rng_state(after)
    resumed, resumed_stats = select_negatives(z, 2, 10, cfg)
    assert torch.equal(next_result, resumed)
    assert next_stats == resumed_stats


def test_result_obeys_mask_and_matches_reported_fitness():
    from cnpm.engine.fitness import (
        build_strided_pools, collision_scores, curriculum_window, fitness,
        gather_pool, hard_mask, window_distance,
    )
    from cnpm.engine.operators import greedy_window_seed

    z, cfg = _small_problem()
    torch.manual_seed(71)
    selected, stats = select_negatives(z, 5, 10, cfg)
    generator = torch.Generator().manual_seed(71)
    pool = build_strided_pools(len(z), cfg.pool_size, generator, z.device)
    S, Zc = gather_pool(z, pool)
    c = collision_scores(z, pool, cfg.knn_k)
    mask = hard_mask(S, c, cfg.delta, cfg.delta_sim, cfg.num_negatives)
    wdist = window_distance(S, *curriculum_window(5, 10))
    selected_mask = (pool.unsqueeze(2) == selected.unsqueeze(1)).any(dim=2).float()
    assert torch.all(selected_mask.sum(dim=1) == cfg.num_negatives)
    assert not bool(selected_mask.bool().masked_select(mask).any())
    f, terms = fitness(selected_mask.unsqueeze(1), S, Zc, c, wdist, cfg.num_negatives,
                       cfg.lambda_div, cfg.lambda_fn, cfg.lambda_cur)
    greedy = greedy_window_seed(S, wdist, mask, cfg.num_negatives)
    greedy_f, _ = fitness(greedy.unsqueeze(1), S, Zc, c, wdist, cfg.num_negatives,
                         cfg.lambda_div, cfg.lambda_fn, cfg.lambda_cur)
    assert torch.all(f <= greedy_f + 1e-6), "Search must retain its best initialization."
    assert stats['mean_fitness'] == pytest.approx(f.mean().item(), abs=1e-6)
    assert stats['mean_collision'] == pytest.approx(terms['C'])
    assert all(math.isfinite(v) for v in stats.values())


def test_default_selector_supports_actual_loss_backward():
    from cnpm.ssl.losses import ContrastiveLoss

    z, cfg = _small_problem()
    z = z.requires_grad_()
    original = z.detach().clone()
    loss_fn = ContrastiveLoss('bpso_cnpm', num_negatives=cfg.num_negatives, bpso_cfg=cfg)
    loss, stats = loss_fn(z[:8], z[8:], epoch=1, total_epochs=10)
    loss.backward()
    assert math.isfinite(loss.item())
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert z.grad.abs().sum() > 0
    assert torch.equal(z.detach(), original)
    assert 'mean_fitness' in stats


def test_search_stays_float32_under_autocast():
    z, cfg = _small_problem()
    torch.manual_seed(7)
    expected, expected_stats = select_negatives(z, 1, 10, cfg)
    torch.manual_seed(7)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual, actual_stats = select_negatives(z, 1, 10, cfg)
    assert torch.equal(actual, expected)
    assert actual_stats == expected_stats


def test_last_iteration_mutation_can_improve_returned_best(monkeypatch):
    """A stalled final iteration must evaluate and keep a better mutation."""
    import cnpm.engine.bpso_cnpm as engine

    z, cfg = _small_problem()
    cfg = replace(cfg, swarm_size=1, num_iters=1, stagnation_q=1)
    k = cfg.num_negatives

    def fixed_repair(scores, mask, K, generator):
        out = torch.zeros_like(scores)
        out[..., :K] = 1
        return out

    def fixed_seed(S, wdist, mask, K):
        return fixed_repair(S.unsqueeze(1), mask, K, None).squeeze(1)

    def objective(X, *args):
        values = -X[..., k]
        return values, {'H': 0.0, 'R': 0.0, 'C': 0.0, 'W': 0.0}

    def improving_swap(X, f, mask, frac, generator):
        out = X.clone()
        out[..., 0] = 0
        out[..., k] = 1
        return out

    monkeypatch.setattr(engine, 'repair', fixed_repair)
    monkeypatch.setattr(engine, 'greedy_window_seed', fixed_seed)
    monkeypatch.setattr(engine, 'fitness', objective)
    monkeypatch.setattr(engine, 'swap_mutation', improving_swap)
    monkeypatch.setattr(engine, 'hard_mask', lambda S, *args: torch.zeros_like(S, dtype=torch.bool))
    torch.manual_seed(9)
    selected, stats = select_negatives(z, 1, 10, cfg)
    pool = engine.build_strided_pools(len(z), cfg.pool_size, torch.Generator().manual_seed(9), z.device)
    assert stats['mean_fitness'] == -1.0
    assert (selected == pool[:, k:k + 1]).any(dim=1).all()
    assert not (selected == pool[:, :1]).any()


@pytest.mark.parametrize('k', [1, 10])
def test_edge_cardinality_and_mask_relaxation(k):
    z, cfg = _small_problem()
    # Identical normalized embeddings force the existing hard-mask fallback.
    z = z[0].expand_as(z).clone()
    cfg = replace(cfg, num_negatives=k)
    selected, stats = select_negatives(z, 1, 10, cfg)
    assert stats['mask_relaxed_anchor_fraction'] == 1.0
    assert all(torch.unique(row).numel() == k for row in selected)
    idx = torch.arange(len(z)).unsqueeze(1)
    assert not (selected == idx).any()
    assert not (selected == (idx + 8) % 16).any()
    assert all(math.isfinite(v) for v in stats.values())


@pytest.mark.parametrize('change', [
    {'num_negatives': 0}, {'pool_size': 20}, {'num_negatives': 11},
    {'swarm_size': 0}, {'num_iters': -1}, {'knn_k': 11},
    {'stagnation_q': 0}, {'lambda_div': float('nan')}, {'v_max': -1},
])
def test_invalid_config_fails_clearly(change):
    z, cfg = _small_problem()
    with pytest.raises(ValueError):
        select_negatives(z, 1, 10, replace(cfg, **change))


@pytest.mark.parametrize("method", ["bpso_cnpm_no_fn", "bpso_cnpm_no_repair"])
def test_ablation_variants_select_valid_negatives_and_train(method):
    from cnpm.ssl.losses import BPSO_VARIANTS, ContrastiveLoss

    z, cfg = _small_problem()
    two_b, b = z.shape[0], z.shape[0] // 2
    torch.manual_seed(3)
    selected, _ = select_negatives(z, 1, 10, cfg, **BPSO_VARIANTS[method])
    assert selected.shape == (two_b, cfg.num_negatives)
    for i, row in enumerate(selected.tolist()):
        assert len(set(row)) == cfg.num_negatives
        assert i not in row and (i + b) % two_b not in row

    z = z.clone().requires_grad_()
    loss, stats = ContrastiveLoss(method, num_negatives=cfg.num_negatives, bpso_cfg=cfg)(
        z[:b], z[b:], epoch=1, total_epochs=10)
    loss.backward()
    assert math.isfinite(loss.item()) and z.grad.abs().sum() > 0
    assert ('mask_relaxed_anchor_fraction' in stats) == (method != "bpso_cnpm_no_fn")


@pytest.mark.parametrize("flags", [{}, {"fn_aware": False}, {"repair_enabled": False}])
def test_ablation_flags_reach_the_search(monkeypatch, flags):
    import cnpm.engine.bpso_cnpm as engine

    seen = {}
    original = engine.search_pool
    def spy(similarities, candidates, collisions, distances, mask, cfg, generator, **kw):
        seen.update(mask_empty=not bool(mask.any()), lambda_fn=cfg.lambda_fn, repair=kw.get("repair_enabled", True))
        return original(similarities, candidates, collisions, distances, mask, cfg, generator, **kw)
    monkeypatch.setattr(engine, "search_pool", spy)

    z, cfg = _small_problem()
    z = torch.cat([z[:4], z[:4] + 1e-3, z[8:12], z[8:12] + 1e-3])
    z = torch.nn.functional.normalize(z, dim=-1)
    engine.select_negatives(z, 1, 10, cfg, **flags)
    fn_aware = flags.get("fn_aware", True)
    assert seen["mask_empty"] == (not fn_aware)
    assert seen["lambda_fn"] == (cfg.lambda_fn if fn_aware else 0.0)
    assert seen["repair"] == flags.get("repair_enabled", True)
