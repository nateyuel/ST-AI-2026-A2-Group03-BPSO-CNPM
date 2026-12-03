"""Unit tests for the BPSO-CNPM fitness and operator modules."""

from __future__ import annotations

import time

import pytest
import torch

from cnpm.engine.fitness import (
    build_strided_pools,
    collision_scores,
    curriculum_window,
    fitness,
    gather_pool,
    hard_mask,
    window_distance,
)
from cnpm.engine.operators import (
    greedy_window_seed,
    inertia,
    repair,
    swap_mutation,
    transfer,
    update_velocity,
)


def _generator(seed: int = 0) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _make_particles(A: int, M: int, P: int, K: int, seed: int = 0) -> torch.Tensor:
    generator = _generator(seed)
    scores = torch.randn(A, M, P, generator=generator)
    mask = torch.zeros(A, P, dtype=torch.bool)
    return repair(scores, mask, K, generator)


def test_strided_pools_exclude_self_and_positive() -> None:
    A, P = 16, 6
    generator = _generator(0)
    pool = build_strided_pools(A, P, generator, torch.device("cpu"))

    assert pool.shape == (A, P)
    assert pool.dtype == torch.long

    B = A // 2
    for a in range(A):
        row = pool[a].tolist()
        assert len(row) == len(set(row))
        assert a not in row
        assert (a + B) % A not in row
        assert all(0 <= idx < A for idx in row)

    with pytest.raises(ValueError):
        build_strided_pools(10, 10, _generator(1), torch.device("cpu"))


def test_redundancy_matches_bruteforce_pairwise_similarity() -> None:
    torch.manual_seed(0)
    A, M, P, K, d = 3, 4, 8, 3, 7
    generator = _generator(3)

    Zc = torch.randn(A, P, d, generator=generator)
    Zc = torch.nn.functional.normalize(Zc, dim=-1)
    X = _make_particles(A, M, P, K, seed=4)
    S = torch.randn(A, P, generator=generator)
    c = torch.rand(A, P, generator=generator)
    wdist = torch.rand(A, P, generator=generator)

    f_with, _ = fitness(X, S, Zc, c, wdist, K, 1.0, 0.0, 0.0)
    f_without, _ = fitness(X, S, Zc, c, wdist, K, 0.0, 0.0, 0.0)
    R = f_with - f_without

    eye = torch.eye(K, dtype=torch.bool)
    for a in range(A):
        for m in range(M):
            selected = Zc[a][X[a, m] > 0.5]
            gram = selected @ selected.T
            brute = gram[~eye].mean()
            assert torch.allclose(R[a, m], brute, atol=1e-5)


def test_handmade_fitness_terms_and_curriculum_window() -> None:
    S = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
    c = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    wdist = torch.tensor([[0.5, 0.1, 0.3, 0.7]])
    X = torch.tensor([[[0.0, 1.0, 0.0, 1.0]]])
    Zc = torch.eye(4).unsqueeze(0)
    K = 2

    f, stats = fitness(X, S, Zc, c, wdist, K, 0.5, 1.0, 1.0)

    assert stats["H"] == pytest.approx(0.6, abs=1e-6)
    assert stats["R"] == pytest.approx(0.0, abs=1e-6)
    assert stats["C"] == pytest.approx(0.3, abs=1e-6)
    assert stats["W"] == pytest.approx(0.4, abs=1e-6)
    assert f.item() == pytest.approx(0.1, abs=1e-6)

    assert curriculum_window(1, 100) == pytest.approx((0.2, 0.5))
    assert curriculum_window(100, 100) == pytest.approx((0.6, 0.85))

    S_line = torch.tensor([[0.1, 0.3, 0.5, 0.8]])
    expected = torch.tensor([[0.1, 0.0, 0.0, 0.3]])
    assert torch.allclose(window_distance(S_line, 0.2, 0.5), expected)


def test_collision_scores_range_and_duplicate_anchor() -> None:
    torch.manual_seed(1)
    A, P, d, knn_k = 8, 4, 8, 3
    generator = _generator(5)

    z = torch.randn(A, d, generator=generator)
    z = torch.nn.functional.normalize(z, dim=-1)
    pool = build_strided_pools(A, P, generator, torch.device("cpu"))

    z = z.clone()
    z[pool[0, 0]] = z[0]

    c = collision_scores(z, pool, knn_k)
    assert c.shape == (A, P)
    assert torch.all(c >= 0.0) and torch.all(c <= 1.0)
    assert c[0, 0] >= (knn_k - 1) / knn_k


def test_hard_mask_masks_entries_and_fallback_keeps_k_allowed() -> None:
    delta, delta_sim, K = 0.5, 0.95, 3

    S = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.96, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    c = torch.tensor(
        [
            [0.1, 0.6, 0.2, 0.7, 0.0, 0.3],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        ]
    )
    expected = torch.tensor(
        [
            [False, True, False, True, True, False],
            [False, False, False, False, False, False],
        ]
    )
    assert torch.equal(hard_mask(S, c, delta, delta_sim, K), expected)

    c_all = torch.tensor(
        [
            [0.6, 0.95, 0.7, 0.8, 0.65, 0.9],
            [0.6, 0.95, 0.7, 0.8, 0.65, 0.9],
        ]
    )
    S_all = torch.full((2, 6), 0.99)
    mask = hard_mask(S_all, c_all, delta, delta_sim, K)
    assert torch.all((~mask).sum(dim=1) >= K)
    assert (~mask).sum(dim=1).tolist() == [K, K]
    assert set(torch.nonzero(~mask[0]).flatten().tolist()) == {0, 2, 4}

    # Ties in collision should prefer the lower similarity when un-masking.
    c_tie = torch.full((1, 4), 0.9)
    S_tie = torch.tensor([[0.97, 0.98, 0.99, 0.96]])
    mask_tie = hard_mask(S_tie, c_tie, delta, delta_sim, 2)
    assert set(torch.nonzero(~mask_tie[0]).flatten().tolist()) == {0, 3}


def test_repair_exact_k_unmasked_and_deterministic() -> None:
    A, M, P, K = 3, 4, 8, 3
    scores = torch.randn(A, M, P, generator=_generator(6))
    mask = torch.zeros(A, P, dtype=torch.bool)
    mask[:, :2] = True

    x1 = repair(scores, mask, K, _generator(7))
    x2 = repair(scores, mask, K, _generator(7))

    assert x1.shape == (A, M, P)
    assert x1.dtype == torch.float32
    assert torch.equal(x1.sum(dim=-1), torch.full((A, M), float(K)))
    assert torch.all(x1.masked_select(mask.unsqueeze(1)) == 0.0)
    assert set(x1.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(x1, x2)


def test_greedy_seed_prefers_small_window_distance() -> None:
    S = torch.zeros(2, 8)
    wdist = torch.tensor(
        [
            [0.0, 0.1, 0.2, 0.9, 0.3, 0.05, 0.7, 0.4],
            [0.9, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        ]
    )
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, 3] = True
    mask[1, 0] = True
    K = 3

    x = greedy_window_seed(S, wdist, mask, K)

    assert x.shape == (2, 8)
    assert torch.equal(x.sum(dim=1), torch.full((2,), float(K)))
    assert torch.all(x.masked_select(mask) == 0.0)
    assert set(torch.nonzero(x[0]).flatten().tolist()) == {0, 1, 5}
    assert set(torch.nonzero(x[1]).flatten().tolist()) == {1, 2, 3}


def test_swap_mutation_only_changes_worst_particles() -> None:
    A, M, P, K = 2, 6, 8, 3
    X = torch.zeros(A, M, P)
    X[:, :, :K] = 1.0
    mask = torch.zeros(A, P, dtype=torch.bool)
    mask[:, 6:] = True
    f = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        ]
    )
    X_before = X.clone()

    out = swap_mutation(X, f, mask, frac=1.0 / 3.0, generator=_generator(8))

    assert out.shape == X.shape
    assert torch.equal(X, X_before)
    assert torch.equal(out.sum(dim=-1), torch.full((A, M), float(K)))
    assert torch.all(out.masked_select(mask.unsqueeze(1)) == 0.0)
    assert set(out.unique().tolist()) <= {0.0, 1.0}

    changed = (out != X).any(dim=-1)
    assert set(torch.nonzero(changed[0]).flatten().tolist()) == {4, 5}
    assert set(torch.nonzero(changed[1]).flatten().tolist()) == {0, 1}


def test_transfer_and_inertia_and_velocity_clamp() -> None:
    v = torch.tensor([-2.0, 0.0, 2.0])
    assert torch.allclose(transfer(v), torch.sigmoid(v))
    assert inertia(0, 10, 0.9, 0.4) == pytest.approx(0.9)
    assert inertia(10, 10, 0.9, 0.4) == pytest.approx(0.4)

    A, M, P = 2, 3, 5
    torch.manual_seed(2)
    V = torch.randn(A, M, P)
    X = torch.randint(0, 2, (A, M, P)).float()
    pbest = torch.randint(0, 2, (A, M, P)).float()
    gbest = torch.randint(0, 2, (A, P)).float()
    v_max = 0.25

    V_new = update_velocity(
        V, X, pbest, gbest, 0.9, 2.0, 2.0, v_max, _generator(9)
    )
    assert V_new.shape == (A, M, P)
    assert torch.all(V_new.abs() <= v_max + 1e-6)


def test_fitness_single_negative_has_zero_redundancy() -> None:
    X = torch.tensor([[[0.0, 1.0, 0.0]]])
    S = torch.tensor([[0.1, 0.4, 0.7]])
    Zc = torch.nn.functional.normalize(torch.randn(1, 3, 4), dim=-1)
    zeros = torch.zeros(1, 3)
    f, stats = fitness(X, S, Zc, zeros, zeros, 1, 0.5, 1.0, 1.0)
    assert torch.isfinite(f).all()
    assert stats["R"] == 0.0
    assert f.item() == pytest.approx(-0.4, abs=1e-6)


def test_fitness_performance() -> None:
    A, M, P, K, d = 512, 20, 128, 32, 128
    torch.manual_seed(3)
    z = torch.nn.functional.normalize(torch.randn(A, d), dim=-1)
    generator = _generator(10)
    pool = build_strided_pools(A, P, generator, torch.device("cpu"))
    S, Zc = gather_pool(z, pool)
    c = torch.rand(A, P)
    wdist = torch.rand(A, P)
    X = _make_particles(A, M, P, K, seed=11)

    start = time.perf_counter()
    f, stats = fitness(X, S, Zc, c, wdist, K, 0.5, 1.0, 1.0)
    elapsed = time.perf_counter() - start
    print(f"fitness performance: {elapsed:.3f}s")

    assert f.shape == (A, M)
    assert torch.isfinite(f).all()
    assert set(stats) == {"H", "R", "C", "W"}
    assert elapsed < 3.0
