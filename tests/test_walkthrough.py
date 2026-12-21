"""Checks every number of the worked example in Section 3 of the paper."""
import math

import pytest
import torch

import cnpm.engine.operators as operators
from cnpm.engine.fitness import debiased_dpp_fitness, hard_mask
from cnpm.engine.operators import greedy_window_seed, inertia, repair, transfer, update_velocity

ANGLES = torch.tensor([0.0, 30.0, 60.0, 90.0, 120.0], dtype=torch.float64) * math.pi / 180
Z = torch.stack([ANGLES.cos(), ANGLES.sin()], dim=1)
S = (Z @ torch.tensor([1.0, 0.0], dtype=torch.float64)).unsqueeze(0)
C = torch.tensor([[0.9, 0.3, 0.4, 0.1, 0.2]], dtype=torch.float64)
K, TAU, COS_FN, LAMBDA = 2, 0.2, 0.7, 0.05
V = torch.tensor([[[0.0, -0.2, 0.1, 0.9, -0.3], [0.1, 0.3, -0.1, 0.2, 0.4]]], dtype=torch.float64)


def subset(*candidates):
    x = torch.zeros(5, dtype=torch.float64)
    x[[j - 1 for j in candidates]] = 1
    return x


def score(*particles):
    f, terms = debiased_dpp_fitness(torch.stack(particles)[None], S, (Z @ Z.T)[None], K, TAU, COS_FN, LAMBDA)
    return (-f[0]).tolist(), terms


X = torch.stack([subset(4, 5), subset(2, 5)])[None]
PBEST = torch.stack([subset(4, 5), subset(3, 5)])[None]
GBEST = subset(3, 5)[None]


def step(monkeypatch):
    draws = iter([0.5, 0.25])
    monkeypatch.setattr(operators, "_uniform", lambda shape, *_: torch.full(shape, next(draws, 0.0), dtype=torch.float64))
    generator = torch.Generator()
    w = inertia(1, 5, 0.9, 0.4)
    v = update_velocity(V, X, PBEST, GBEST, w, 2.0, 2.0, 4.0, generator)
    mask = hard_mask(S, C, 0.5, 0.95, K)
    return w, mask, v, repair(transfer(v), mask, K, generator)


def test_similarities_mask_and_rewards():
    assert S[0].tolist() == pytest.approx([1.0, 0.866, 0.5, 0.0, -0.5], abs=5e-4)
    assert hard_mask(S, C, 0.5, 0.95, K).tolist() == [[True, False, False, False, False]]
    reward = torch.exp(S / TAU) * (S <= COS_FN)
    assert reward[0].tolist() == pytest.approx([0.0, 0.0, 12.182, 1.0, 0.082], abs=5e-4)


def test_scores_of_the_starting_state():
    values, _ = score(subset(4, 5), subset(2, 5), subset(3, 5))
    assert values == pytest.approx([0.472, 0.041, 6.118], abs=5e-4)
    assert score(subset(3, 4))[0][0] == pytest.approx(6.522, abs=5e-4)
    assert score(subset(2, 3))[0][0] == pytest.approx(6.022, abs=5e-4)


def test_one_swarm_step(monkeypatch):
    w, mask, v, x = step(monkeypatch)
    assert w == pytest.approx(0.8)
    assert v[0, 0].tolist() == pytest.approx([0.0, -0.16, 0.58, 0.22, -0.24])
    assert v[0, 1].tolist() == pytest.approx([0.08, -1.26, 1.42, 0.16, 0.32])
    assert transfer(v)[0, 0].tolist() == pytest.approx([0.5, 0.460, 0.641, 0.555, 0.440], abs=5e-4)
    assert transfer(v)[0, 1].tolist() == pytest.approx([0.520, 0.221, 0.805, 0.540, 0.579], abs=5e-4)
    assert torch.equal(x[0], torch.stack([subset(3, 4), subset(3, 5)]))


def test_terms_and_best_updates():
    _, first = score(subset(3, 4))
    _, second = score(subset(3, 5))
    assert (first["E"], first["D"]) == pytest.approx((6.591, -1.378), abs=5e-4)
    assert (second["E"], second["D"]) == pytest.approx((6.132, -0.285), abs=5e-4)
    pairs = [(a, b) for a in range(2, 6) for b in range(a + 1, 6)]
    assert max(pairs, key=lambda p: score(subset(*p))[0][0]) == (3, 4)


def test_greedy_seed_skips_the_candidate_above_the_cutoff():
    over = (S > COS_FN).double()
    seed = greedy_window_seed(S, over, hard_mask(S, C, 0.5, 0.95, K), K)
    assert torch.equal(seed[0], subset(3, 4))
