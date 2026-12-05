# Numbers here must match Section 3.8 of the paper exactly.
"""Walkthrough test for the numerical example in Section 3.8."""

from __future__ import annotations

import torch
import pytest

import cnpm.engine.operators as operators
from cnpm.engine.fitness import (
    curriculum_window,
    fitness,
    hard_mask,
    window_distance,
)
from cnpm.engine.operators import inertia, repair, transfer, update_velocity


INPUTS = {
    "anchor": torch.tensor([1.0, 0.0]),
    "angles_deg": [0, 30, 60, 90, 120],
    "vectors": torch.tensor(
        [
            [1.0, 0.0],
            [0.8660254, 0.5],
            [0.5, 0.8660254],
            [0.0, 1.0],
            [-0.5, 0.8660254],
        ]
    ),
    "S": torch.tensor([1.000, 0.866, 0.500, 0.000, -0.500]),
    "c": torch.tensor([[0.900, 0.300, 0.400, 0.100, 0.200]]),
    "delta": 0.5,
    "delta_S": 0.95,
    "P": 5,
    "K": 2,
    "M": 2,
    "d": 2,
    "T": 5,
    "ell": 1,
    "w_max": 0.9,
    "w_min": 0.4,
    "c1": 2.0,
    "c2": 2.0,
    "V_max": 4.0,
    "r1": 0.50,
    "r2": 0.25,
    "lambda_div": 0.5,
    "lambda_fn": 1.0,
    "lambda_cur": 1.0,
    "epoch": 1,
    "total_epochs": 100,
    "x": torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 0.0, 1.0],
            ]
        ]
    ),
    "p": torch.tensor(
        [
            [
                [0.0, 0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0, 0.0],
            ]
        ]
    ),
    "g": torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]]),
    "v": torch.tensor(
        [
            [
                [0.00, -0.20, 0.10, -0.10, 0.20],
                [0.10, 0.30, -0.10, 0.20, -0.20],
            ]
        ]
    ),
}

EXPECTED = {
    "mask": torch.tensor([[True, False, False, False, False]]),
    "window": (0.2, 0.5),
    "dist": torch.tensor([[0.500, 0.366, 0.000, 0.200, 0.700]]),
    "w1": 0.800,
    "v_new": torch.tensor(
        [
            [
                [0.000, -0.160, 1.580, -1.080, -0.340],
                [0.080, 0.240, -0.080, 1.660, -1.660],
            ]
        ]
    ),
    "sigma": torch.tensor(
        [
            [
                [0.500, 0.460, 0.829, 0.254, 0.416],
                [0.520, 0.560, 0.480, 0.840, 0.160],
            ]
        ]
    ),
    "new_x": torch.tensor(
        [
            [
                [0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0],
            ]
        ]
    ),
    "f_old_x": torch.tensor([1.283, 0.900]),
    "f_old_p": torch.tensor([0.900, 0.533]),
    "f_old_g": 0.533,
    "f_new": torch.tensor([0.283, 0.300]),
    "terms_new": {
        "H": torch.tensor([0.683, 0.433]),
        "R": torch.tensor([0.866, 0.500]),
        "C": torch.tensor([0.350, 0.200]),
        "W": torch.tensor([0.183, 0.283]),
    },
    "improved_personal": [True, True],
    "personal_new": torch.tensor(
        [
            [0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
        ]
    ),
    "g_new": torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0]),
    "f_g_new": 0.283,
}


def _assert_tensor_approx(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.detach().cpu().flatten().tolist() == pytest.approx(
        expected.detach().cpu().flatten().tolist(), abs=5e-4
    )


def _prepare_state() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    anchor = INPUTS["anchor"]
    vectors = INPUTS["vectors"]
    similarities = anchor @ vectors.T
    _assert_tensor_approx(similarities, INPUTS["S"])

    S = similarities.unsqueeze(0)
    mask = hard_mask(S, INPUTS["c"], INPUTS["delta"], INPUTS["delta_S"], INPUTS["K"])
    low, high = curriculum_window(INPUTS["epoch"], INPUTS["total_epochs"])
    dist = window_distance(S, low, high)
    w = inertia(INPUTS["ell"], INPUTS["T"], INPUTS["w_max"], INPUTS["w_min"])
    return S, mask, dist, w


def _fake_uniform_factory(r1: torch.Tensor, r2: torch.Tensor):
    calls = {"n": 0}

    def fake_uniform(shape, generator, device, dtype):
        calls["n"] += 1
        assert tuple(shape) == (1, 2, 5)
        if calls["n"] == 1:
            return r1.to(device=device, dtype=dtype)
        if calls["n"] == 2:
            return r2.to(device=device, dtype=dtype)
        return torch.zeros(shape, device=device, dtype=dtype)

    return fake_uniform


def test_walkthrough_fixed_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    S, mask, dist, w = _prepare_state()

    assert torch.equal(mask, EXPECTED["mask"])
    assert int(mask.sum().item()) == 1
    assert int((~mask).sum().item()) >= INPUTS["K"]

    assert w == pytest.approx(EXPECTED["w1"], abs=5e-4)
    _assert_tensor_approx(dist, EXPECTED["dist"])

    r1 = torch.full((1, INPUTS["M"], INPUTS["P"]), INPUTS["r1"])
    r2 = torch.full((1, INPUTS["M"], INPUTS["P"]), INPUTS["r2"])
    monkeypatch.setattr(operators, "_uniform", _fake_uniform_factory(r1, r2))

    generator = torch.Generator(device="cpu").manual_seed(0)
    v_new = update_velocity(
        INPUTS["v"],
        INPUTS["x"],
        INPUTS["p"],
        INPUTS["g"],
        w,
        INPUTS["c1"],
        INPUTS["c2"],
        INPUTS["V_max"],
        generator,
    )
    _assert_tensor_approx(v_new, EXPECTED["v_new"])
    assert torch.all(v_new.abs() <= INPUTS["V_max"])

    sigma = transfer(v_new)
    _assert_tensor_approx(sigma, EXPECTED["sigma"])

    for m in range(INPUTS["M"]):
        allowed_scores = sigma[0, m][~mask[0]]
        assert allowed_scores.numel() == torch.unique(allowed_scores).numel()

    new_x = repair(sigma, mask, INPUTS["K"], generator)
    assert torch.equal(new_x, EXPECTED["new_x"])
    assert torch.equal(
        new_x.sum(dim=-1), torch.full((1, INPUTS["M"]), float(INPUTS["K"]))
    )
    assert torch.all(new_x[0][:, mask[0]] == 0.0)
    assert bool((new_x != INPUTS["x"]).any())

    Zc = INPUTS["vectors"].unsqueeze(0)
    lambdas = (INPUTS["lambda_div"], INPUTS["lambda_fn"], INPUTS["lambda_cur"])
    f_new, _ = fitness(
        new_x, S, Zc, INPUTS["c"], dist, INPUTS["K"], *lambdas
    )
    _assert_tensor_approx(f_new[0], EXPECTED["f_new"])

    for m in range(INPUTS["M"]):
        f_m, stats_m = fitness(
            new_x[:, m : m + 1, :],
            S,
            Zc,
            INPUTS["c"],
            dist,
            INPUTS["K"],
            *lambdas,
        )
        assert f_m.item() == pytest.approx(EXPECTED["f_new"][m].item(), abs=5e-4)
        for key in ("H", "R", "C", "W"):
            assert stats_m[key] == pytest.approx(
                EXPECTED["terms_new"][key][m].item(), abs=5e-4
            )

    f_p, _ = fitness(INPUTS["p"], S, Zc, INPUTS["c"], dist, INPUTS["K"], *lambdas)
    f_g, _ = fitness(
        INPUTS["g"].unsqueeze(0), S, Zc, INPUTS["c"], dist, INPUTS["K"], *lambdas
    )
    _assert_tensor_approx(f_p[0], EXPECTED["f_old_p"])
    assert f_g.item() == pytest.approx(EXPECTED["f_old_g"], abs=5e-4)

    # The starting state must be one a real swarm can reach: no current
    # position beats its own personal best, and g is the best personal best.
    f_x, _ = fitness(INPUTS["x"], S, Zc, INPUTS["c"], dist, INPUTS["K"], *lambdas)
    _assert_tensor_approx(f_x[0], EXPECTED["f_old_x"])
    assert torch.all(f_x[0] >= f_p[0])
    assert f_g.item() == pytest.approx(f_p[0].min().item(), abs=1e-6)

    improved = f_new[0] < f_p[0]
    assert improved.tolist() == EXPECTED["improved_personal"]

    personal_new = torch.where(improved[:, None], new_x[0], INPUTS["p"][0])
    assert torch.equal(personal_new, EXPECTED["personal_new"])

    f_personal_new = torch.where(improved, f_new[0], f_p[0])
    best_m = int(f_personal_new.argmin().item())
    assert torch.equal(personal_new[best_m], EXPECTED["g_new"])
    assert f_personal_new[best_m].item() == pytest.approx(
        EXPECTED["f_g_new"], abs=5e-4
    )
    assert f_personal_new[best_m] < f_g[0, 0]


def test_walkthrough_random_noise_keeps_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    S, mask, dist, w = _prepare_state()

    r1 = torch.full((1, INPUTS["M"], INPUTS["P"]), INPUTS["r1"])
    r2 = torch.full((1, INPUTS["M"], INPUTS["P"]), INPUTS["r2"])
    real_uniform = operators._uniform
    calls = {"n": 0}

    def mixed_uniform(shape, generator, device, dtype):
        calls["n"] += 1
        assert tuple(shape) == (1, 2, 5)
        if calls["n"] == 1:
            return r1.to(device=device, dtype=dtype)
        if calls["n"] == 2:
            return r2.to(device=device, dtype=dtype)
        return real_uniform(shape, generator, device, dtype)

    monkeypatch.setattr(operators, "_uniform", mixed_uniform)

    generator = torch.Generator(device="cpu").manual_seed(123)
    v_new = update_velocity(
        INPUTS["v"],
        INPUTS["x"],
        INPUTS["p"],
        INPUTS["g"],
        w,
        INPUTS["c1"],
        INPUTS["c2"],
        INPUTS["V_max"],
        generator,
    )
    sigma = transfer(v_new)
    new_x = repair(sigma, mask, INPUTS["K"], generator)

    assert torch.equal(new_x, EXPECTED["new_x"])
