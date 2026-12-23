"""Unit tests for C4: DCL over BPSO-selected K negatives (bpso_cnpm_dcl)."""

from __future__ import annotations

import math

import pytest
import torch

from cnpm.engine.bpso_cnpm import BPSOConfig
from cnpm.ssl.losses import ContrastiveLoss, SUPPORTED_METHODS


def _fixed_selector(selected_idx: torch.Tensor):
    def _sel(z_det, epoch, total_epochs, cfg):
        return selected_idx, {"mean_fitness": 0.123}
    return _sel


def test_bpso_cnpm_dcl_in_supported_methods():
    assert "bpso_cnpm_dcl" in SUPPORTED_METHODS


def test_bpso_cnpm_dcl_forward_backward_finite():
    g = torch.Generator().manual_seed(42)
    z1 = torch.nn.functional.normalize(torch.randn(8, 12, generator=g), dim=-1).requires_grad_()
    z2 = torch.nn.functional.normalize(torch.randn(8, 12, generator=g), dim=-1).requires_grad_()
    labels = torch.arange(8) % 3
    cfg = BPSOConfig(pool_size=6, num_negatives=3, swarm_size=4, num_iters=4, knn_k=3, stagnation_q=1)
    criterion = ContrastiveLoss("bpso_cnpm_dcl", num_negatives=3, tau_plus=0.01, bpso_cfg=cfg, neg_weight=16.0)
    loss, metrics = criterion(z1, z2, labels=labels, epoch=1, total_epochs=10)
    assert torch.isfinite(loss)
    loss.backward()
    assert z1.grad is not None and torch.isfinite(z1.grad).all()
    assert z2.grad is not None and torch.isfinite(z2.grad).all()
    assert "mean_hardness" in metrics and "fnr_selected" in metrics and "mean_fitness" in metrics


def test_bpso_cnpm_dcl_tau_plus_zero_matches_bpso_cnpm():
    g = torch.Generator().manual_seed(101)
    z = torch.nn.functional.normalize(torch.randn(12, 8, generator=g), dim=-1)
    z1, z2 = z[:6].clone().requires_grad_(), z[6:].clone().requires_grad_()
    selected = torch.tensor(
        [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 0], [5, 0, 1], [0, 1, 2],
         [7, 8, 9], [8, 9, 10], [9, 10, 11], [10, 11, 6], [11, 6, 7], [6, 7, 8]],
        dtype=torch.long,
    )
    sel = _fixed_selector(selected)
    loss_dcl, _ = ContrastiveLoss(
        "bpso_cnpm_dcl", tau=0.2, num_negatives=3, tau_plus=0.0, neg_weight=16.0, bpso_selector=sel
    )(z1, z2)
    loss_infonce, _ = ContrastiveLoss(
        "bpso_cnpm", tau=0.2, num_negatives=3, neg_weight=16.0, bpso_selector=sel
    )(z1, z2)
    assert loss_dcl.item() == pytest.approx(loss_infonce.item(), abs=1e-5, rel=1e-5)


def test_bpso_cnpm_dcl_neg_weight_one_matches_standard_dcl_over_selected_k():
    g = torch.Generator().manual_seed(202)
    z = torch.nn.functional.normalize(torch.randn(8, 10, generator=g), dim=-1)
    z1, z2 = z[:4], z[4:]
    selected = torch.tensor(
        [[1, 2], [2, 3], [3, 0], [0, 1], [5, 6], [6, 7], [7, 4], [4, 5]],
        dtype=torch.long,
    )
    tau, tau_plus, k = 0.2, 0.05, 2
    loss, _ = ContrastiveLoss(
        "bpso_cnpm_dcl", tau=tau, num_negatives=k, tau_plus=tau_plus, neg_weight=1.0,
        bpso_selector=_fixed_selector(selected),
    )(z1, z2)

    z_all = torch.cat([z1, z2], dim=0).float()
    pos_idx = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.long)
    pos_exp = torch.exp((z_all * z_all[pos_idx]).sum(dim=-1) / tau)
    neg_exp = torch.exp((z_all.unsqueeze(1) * z_all[selected]).sum(dim=-1) / tau)
    ng = torch.clamp((-tau_plus * k * pos_exp + neg_exp.sum(dim=-1)) / (1.0 - tau_plus), min=k * math.exp(-1.0 / tau))
    expected = (-torch.log(pos_exp / (pos_exp + ng))).mean()
    torch.testing.assert_close(loss, expected)


def test_bpso_cnpm_dcl_clamping_floor():
    # Identical positives (sim=1.0) and orthogonal/negative selected negatives trigger the clamp floor
    z1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    z2 = z1.clone()
    selected = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]] * 2, dtype=torch.long)
    tau, tau_plus, k, neg_weight = 0.2, 0.5, 2, 4.0
    loss, _ = ContrastiveLoss(
        "bpso_cnpm_dcl", tau=tau, num_negatives=k, tau_plus=tau_plus, neg_weight=neg_weight,
        bpso_selector=_fixed_selector(selected),
    )(z1, z2)

    pos_exp = math.exp(1.0 / tau)
    ng_floor = k * math.exp(-1.0 / tau)
    expected = -math.log(pos_exp / (pos_exp + neg_weight * ng_floor))
    assert loss.item() == pytest.approx(expected, abs=1e-6, rel=1e-6)
