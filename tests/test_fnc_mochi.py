"""Unit, gradient, RNG-isolation, and checkpoint tests for E3 baselines (FNC, MoCHi)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cnpm.ssl.baselines_e3 import FNCConfig, MoCHiConfig, _detect_false_negatives, isolated_eval_rng
from cnpm.ssl.losses import SUPPORTED_METHODS, ContrastiveLoss, _build_candidate_indices
from cnpm.ssl.simclr import SimCLRResNet18
from cnpm.ssl.train import _load_checkpoint, _save_checkpoint, evaluate_labeled_fnr, set_seed
from experiments.level_b import load_config


def _unit_views(b: int = 8, d: int = 16, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    z1 = F.normalize(torch.randn(b, d, generator=g), dim=-1)
    z2 = F.normalize(z1 + 0.3 * torch.randn(b, d, generator=g), dim=-1)
    return z1, z2


# ---------------------------------------------------------------------------
# Configuration & Registration
# ---------------------------------------------------------------------------


def test_supported_methods_and_defaults() -> None:
    for m in ("simclr", "random_k", "topk", "dcl", "hcl", "fnc", "mochi",
              "bpso_cnpm", "bpso_cnpm_no_fn", "bpso_cnpm_no_repair"):
        assert m in SUPPORTED_METHODS

    fc = FNCConfig()
    assert fc.mode == "elimination"
    assert fc.agg == "support"
    assert fc.strategy == "combined"
    assert fc.fn_topk == 10
    assert fc.fn_threshold == 0.7

    mc = MoCHiConfig()
    assert mc.n_hard == 64
    assert mc.s == 64
    assert mc.s_prime == 32
    assert mc.beta_max == 0.5
    assert mc.warmup_epochs == 10


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        FNCConfig(mode="invalid")
    with pytest.raises(ValueError):
        FNCConfig(agg="invalid")
    with pytest.raises(ValueError):
        FNCConfig(strategy="invalid")
    with pytest.raises(ValueError):
        FNCConfig(fn_topk=-1)
    with pytest.raises(ValueError):
        FNCConfig(fn_threshold=1.5)
    with pytest.raises(ValueError):
        MoCHiConfig(n_hard=-1)
    with pytest.raises(ValueError):
        MoCHiConfig(s=-1)
    with pytest.raises(ValueError):
        MoCHiConfig(s_prime=-1)
    with pytest.raises(ValueError):
        MoCHiConfig(beta_max=0.0)
    with pytest.raises(ValueError):
        MoCHiConfig(beta_max=1.1)
    with pytest.raises(ValueError):
        MoCHiConfig(warmup_epochs=-1)


def test_e3_yaml_configs_load_cleanly() -> None:
    for name, epochs, warmup in (("cifar10", 100, 10), ("cifar100", 100, 10), ("stl10", 50, 5)):
        cfg = load_config(f"configs/level_b_e3_{name}.yaml")
        assert cfg["dataset"] == name
        assert cfg["epochs"] == epochs
        assert cfg["warmup_epochs"] == warmup
        assert cfg["tau"] == 0.2
        assert cfg["neg_weight"] == 1.0
        assert cfg["fnc_mode"] == "elimination"
        assert cfg["fnc_agg"] == "support"
        assert cfg["fnc_strategy"] == "combined"
        assert cfg["fnc_fn_topk"] == 10
        assert cfg["fnc_fn_threshold"] == 0.7
        assert cfg["mochi_n"] == 64
        assert cfg["mochi_s"] == 64
        assert cfg["mochi_s_prime"] == 32
        assert cfg["mochi_beta_max"] == 0.5
        assert cfg["mochi_warmup_epochs"] == warmup
        assert cfg["log_dir"] == "logs/e3"
        assert cfg["ckpt_dir"] == "checkpoints_e3"


# ---------------------------------------------------------------------------
# FNC Tests
# ---------------------------------------------------------------------------


def test_fnc_reduces_to_simclr_when_nothing_flagged() -> None:
    z1, z2 = _unit_views(b=12, d=32, seed=1)
    l_sim, _ = ContrastiveLoss("simclr", tau=0.2)(z1, z2)

    for mode in ("elimination", "attraction"):
        cfg_zero_k = FNCConfig(mode=mode, strategy="combined", fn_topk=0, fn_threshold=-1.0)
        l_k0, m_k0 = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_zero_k)(z1, z2)
        assert torch.allclose(l_sim, l_k0, atol=1e-5)
        assert m_k0["fnc_flagged_fraction"] == 0.0

        cfg_hi_t = FNCConfig(mode=mode, strategy="combined", fn_topk=10, fn_threshold=1.0)
        l_hi, m_hi = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_hi_t)(z1, z2)
        assert torch.allclose(l_sim, l_hi, atol=1e-5)
        assert m_hi["fnc_flagged_fraction"] == 0.0


def test_fnc_exact_fne_and_fna_equations() -> None:
    torch.manual_seed(3)
    tau = 0.2
    z1 = F.normalize(torch.tensor([
        [1.0, 0.0, 0.0],
        [0.95, 0.31, 0.0],  # very close to anchor 0 -> FN
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]), dim=-1)
    z2 = F.normalize(torch.tensor([
        [0.98, 0.2, 0.0],
        [0.92, 0.39, 0.0],
        [0.1, 0.99, 0.0],
        [0.0, 0.1, 0.99],
    ]), dim=-1)
    z = torch.cat([z1, z2], dim=0)
    pos_idx, neg_cands = _build_candidate_indices(z.shape[0], z.device)
    sim = z @ z.T

    # Reference FNE (Eq. 2) and FNA (Eq. 3, SupCon average log-prob)
    for mode in ("elimination", "attraction"):
        cfg = FNCConfig(mode=mode, agg="support", strategy="combined", fn_topk=2, fn_threshold=0.7)
        fn_mask = _detect_false_negatives(sim.detach(), pos_idx, neg_cands, cfg)
        assert bool(fn_mask.any()), "Expected at least one detected false negative"

        ref_losses = []
        for i in range(z.shape[0]):
            pos_logit = sim[i, pos_idx[i]] / tau
            neg_logits = sim[i, neg_cands[i]] / tau
            mask_i = fn_mask[i]
            if mode == "elimination":
                denom = torch.exp(pos_logit) + torch.exp(neg_logits[~mask_i]).sum()
                ref_losses.append(-torch.log(torch.exp(pos_logit) / denom))
            else:
                denom = torch.exp(pos_logit) + torch.exp(neg_logits).sum()
                terms = [torch.log(torch.exp(pos_logit) / denom)]
                for j in torch.nonzero(mask_i, as_tuple=False).squeeze(1):
                    terms.append(torch.log(torch.exp(neg_logits[j]) / denom))
                ref_losses.append(-torch.stack(terms).mean())

        ref_loss = torch.stack(ref_losses).mean()
        got_loss, _ = ContrastiveLoss("fnc", tau=tau, fnc_cfg=cfg)(z1, z2)
        assert torch.allclose(got_loss, ref_loss, atol=1e-5)


def test_fnc_excludes_self_and_pos_and_agg_support_semantics() -> None:
    # Construct anchor 0 and its counterpart pos(0) pointing in different directions:
    # neg 1 is orthogonal to anchor 0, but identical to pos(0).
    z1 = F.normalize(torch.tensor([
        [1.0, 0.0, 0.0],  # anchor 0
        [0.0, 1.0, 0.0],  # image 1: matches pos(0), orthogonal to anchor 0
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ]), dim=-1)
    z2 = F.normalize(torch.tensor([
        [0.0, 1.0, 0.0],  # pos(0): identical to image 1
        [0.0, 1.0, 0.0],  # pos(1)
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ]), dim=-1)
    z = torch.cat([z1, z2], dim=0)
    pos_idx, neg_cands = _build_candidate_indices(z.shape[0], z.device)
    # Self and pos are absent from neg_cands by construction
    for i in range(z.shape[0]):
        row = set(neg_cands[i].tolist())
        assert i not in row and int(pos_idx[i].item()) not in row

    sim = z @ z.T
    cfg_sup = FNCConfig(mode="elimination", agg="support", strategy="threshold", fn_threshold=0.9)
    mask_sup = _detect_false_negatives(sim, pos_idx, neg_cands, cfg_sup)
    # For anchor 0, image 1 (index 1 and 5) should be flagged via pos(0)
    cands_0 = neg_cands[0].tolist()
    assert bool(mask_sup[0, cands_0.index(1)].item())
    assert bool(mask_sup[0, cands_0.index(5)].item())

    # Under agg="mean", sim(anchor 0, image 1) = 0.0 and sim(pos(0), image 1) = 1.0 -> mean 0.5 < 0.9
    cfg_mean = FNCConfig(mode="elimination", agg="mean", strategy="threshold", fn_threshold=0.9)
    mask_mean = _detect_false_negatives(sim, pos_idx, neg_cands, cfg_mean)
    assert not bool(mask_mean[0, cands_0.index(1)].item())


def test_fnc_safety_gradients_labels_and_zero_rng() -> None:
    z1, z2 = _unit_views(b=8, d=16, seed=9)
    z1_g = z1.clone().requires_grad_(True)
    z2_g = z2.clone().requires_grad_(True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    # Even with threshold=-1.0 in elimination, at least 1 negative remains unmasked
    cfg_all = FNCConfig(mode="elimination", strategy="threshold", fn_threshold=-1.0)
    rng_before = torch.get_rng_state().clone()
    loss, metrics = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_all)(z1_g, z2_g, labels=labels)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)
    assert torch.isfinite(loss)
    assert metrics["fnc_precision"] is not None
    assert 0.0 <= float(metrics["fnc_precision"]) <= 1.0
    loss.backward()
    assert z1_g.grad is not None and torch.isfinite(z1_g.grad).all()
    assert z2_g.grad is not None and torch.isfinite(z2_g.grad).all()

    # Labels must never affect the loss value
    l_nolabel, m_nolabel = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_all)(z1, z2, labels=None)
    assert torch.allclose(loss.detach(), l_nolabel.detach(), atol=1e-7)
    assert m_nolabel["fnr_selected"] is None
    assert m_nolabel["fnc_precision"] is None

    # Unlabeled (-1) batch handled cleanly
    unlabeled = torch.full((8,), -1, dtype=torch.long)
    _, m_unl = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_all)(z1, z2, labels=unlabeled)
    assert m_unl["fnr_selected"] is None
    assert m_unl["fnc_precision"] is None

    # Attraction backward finite too
    z1_a = z1.clone().requires_grad_(True)
    z2_a = z2.clone().requires_grad_(True)
    cfg_att = FNCConfig(mode="attraction", strategy="topk", fn_topk=2)
    l_att, m_att = ContrastiveLoss("fnc", tau=0.2, fnc_cfg=cfg_att)(z1_a, z2_a, labels=labels)
    assert torch.isfinite(l_att) and m_att["fnc_num_flagged_mean"] == pytest.approx(2.0)
    l_att.backward()
    assert z1_a.grad is not None and torch.isfinite(z1_a.grad).all()
    assert z2_a.grad is not None and torch.isfinite(z2_a.grad).all()

    # neg_weight must not affect FNC
    l_nw, _ = ContrastiveLoss("fnc", tau=0.2, neg_weight=16.0, fnc_cfg=cfg_att)(z1, z2)
    assert torch.allclose(l_att.detach(), l_nw.detach(), atol=1e-7)


# ---------------------------------------------------------------------------
# MoCHi Tests
# ---------------------------------------------------------------------------


def test_mochi_warmup_and_zero_synthetic_reduce_to_simclr() -> None:
    z1, z2 = _unit_views(b=12, d=32, seed=2)
    l_sim, _ = ContrastiveLoss("simclr", tau=0.2)(z1, z2)

    cfg = MoCHiConfig(n_hard=8, s=8, s_prime=4, beta_max=0.5, warmup_epochs=5)
    crit = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)
    l_warm, m_warm = crit(z1, z2, epoch=5, total_epochs=20)
    assert torch.allclose(l_sim, l_warm, atol=1e-5)
    assert m_warm["mochi_active"] == 0.0
    assert m_warm["mochi_syn_hardness"] is None

    # Active after warmup
    l_act, m_act = crit(z1, z2, epoch=6, total_epochs=20)
    assert m_act["mochi_active"] == 1.0
    assert m_act["mochi_syn_hardness"] is not None
    assert float(m_act["mochi_syn_hardness"]) >= float(m_act["mean_hardness"])
    assert not torch.allclose(l_sim, l_act)

    # Zero synthetic negatives reduces to SimCLR even after warmup
    cfg_zero = MoCHiConfig(n_hard=8, s=0, s_prime=0, warmup_epochs=0)
    l_zero, m_zero = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg_zero)(z1, z2, epoch=1)
    assert torch.allclose(l_sim, l_zero, atol=1e-5)
    assert m_zero["mochi_active"] == 0.0

    # neg_weight must not affect MoCHi
    l_nw, _ = ContrastiveLoss("mochi", tau=0.2, neg_weight=16.0, mochi_cfg=cfg_zero)(z1, z2, epoch=1)
    assert torch.allclose(l_sim, l_nw, atol=1e-5)


def test_mochi_per_anchor_isolation_and_exact_formulas() -> None:
    # Construct two completely orthogonal clusters so anchor 0's hardest negatives
    # live in axis 0..1 while anchor 1's hardest negatives live in axis 2..3.
    # If the MocoAndMochi flat-index bug were present, anchor 1 would mix anchor 0's vectors.
    z1 = F.normalize(torch.tensor([
        [1.0, 0.0, 0.0, 0.0],   # 0 (cluster A)
        [0.0, 0.0, 1.0, 0.0],   # 1 (cluster B)
        [0.9, 0.4, 0.0, 0.0],   # 2 (cluster A)
        [0.0, 0.0, 0.9, 0.4],   # 3 (cluster B)
    ]), dim=-1)
    z2 = F.normalize(torch.tensor([
        [0.95, 0.3, 0.0, 0.0],  # 4 = pos(0), cluster A
        [0.0, 0.0, 0.95, 0.3],  # 5 = pos(1), cluster B
        [0.85, 0.5, 0.0, 0.0],  # 6 = pos(2), cluster A
        [0.0, 0.0, 0.85, 0.5],  # 7 = pos(3), cluster B
    ]), dim=-1)
    z = torch.cat([z1, z2], dim=0)
    pos_idx, neg_cands = _build_candidate_indices(z.shape[0], z.device)
    cfg = MoCHiConfig(n_hard=2, s=3, s_prime=2, beta_max=0.5, warmup_epochs=0)

    gen_got = torch.Generator().manual_seed(123)
    got_loss, got_m = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)(
        z1, z2, epoch=1, generator=gen_got
    )

    # Manual reference matching exact RNG draw order
    gen_ref = torch.Generator().manual_seed(123)
    two_b = z.shape[0]
    sim_det = z.detach() @ z.detach().T
    neg_sim = sim_det.gather(1, neg_cands)
    hard_pos = neg_sim.topk(2, dim=1).indices
    hard_idx = neg_cands.gather(1, hard_pos)

    idx_a = torch.randint(0, 2, (two_b, 3), generator=gen_ref)
    offset = torch.randint(1, 2, (two_b, 3), generator=gen_ref)
    idx_b = (idx_a + offset) % 2
    alpha = torch.rand((two_b, 3, 1), generator=gen_ref)
    syn_1 = F.normalize(
        alpha * z[hard_idx.gather(1, idx_a)] + (1.0 - alpha) * z[hard_idx.gather(1, idx_b)],
        dim=-1, eps=1e-12,
    )
    # Check per-anchor isolation: anchor 1's synthetic negatives must have zero energy in cluster A
    assert torch.allclose(syn_1[1, :, :2], torch.zeros(3, 2), atol=1e-6)
    assert torch.allclose(syn_1.norm(dim=-1), torch.ones(two_b, 3), atol=1e-5)

    idx_c = torch.randint(0, 2, (two_b, 2), generator=gen_ref)
    beta = torch.rand((two_b, 2, 1), generator=gen_ref) * 0.5
    syn_2 = F.normalize(
        beta * z.unsqueeze(1) + (1.0 - beta) * z[hard_idx.gather(1, idx_c)],
        dim=-1, eps=1e-12,
    )
    assert torch.allclose(syn_2[1, :, :2], torch.zeros(2, 2), atol=1e-6)
    assert torch.allclose(syn_2.norm(dim=-1), torch.ones(two_b, 2), atol=1e-5)

    syn_neg = torch.cat([syn_1, syn_2], dim=1)
    pos_logit = sim_det.gather(1, pos_idx.unsqueeze(1)) / 0.2
    real_neg = sim_det.gather(1, neg_cands) / 0.2
    syn_logits = torch.einsum("bd,bsd->bs", z, syn_neg) / 0.2
    ref_loss = F.cross_entropy(
        torch.cat([pos_logit, real_neg, syn_logits], dim=1),
        torch.zeros(two_b, dtype=torch.long),
    )
    assert torch.allclose(got_loss, ref_loss, atol=1e-5)
    assert got_m["mochi_active"] == 1.0


def test_mochi_antipodal_safety_small_batch_and_detached_grad() -> None:
    # Small batch B=4 (2B-2=6 < n_hard=64) clamps cleanly
    z1, z2 = _unit_views(b=4, d=8, seed=7)
    z1_g = z1.clone().requires_grad_(True)
    z2_g = z2.clone().requires_grad_(True)
    cfg = MoCHiConfig(n_hard=64, s=16, s_prime=8, beta_max=0.5, warmup_epochs=0)
    labels = torch.tensor([0, 0, 1, 1])
    loss, metrics = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)(
        z1_g, z2_g, labels=labels, epoch=1
    )
    assert torch.isfinite(loss)
    assert metrics["mochi_fn_frac_syn"] is not None
    assert 0.0 <= float(metrics["mochi_fn_frac_syn"]) <= 1.0
    loss.backward()
    assert z1_g.grad is not None and torch.isfinite(z1_g.grad).all()
    assert z2_g.grad is not None and torch.isfinite(z2_g.grad).all()

    # Exact antipodal pair safety (alpha=0.5 could cancel to 0 vector)
    v = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    loss_a, _ = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=MoCHiConfig(n_hard=2, s=8, s_prime=4, warmup_epochs=0))(v, v, epoch=1)
    assert torch.isfinite(loss_a)

    # Verify unlabeled (-1) returns None for label-based metrics
    unl = torch.full((4,), -1, dtype=torch.long)
    _, m_unl = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)(z1, z2, labels=unl, epoch=1)
    assert m_unl["fnr_selected"] is None
    assert m_unl["mochi_fn_frac_syn"] is None


# ---------------------------------------------------------------------------
# Reproducibility: Eval RNG Isolation & Checkpoint Resume
# ---------------------------------------------------------------------------


def test_eval_labeled_fnr_does_not_advance_global_rng() -> None:
    device = torch.device("cpu")
    model = SimCLRResNet18(proj_dim=128)
    cfg = MoCHiConfig(n_hard=4, s=8, s_prime=4, beta_max=0.5, warmup_epochs=0)
    criterion = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)
    criterion.train()

    # Tiny synthetic labeled two-view loader
    v1 = torch.randn(8, 3, 32, 32)
    v2 = torch.randn(8, 3, 32, 32)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    class _PairDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(y)

        def __getitem__(self, idx: int):
            return (v1[idx], v2[idx]), y[idx]

    loader = DataLoader(_PairDS(), batch_size=8, shuffle=False)

    # Reference random draw + MoCHi training loss WITHOUT running evaluation
    set_seed(42, deterministic=True)
    ref_draw = torch.rand(16)
    z1_t, z2_t = _unit_views(b=8, d=128, seed=11)
    ref_loss, _ = criterion(z1_t, z2_t, epoch=5, total_epochs=10)

    # Same seed WITH isolated evaluate_labeled_fnr interleaved before the training step
    set_seed(42, deterministic=True)
    with isolated_eval_rng(criterion):
        fnr_res = evaluate_labeled_fnr(model, criterion, loader, device, epoch=5, total_epochs=10)
    assert fnr_res["fnr_selected"] is not None
    assert criterion.training is True, "isolated_eval_rng must restore criterion.training"
    got_draw = torch.rand(16)
    got_loss, _ = criterion(z1_t, z2_t, epoch=5, total_epochs=10)

    assert torch.equal(ref_draw, got_draw), "evaluate_labeled_fnr mutated global RNG state!"
    assert torch.allclose(ref_loss, got_loss, atol=1e-7)

    # Direct criterion.eval() call without explicit generator must also leave global RNG intact
    rng_before = torch.get_rng_state().clone()
    criterion.eval()
    criterion(z1_t, z2_t, epoch=5, total_epochs=10)
    assert torch.equal(rng_before, torch.get_rng_state())


def test_mochi_checkpoint_save_and_resume_equivalence(tmp_path: Path) -> None:
    device = torch.device("cpu")
    set_seed(321, deterministic=True)
    cfg = MoCHiConfig(n_hard=4, s=8, s_prime=4, beta_max=0.5, warmup_epochs=1)
    crit = ContrastiveLoss("mochi", tau=0.2, mochi_cfg=cfg)

    m1 = SimCLRResNet18(proj_dim=128)
    o1 = torch.optim.SGD(m1.parameters(), lr=0.06, momentum=0.9)
    s1 = torch.optim.lr_scheduler.CosineAnnealingLR(o1, T_max=4)
    sc1 = torch.amp.GradScaler("cuda", enabled=False)

    losses_straight = []
    ckpt_path = tmp_path / "mochi_ckpt.pt"
    for ep in range(1, 5):
        x1 = torch.randn(8, 3, 32, 32)
        x2 = torch.randn(8, 3, 32, 32)
        o1.zero_grad(set_to_none=True)
        loss, _ = crit(m1(x1), m1(x2), epoch=ep, total_epochs=4)
        loss.backward()
        o1.step()
        s1.step()
        losses_straight.append(float(loss.item()))
        if ep == 2:
            _save_checkpoint(ckpt_path, ep, m1, o1, s1, sc1)

    m2 = SimCLRResNet18(proj_dim=128)
    o2 = torch.optim.SGD(m2.parameters(), lr=0.06, momentum=0.9)
    s2 = torch.optim.lr_scheduler.CosineAnnealingLR(o2, T_max=4)
    sc2 = torch.amp.GradScaler("cuda", enabled=False)
    loaded_ep = _load_checkpoint(ckpt_path, m2, o2, s2, sc2, device)
    assert loaded_ep == 2

    losses_resumed = []
    for ep in range(3, 5):
        x1 = torch.randn(8, 3, 32, 32)
        x2 = torch.randn(8, 3, 32, 32)
        o2.zero_grad(set_to_none=True)
        loss, _ = crit(m2(x1), m2(x2), epoch=ep, total_epochs=4)
        loss.backward()
        o2.step()
        s2.step()
        losses_resumed.append(float(loss.item()))

    assert abs(losses_straight[2] - losses_resumed[0]) < 1e-6
    assert abs(losses_straight[3] - losses_resumed[1]) < 1e-6
