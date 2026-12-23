"""Additional Level B contrastive baselines for E3: FNC and in-batch MoCHi.

Both methods are implemented as standalone, additive modules so existing
methods (SimCLR, DCL, HCL, Random-K, Top-K, BPSO-CNPM) remain untouched.

References:
    - FNC: Huynh et al., "Boosting Contrastive Self-Supervised Learning with
      False Negative Cancellation", WACV 2022.
      Official TensorFlow implementation: https://github.com/google-research/fnc
    - MoCHi: Kalantidis et al., "Hard Negative Mixing for Contrastive Learning",
      NeurIPS 2020.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FNC_MODES = ("elimination", "attraction")
FNC_STRATEGIES = ("topk", "threshold", "combined")
FNC_AGGS = ("support", "mean", "max")


@dataclass(frozen=True)
class FNCConfig:
    """Configuration for the two-view in-batch adaptation of FNC.

    Adaptation note:
        The original FNC paper uses a multi-view support set (support_size=8)
        and, in its best configuration, a momentum encoder memory bank.
        Our fair Level B SimCLR setup uses only two augmented views per image
        and no momentum encoder, so the counterpart view z_{pos(i)} serves as
        the single available support view (agg="support").

        The screening defaults (strategy="combined", fn_topk=10,
        fn_threshold=0.7) match the original paper's reference values
        (Section 4.2 / google-research/fnc/run.py). Note that at batch size
        B=256 (510 candidate negatives per anchor), expected same-class views
        are ~5 on CIFAR-100 and ~51 on CIFAR-10/STL-10; the cosine threshold
        fn_threshold=0.7 limits false-positive cancellation when fewer true
        false negatives exist.
    """

    mode: str = "elimination"   # "elimination" (FNE, Eq. 2) or "attraction" (FNA, Eq. 3)
    agg: str = "support"        # "support" (counterpart view), "mean", or "max"
    strategy: str = "combined"  # "topk", "threshold", or "combined" (topk & > threshold)
    fn_topk: int = 10           # paper reference value
    fn_threshold: float = 0.7   # paper reference value

    def __post_init__(self) -> None:
        if self.mode.lower() not in FNC_MODES:
            raise ValueError(f"Unsupported FNC mode '{self.mode}'. Expected one of {FNC_MODES}.")
        if self.agg.lower() not in FNC_AGGS:
            raise ValueError(f"Unsupported FNC agg '{self.agg}'. Expected one of {FNC_AGGS}.")
        if self.strategy.lower() not in FNC_STRATEGIES:
            raise ValueError(
                f"Unsupported FNC strategy '{self.strategy}'. Expected one of {FNC_STRATEGIES}."
            )
        if not isinstance(self.fn_topk, int) or isinstance(self.fn_topk, bool) or self.fn_topk < 0:
            raise ValueError("fn_topk must be a non-negative integer.")
        if not (-1.0 <= float(self.fn_threshold) <= 1.0):
            raise ValueError("fn_threshold must lie in [-1.0, 1.0].")


@dataclass(frozen=True)
class MoCHiConfig:
    """Configuration for the in-batch SimCLR adaptation of MoCHi.

    Adaptation note:
        The original MoCHi paper builds on MoCo-v2 with a detached momentum
        encoder queue of size K=16k/65k and settings such as (N, s, s') =
        (1024, 1024, 128) or (1024, 256, 512). Because our fair Level B setup
        is queue-free SimCLR at B=256 (510 in-batch negatives per anchor),
        (N, s, s') are adapted to (64, 64, 32) with beta_max=0.5.

        Synthetic vectors are constructed from detached embeddings (matching
        MoCo's detached queue and preventing Type-2 self-repulsion gradients on
        the anchor). Per-anchor gather is used so each anchor mixes only from
        its own top-N hardest negatives.
    """

    n_hard: int = 64          # N: number of hardest in-batch negatives per anchor
    s: int = 64               # s: Type-1 synthetic negatives (hard-neg x hard-neg)
    s_prime: int = 32         # s': Type-2 synthetic negatives (query x hard-neg)
    beta_max: float = 0.5     # beta ~ U(0, beta_max); paper constrains beta < 0.5
    warmup_epochs: int = 10   # epochs before enabling synthetic negative mixing

    def __post_init__(self) -> None:
        for name, val in (
            ("n_hard", self.n_hard),
            ("s", self.s),
            ("s_prime", self.s_prime),
            ("warmup_epochs", self.warmup_epochs),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if not (0.0 < float(self.beta_max) <= 1.0):
            raise ValueError("beta_max must lie in (0.0, 1.0].")


@contextmanager
def isolated_eval_rng(criterion: nn.Module) -> Iterator[None]:
    """Run evaluation without mutating global torch RNG or leaving criterion in eval mode.

    Saves/restores CPU and CUDA PyTorch RNG states (guarding against both
    criterion sampling and DataLoader.__iter__ worker-seed draws) and switches
    ``criterion`` to eval mode so MoCHi uses its isolated local generator.
    """
    was_training = criterion.training
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    criterion.eval()
    try:
        yield
    finally:
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        if was_training:
            criterion.train()


@torch.no_grad()
def _default_train_generator(device: torch.device) -> torch.Generator:
    """Return PyTorch's default generator for the given tensor device."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return torch.cuda.default_generators[idx]
    return torch.default_generator


@torch.no_grad()
def _detect_false_negatives(
    sim_det: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_candidates: torch.Tensor,
    cfg: FNCConfig,
) -> torch.Tensor:
    """Screen candidate negatives (2B, 2B-2) for likely false negatives.

    Self and positive indices are already excluded by ``neg_candidates`` before
    any scoring or top-k/threshold screening happens.
    """
    agg = cfg.agg.lower()
    strategy = cfg.strategy.lower()
    mode = cfg.mode.lower()

    support_sim = sim_det[pos_idx].gather(1, neg_candidates)  # (2B, N)
    if agg == "support":
        scores = support_sim
    elif agg == "mean":
        anchor_sim = sim_det.gather(1, neg_candidates)
        scores = 0.5 * (anchor_sim + support_sim)
    else:  # max
        anchor_sim = sim_det.gather(1, neg_candidates)
        scores = torch.maximum(anchor_sim, support_sim)

    two_b, n_neg = scores.shape
    fn_mask = torch.zeros((two_b, n_neg), dtype=torch.bool, device=scores.device)

    if strategy in ("topk", "combined"):
        k_eff = min(cfg.fn_topk, max(0, n_neg - 1))
        if k_eff > 0:
            topk_idx = scores.topk(k_eff, dim=1).indices
            fn_mask.scatter_(1, topk_idx, True)

    if strategy == "threshold":
        fn_mask = scores > cfg.fn_threshold
    elif strategy == "combined":
        fn_mask = fn_mask & (scores > cfg.fn_threshold)

    # In elimination mode, guarantee at least one unmasked negative per anchor
    # so the contrastive denominator never collapses to the positive alone.
    if mode == "elimination":
        all_masked = fn_mask.all(dim=1)
        if bool(all_masked.any()):
            row_idx = torch.nonzero(all_masked, as_tuple=False).squeeze(1)
            least_sim = scores[all_masked].argmin(dim=1)
            fn_mask[row_idx, least_sim] = False

    return fn_mask


def fnc_loss(
    z: torch.Tensor,
    z_det: torch.Tensor,
    sim_det: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_candidates: torch.Tensor,
    tau: float,
    cfg: FNCConfig,
    labels: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Optional[float]]]:
    """Compute two-view in-batch FNC loss (FNE Eq. 2 or FNA Eq. 3) in float32.

    Args:
        z: Float32 l2-normalized embeddings (2B, d) requiring gradients.
        z_det: Detached copy of z (unused directly; kept for API symmetry).
        sim_det: Detached cosine similarity matrix (2B, 2B).
        pos_idx: Positive view indices (2B,).
        neg_candidates: Valid negative indices (2B, 2B-2), excluding self & pos.
        tau: InfoNCE temperature.
        cfg: FNCConfig hyperparameters.
        labels: Optional class labels (B,) for logging FNR/precision only.
    """
    del z_det  # Screening uses sim_det; labels are never used in the loss.
    mode = cfg.mode.lower()
    fn_mask = _detect_false_negatives(sim_det, pos_idx, neg_candidates, cfg)

    sim = torch.matmul(z, z.T)
    pos_logit = sim.gather(1, pos_idx.unsqueeze(1)) / tau  # (2B, 1)
    neg_logits = sim.gather(1, neg_candidates) / tau  # (2B, N)

    if mode == "elimination":
        # Eq. (2): exclude detected false negatives from denominator.
        masked_neg_logits = neg_logits.masked_fill(fn_mask, float("-inf"))
        logits = torch.cat([pos_logit, masked_neg_logits], dim=1)
        targets = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        loss = F.cross_entropy(logits, targets)
        active_neg_mask = ~fn_mask
    else:
        # Eq. (3): SupCon-style average of log-probabilities over {pos} U F_i,
        # matching google-research/fnc/objective.py. Multiply by float mask so
        # masked entries contribute exact zeros without NaN.
        log_denom = torch.logsumexp(torch.cat([pos_logit, neg_logits], dim=1), dim=1)
        fn_mask_f = fn_mask.to(z.dtype)
        fn_count = fn_mask_f.sum(dim=1)
        fn_logit_sum = (neg_logits * fn_mask_f).sum(dim=1)
        log_numer_avg = (pos_logit.squeeze(1) + fn_logit_sum) / (1.0 + fn_count)
        loss = (log_denom - log_numer_avg).mean()
        active_neg_mask = torch.ones_like(fn_mask)

    with torch.no_grad():
        neg_sim_det = sim_det.gather(1, neg_candidates)
        if bool(active_neg_mask.any()):
            mean_hardness = float(neg_sim_det[active_neg_mask].mean().item())
        else:
            mean_hardness = float(neg_sim_det.mean().item())

        flagged_count = int(fn_mask.sum().item())
        flagged_fraction = float(fn_mask.float().mean().item())
        num_flagged_mean = float(fn_mask.float().sum(dim=1).mean().item())

        fnr: Optional[float] = None
        precision: Optional[float] = None
        if labels is not None and labels.numel() > 0 and bool((labels >= 0).all()):
            labels_2b = torch.cat([labels, labels], dim=0).to(neg_candidates.device)
            same_class = labels_2b[neg_candidates] == labels_2b.unsqueeze(1)
            if bool(active_neg_mask.any()):
                fnr = float(same_class[active_neg_mask].float().mean().item())
            if flagged_count > 0:
                precision = float(same_class[fn_mask].float().mean().item())

    return loss, {
        "mean_hardness": mean_hardness,
        "fnr_selected": fnr,
        "fnc_flagged_fraction": flagged_fraction,
        "fnc_num_flagged_mean": num_flagged_mean,
        "fnc_precision": precision,
    }


def mochi_loss(
    z: torch.Tensor,
    z_det: torch.Tensor,
    sim_det: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_candidates: torch.Tensor,
    tau: float,
    epoch: int,
    cfg: MoCHiConfig,
    labels: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    training: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Optional[float]]]:
    """Compute in-batch MoCHi hard negative mixing loss in float32.

    Args:
        z: Float32 l2-normalized embeddings (2B, d) requiring gradients.
        z_det: Detached copy of z used to construct synthetic hard negatives.
        sim_det: Detached cosine similarity matrix (2B, 2B).
        pos_idx: Positive view indices (2B,).
        neg_candidates: Valid negative indices (2B, 2B-2), excluding self & pos.
        tau: InfoNCE temperature.
        epoch: Current 1-based training epoch (used for warmup gating).
        cfg: MoCHiConfig hyperparameters.
        labels: Optional class labels (B,) for logging FNR diagnostics only.
        generator: Optional explicit torch.Generator for reproducible sampling.
            If None and ``training=True``, uses PyTorch's default generator
            (saved in training checkpoints). If None and ``training=False``,
            uses a fresh local deterministic generator so evaluation never
            advances the global training RNG state.
        training: Whether the criterion is in training mode.
    """
    two_b = z.shape[0]
    n_neg = neg_candidates.shape[1]

    sim = torch.matmul(z, z.T)
    pos_logit = sim.gather(1, pos_idx.unsqueeze(1)) / tau  # (2B, 1)
    real_neg_logits = sim.gather(1, neg_candidates) / tau  # (2B, N)

    with torch.no_grad():
        neg_sim_det = sim_det.gather(1, neg_candidates)
        mean_hardness = float(neg_sim_det.mean().item())
        fnr: Optional[float] = None
        has_labels = labels is not None and labels.numel() > 0 and bool((labels >= 0).all())
        if has_labels:
            labels_2b = torch.cat([labels, labels], dim=0).to(neg_candidates.device)
            same_class_real = labels_2b[neg_candidates] == labels_2b.unsqueeze(1)
            fnr = float(same_class_real.float().mean().item())

    use_mixing = (
        epoch > cfg.warmup_epochs
        and cfg.n_hard > 0
        and (cfg.s > 0 or cfg.s_prime > 0)
    )
    if not use_mixing:
        logits = torch.cat([pos_logit, real_neg_logits], dim=1)
        targets = torch.zeros(two_b, dtype=torch.long, device=z.device)
        loss = F.cross_entropy(logits, targets)
        return loss, {
            "mean_hardness": mean_hardness,
            "fnr_selected": fnr,
            "mochi_active": 0.0,
            "mochi_syn_hardness": None,
            "mochi_fn_frac_syn": None,
        }

    if generator is not None:
        gen = generator
    elif training:
        gen = _default_train_generator(z.device)
    else:
        # Isolated local generator guarantees eval never mutates global RNG.
        gen = torch.Generator(device=z.device)
        gen.manual_seed(0)

    n_hard = min(cfg.n_hard, n_neg)
    gen_dev = gen.device
    syn_chunks = []
    syn_fn_flags = []

    with torch.no_grad():
        # Per-anchor top-N hardest in-batch negatives (2B, n_hard)
        hard_pos = neg_sim_det.topk(n_hard, dim=1).indices
        hard_idx = neg_candidates.gather(1, hard_pos)  # indices in [0, 2B)

        # Type 1: h_k = normalize(alpha * n_a + (1 - alpha) * n_b), alpha ~ U(0, 1)
        if cfg.s > 0:
            idx_a = torch.randint(0, n_hard, (two_b, cfg.s), generator=gen, device=gen_dev).to(z.device)
            if n_hard >= 2:
                offset = torch.randint(1, n_hard, (two_b, cfg.s), generator=gen, device=gen_dev).to(z.device)
                idx_b = (idx_a + offset) % n_hard
            else:
                idx_b = idx_a
            global_a = hard_idx.gather(1, idx_a)  # (2B, s)
            global_b = hard_idx.gather(1, idx_b)  # (2B, s)
            alpha = torch.rand(
                (two_b, cfg.s, 1), generator=gen, device=gen_dev, dtype=z_det.dtype
            ).to(z.device)
            mixed_1 = alpha * z_det[global_a] + (1.0 - alpha) * z_det[global_b]
            syn_1 = F.normalize(mixed_1, dim=-1, eps=1e-12)
            syn_chunks.append(syn_1)
            if has_labels:
                anchor_y = labels_2b.unsqueeze(1)
                syn_fn_flags.append((labels_2b[global_a] == anchor_y) | (labels_2b[global_b] == anchor_y))

        # Type 2: h'_l = normalize(beta * q + (1 - beta) * n_c), beta ~ U(0, beta_max)
        if cfg.s_prime > 0:
            idx_c = torch.randint(
                0, n_hard, (two_b, cfg.s_prime), generator=gen, device=gen_dev
            ).to(z.device)
            global_c = hard_idx.gather(1, idx_c)  # (2B, s')
            beta = (
                torch.rand(
                    (two_b, cfg.s_prime, 1), generator=gen, device=gen_dev, dtype=z_det.dtype
                ).to(z.device)
                * cfg.beta_max
            )
            mixed_2 = beta * z_det.unsqueeze(1) + (1.0 - beta) * z_det[global_c]
            syn_2 = F.normalize(mixed_2, dim=-1, eps=1e-12)
            syn_chunks.append(syn_2)
            if has_labels:
                anchor_y = labels_2b.unsqueeze(1)
                syn_fn_flags.append(labels_2b[global_c] == anchor_y)

        # Explicitly detached: gradients flow only through the anchor z and real negatives.
        syn_neg = torch.cat(syn_chunks, dim=1).detach()  # (2B, s + s', d)
        syn_hardness = float((z_det.unsqueeze(1) * syn_neg).sum(dim=-1).mean().item())
        fn_frac_syn = (
            float(torch.cat(syn_fn_flags, dim=1).float().mean().item())
            if has_labels and syn_fn_flags
            else None
        )

    syn_logits = torch.einsum("bd,bsd->bs", z, syn_neg) / tau  # (2B, s + s')
    logits = torch.cat([pos_logit, real_neg_logits, syn_logits], dim=1)
    targets = torch.zeros(two_b, dtype=torch.long, device=z.device)
    loss = F.cross_entropy(logits, targets)

    return loss, {
        "mean_hardness": mean_hardness,
        "fnr_selected": fnr,
        "mochi_active": 1.0,
        "mochi_syn_hardness": syn_hardness,
        "mochi_fn_frac_syn": fn_frac_syn,
    }
