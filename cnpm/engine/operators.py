"""Vectorized binary-particle operators for the BPSO-CNPM engine.

The operators are device-agnostic and take all randomness from an explicit
``torch.Generator`` so runs are reproducible.
"""

from __future__ import annotations

import math

import torch


def _uniform(
    shape: tuple[int, ...],
    generator: torch.Generator,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Draw U(0, 1) on the generator's device and move it to ``device``."""
    sample = torch.rand(shape, generator=generator, device=generator.device, dtype=dtype)
    return sample.to(device)


@torch.no_grad()
def transfer(v: torch.Tensor) -> torch.Tensor:
    """Map velocities to flipping probabilities with a logistic sigmoid.

    Args:
        v: Velocity tensor of arbitrary shape.

    Returns:
        Tensor with ``1 / (1 + exp(-v))`` elementwise.
    """
    return torch.sigmoid(v)


@torch.no_grad()
def repair(
    scores: torch.Tensor,
    mask: torch.BoolTensor,
    K: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Repair particles to exactly ``K`` one-bits on allowed positions.

    Args:
        scores: Per-position selection scores of shape ``(A, M, P)``.
        mask: Forbidden positions of shape ``(A, P)`` (broadcast over particles).
        K: Required number of selected positions per particle.
        generator: Torch RNG used for tie-breaking noise.

    Returns:
        Float 0/1 tensor of shape ``(A, M, P)`` with exactly ``K`` ones per
        particle and zeros at every masked position.

    Raises:
        ValueError: If ``K`` is out of range or some row has fewer than ``K``
            allowed candidates.
    """
    p = scores.shape[-1]
    if K < 0 or K > p:
        raise ValueError(f"K must be in [0, {p}], got {K}.")
    allowed = (~mask).sum(dim=-1)
    if K > int(allowed.min().item()):
        raise ValueError("At least one anchor has fewer than K allowed candidates.")

    noise = _uniform(scores.shape, generator, scores.device, scores.dtype)
    ranked = scores + 1e-6 * noise
    ranked = ranked.masked_fill(mask.unsqueeze(1), float("-inf"))

    selected = torch.topk(ranked, K, dim=-1).indices
    x = torch.zeros_like(scores)
    x.scatter_(-1, selected, 1.0)
    return x


def inertia(it: int, num_iters: int, w_max: float, w_min: float) -> float:
    """Return the linearly decreasing BPSO inertia weight.

    Args:
        it: Current iteration index.
        num_iters: Total number of iterations.
        w_max: Initial inertia weight.
        w_min: Final inertia weight.

    Returns:
        ``w_max - (w_max - w_min) * it / num_iters``.
    """
    return float(w_max - (w_max - w_min) * it / num_iters)


@torch.no_grad()
def update_velocity(
    V: torch.Tensor,
    X: torch.Tensor,
    pbest: torch.Tensor,
    gbest: torch.Tensor,
    w: float,
    c1: float,
    c2: float,
    v_max: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply one BPSO velocity update and clamp it to ``[-v_max, v_max]``.

    Args:
        V: Current velocities of shape ``(A, M, P)``.
        X: Current particles of shape ``(A, M, P)``.
        pbest: Personal bests of shape ``(A, M, P)``.
        gbest: Global bests of shape ``(A, P)``, broadcast over particles.
        w: Inertia weight.
        c1: Cognitive coefficient.
        c2: Social coefficient.
        v_max: Velocity magnitude bound.
        generator: Torch RNG used for the two uniform factors.

    Returns:
        Updated velocities of shape ``(A, M, P)``.
    """
    r1 = _uniform(V.shape, generator, V.device, V.dtype)
    r2 = _uniform(V.shape, generator, V.device, V.dtype)
    gbest_b = gbest.unsqueeze(1)

    v_new = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest_b - X)
    return torch.clamp(v_new, min=-v_max, max=v_max)


@torch.no_grad()
def greedy_window_seed(
    S: torch.Tensor,
    wdist: torch.Tensor,
    mask: torch.BoolTensor,
    K: int,
) -> torch.Tensor:
    """Build one deterministic seed particle per anchor.

    Selects the ``K`` allowed candidates with the smallest window distance,
    breaking ties by the larger anchor similarity.

    Args:
        S: Anchor-candidate similarities of shape ``(A, P)``.
        wdist: Curriculum window distances of shape ``(A, P)``.
        mask: Forbidden positions of shape ``(A, P)``.
        K: Number of selected positions per particle.

    Returns:
        Float 0/1 tensor of shape ``(A, P)`` with exactly ``K`` ones.

    Raises:
        ValueError: If ``K`` is out of range or some row has fewer than ``K``
            allowed candidates.
    """
    p = S.shape[1]
    if K < 0 or K > p:
        raise ValueError(f"K must be in [0, {p}], got {K}.")
    allowed = (~mask).sum(dim=-1)
    if K > int(allowed.min().item()):
        raise ValueError("At least one anchor has fewer than K allowed candidates.")

    # Lexicographic order: ascending window distance, ties by descending S.
    order_s = torch.argsort(-S, dim=1, stable=True)
    wdist_ordered_by_s = torch.gather(wdist, 1, order_s)
    order_w = torch.argsort(wdist_ordered_by_s, dim=1, stable=True)
    order = torch.gather(order_s, 1, order_w)

    mask_ordered = torch.gather(mask, 1, order)
    allowed_ordered = ~mask_ordered
    allowed_rank = torch.cumsum(allowed_ordered.to(torch.long), dim=1)
    pick = allowed_ordered & (allowed_rank <= K)

    x = torch.zeros_like(S)
    x.scatter_(1, order, pick.to(S.dtype))
    return x


@torch.no_grad()
def swap_mutation(
    X: torch.Tensor,
    f: torch.Tensor,
    mask: torch.BoolTensor,
    frac: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Swap one selected bit for one allowed unselected bit in the worst particles.

    Args:
        X: Binary particles of shape ``(A, M, P)``.
        f: Fitness values of shape ``(A, M)``, higher is worse.
        mask: Forbidden positions of shape ``(A, P)``.
        frac: Fraction of the worst particles to mutate per anchor.
        generator: Torch RNG used for position selection.

    Returns:
        A new float 0/1 tensor of shape ``(A, M, P)`` with the same one-count
        per particle, zeros on masked positions, and unchanged non-selected
        particles.
    """
    a, m, _ = X.shape
    n_sel = min(m, max(0, math.ceil(frac * m)))
    if n_sel == 0:
        return X.clone()

    worst = torch.topk(f, n_sel, dim=1).indices
    selected = torch.zeros((a, m), dtype=torch.bool, device=X.device)
    selected.scatter_(1, worst, True)

    valid_one = X > 0.5
    valid_zero = (X < 0.5) & (~mask.unsqueeze(1))
    do_swap = selected & valid_one.any(dim=-1) & valid_zero.any(dim=-1)

    u_one = _uniform(X.shape, generator, X.device, X.dtype)
    u_zero = _uniform(X.shape, generator, X.device, X.dtype)
    pos_one = (u_one * valid_one.to(X.dtype)).argmax(dim=-1)
    pos_zero = (u_zero * valid_zero.to(X.dtype)).argmax(dim=-1)

    idx_one = pos_one.unsqueeze(-1)
    idx_zero = pos_zero.unsqueeze(-1)
    one_old = torch.gather(X, -1, idx_one)
    zero_old = torch.gather(X, -1, idx_zero)

    swap = do_swap.unsqueeze(-1)
    one_new = torch.where(swap, torch.zeros_like(one_old), one_old)
    zero_new = torch.where(swap, torch.ones_like(zero_old), zero_old)

    out = X.clone()
    out.scatter_(-1, idx_one, one_new)
    out.scatter_(-1, idx_zero, zero_new)
    return out


@torch.no_grad()
def abc_swap(
    X: torch.Tensor,
    partner: torch.Tensor,
    gram: torch.Tensor,
    mask: torch.BoolTensor,
    generator: torch.Generator,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Propose one Artificial Bee Colony 1-swap neighbor per food source.

    Redundant negatives are more likely to leave. The entering candidate comes
    from the partner source when it offers one, otherwise from the whole pool.

    Args:
        X: Binary food sources of shape ``(A, M, P)``.
        partner: Partner food sources of shape ``(A, M, P)``.
        gram: Candidate similarities of shape ``(A, P, P)``.
        mask: Forbidden positions of shape ``(A, P)``.
        generator: Torch RNG used for sampling.
        temperature: Softmax temperature of the redundancy preference.

    Returns:
        Neighbors of shape ``(A, M, P)`` with unchanged cardinality.
    """
    selected = X > 0.5
    open_slots = ~selected & ~mask.unsqueeze(1)
    offered = open_slots & (partner > 0.5)
    entering = torch.where(offered.any(dim=-1, keepdim=True), offered, open_slots)

    k = X.sum(dim=-1, keepdim=True).clamp(min=2.0)
    diagonal = torch.diagonal(gram, dim1=-2, dim2=-1).unsqueeze(1)
    redundancy = (torch.matmul(X, gram) - diagonal) / (k - 1.0)

    u = _uniform(X.shape, generator, X.device, X.dtype).clamp(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    leave = (redundancy / temperature + gumbel).masked_fill(~selected, float("-inf")).argmax(-1, keepdim=True)
    v = _uniform(X.shape, generator, X.device, X.dtype)
    enter = v.masked_fill(~entering, -1.0).argmax(-1, keepdim=True)

    swapped = X.scatter(-1, leave, 0.0).scatter(-1, enter, 1.0)
    possible = selected.any(-1, keepdim=True) & entering.any(-1, keepdim=True)
    return torch.where(possible, swapped, X)
