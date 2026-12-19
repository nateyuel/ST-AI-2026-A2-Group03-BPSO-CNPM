"""Fitness construction and candidate-pool utilities for the BPSO-CNPM engine.

Everything here is vectorized over anchors, particles, and candidates and is
device-agnostic.  Class labels are intentionally never used.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


@torch.no_grad()
def build_strided_pools(
    two_b: int,
    pool_size: int,
    generator: torch.Generator,
    device: torch.device | str,
) -> torch.LongTensor:
    """Build one strided candidate pool per anchor.

    Args:
        two_b: Number of anchors ``A = 2B`` (must be even).
        pool_size: Number of candidates ``P`` selected per anchor.
        generator: Torch RNG used to draw the shared stride offset.
        device: Device on which to allocate the returned tensor.

    Returns:
        LongTensor of shape ``(A, P)`` whose rows contain distinct indices,
        never the anchor itself nor its positive ``(a + B) % A``.

    Raises:
        ValueError: If ``two_b`` is odd, ``pool_size`` is non-positive, or
            fewer than ``P`` valid candidates are available.
    """
    a = int(two_b)
    p = int(pool_size)
    if a % 2 != 0:
        raise ValueError(f"two_b must be even, got {two_b}.")
    if p <= 0:
        raise ValueError(f"pool_size must be positive, got {pool_size}.")
    num_valid = a - 2
    if num_valid < p:
        raise ValueError(
            f"Cannot build pools of size {p} from {num_valid} valid candidates."
        )

    dev = torch.device(device)
    b = a // 2
    stride = num_valid // p
    # Draw on the generator's own device so CPU and CUDA generators both work.
    offset = int(
        torch.randint(0, num_valid, (1,), generator=generator, device=generator.device).item()
    )
    positions = (offset % stride) + torch.arange(p, device=dev) * stride

    idx = torch.arange(a, device=dev)
    pos = (idx + b) % a
    lo = torch.minimum(idx, pos)
    hi = torch.maximum(idx, pos)

    # Map ranks in the ordered valid list (all indices except lo/hi) back to
    # original indices by skipping the two excluded entries.
    positions = positions.unsqueeze(0)
    shifted = positions + (positions >= lo.unsqueeze(1)).long()
    pool_idx = shifted + (shifted >= hi.unsqueeze(1)).long()
    return pool_idx


@torch.no_grad()
def build_distinct_pools(
    two_b: int,
    pool_size: int,
    generator: torch.Generator,
    device: torch.device | str,
) -> torch.LongTensor:
    """Draw P different images per anchor, then one random view of each.

    Args:
        two_b: Number of anchors ``A = 2B`` (must be even).
        pool_size: Number of candidates ``P``, at most ``B - 1``.
        generator: Torch RNG used for the images and views.
        device: Device on which to return the tensor.

    Returns:
        LongTensor of shape ``(A, P)`` that never holds the anchor's own image.
    """
    a, p = int(two_b), int(pool_size)
    if a % 2 != 0:
        raise ValueError(f"two_b must be even, got {two_b}.")
    b = a // 2
    if not 1 <= p <= b - 1:
        raise ValueError(f"Distinct pools need 1 <= P <= B - 1 = {b - 1}, got {p}.")

    gen_dev = generator.device
    scores = torch.rand((a, b), generator=generator, device=gen_dev)
    rows = torch.arange(a, device=gen_dev)
    scores[rows, rows % b] = -1.0
    images = scores.topk(p, dim=1).indices
    views = torch.randint(0, 2, (a, p), generator=generator, device=gen_dev)
    return (images + b * views).to(device)


@torch.no_grad()
def gather_pool(z: torch.Tensor, pool_idx: torch.LongTensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather pool candidates and compute anchor-candidate cosine similarities.

    Args:
        z: l2-normalized embeddings of shape ``(A, d)``.
        pool_idx: Candidate indices of shape ``(A, P)``.

    Returns:
        ``S`` of shape ``(A, P)`` with ``S[a, p] = z[a] . z[pool_idx[a, p]]``
        and ``Zc`` of shape ``(A, P, d)`` with the candidate embeddings.
    """
    zc = z[pool_idx]
    s = torch.einsum("ad,apd->ap", z, zc)
    return s, zc


@torch.no_grad()
def collision_scores(
    z: torch.Tensor, pool_idx: torch.LongTensor, knn_k: int,
    anchor_idx: torch.LongTensor | None = None,
) -> torch.Tensor:
    """Compute shared-nearest-neighbor collision scores inside each local set.

    The neighborhood graph is restricted to ``Q_a = {a} U pool(a)`` (size
    ``P + 1``), so no ``A x A`` matrix is formed.

    Args:
        z: l2-normalized embeddings of shape ``(A, d)``.
        pool_idx: Candidate indices of shape ``(A, P)``.
        knn_k: Number of nearest neighbors retained per point.
        anchor_idx: Optional global anchor indices for a subset of rows.

    Returns:
        Tensor of shape ``(A, P)`` with values in ``[0, 1]``, where entry
        ``(a, p)`` is the fraction of the anchor's kNN shared by candidate p.
    """
    a, p = pool_idx.shape
    if not 1 <= knn_k <= p:
        raise ValueError(f"knn_k must be in [1, {p}], got {knn_k}.")

    anchors = z if anchor_idx is None else z[anchor_idx]
    if anchors.shape[0] != a:
        raise ValueError("Provide one anchor index per candidate pool row.")
    q = torch.cat([anchors.unsqueeze(1), z[pool_idx]], dim=1)
    gram = torch.matmul(q, q.transpose(1, 2))

    diag = torch.arange(p + 1, device=z.device)
    gram[:, diag, diag] = float("-inf")

    knn = torch.topk(gram, knn_k, dim=-1).indices
    membership = torch.zeros((a, p + 1, p + 1), dtype=torch.bool, device=z.device)
    membership.scatter_(2, knn, True)

    anchor_nb = membership[:, 0, :]
    candidate_nb = membership[:, 1:, :]
    intersection = (candidate_nb & anchor_nb.unsqueeze(1)).sum(dim=-1)
    c = intersection.to(z.dtype) / float(knn_k)
    return c


@torch.no_grad()
def hard_mask(
    S: torch.Tensor,
    c: torch.Tensor,
    delta: float,
    delta_sim: float,
    K: int,
) -> torch.BoolTensor:
    """Forbid candidates that are too collided or too similar to the anchor.

    Args:
        S: Anchor-candidate similarities of shape ``(A, P)``.
        c: Collision scores of shape ``(A, P)``.
        delta: Maximum allowed collision score.
        delta_sim: Maximum allowed anchor-candidate similarity.
        K: Required number of allowed candidates per anchor.

    Returns:
        Boolean tensor of shape ``(A, P)`` where ``True`` means forbidden.

    Raises:
        ValueError: If ``K`` is negative or exceeds the pool size.

    Notes:
        If a row has fewer than ``K`` allowed candidates, the least-collided
        masked candidates (ties broken by lower similarity) are un-masked until
        exactly ``K`` remain allowed when possible.
    """
    p = S.shape[1]
    if K < 0 or K > p:
        raise ValueError(f"K must be in [0, {p}], got {K}.")

    mask = (c > delta) | (S > delta_sim)
    allowed = (~mask).sum(dim=1)
    need = (K - allowed).clamp(min=0)

    if int(need.max().item()) == 0:
        return mask

    # Lexicographic order: ascending collision, then ascending similarity.
    order_s = torch.argsort(S, dim=1, stable=True)
    c_ordered_by_s = torch.gather(c, 1, order_s)
    order_c = torch.argsort(c_ordered_by_s, dim=1, stable=True)
    order = torch.gather(order_s, 1, order_c)

    mask_ordered = torch.gather(mask, 1, order)
    masked_rank = torch.cumsum(mask_ordered.to(torch.long), dim=1)
    unmask = mask_ordered & (masked_rank <= need.unsqueeze(1))

    new_mask = torch.empty_like(mask)
    new_mask.scatter_(1, order, mask_ordered & ~unmask)
    return new_mask


def curriculum_window(epoch: int, total_epochs: int) -> Tuple[float, float]:
    """Return the linear similarity window for the current epoch.

    Args:
        epoch: Current 1-based training epoch.
        total_epochs: Total number of training epochs.

    Returns:
        ``(low, high)`` moving linearly from ``(0.2, 0.5)`` at epoch 1 to
        ``(0.6, 0.85)`` at the final epoch.
    """
    r = (epoch - 1) / max(1, total_epochs - 1)
    low = 0.2 + (0.6 - 0.2) * r
    high = 0.5 + (0.85 - 0.5) * r
    return float(low), float(high)


@torch.no_grad()
def window_distance(S: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Measure how far each similarity lies outside the curriculum window.

    Args:
        S: Anchor-candidate similarities of shape ``(A, P)``.
        low: Lower edge of the target similarity window.
        high: Upper edge of the target similarity window.

    Returns:
        Tensor of shape ``(A, P)`` with ``max(low - S, 0) + max(S - high, 0)``.
    """
    return torch.clamp(low - S, min=0.0) + torch.clamp(S - high, min=0.0)


@torch.no_grad()
def fitness(
    X: torch.Tensor,
    S: torch.Tensor,
    Zc: torch.Tensor,
    c: torch.Tensor,
    wdist: torch.Tensor,
    K: int,
    lambda_div: float,
    lambda_fn: float,
    lambda_cur: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Evaluate the minimization objective for every particle and anchor.

    Args:
        X: Binary particle matrix of shape ``(A, M, P)``.
        S: Anchor-candidate similarities of shape ``(A, P)``.
        Zc: Candidate embeddings of shape ``(A, P, d)``.
        c: Collision scores of shape ``(A, P)``.
        wdist: Curriculum window distances of shape ``(A, P)``.
        K: Number of selected negatives per particle.
        lambda_div: Weight of the redundancy term.
        lambda_fn: Weight of the collision term.
        lambda_cur: Weight of the curriculum term.

    Returns:
        A tuple ``(f, stats)`` where ``f`` has shape ``(A, M)`` and lower is
        better, and ``stats`` holds the mean of each term as Python floats.
    """
    hardness = (X * S.unsqueeze(1)).sum(dim=-1) / K

    if K > 1:
        selected = torch.einsum("amp,apd->amd", X, Zc)
        sq_norm = (selected * selected).sum(dim=-1)
        redundancy = (sq_norm - K) / (K * (K - 1))
    else:
        # A single negative has no pairs, so there is no redundancy to penalize.
        redundancy = torch.zeros_like(hardness)

    collision = (X * c.unsqueeze(1)).sum(dim=-1) / K
    curriculum = (X * wdist.unsqueeze(1)).sum(dim=-1) / K

    f = (
        -hardness
        + lambda_div * redundancy
        + lambda_fn * collision
        + lambda_cur * curriculum
    )
    stats = {
        "H": float(hardness.mean().item()),
        "R": float(redundancy.mean().item()),
        "C": float(collision.mean().item()),
        "W": float(curriculum.mean().item()),
    }
    return f, stats


@torch.no_grad()
def debiased_dpp_fitness(
    X: torch.Tensor,
    S: torch.Tensor,
    gram: torch.Tensor,
    K: int,
    tau: float,
    cos_fn: float,
    lambda_div: float,
    eps: float = 1e-3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Negated collision-filtered InfoNCE score plus DPP log-det diversity.

    Args:
        X: Binary particles of shape ``(A, M, P)`` with exactly ``K`` ones each.
        S: Anchor-candidate similarities of shape ``(A, P)``.
        gram: Candidate similarities ``Zc Zc^T`` of shape ``(A, P, P)``.
        K: Number of selected negatives per particle.
        tau: InfoNCE temperature.
        cos_fn: Similarity above which a candidate earns no hardness reward.
        lambda_div: Weight of the log-det term.
        eps: Ridge added to the subset Gram matrix.

    Returns:
        ``(f, stats)`` where ``f`` has shape ``(A, M)`` and lower is better.
    """
    if not bool((X.sum(dim=-1) == K).all()):
        raise ValueError("The log-det objective needs exactly K negatives per particle.")
    reward = torch.exp(S / tau) * (S <= cos_fn)
    hardness = (X * reward.unsqueeze(1)).sum(dim=-1) / K

    idx = X.topk(K, dim=-1).indices
    a = X.shape[0]
    rows = torch.arange(a, device=X.device).view(a, 1, 1, 1)
    sub = gram[rows, idx.unsqueeze(-1), idx.unsqueeze(-2)]
    sub = sub + eps * torch.eye(K, device=X.device, dtype=gram.dtype)
    chol = torch.linalg.cholesky(sub)
    log_det = 2.0 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(dim=-1)

    f = -(hardness + lambda_div * log_det)
    stats = {"E": float(hardness.mean().item()), "D": float(log_det.mean().item())}
    return f, stats
