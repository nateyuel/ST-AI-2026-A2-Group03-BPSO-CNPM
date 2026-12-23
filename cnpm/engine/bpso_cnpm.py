"""Batched, from-scratch BPSO-CNPM negative selection.

This module defines the batched PyTorch interface between the from-scratch
BPSO-CNPM optimizer engine and the Level B SSL training loss in
``cnpm/ssl/losses.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import functools
import math
from typing import Dict, Tuple

import torch

from cnpm.engine.fitness import (
    build_distinct_pools, build_strided_pools, collision_scores, curriculum_window,
    debiased_dpp_fitness, fitness, gather_pool, hard_mask, window_distance,
)
from cnpm.engine.operators import (
    abc_swap, greedy_window_seed, inertia, repair, swap_mutation, transfer, update_velocity,
)


@dataclass(frozen=True)
class BPSOConfig:
    pool_size: int = 128          # P: strided candidate pool size per anchor
    num_negatives: int = 32       # K: selected negatives per anchor
    swarm_size: int = 20          # M: particles per anchor
    num_iters: int = 15           # T: online BPSO iterations in Level B
    w_max: float = 0.9
    w_min: float = 0.4
    c1: float = 2.0
    c2: float = 2.0
    v_max: float = 4.0
    stagnation_q: int = 5
    lambda_div: float = 0.5
    lambda_fn: float = 1.0
    lambda_cur: float = 1.0
    knn_k: int = 10
    delta: float = 0.5
    delta_sim: float = 0.95
    objective: str = "windowed"   # or "debiased_dpp" (InfoNCE score + log-det)
    pool_mode: str = "strided"    # or "distinct" (one view of P different images)
    tau: float = 0.2
    cos_fn: float = 0.7
    dpp_eps: float = 1e-3
    abc_cycles: int = 0           # ABC 1-swap cycles after the swarm (2M evaluations each)
    mask_off: bool = False        # Disable hard_mask while keeping fn_aware objective weights


@torch.no_grad()
def select_negatives(
    z: torch.Tensor,
    epoch: int,
    total_epochs: int,
    cfg: BPSOConfig,
    *,
    fn_aware: bool = True,
    repair_enabled: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Select K negative indices per anchor from detached batch embeddings.

    Args:
        z: Detached l2-normalized embeddings of shape (2B, d) in float32.
        epoch: Current 1-based training epoch.
        total_epochs: Total pre-training epochs for curriculum scheduling.
        cfg: BPSOConfig hyperparameters.
        fn_aware: If False, drop the hard mask and the collision term (O2 ablation).
        repair_enabled: If False, use Bernoulli updates with a cardinality penalty (O1 ablation).

    Returns:
        selected_idx: LongTensor of shape (2B, K) with indices in [0, 2B),
            excluding self (i) and positive counterpart ((i + B) % 2B).
        stats: Dict of scalar diagnostics (e.g., mean_fitness, mean_collision).
    """
    if z.ndim != 2 or z.shape[0] < 4 or z.shape[0] % 2 or z.shape[1] < 1:
        raise ValueError("z must have shape (2B, d), with B >= 2 and d >= 1.")
    if not z.is_floating_point() or not bool(torch.isfinite(z).all()):
        raise ValueError("z must contain finite floating-point embeddings.")
    if not 1 <= epoch <= total_epochs:
        raise ValueError("Expected 1 <= epoch <= total_epochs.")
    for name in ("pool_size", "num_negatives", "swarm_size", "num_iters", "knn_k", "stagnation_q"):
        value = getattr(cfg, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer.")
    if not 1 <= cfg.num_negatives <= cfg.pool_size <= z.shape[0] - 2:
        raise ValueError("Expected 1 <= K <= P <= 2B - 2.")
    if cfg.swarm_size < 1 or cfg.num_iters < 0 or cfg.stagnation_q < 1:
        raise ValueError("Swarm size and stagnation_q must be positive; num_iters must be nonnegative.")
    if not 1 <= cfg.knn_k <= cfg.pool_size:
        raise ValueError("knn_k must lie between 1 and P.")
    for name in ("w_max", "w_min", "c1", "c2", "v_max", "lambda_div", "lambda_fn", "lambda_cur", "delta", "delta_sim", "tau", "cos_fn", "dpp_eps"):
        if not math.isfinite(getattr(cfg, name)):
            raise ValueError(f"{name} must be finite.")
    if not 0 <= cfg.w_min <= cfg.w_max or min(cfg.c1, cfg.c2, cfg.v_max, cfg.lambda_div, cfg.lambda_fn, cfg.lambda_cur) < 0:
        raise ValueError("Weights and velocity bounds must be nonnegative, with w_min <= w_max.")
    if cfg.objective not in ("windowed", "debiased_dpp"):
        raise ValueError(f"Unknown objective '{cfg.objective}'.")
    if cfg.pool_mode not in ("strided", "distinct"):
        raise ValueError(f"Unknown pool_mode '{cfg.pool_mode}'.")
    if cfg.tau <= 0 or cfg.dpp_eps <= 0:
        raise ValueError("tau and dpp_eps must be positive.")
    use_dpp = cfg.objective == "debiased_dpp"
    if not isinstance(cfg.abc_cycles, int) or isinstance(cfg.abc_cycles, bool) or cfg.abc_cycles < 0:
        raise ValueError("abc_cycles must be a nonnegative integer.")
    if not isinstance(cfg.mask_off, bool):
        raise ValueError("mask_off must be a boolean.")
    if cfg.abc_cycles and not repair_enabled:
        raise ValueError("ABC refinement requires exact-K repair.")
    if use_dpp and not repair_enabled:
        raise ValueError("The log-det objective requires exact-K repair.")
    # Share the RNG already seeded and saved by the training checkpoint code.
    # Reseeding a private generator per batch would repeat the search sequence.
    if z.device.type == "cuda":
        generator = torch.cuda.default_generators[z.device.index]
    elif z.device.type == "cpu":
        generator = torch.default_generator
    else:
        raise ValueError("BPSO-CNPM currently supports CPU and CUDA tensors.")

    # The SSL caller may be inside mixed precision. Search stays in float32
    # on detached embeddings; gradients flow only through the subsequent loss.
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = z.detach().float()
        a = z.shape[0]
        build_pools = build_distinct_pools if cfg.pool_mode == "distinct" else build_strided_pools
        pool = build_pools(a, cfg.pool_size, generator, z.device)
        similarities, candidates = gather_pool(z, pool)
        collisions = collision_scores(z, pool, cfg.knn_k)
        if fn_aware and not cfg.mask_off:
            mask = hard_mask(similarities, collisions, cfg.delta, cfg.delta_sim, cfg.num_negatives)
        elif not fn_aware:
            cfg = replace(cfg, lambda_fn=0.0, cos_fn=1.01)
            mask = torch.zeros_like(similarities, dtype=torch.bool)
        else:
            mask = torch.zeros_like(similarities, dtype=torch.bool)
        low, high = curriculum_window(epoch, total_epochs)
        distances = window_distance(similarities, low, high)
        objective = None
        if use_dpp:
            # Seeds one particle with the hardest candidates below the cutoff.
            distances = (similarities > cfg.cos_fn).to(similarities.dtype)
            objective = functools.partial(
                debiased_dpp_fitness, S=similarities,
                gram=torch.matmul(candidates, candidates.transpose(1, 2)),
                K=cfg.num_negatives, tau=cfg.tau, cos_fn=cfg.cos_fn,
                lambda_div=cfg.lambda_div, eps=cfg.dpp_eps,
            )

        best, final_values, terms, _ = search_pool(
            similarities, candidates, collisions, distances, mask, cfg, generator,
            repair_enabled=repair_enabled, objective=objective,
        )
        if not repair_enabled:
            best = repair(best.unsqueeze(1), mask, cfg.num_negatives, generator).squeeze(1)
        selected_positions = best.topk(cfg.num_negatives, dim=1).indices
        selected = pool.gather(1, selected_positions)
        stats = {"mean_fitness": float(final_values.mean().item())}
        if use_dpp:
            stats["mean_collision"] = float(collisions.gather(1, selected_positions).mean().item())
            stats["mean_filtered_hardness"] = terms["E"]
            stats["mean_log_det"] = terms["D"]
            stats["over_cutoff_fraction"] = float(distances.gather(1, selected_positions).mean().item())
        else:
            stats["mean_collision"] = terms["C"]
            stats["mean_redundancy"] = terms["R"]
            stats["mean_curriculum_distance"] = terms["W"]
        if fn_aware:
            if cfg.mask_off:
                stats["mask_relaxed_anchor_fraction"] = 0.0
            else:
                original_mask = (collisions > cfg.delta) | (similarities > cfg.delta_sim)
                stats["mask_relaxed_anchor_fraction"] = float((original_mask & ~mask).any(dim=1).float().mean().item())
        return selected, stats


@torch.no_grad()
def search_pool(
    similarities: torch.Tensor, candidates: torch.Tensor, collisions: torch.Tensor,
    distances: torch.Tensor, mask: torch.Tensor, cfg: BPSOConfig,
    generator: torch.Generator, evaluation_budget: int | None = None,
    *, repair_enabled: bool = True, heuristic_seed: bool = True,
    mutation_enabled: bool = True, objective=None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], list[dict]]:
    """Search fixed pools; count initialization and mutation evaluations too.

    A budget is per anchor and must be a positive multiple of swarm_size.
    Budgeted runs stop at the budget, rather than silently exceeding it to
    finish an iteration. Unbudgeted online training retains num_iters updates.
    """
    a = similarities.shape[0]
    device = similarities.device
    dtype = similarities.dtype
    if evaluation_budget is not None and (evaluation_budget < cfg.swarm_size or evaluation_budget % cfg.swarm_size):
        raise ValueError("BPSO budget must be a positive multiple of swarm_size.")
    if evaluation_budget is not None and cfg.abc_cycles:
        raise ValueError("ABC refinement is not supported in budgeted searches.")
    evaluations = 0
    history = []
    def raw_fitness(particles):
        if objective is not None:
            return objective(particles)
        return fitness(particles, similarities, candidates, collisions, distances,
                       cfg.num_negatives, cfg.lambda_div, cfg.lambda_fn, cfg.lambda_cur)

    p, k = cfg.pool_size, cfg.num_negatives
    bound = (p / k) * (1 + abs(cfg.lambda_fn) + 2 * abs(cfg.lambda_cur))
    if k > 1:
        bound += abs(cfg.lambda_div) * (p * p + k) / (k * (k - 1))
    cardinality_penalty = 2 * bound + 1
    def evaluate(particles: torch.Tensor) -> torch.Tensor:
        nonlocal evaluations
        evaluations += particles.shape[1]
        values, _ = raw_fitness(particles)
        if not repair_enabled:
            values = values + cardinality_penalty * (particles.sum(-1) - k).square()
        return values

    scores = torch.rand(
        (a, cfg.swarm_size, cfg.pool_size), device=device, dtype=dtype, generator=generator,
    )
    particles = repair(scores, mask, cfg.num_negatives, generator)
    if heuristic_seed:
        particles[:, 0] = greedy_window_seed(similarities, distances, mask, cfg.num_negatives)
    velocities = torch.zeros_like(particles)
    values = evaluate(particles)
    personal = particles.clone()
    personal_values = values.clone()
    rows = torch.arange(a, device=device)
    best_indices = values.argmin(dim=1)
    best = particles[rows, best_indices].clone()
    best_values = values[rows, best_indices].clone()
    stalled = torch.zeros(a, dtype=torch.long, device=device)

    def update_bests() -> torch.Tensor:
        nonlocal personal, personal_values, best, best_values
        improved = values < personal_values
        personal = torch.where(improved.unsqueeze(-1), particles, personal)
        personal_values = torch.minimum(personal_values, values)
        indices = personal_values.argmin(dim=1)
        candidate_values = personal_values[rows, indices]
        improved_global = candidate_values < best_values
        best = torch.where(improved_global.unsqueeze(-1), personal[rows, indices], best)
        best_values = torch.minimum(best_values, candidate_values)
        return improved_global

    def record():
        if evaluation_budget is not None:
            history.append({'evaluations': evaluations, 'best_fitness': best_values.cpu().tolist()})

    record()
    updates = cfg.num_iters if evaluation_budget is None else evaluation_budget // cfg.swarm_size - 1
    for iteration in range(1, updates + 1):
        if evaluation_budget is not None and evaluations >= evaluation_budget:
            break
        velocities = update_velocity(
            velocities, particles, personal, best,
            inertia(iteration if evaluation_budget is None else evaluations // cfg.swarm_size, max(1, updates), cfg.w_max, cfg.w_min),
            cfg.c1, cfg.c2, cfg.v_max, generator,
        )
        if repair_enabled:
            particles = repair(transfer(velocities), mask, cfg.num_negatives, generator)
        else:
            draws = torch.rand(velocities.shape, generator=generator, device=device, dtype=dtype)
            particles = (draws < transfer(velocities)).to(dtype).masked_fill(mask[:, None], 0)
        values = evaluate(particles)
        improved = update_bests()
        stalled = torch.where(improved, 0, stalled + 1)
        record()

        # Stagnation is tracked separately for each anchor. Mutations are
        # evaluated immediately, including on the final search iteration.
        mutate = stalled >= cfg.stagnation_q
        if mutation_enabled and bool(mutate.any()) and (evaluation_budget is None or evaluations + cfg.swarm_size <= evaluation_budget):
            particles[mutate] = swap_mutation(
                particles[mutate], values[mutate], mask[mutate], 0.2, generator,
            )
            values = evaluate(particles)
            update_bests()
            stalled[mutate] = 0
            record()

    if cfg.abc_cycles:
        gram = torch.matmul(candidates, candidates.transpose(1, 2))
        m = cfg.swarm_size

        def pick(sources, index):
            return sources.gather(1, index.unsqueeze(-1).expand(-1, -1, p))

        for _ in range(cfg.abc_cycles):
            for onlooker in (False, True):
                if onlooker:
                    # Rank-based choice, so better sources attract more bees.
                    draws = torch.rand((a, m, 2), device=device, generator=generator)
                    order = personal_values.argsort(dim=1)
                    source = order.gather(1, (draws * m).long().clamp(max=m - 1).min(dim=-1).values)
                else:
                    source = torch.arange(m, device=device).expand(a, m)
                shift = torch.randint(1, max(2, m), (a, m), device=device, generator=generator)
                particles = abc_swap(pick(personal, source), pick(personal, (source + shift) % m),
                                     gram, mask, generator)
                values = evaluate(particles)
                # Several onlookers may share a source; keep its best neighbor.
                same = source.unsqueeze(1) == torch.arange(m, device=device).view(1, m, 1)
                winner = values.unsqueeze(1).masked_fill(~same, float("inf")).argmin(dim=-1)
                winner_values = values.gather(1, winner).masked_fill(~same.any(dim=-1), float("inf"))
                particles, values = pick(particles, winner), winner_values
                update_bests()

    final_values, terms = raw_fitness(best.unsqueeze(1))
    return best, final_values.squeeze(1), terms, history
