"""Exhaustive exact references for small fixed candidate pools.

Enumeration is outside the optimizers' shared evaluation budget. Larger
instances must not be labeled exact without a solved reference.
"""
import itertools
import math
import time

import torch

from cnpm.baselines.optimizers import SelectionProblem


@torch.no_grad()
def enumerate_optimum(problem: SelectionProblem, max_subsets: int = 200_000, chunk_size: int = 4096):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive.')
    best_masks, best_values, counts = [], [], []
    for a in range(len(problem.mask)):
        allowed = (~problem.mask[a]).nonzero().flatten().tolist()
        count = math.comb(len(allowed), problem.K)
        if count == 0 or count > max_subsets:
            raise ValueError(f'Anchor {a}: {count} subsets exceeds enumeration limit {max_subsets}, or is infeasible.')
        sub = SelectionProblem(problem.similarities[a:a+1], problem.candidates[a:a+1],
                               problem.collisions[a:a+1], problem.distances[a:a+1],
                               problem.mask[a:a+1], problem.cfg, dense_redundancy=True)
        combinations = iter(itertools.combinations(allowed, problem.K))
        best_value, best_mask = float('inf'), None
        while batch := list(itertools.islice(combinations, chunk_size)):
            x = torch.zeros((1, len(batch), problem.mask.shape[1]),
                            dtype=problem.similarities.dtype, device=problem.mask.device)
            idx = torch.tensor(batch, device=x.device).unsqueeze(0)
            x.scatter_(-1, idx, 1)
            values = sub.evaluate(x)[0]
            winner = int(values.argmin())
            if float(values[winner]) < best_value:
                best_value, best_mask = float(values[winner]), x[0, winner].clone()
        best_masks.append(best_mask)
        best_values.append(best_value)
        counts.append(count)
    return torch.stack(best_masks), torch.tensor(best_values, dtype=problem.similarities.dtype), counts


def relative_gap(value: float, optimum: float):
    """The prescribed gap is undefined at zero; never hide that with epsilon."""
    return None if abs(optimum) < 1e-12 else (value - optimum) / abs(optimum)


def quadratic_coefficients(problem, anchor):
    """Expand the shared low-rank objective without changing its meaning."""
    k, cfg = problem.K, problem.cfg
    if cfg.objective != 'windowed':
        raise ValueError('The quadratic reference only fits the windowed objective.')
    linear = (-problem.similarities[anchor] + cfg.lambda_fn * problem.collisions[anchor]
              + cfg.lambda_cur * problem.distances[anchor]) / k
    z = problem.candidates[anchor]
    gram = z @ z.T
    if k == 1:
        return linear, torch.zeros_like(gram), 0.0
    factor = cfg.lambda_div / (k * (k - 1))
    return linear + factor * gram.diag(), 2 * factor * gram, -cfg.lambda_div / (k - 1)


@torch.no_grad()
def cp_sat_reference(problem, warm_start=None, time_limit=5.0, scale=100_000_000, seed=0):
    """Time-limited CP-SAT reference, with explicit integer-rounding bounds.

    OPTIMAL proves optimality of the scaled integer objective only. Returned
    floating lower bounds include the rounding error. A valid warm start is
    retained even when presolve uses the entire time limit (UNKNOWN status).
    The solver is an external reference, never part of the proposed optimizer.
    """
    from ortools.sat.python import cp_model
    from cnpm.engine.operators import greedy_window_seed

    if time_limit <= 0 or scale < 1:
        raise ValueError('time_limit and integer scale must be positive.')
    if warm_start is None:
        warm_start = greedy_window_seed(problem.similarities, problem.distances, problem.mask, problem.K)
    if not ((warm_start == 0) | (warm_start == 1)).all() or not (warm_start.sum(-1) == problem.K).all() or (warm_start.bool() & problem.mask).any():
        raise ValueError('The reference warm start must be feasible.')
    rows = []
    for a in range(len(problem.mask)):
        started = time.perf_counter()
        linear, pair, constant = quadratic_coefficients(problem, a)
        allowed = (~problem.mask[a]).nonzero().flatten().tolist()
        k = problem.K
        model = cp_model.CpModel()
        bits = {j: model.new_bool_var(f'x{j}') for j in allowed}
        model.add(sum(bits.values()) == k)
        terms, all_pair_coefficients = [], []
        for j in allowed:
            terms.append(round(float(linear[j]) * scale) * bits[j])
            model.add_hint(bits[j], int(warm_start[a, j]))
        for offset, j in enumerate(allowed):
            for l in allowed[offset + 1:]:
                coefficient = float(pair[j, l])
                all_pair_coefficients.append(coefficient)
                integer = round(coefficient * scale)
                if integer:
                    both = model.new_bool_var(f'y{j}_{l}')
                    model.add_multiplication_equality(both, [bits[j], bits[l]])
                    model.add_hint(both, int(warm_start[a, j] * warm_start[a, l]))
                    terms.append(integer * both)
        model.minimize(sum(terms))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = seed
        status = solver.solve(model)
        if status in (cp_model.MODEL_INVALID, cp_model.INFEASIBLE):
            raise RuntimeError(f'CP-SAT rejected a problem with a feasible warm start: {solver.status_name(status)}')
        sub = SelectionProblem(problem.similarities[a:a+1], problem.candidates[a:a+1],
                               problem.collisions[a:a+1], problem.distances[a:a+1], problem.mask[a:a+1], problem.cfg)
        best = warm_start[a].clone()
        upper = float(sub.evaluate(best[None, None])[0, 0])
        incumbent_source = 'optimizer_warm_start'
        if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            candidate = torch.zeros_like(best)
            for j in allowed:
                candidate[j] = solver.value(bits[j])
            candidate_value = float(sub.evaluate(candidate[None, None])[0, 0])
            if candidate_value < upper:
                best, upper = candidate, candidate_value
                incumbent_source = 'cp_sat'
        rounding_error = 0.5 * (k + k * (k - 1) // 2) / scale
        # This relaxation is a valid floating lower bound even if CP-SAT has
        # not produced a meaningful objective bound before a timeout.
        lower = constant + sum(sorted(float(linear[j]) for j in allowed)[:k])
        lower += sum(sorted(all_pair_coefficients)[:k * (k - 1) // 2])
        if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            lower = max(lower, solver.best_objective_bound / scale + constant - rounding_error)
        if lower > upper + 1e-8:
            raise AssertionError('Reference lower bound exceeds its feasible upper bound.')
        rows.append({
            'type': 'cp_sat', 'status': solver.status_name(status),
            'fitness': upper, 'lower_bound': lower,
            'selection': best.nonzero().flatten().tolist(),
            'optimal_for_scaled_objective': status == cp_model.OPTIMAL,
            'integer_scale': scale, 'rounding_error_bound': rounding_error,
            'incumbent_source': incumbent_source, 'time_limit_seconds': time_limit,
            'solver_seconds': solver.wall_time, 'total_seconds': time.perf_counter() - started,
        })
    return rows


def best_observed_reference(results):
    """Per-anchor reference over every supplied method and seed, not an optimum."""
    if not results:
        raise ValueError('At least one completed search is required.')
    values = torch.stack([r.fitness for r in results])
    best, indices = values.min(0)
    return [{'type': 'best_observed', 'status': 'NOT_PROVEN_OPTIMAL', 'fitness': float(v),
             'lower_bound': None, 'source_result_index': int(indices[a]),
             'selection': results[int(indices[a])].selection[a].nonzero().flatten().tolist()}
            for a, v in enumerate(best)]
