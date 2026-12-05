"""Operational definitions of the O1 to O7 leave-one-operator-out study."""
from dataclasses import replace

import torch

from cnpm.baselines.optimizers import SelectionProblem, SearchResult
from cnpm.engine.bpso_cnpm import search_pool

VARIANTS = ('full', 'without_o1', 'without_o2', 'without_o3', 'without_o4',
            'without_o5', 'without_o6', 'without_o7')
DEFINITIONS = {
    'full': 'All seven operators enabled.',
    'without_o1': 'Bernoulli updates plus a cardinality penalty instead of per-update repair; feasible random initialization retained.',
    'without_o2': 'Disable collision/similarity pre-mask and set the soft collision weight to zero.',
    'without_o3': 'Set the curriculum fitness weight to zero; O6 window-based seeding remains enabled.',
    'without_o4': 'Use constant inertia 0.7 instead of the dynamic schedule.',
    'without_o5': 'Disable stagnation swap mutation.',
    'without_o6': 'Disable the greedy initial particle.',
    'without_o7': 'Use uniform random pools, explicit dense pairwise redundancy, and serial anchor searches. This jointly removes the bundled O7 engineering choices.',
}


def variant_problem(problem, variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown ablation {variant}')
    cfg, mask = problem.cfg, problem.mask
    if variant == 'without_o2':
        cfg, mask = replace(cfg, lambda_fn=0.0), torch.zeros_like(mask)
    if variant == 'without_o3':
        cfg = replace(cfg, lambda_cur=0.0)
    if variant == 'without_o4':
        cfg = replace(cfg, w_max=0.7, w_min=0.7)
    return SelectionProblem(problem.similarities, problem.candidates, problem.collisions,
                            problem.distances, mask, cfg, dense_redundancy=variant == 'without_o7')


@torch.no_grad()
def optimize_ablation(problem, variant, seed, budget=1000):
    p = variant_problem(problem, variant)
    flags = {'repair_enabled': variant != 'without_o1', 'heuristic_seed': variant != 'without_o6',
             'mutation_enabled': variant != 'without_o5'}
    if variant != 'without_o7':
        selected, values, _, history = search_pool(
            p.similarities, p.candidates, p.collisions, p.distances, p.mask, p.cfg,
            torch.Generator(device=p.mask.device).manual_seed(seed), budget,
            objective=p.evaluate_with_terms, **flags,
        )
        return SearchResult(selected, values, history[-1]['evaluations'], history)
    selections, values, traces = [], [], []
    for a in range(len(p.mask)):
        sub = SelectionProblem(p.similarities[a:a+1], p.candidates[a:a+1], p.collisions[a:a+1],
                               p.distances[a:a+1], p.mask[a:a+1], p.cfg, dense_redundancy=True)
        selected, value, _, history = search_pool(
            sub.similarities, sub.candidates, sub.collisions, sub.distances, sub.mask, sub.cfg,
            torch.Generator(device=p.mask.device).manual_seed(seed * 100003 + a), budget,
            objective=sub.evaluate_with_terms,
        )
        selections.append(selected)
        values.append(value)
        traces.append({r['evaluations']: r['best_fitness'][0] for r in history})
    # Every evaluation batch has M particles even when a mutation consumes it.
    history = [{'evaluations': e, 'best_fitness': [trace[e] for trace in traces]}
               for e in range(p.cfg.swarm_size, budget + 1, p.cfg.swarm_size)]
    return SearchResult(torch.cat(selections), torch.cat(values), budget, history)
