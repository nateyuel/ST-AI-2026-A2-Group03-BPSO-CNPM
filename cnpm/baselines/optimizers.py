"""From-scratch Level A optimizers over identical fixed candidate pools.

Labels are deliberately absent. Initialization and infeasible penalty-BPSO
particles count toward the evaluation budget. Deterministic heuristics use
one evaluation; all stochastic methods consume the full configured budget.
"""
from dataclasses import dataclass
import math

import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, search_pool
from cnpm.engine.fitness import debiased_dpp_fitness, fitness
from cnpm.engine.operators import greedy_window_seed, repair, transfer, update_velocity

METHODS = ('random_k', 'topk', 'window_topk', 'vanilla_bpso', 'binary_ga', 'simulated_annealing', 'bpso_cnpm')


@dataclass
class SelectionProblem:
    similarities: torch.Tensor
    candidates: torch.Tensor
    collisions: torch.Tensor
    distances: torch.Tensor
    mask: torch.Tensor
    cfg: BPSOConfig
    dense_redundancy: bool = False

    @property
    def K(self):
        return self.cfg.num_negatives

    def evaluate(self, particles):
        return self.evaluate_with_terms(particles)[0]

    def _debiased_dpp(self, particles):
        if not hasattr(self, '_gram'):
            self._gram = self.candidates @ self.candidates.transpose(1, 2)
        # Penalty BPSO proposes wrong-sized sets; they score 0 before its penalty.
        feasible = particles.sum(-1) == self.K
        filler = torch.zeros_like(particles)
        filler[..., :self.K] = 1
        values, terms = debiased_dpp_fitness(
            torch.where(feasible[..., None], particles, filler), self.similarities, self._gram,
            self.K, self.cfg.tau, self.cfg.cos_fn, self.cfg.lambda_div, self.cfg.dpp_eps)
        return values.masked_fill(~feasible, 0.0), terms

    def evaluate_with_terms(self, particles):
        if self.cfg.objective == 'debiased_dpp':
            return self._debiased_dpp(particles)
        if not self.dense_redundancy:
            return fitness(particles, self.similarities, self.candidates,
                       self.collisions, self.distances, self.K,
                       self.cfg.lambda_div, self.cfg.lambda_fn, self.cfg.lambda_cur)
        if not hasattr(self, '_gram'):
            self._gram = self.candidates @ self.candidates.transpose(1, 2)
        h = (particles * self.similarities[:, None]).sum(-1) / self.K
        c = (particles * self.collisions[:, None]).sum(-1) / self.K
        w = (particles * self.distances[:, None]).sum(-1) / self.K
        r = (torch.einsum('amp,apq,amq->am', particles, self._gram, particles) - self.K) / (self.K * (self.K - 1)) if self.K > 1 else torch.zeros_like(h)
        values = -h + self.cfg.lambda_div * r + self.cfg.lambda_fn * c + self.cfg.lambda_cur * w
        return values, {'H': float(h.mean()), 'R': float(r.mean()), 'C': float(c.mean()), 'W': float(w.mean())}


@dataclass
class SearchResult:
    selection: torch.Tensor
    fitness: torch.Tensor
    evaluations: int
    history: list[dict]


class _Tracker:
    def __init__(self, problem, budget):
        self.problem, self.budget = problem, budget
        self.count, self.history = 0, []
        self.best = None
        self.values = torch.full((len(problem.mask),), float('inf'), dtype=problem.similarities.dtype,
                                 device=problem.mask.device)

    def evaluate(self, x):
        if self.count + x.shape[1] > self.budget:
            raise ValueError('Fitness evaluation budget exceeded.')
        values = self.problem.evaluate(x)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite fitness.')
        self.count += x.shape[1]
        feasible = (x.sum(-1) == self.problem.K) & ~(x.bool() & self.problem.mask[:, None]).any(-1)
        valid_values = values.masked_fill(~feasible, float('inf'))
        v, indices = valid_values.min(1)
        rows = torch.arange(len(v), device=x.device)
        improved = v < self.values
        selected = x[rows, indices]
        self.best = selected.clone() if self.best is None else torch.where(improved[:, None], selected, self.best)
        self.values = torch.minimum(self.values, v)
        self.history.append({'evaluations': self.count, 'best_fitness': self.values.cpu().tolist()})
        return values

    def result(self):
        if not torch.isfinite(self.values).all():
            raise ValueError('No feasible solution found for an anchor.')
        return SearchResult(self.best, self.values, self.count, self.history)


@torch.no_grad()
def optimize(problem: SelectionProblem, method: str, seed: int, budget: int = 1000) -> SearchResult:
    if method not in METHODS:
        raise ValueError(f'Unknown optimizer: {method}')
    if budget < 1:
        raise ValueError('Budget must be positive.')
    a, p = problem.mask.shape
    k, cfg = problem.K, problem.cfg
    if cfg.swarm_size < 1:
        raise ValueError('swarm_size must be positive.')
    if not 1 <= k <= p or ((~problem.mask).sum(-1) < k).any():
        raise ValueError('Every pool must contain at least K allowed candidates.')
    device, dtype = problem.similarities.device, problem.similarities.dtype
    generator = torch.Generator(device=device).manual_seed(seed)

    def rand(shape):
        return torch.rand(shape, generator=generator, device=device, dtype=dtype)

    def random_particles(n):
        return repair(rand((a, n, p)), problem.mask, k, generator)

    if method == 'bpso_cnpm':
        selected, values, _, history = search_pool(
            problem.similarities, problem.candidates, problem.collisions,
            problem.distances, problem.mask, cfg, generator, budget,
            objective=problem.evaluate_with_terms if cfg.objective == 'debiased_dpp' else None,
        )
        return SearchResult(selected, values, history[-1]['evaluations'], history)

    tracker = _Tracker(problem, budget)
    if method in ('topk', 'window_topk'):
        distances = torch.zeros_like(problem.distances) if method == 'topk' else problem.distances
        x = greedy_window_seed(problem.similarities, distances, problem.mask, k)
        tracker.evaluate(x[:, None])
        return tracker.result()

    if method == 'random_k':
        while tracker.count < budget:
            tracker.evaluate(random_particles(min(cfg.swarm_size, budget - tracker.count)))
        return tracker.result()

    if method == 'simulated_annealing':
        current = random_particles(1)
        current_value = tracker.evaluate(current)
        while tracker.count < budget:
            # Uniformly choose a selected bit and an allowed unselected bit.
            one = rand(current.shape).masked_fill(current < 0.5, -1).argmax(-1, keepdim=True)
            allowed_zero = (current < 0.5) & ~problem.mask[:, None]
            zero = rand(current.shape).masked_fill(~allowed_zero, -1).argmax(-1, keepdim=True)
            proposal = current.clone().scatter_(-1, one, 0).scatter_(-1, zero, 1)
            proposal = torch.where(allowed_zero.any(-1, keepdim=True), proposal, current)
            value = tracker.evaluate(proposal)
            temperature = math.exp(math.log(1e-3) * (tracker.count - 1) / max(1, budget - 1))
            accept = (value <= current_value) | (rand(value.shape) < torch.exp(((current_value - value) / temperature).clamp(max=0)))
            current = torch.where(accept[..., None], proposal, current)
            current_value = torch.where(accept, value, current_value)
        return tracker.result()

    m = min(cfg.swarm_size, budget)
    x = random_particles(m)
    values = tracker.evaluate(x)
    if method == 'binary_ga':
        while tracker.count < budget:
            n = min(cfg.swarm_size, budget - tracker.count)
            # Two-way tournaments; uniform crossover; bit mutation at 1/P.
            contenders = torch.randint(x.shape[1], (a, n, 2, 2), generator=generator, device=device)
            expanded = values[:, None, None, :].expand(a, n, 2, -1)
            scores = expanded.gather(-1, contenders)
            winners = contenders.gather(-1, scores.argmin(-1, keepdim=True)).squeeze(-1)
            rows = torch.arange(a, device=device)[:, None, None]
            parents = x[rows, winners]
            children = torch.where(rand((a, n, p)) < 0.5, parents[:, :, 0], parents[:, :, 1])
            children = torch.where(rand(children.shape) < 1 / p, 1 - children, children)
            x = repair(children, problem.mask, k, generator)
            values = tracker.evaluate(x)
        return tracker.result()

    # Vanilla BPSO: Bernoulli transfer and a cardinality penalty, with no
    # cardinality repair after initialization, no heuristic seed or mutation.
    # A conservative bound makes any count violation worse than a feasible
    # objective for unit-normalized embeddings. Both feasible and infeasible
    # candidates count; only feasible solutions enter the reported incumbent.
    bound = (p / k) * (1 + abs(cfg.lambda_fn) + 2 * abs(cfg.lambda_cur))
    if k > 1:
        bound += abs(cfg.lambda_div) * (p * p + k) / (k * (k - 1))
    if cfg.objective == 'debiased_dpp':
        bound = math.exp(cfg.cos_fn / cfg.tau) + cfg.lambda_div * k * abs(math.log(cfg.dpp_eps))
    penalty = 2 * bound + 1
    personal, personal_values = x.clone(), values.clone()
    rows = torch.arange(a, device=device)
    best = personal[rows, personal_values.argmin(1)]
    velocity = torch.zeros_like(x)
    while tracker.count < budget:
        n = min(m, budget - tracker.count)
        velocity = update_velocity(velocity, x, personal, best, 0.7, cfg.c1, cfg.c2, cfg.v_max, generator)
        x = (rand(x.shape) < transfer(velocity)).to(dtype).masked_fill(problem.mask[:, None], 0)
        values = tracker.evaluate(x[:, :n])
        penalized = values + penalty * (x[:, :n].sum(-1) - k).square()
        improved = penalized < personal_values[:, :n]
        personal[:, :n] = torch.where(improved[..., None], x[:, :n], personal[:, :n])
        personal_values[:, :n] = torch.minimum(personal_values[:, :n], penalized)
        best = personal[rows, personal_values.argmin(1)]
    return tracker.result()
