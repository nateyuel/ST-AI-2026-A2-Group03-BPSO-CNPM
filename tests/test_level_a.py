import itertools
import json
from dataclasses import replace

import pytest
import torch

from cnpm.baselines.optimizers import METHODS, SelectionProblem, optimize
from cnpm.baselines.exact_ref import enumerate_optimum, relative_gap
from cnpm.engine.bpso_cnpm import BPSOConfig
from cnpm.engine.fitness import collision_scores
from experiments.level_a import build_problem, load_snapshot, run


def problem():
    generator = torch.Generator().manual_seed(8)
    z = torch.nn.functional.normalize(torch.randn(2, 6, 5, generator=generator, dtype=torch.float64), dim=-1)
    s = torch.rand(2, 6, generator=generator, dtype=torch.float64)
    c = torch.rand(2, 6, generator=generator, dtype=torch.float64) / 5
    w = torch.rand(2, 6, generator=generator, dtype=torch.float64) / 3
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[:, 0] = True
    cfg = BPSOConfig(pool_size=6, num_negatives=2, swarm_size=4, knn_k=2, stagnation_q=1)
    return SelectionProblem(s, z, c, w, mask, cfg)


def manual_objective(p, anchor, indices):
    z = p.candidates[anchor, indices]
    redundancy = (z @ z.T)[~torch.eye(len(indices), dtype=torch.bool)].mean()
    return (-p.similarities[anchor, indices].mean() + p.cfg.lambda_div * redundancy
            + p.cfg.lambda_fn * p.collisions[anchor, indices].mean()
            + p.cfg.lambda_cur * p.distances[anchor, indices].mean()).item()


def test_exact_reference_matches_independent_pairwise_enumeration():
    p = problem()
    masks, values, counts = enumerate_optimum(p, chunk_size=3)
    assert counts == [10, 10]
    for a in range(2):
        expected = min(manual_objective(p, a, list(c)) for c in itertools.combinations(range(1, 6), 2))
        assert values[a].item() == pytest.approx(expected, abs=1e-12)
        assert masks[a].sum() == 2
    with pytest.raises(ValueError):
        enumerate_optimum(p, max_subsets=5)
    assert relative_gap(1.0, 0.0) is None
    assert relative_gap(-1.0, -2.0) == 0.5


@pytest.mark.parametrize('method', METHODS)
def test_optimizers_budget_feasibility_reproducibility_and_optimality(method):
    p = problem()
    result = optimize(p, method, 0, budget=40)
    again = optimize(p, method, 0, budget=40)
    assert torch.equal(result.selection, again.selection)
    assert torch.equal(result.fitness, again.fitness)
    assert result.history == again.history
    assert result.evaluations == (1 if method in ('topk', 'window_topk') else 40)
    assert (result.selection.sum(-1) == p.K).all()
    assert not (result.selection.bool() & p.mask).any()
    previous = torch.full((2,), float('inf'))
    for entry in result.history:
        values = torch.tensor(entry['best_fitness'])
        assert torch.isfinite(values).all()
        assert (values <= previous + 1e-7).all()
        previous = values
    _, optimum, _ = enumerate_optimum(p)
    assert (result.fitness >= optimum - 1e-12).all()
    for a in range(2):
        positions = result.selection[a].nonzero().flatten().tolist()
        assert result.fitness[a].item() == pytest.approx(manual_objective(p, a, positions), abs=1e-12)


def test_budget_includes_initialization_and_final_mutation():
    p = problem()
    for budget in (4, 8, 12, 40):
        result = optimize(p, 'bpso_cnpm', 3, budget)
        assert result.history[-1]['evaluations'] == budget
        assert [x['evaluations'] for x in result.history] == list(range(4, budget + 1, 4))
    with pytest.raises(ValueError):
        optimize(p, 'bpso_cnpm', 0, 5)


def test_collision_subset_equals_full_computation():
    generator = torch.Generator().manual_seed(3)
    z = torch.nn.functional.normalize(torch.randn(8, 5, generator=generator), dim=-1)
    pool = torch.tensor([[j for j in range(8) if j not in (a, (a + 4) % 8)][:4] for a in range(8)])
    idx = torch.tensor([1, 5])
    full = collision_scores(z, pool, 2)
    subset = collision_scores(z, pool[idx], 2, idx)
    assert torch.equal(subset, full[idx])


def snapshot(tmp_path):
    generator = torch.Generator().manual_seed(16)
    state = {'z1': torch.nn.functional.normalize(torch.randn(16, 8, generator=generator), dim=-1),
             'z2': torch.nn.functional.normalize(torch.randn(16, 8, generator=generator), dim=-1),
             'labels': torch.arange(16) % 4, 'dataset': 'cifar100', 'epoch': 10,
             'seed': 0, 'git_commit': 'test-fixture'}
    path = tmp_path / 'cifar100_simclr_seed0_ep010.pt'
    torch.save(state, path)
    return path, state


def test_labels_never_change_optimizer_inputs(tmp_path):
    path, state = snapshot(tmp_path)
    cfg = problem().cfg
    p, meta, _, _ = build_problem(path, cfg, 2)
    state['labels'] = state['labels'].roll(1)
    torch.save(state, path)
    altered, newmeta, _, _ = build_problem(path, cfg, 2)
    for field in ('similarities', 'candidates', 'collisions', 'distances', 'mask'):
        assert torch.equal(getattr(p, field), getattr(altered, field))
    assert meta['anchor_indices'] == newmeta['anchor_indices']
    assert meta['pool_indices'] == newmeta['pool_indices']


def test_runner_complete_logs_and_overwrite_protection(tmp_path):
    path, _ = snapshot(tmp_path)
    output = tmp_path / 'pilot.jsonl'
    config = {'snapshots': [str(path)], 'cases': [{'pool_size': 6, 'num_negatives': 2}],
              'anchors': 2, 'seeds': [0, 1], 'budget': 20, 'reference': 'enumeration',
              'bpso': {'swarm_size': 4, 'knn_k': 2}}
    manifest = run(config, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert manifest['status'] == 'complete' and manifest['rows'] == 28
    assert len(rows) == 28
    assert len({r['instance_id'] for r in rows}) == 1
    assert {r['method'] for r in rows} == set(METHODS)
    assert all(0 <= r['fnr_selected'] <= 1 and r['optimality_gap'] >= -1e-10 for r in rows)
    assert all(len(r['source_sha256']) == 64 for r in rows)
    with pytest.raises(FileExistsError):
        run(config, output)


def test_invalid_snapshot_rejected(tmp_path):
    path, state = snapshot(tmp_path)
    state['z1'][0] = float('nan')
    torch.save(state, path)
    with pytest.raises(ValueError, match='finite'):
        load_snapshot(path)
