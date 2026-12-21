import itertools
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from analysis.level_a_debiased_dpp import load_seed_means, summarize
from cnpm.baselines.exact_ref import enumerate_optimum, quadratic_coefficients
from cnpm.baselines.optimizers import METHODS, SelectionProblem, optimize
from cnpm.engine.bpso_cnpm import BPSOConfig
from experiments.level_a import build_problem, run
from experiments.studies import run_study

FINAL = dict(objective='debiased_dpp', pool_mode='distinct', lambda_div=0.05, cos_fn=0.7, tau=0.2)


def problem(a=2, p=8, k=3, d=6):
    g = torch.Generator().manual_seed(8)
    z = torch.nn.functional.normalize(torch.randn(a, p, d, generator=g, dtype=torch.float64), dim=-1)
    s = 2 * torch.rand(a, p, generator=g, dtype=torch.float64) - 1
    s[:, 1] = 0.9
    mask = torch.zeros(a, p, dtype=torch.bool)
    mask[:, 0] = True
    cfg = BPSOConfig(pool_size=p, num_negatives=k, swarm_size=4, knn_k=2, stagnation_q=1, **FINAL)
    return SelectionProblem(s, z, torch.zeros_like(s), (s > 0.7).double(), mask, cfg)


def manual(p, a, idx):
    z = p.candidates[a, idx]
    kept = [math.exp(s / 0.2) if s <= 0.7 else 0.0 for s in p.similarities[a, idx].tolist()]
    det = torch.linalg.det(z @ z.T + 1e-3 * torch.eye(len(idx), dtype=z.dtype)).item()
    return -(sum(kept) / len(idx) + 0.05 * math.log(det))


def snapshot(tmp_path, n=40):
    g = torch.Generator().manual_seed(16)
    z = [torch.nn.functional.normalize(torch.randn(n, 8, generator=g), dim=-1) for _ in range(2)]
    path = tmp_path / 'cifar100_simclr_seed0_ep010.pt'
    torch.save({'z1': z[0], 'z2': z[1], 'labels': torch.arange(n) % 4, 'dataset': 'cifar100',
                'epoch': 10, 'seed': 0, 'git_commit': 'fixture'}, path)
    return path


@pytest.mark.parametrize('method', METHODS)
def test_every_optimizer_reports_the_new_score_within_budget(method):
    p = problem()
    result = optimize(p, method, 0, budget=40)
    again = optimize(p, method, 0, budget=40)
    assert torch.equal(result.selection, again.selection) and result.history == again.history
    assert result.evaluations == (1 if method in ('topk', 'window_topk') else 40)
    assert (result.selection.sum(-1) == p.K).all() and not (result.selection.bool() & p.mask).any()
    _, optimum, _ = enumerate_optimum(p)
    for a in range(2):
        chosen = result.selection[a].nonzero().flatten().tolist()
        assert result.fitness[a].item() == pytest.approx(manual(p, a, chosen), abs=1e-9)
        assert result.fitness[a] >= optimum[a] - 1e-12


def test_exhaustive_optimum_matches_manual_enumeration():
    p = problem()
    _, values, _ = enumerate_optimum(p, chunk_size=5)
    for a in range(2):
        best = min(manual(p, a, list(c)) for c in itertools.combinations(range(1, 8), 3))
        assert values[a].item() == pytest.approx(best, abs=1e-9)
    with pytest.raises(ValueError, match='windowed'):
        quadratic_coefficients(p, 0)


def test_wrong_sized_particles_never_beat_feasible_ones():
    p = problem()
    x = torch.zeros(2, 3, 8, dtype=torch.float64)
    x[:, 0, 1:4] = 1
    x[:, 1, 1:7] = 1
    values = p.evaluate(x)
    assert values[0, 0].item() == pytest.approx(manual(p, 0, [1, 2, 3]), abs=1e-9)
    assert (values[:, 1:] == 0).all()
    largest = 0.05 * p.K * abs(math.log(1e-3))
    assert 2 * (math.exp(3.5) + largest) + 1 > largest


def test_build_problem_uses_distinct_images_and_the_cutoff(tmp_path):
    cfg = replace(problem().cfg, pool_size=24, num_negatives=4, knn_k=5)
    p, meta, _, _ = build_problem(snapshot(tmp_path), cfg, 10)
    assert meta['pool_mode'] == 'distinct'
    for anchor, pool in zip(meta['anchor_indices'], meta['pool_indices']):
        images = [i % 40 for i in pool]
        assert len(set(images)) == 24 and anchor % 40 not in images
    assert torch.equal(p.distances, (p.similarities > 0.7).double())
    old, old_meta, _, _ = build_problem(snapshot(tmp_path), replace(cfg, objective='windowed', pool_mode='strided'), 10)
    assert old_meta['pool_mode'] == 'strided' and old_meta['anchor_indices'] == meta['anchor_indices']


def test_windowed_studies_reject_the_new_objective(tmp_path):
    with pytest.raises(ValueError, match='windowed'):
        run_study({'snapshots': [], 'seeds': [0], 'bpso': FINAL}, 'benchmark', tmp_path / 'x')


@pytest.mark.parametrize('name,p,k', [('p128_k32', 128, 32), ('p24_k4', 24, 4)])
def test_configs_hold_the_frozen_setting(name, p, k):
    config = yaml.safe_load(Path(f'configs/level_a_debiased_dpp_{name}.yaml').read_text())
    assert config['cases'] == [{'pool_size': p, 'num_negatives': k}]
    assert {key: config['bpso'][key] for key in FINAL} == FINAL
    assert config['seeds'] == list(range(30)) and config['anchors'] == 50 and config['budget'] == 1000
    assert len(config['snapshots']) == 5


def test_runner_and_summary_agree(tmp_path):
    output = tmp_path / 'run.jsonl'
    config = {'snapshots': [str(snapshot(tmp_path))], 'cases': [{'pool_size': 12, 'num_negatives': 3}],
              'anchors': 3, 'seeds': [0, 1, 2], 'budget': 40, 'cpu_threads': 1, 'reference': 'enumeration',
              'bpso': {'swarm_size': 4, 'knn_k': 3, **FINAL}}
    assert run(config, output)['rows'] == 3 * 3 * len(METHODS)
    rows = {r['method']: r for r in summarize(load_seed_means([output]))}
    assert set(rows) == {*METHODS, 'swarm_off'}
    assert rows['swarm_off']['bpso_seed_losses'] == 0
    assert rows['swarm_off']['fitness_mean'] <= rows['window_topk']['fitness_mean'] + 1e-12
    assert all(r['optimality_gap_mean'] >= -1e-12 for m, r in rows.items() if m != 'swarm_off')
    with pytest.raises(ValueError, match='Duplicate'):
        load_seed_means([output, output])
