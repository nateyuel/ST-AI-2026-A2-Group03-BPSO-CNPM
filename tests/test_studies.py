from dataclasses import replace
import itertools
from pathlib import Path

import pytest

pytest.importorskip("ortools")

import torch
import yaml

from cnpm.baselines.ablations import VARIANTS, optimize_ablation, variant_problem
from cnpm.baselines.exact_ref import cp_sat_reference, enumerate_optimum, quadratic_coefficients, best_observed_reference
from cnpm.baselines.optimizers import optimize
from experiments.level_a import digest, source_provenance
from experiments.scaling import scaling_cases, scaling_case
from experiments.studies import _case_run, make_cases
from test_level_a import problem, snapshot


@pytest.mark.parametrize('k', [1, 2, 4])
def test_cp_sat_bounds_and_quadratic_objective_against_exhaustive(k):
    p = problem()
    p.cfg = replace(p.cfg, num_negatives=k)
    for a in range(2):
        linear, pair, constant = quadratic_coefficients(p, a)
        for chosen in itertools.combinations(range(1, 6), k):
            expected = constant + sum(float(linear[j]) for j in chosen)
            expected += sum(float(pair[j, l]) for j, l in itertools.combinations(chosen, 2))
            x = torch.zeros_like(p.similarities)
            x[a, list(chosen)] = 1
            assert float(p.evaluate(x[:, None])[a, 0]) == pytest.approx(expected, abs=1e-12)
    _, exact, _ = enumerate_optimum(p)
    refs = cp_sat_reference(p, time_limit=30.0)
    for a, ref in enumerate(refs):
        assert ref['status'] == 'OPTIMAL'
        assert ref['lower_bound'] <= float(exact[a]) + 1e-12
        assert ref['fitness'] == pytest.approx(float(exact[a]), abs=1e-7)
        assert ref['fitness'] - ref['lower_bound'] <= 2 * ref['rounding_error_bound'] + 1e-10
        assert 0 not in ref['selection']


def test_reference_timeout_keeps_feasible_incumbent_and_bounds():
    p = problem()
    warm = optimize(p, 'random_k', 9, 40)
    refs = cp_sat_reference(p, warm.selection, time_limit=1e-9)
    _, exact, _ = enumerate_optimum(p)
    for a, ref in enumerate(refs):
        assert ref['fitness'] <= float(warm.fitness[a]) + 1e-12
        assert ref['lower_bound'] <= float(exact[a]) + 1e-12
        assert len(ref['selection']) == p.K
        assert not ref['optimal_for_scaled_objective']
    best = best_observed_reference([warm, optimize(p, 'bpso_cnpm', 1, 40)])
    assert all(r['status'] == 'NOT_PROVEN_OPTIMAL' for r in best)


@pytest.mark.parametrize('variant', VARIANTS)
def test_ablation_feasibility_budget_and_objective(variant):
    p = problem()
    actual = optimize_ablation(p, variant, 2, 40)
    effective = variant_problem(p, variant)
    assert actual.evaluations == 40
    assert (actual.selection.sum(-1) == p.K).all()
    assert not (actual.selection.bool() & effective.mask).any()
    assert torch.allclose(actual.fitness, effective.evaluate(actual.selection[:, None])[:, 0], atol=1e-12, rtol=0)
    if variant == 'full':
        default = optimize(p, 'bpso_cnpm', 2, 40)
        assert torch.equal(actual.selection, default.selection)
        assert actual.history == default.history


def test_ablation_changes_are_explicit_and_dense_matches_low_rank():
    p = problem()
    assert not variant_problem(p, 'without_o2').mask.any()
    assert variant_problem(p, 'without_o2').cfg.lambda_fn == 0
    assert variant_problem(p, 'without_o3').cfg.lambda_cur == 0
    assert variant_problem(p, 'without_o4').cfg.w_max == variant_problem(p, 'without_o4').cfg.w_min
    x = optimize(p, 'random_k', 1, 40).selection[:, None]
    assert torch.allclose(p.evaluate(x), variant_problem(p, 'without_o7').evaluate(x), atol=1e-12, rtol=0)


def test_full_configuration_coverage():
    config = yaml.safe_load(Path('configs/level_a_full.yaml').read_text())
    assert config['seeds'] == list(range(30)) and config['anchors'] == 50
    assert len(make_cases(config, 'benchmark')) == 40
    assert len(make_cases(config, 'ablation')) == 40
    assert len(make_cases(config, 'sensitivity')) == 50
    assert len(scaling_cases(config)) == 16


def test_case_resume_and_snapshot_change_rejection(tmp_path):
    path, state = snapshot(tmp_path)
    config = {'snapshots': [str(path)], 'snapshot_hashes': {str(path): digest(path)}, 'anchors': 2,
              'seeds': [0, 1], 'instance_seed': 0, 'budget': 20, 'cpu_threads_per_worker': 1,
              'bpso': {'swarm_size': 4, 'knn_k': 2}, 'reference_time_limit_seconds': 0.01,
              'reference_integer_scale': 100000000}
    case = {'snapshot': str(path), 'study': 'benchmark', 'setting': 'tiny', 'pool_size': 6, 'num_negatives': 2}
    payload = case, config, source_provenance(), str(tmp_path / 'output')
    result = _case_run(payload)
    assert result['rows'] == 28
    shard = next((tmp_path / 'output').glob('cases/*/seed000_random_k.json'))
    previous = shard.stat().st_mtime_ns
    # Force assembly from completed search shards, as after a process interruption.
    (shard.parent / 'complete.json').unlink()
    again = _case_run(payload)
    assert again['rows'] == result['rows']
    assert shard.stat().st_mtime_ns == previous
    state['labels'] = state['labels'].roll(1)
    torch.save(state, path)
    with pytest.raises(ValueError, match='Snapshot changed'):
        _case_run(payload)


def test_scaling_measures_cpu_without_fabricating_gpu_memory(tmp_path):
    path, _ = snapshot(tmp_path)
    config = {'bpso': {'swarm_size': 4, 'knn_k': 2}, 'seeds': [0, 1],
              'scaling': {'device': 'cpu', 'cpu_threads': 1, 'num_iters': 1}}
    case = {'snapshot': str(path), 'batch_size': 4, 'pool_size': 6, 'num_negatives': 2}
    result = scaling_case((case, config, source_provenance(), str(tmp_path / 'scaling')))
    assert result['rows'] == 2 and result['mean_runtime_seconds'] > 0
    import json
    for file in (tmp_path / 'scaling').glob('cases/*/seed*.json'):
        row = json.loads(file.read_text())
        assert row['peak_gpu_memory_mb'] is None and row['process_peak_rss_mb'] > 0
