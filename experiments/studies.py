"""Resumable full benchmark, O1 to O7 ablations and one-factor sensitivity studies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import torch
import yaml

from cnpm.baselines.ablations import DEFINITIONS, VARIANTS, optimize_ablation, variant_problem
from cnpm.baselines.exact_ref import cp_sat_reference, enumerate_optimum, relative_gap
from cnpm.baselines.optimizers import METHODS, optimize
from cnpm.engine.bpso_cnpm import BPSOConfig
from experiments.level_a import build_problem, source_provenance, digest


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))
        f.flush()
        os.fsync(f.fileno())
        temp = f.name
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def make_cases(config, study):
    cases = []
    for snapshot in config['snapshots']:
        if study == 'benchmark':
            settings = [{'pool_size': p, 'num_negatives': k, 'setting': f'p{p}_k{k}'}
                        for p in config['pool_sizes'] for k in config['negative_counts'] if k < p]
        elif study == 'ablation':
            settings = [{'pool_size': 128, 'num_negatives': 16, 'setting': name, 'variant': name}
                        for name in VARIANTS]
        elif study == 'sensitivity':
            settings = [{'pool_size': 128, 'num_negatives': 16, 'setting': 'default'}]
            for k in config['negative_counts']:
                if k != 16:
                    settings.append({'pool_size': 128, 'num_negatives': k, 'setting': f'k{k}'})
            for name, default in [('lambda_div', 0.5), ('lambda_fn', 1.0)]:
                for value in config['sensitivity'][name]:
                    if value != default:
                        settings.append({'pool_size': 128, 'num_negatives': 16,
                                         'setting': f'{name}_{value}', name: value})
            settings.append({'pool_size': 128, 'num_negatives': 16, 'setting': 'percentile_window', 'window_mode': 'percentile'})
        else:
            raise ValueError(study)
        for setting in settings:
            cases.append({'snapshot': snapshot, 'study': study, **setting})
    return cases


def _case_run(payload):
    case, config, provenance, output = payload
    torch.set_num_threads(config['cpu_threads_per_worker'])
    expected_hash = provenance['source_sha256']
    if digest(case['snapshot']) != config['snapshot_hashes'][case['snapshot']]:
        raise ValueError('Snapshot changed during the study.')
    if source_provenance()['source_sha256'] != expected_hash:
        raise RuntimeError('Source files changed during the study. Stop and use a new output directory.')
    key = canonical_hash(case)[:16]
    directory = Path(output) / 'cases' / key
    directory.mkdir(parents=True, exist_ok=True)
    signature = canonical_hash({'case': case, 'config': config, 'source_sha256': expected_hash})
    complete = directory / 'complete.json'
    if complete.exists():
        saved = read_json(complete)
        if saved['signature'] != signature:
            raise ValueError('Completed case belongs to different source/configuration.')
        results = directory / 'results.jsonl.gz'
        if not results.exists() or hashlib.sha256(results.read_bytes()).hexdigest() != saved['results_sha256']:
            raise ValueError('Completed case output is missing or corrupted.')
        return saved
    cfg = BPSOConfig(**{**config['bpso'], **{k: v for k, v in case.items() if k in BPSOConfig.__dataclass_fields__}})
    variant = case.get('variant', 'full')
    pool_mode = 'random' if variant == 'without_o7' else 'strided'
    preparation = time.perf_counter()
    problem, metadata, anchor_labels, candidate_labels = build_problem(
        case['snapshot'], cfg, config['anchors'], config['instance_seed'],
        pool_mode=pool_mode, window_mode=case.get('window_mode', 'raw'))
    preparation = time.perf_counter() - preparation
    if (directory / 'case.json').exists():
        previous = read_json(directory / 'case.json')
        if previous['signature'] != signature or previous['snapshot_sha256'] != metadata['snapshot_sha256']:
            raise ValueError('Partial case belongs to different source, config, or snapshot.')
    atomic_json(directory / 'case.json', {'signature': signature, 'case': case, **metadata,
                'config': asdict(cfg), 'preparation_seconds': preparation,
                'source_sha256': expected_hash, 'snapshot_sha256': metadata['snapshot_sha256']})
    methods = list(METHODS) if case['study'] == 'benchmark' else ['bpso_cnpm']
    effective = variant_problem(problem, variant) if case['study'] == 'ablation' else problem
    records = []
    best_values = torch.full((config['anchors'],), float('inf'), dtype=torch.float64)
    best_masks = torch.zeros_like(problem.similarities)
    started = time.perf_counter()
    for seed in config['seeds']:
        for method in methods:
            shard = directory / f'seed{seed:03d}_{method}.json'
            if shard.exists():
                result = read_json(shard)
                if result['signature'] != signature or result['seed'] != seed or result['method'] != method or len(result['rows']) != config['anchors']:
                    raise ValueError(f'Invalid completed shard {shard}')
            else:
                begin = time.perf_counter()
                if case['study'] == 'ablation':
                    found = optimize_ablation(problem, variant, seed, config['budget'])
                else:
                    found = optimize(problem, method, seed, config['budget'])
                seconds = time.perf_counter() - begin
                expected_evaluations = 1 if method in ('topk', 'window_topk') else config['budget']
                if found.evaluations != expected_evaluations or not (found.selection.sum(-1) == cfg.num_negatives).all() or (found.selection.bool() & effective.mask).any():
                    raise AssertionError('Search violated budget or selection constraints.')
                # Common weights allow interpretable reporting when an
                # ablation/sensitivity changes the search objective itself.
                common = replace(problem, cfg=replace(cfg, lambda_div=0.5, lambda_fn=1.0, lambda_cur=1.0))
                common_values = common.evaluate(found.selection[:, None])[:, 0]
                rows = []
                for a in range(config['anchors']):
                    selected = found.selection[a].bool()
                    convergence = [entry for entry in found.history if entry['evaluations'] % 20 == 0 or entry is found.history[0] or entry is found.history[-1]]
                    rows.append({
                        'level': 'A', 'study': case['study'], 'case_id': key, 'setting': case['setting'],
                        'dataset': metadata['dataset'], 'snapshot_epoch': metadata['snapshot_epoch'],
                        'snapshot_sha256': metadata['snapshot_sha256'], 'snapshot_git_commit': metadata['snapshot_git_commit'],
                        'anchor_index': metadata['anchor_indices'][a], 'anchor_row': a,
                        'seed': seed, 'method': method, 'variant': variant,
                        'config': asdict(cfg), 'effective_config': asdict(effective.cfg),
                        'fitness': float(found.fitness[a]), 'common_objective_fitness': float(common_values[a]),
                        'fnr_selected': float((candidate_labels[a, selected] == anchor_labels[a]).double().mean()),
                        'mean_hardness': float(problem.similarities[a, selected].mean()),
                        'mean_collision': float(problem.collisions[a, selected].mean()),
                        'original_mask_violations': int((selected & problem.mask[a]).sum()),
                        'mask_relaxed': metadata['mask_relaxed'][a], 'pool_mode': pool_mode,
                        'window_mode': case.get('window_mode', 'raw'),
                        'selected_pool_positions': selected.nonzero().flatten().tolist(),
                        'fitness_evaluations': found.evaluations, 'budget_limit': config['budget'],
                        'search_seconds_for_anchor_batch': seconds, 'anchors_in_batch': config['anchors'],
                        'cpu_threads': config['cpu_threads_per_worker'], 'device': 'cpu',
                        'timing_context': 'concurrent CPU study workers; not isolated scaling measurements',
                        'git_commit': provenance['git_commit'], 'source_dirty': provenance['source_dirty'],
                        'source_sha256': expected_hash,
                        'convergence': [{'evaluations': e['evaluations'], 'best_fitness': e['best_fitness'][a]} for e in convergence],
                    })
                result = {'signature': signature, 'seed': seed, 'method': method, 'rows': rows}
                atomic_json(shard, result)
            for a, row in enumerate(result['rows']):
                if row['fitness'] < best_values[a]:
                    best_values[a] = row['fitness']
                    best_masks[a].zero_()
                    best_masks[a, row['selected_pool_positions']] = 1
            records.extend(result['rows'])
        if seed % 5 == 4:
            print(f"{case['study']} {Path(case['snapshot']).stem} {case['setting']}: seed {seed + 1}/{len(config['seeds'])}", flush=True)

    reference_path = directory / 'reference.json'
    references = None
    if case['study'] == 'benchmark':
        if reference_path.exists():
            reference = read_json(reference_path)
            if reference['signature'] != signature:
                raise ValueError('Reference signature mismatch.')
            references = reference['anchors']
        else:
            if cfg.pool_size == 24:
                masks, values, counts = enumerate_optimum(problem, max_subsets=1_000_000)
                references = [{'type': 'exhaustive', 'status': 'OPTIMAL', 'fitness': float(v), 'lower_bound': float(v),
                               'selection': masks[a].nonzero().flatten().tolist(), 'subsets': counts[a]}
                              for a, v in enumerate(values)]
            elif cfg.pool_size == 128:
                references = cp_sat_reference(problem, best_masks, time_limit=config['reference_time_limit_seconds'],
                                              scale=config['reference_integer_scale'])
            else:
                references = [{'type': 'best_observed', 'status': 'NOT_PROVEN_OPTIMAL', 'fitness': float(v), 'lower_bound': None,
                               'selection': best_masks[a].nonzero().flatten().tolist(), 'methods': methods, 'seeds': config['seeds']}
                              for a, v in enumerate(best_values)]
            atomic_json(reference_path, {'signature': signature, 'anchors': references})

    with tempfile.NamedTemporaryFile(dir=directory, suffix='.gz.tmp', delete=False) as temp:
        temp_name = temp.name
    with gzip.open(temp_name, 'wt') as stream:
        for row in records:
            ref = None if references is None else references[row['anchor_row']]
            if ref is not None:
                if row['fitness'] < ref['fitness'] - 1e-8:
                    raise AssertionError('Reference is worse than a supplied optimizer incumbent.')
                row.update(reference_type=ref['type'], reference_status=ref['status'], reference_fitness=ref['fitness'],
                           reference_lower_bound=ref['lower_bound'], reference_gap=relative_gap(row['fitness'], ref['fitness']),
                           optimality_gap=relative_gap(row['fitness'], ref['fitness']) if ref['type'] == 'exhaustive' else None)
            else:
                row.update(reference_type=None, reference_gap=None, optimality_gap=None)
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    destination = directory / 'results.jsonl.gz'
    os.replace(temp_name, destination)
    summary = {'signature': signature, 'case_id': key, 'case': case, 'status': 'complete',
               'rows': len(records), 'search_elapsed_this_invocation': time.perf_counter() - started,
               'results_sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    atomic_json(complete, summary)
    return summary


def run_study(config, study, output):
    base = BPSOConfig(**config['bpso'])
    if base.objective != 'windowed' or base.pool_mode != 'strided':
        raise ValueError('These studies use the windowed objective; run experiments.level_a instead.')
    config = {**config, 'snapshot_hashes': {p: digest(p) for p in config['snapshots']}}
    if len(set(config['seeds'])) != len(config['seeds']) or not config['seeds']:
        raise ValueError('Seeds must be nonempty and unique.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = source_provenance()
    cases = make_cases(config, study)
    expected_rows = len(cases) * len(config['seeds']) * config['anchors'] * (len(METHODS) if study == 'benchmark' else 1)
    manifest_path = output / 'study_manifest.json'
    signature = canonical_hash({'study': study, 'config': config, 'source_sha256': provenance['source_sha256']})
    if manifest_path.exists() and read_json(manifest_path)['signature'] != signature:
        raise ValueError('Existing study uses a different source/configuration. Choose a new output directory.')
    manifest = {'status': 'running', 'study': study, 'signature': signature, 'config': config,
                'expected_cases': len(cases), 'expected_rows': expected_rows, **provenance,
                'ablation_definitions': DEFINITIONS if study == 'ablation' else None,
                'completed_cases': []}
    atomic_json(manifest_path, manifest)
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=config['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_case_run, (case, config, provenance, str(output))) for case in cases]
            for future in as_completed(futures):
                done = future.result()
                manifest['completed_cases'].append(done)
                atomic_json(manifest_path, manifest)
                print(f"{study}: {len(manifest['completed_cases'])}/{len(cases)} cases complete", flush=True)
        assert sum(c['rows'] for c in manifest['completed_cases']) == expected_rows
        manifest.update(status='complete', elapsed_seconds_this_invocation=time.perf_counter() - start)
        atomic_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status='incomplete', error=str(error))
        atomic_json(manifest_path, manifest)
        raise
    return manifest


def main(study=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    if study is None:
        parser.add_argument('--study', choices=('benchmark', 'ablation', 'sensitivity'), required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    result = run_study(config, study or args.study, args.output)
    print(f"PASS: {result['study']}, {result['expected_rows']} rows.", flush=True)


if __name__ == '__main__':
    main()
