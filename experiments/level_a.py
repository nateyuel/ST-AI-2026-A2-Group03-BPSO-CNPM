"""Reproducible frozen-embedding optimizer benchmark; no image training."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import time

import torch
import yaml

from cnpm.baselines.exact_ref import enumerate_optimum, relative_gap
from cnpm.baselines.optimizers import METHODS, SelectionProblem, optimize
from cnpm.engine.bpso_cnpm import BPSOConfig
from cnpm.engine.fitness import build_distinct_pools, build_strided_pools, collision_scores, curriculum_window, hard_mask, window_distance


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_snapshot(path):
    path = Path(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('z1', 'z2', 'labels', 'dataset', 'epoch', 'seed', 'git_commit'):
        if key not in state:
            raise ValueError(f'{path}: missing {key}')
    if state['dataset'] not in ('cifar100', 'stl10') or state['seed'] != 0:
        raise ValueError('The planned benchmark uses CIFAR-100/STL-10 seed 0 snapshots.')
    expected = f"{state['dataset']}_simclr_seed0_ep{state['epoch']:03d}.pt"
    if path.name != expected:
        raise ValueError(f'Expected SimCLR snapshot filename {expected}.')
    z1, z2, labels = state['z1'], state['z2'], state['labels']
    if z1.ndim != 2 or z1.shape != z2.shape or labels.shape != (len(z1),):
        raise ValueError('Snapshot tensor shapes are inconsistent.')
    if not z1.is_floating_point() or not z2.is_floating_point():
        raise ValueError('Embeddings must be floating point.')
    if labels.dtype not in (torch.int32, torch.int64) or (labels < 0).any():
        raise ValueError('Labeled snapshots are required for FNR measurement.')
    z = torch.cat((z1, z2)).double()
    if not torch.isfinite(z).all() or not torch.allclose(z.norm(dim=1), torch.ones(len(z), dtype=z.dtype), atol=1e-3, rtol=0):
        raise ValueError('Snapshot embeddings must be finite and unit normalized.')
    # Remove float32 norm rounding so the low-rank redundancy identity holds.
    z = torch.nn.functional.normalize(z, dim=-1)
    return state, z, labels.repeat(2)


def build_problem(path, cfg, anchors=50, instance_seed=0, pool_mode=None, window_mode='raw'):
    pool_mode = pool_mode or cfg.pool_mode
    state, z, labels = load_snapshot(path)
    n = len(z) // 2
    if not 1 <= anchors <= n or cfg.pool_size > len(z) - 2:
        raise ValueError('Too many anchors or candidates for this snapshot.')
    generator = torch.Generator().manual_seed(instance_seed)
    # Sample first-view anchors without replacement. Their second-view
    # counterparts are excluded by the same strided-pool builder as Level B.
    anchor_idx = torch.randperm(n, generator=generator)[:anchors]
    if pool_mode == 'strided':
        pool = build_strided_pools(len(z), cfg.pool_size, generator, 'cpu')[anchor_idx]
    elif pool_mode == 'distinct':
        pool = build_distinct_pools(len(z), cfg.pool_size, generator, 'cpu')[anchor_idx]
    elif pool_mode == 'random':
        random_scores = torch.rand((anchors, len(z)), generator=generator)
        rows = torch.arange(anchors)
        random_scores[rows, anchor_idx] = -1
        random_scores[rows, anchor_idx + n] = -1
        pool = random_scores.topk(cfg.pool_size, dim=1).indices
    else:
        raise ValueError('Unknown pool mode.')
    candidates = z[pool]
    similarities = torch.einsum('ad,apd->ap', z[anchor_idx], candidates)
    collisions = collision_scores(z, pool, cfg.knn_k, anchor_idx)
    original_mask = (collisions > cfg.delta) | (similarities > cfg.delta_sim)
    mask = hard_mask(similarities, collisions, cfg.delta, cfg.delta_sim, cfg.num_negatives)
    total_epochs = 100 if state['dataset'] == 'cifar100' else 50
    low, high = curriculum_window(state['epoch'], total_epochs)
    if cfg.objective == 'debiased_dpp':
        distances = (similarities > cfg.cos_fn).to(similarities.dtype)
    elif window_mode == 'raw':
        distances = window_distance(similarities, low, high)
    elif window_mode == 'percentile':
        bounds = torch.quantile(similarities, torch.tensor([low, high], dtype=similarities.dtype), dim=1)
        distances = window_distance(similarities, bounds[0, :, None], bounds[1, :, None])
    else:
        raise ValueError('Unknown window mode.')
    problem = SelectionProblem(similarities, candidates, collisions, distances, mask, cfg)
    metadata = {
        'snapshot': str(path), 'snapshot_sha256': digest(path),
        'snapshot_git_commit': state['git_commit'], 'dataset': state['dataset'],
        'snapshot_epoch': state['epoch'], 'snapshot_seed': state['seed'],
        'instance_seed': instance_seed, 'anchor_indices': anchor_idx.tolist(),
        'pool_indices': pool.tolist(), 'normalization': 'float64 unit normalization',
        'mask_relaxed': (original_mask & ~mask).any(dim=1).tolist(),
        'allowed_candidates': (~mask).sum(dim=1).tolist(),
        'pool_mode': pool_mode, 'window_mode': window_mode,
    }
    return problem, metadata, labels[anchor_idx], labels[pool]


def source_provenance():
    files = sorted([*Path('cnpm').rglob('*.py'), *Path('experiments').rglob('*.py')])
    hashes = {str(p): digest(p) for p in files}
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain', '--', 'cnpm', 'experiments', 'configs'], text=True)
    except subprocess.CalledProcessError:
        commit, status = 'unknown', 'unknown'
    return {'git_commit': commit, 'source_dirty': bool(status.strip()), 'source_files': hashes,
            'source_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def run(config, output, stage='pilot'):
    output = Path(output)
    if output.exists() or output.with_suffix('.manifest.json').exists():
        raise FileExistsError(f'Refusing to overwrite {output} or its manifest.')
    methods = config.get('methods', list(METHODS))
    if not methods or len(methods) != len(set(methods)) or any(m not in METHODS for m in methods):
        raise ValueError('Methods must be a nonempty unique list of known optimizers.')
    seeds = config['seeds']
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Provide unique optimizer seeds.')
    anchors, budget = config['anchors'], config['budget']
    common = BPSOConfig(**config.get('bpso', {}))
    if budget < common.swarm_size or budget % common.swarm_size:
        raise ValueError('Use a budget that is a positive multiple of swarm_size.')
    threads = config.get('cpu_threads', 2)
    if threads < 1:
        raise ValueError('cpu_threads must be positive.')
    torch.set_num_threads(threads)
    provenance = source_provenance()
    manifest = {'status': 'running', 'stage': stage, 'config': config, **provenance,
                'python': platform.python_version(), 'torch': torch.__version__,
                'device': 'cpu', 'dtype': 'float64', 'cpu_threads': threads,
                'reference_note': 'Enumeration only when requested and feasible; missing references have null gaps.',
                'budget_note': 'Initialization and mutations count. Deterministic heuristics use one evaluation; stochastic searches use the full limit.',
                'instances': []}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_suffix('.manifest.json')
    def save_manifest():
        temp = manifest_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(manifest, indent=2, allow_nan=False))
        temp.replace(manifest_path)
    save_manifest()
    rows_written = 0
    started = time.perf_counter()
    try:
        with output.open('x') as log:
            for snapshot in config['snapshots']:
                for case in config['cases']:
                    cfg = BPSOConfig(**{**asdict(common), 'pool_size': case['pool_size'], 'num_negatives': case['num_negatives']})
                    prep_start = time.perf_counter()
                    problem, meta, anchor_labels, candidate_labels = build_problem(snapshot, cfg, anchors, config.get('instance_seed', 0))
                    meta['config'] = asdict(cfg)
                    meta['preparation_seconds'] = time.perf_counter() - prep_start
                    optimum = None
                    reference = config.get('reference', 'none')
                    if reference not in ('none', 'enumeration'):
                        raise ValueError('This runner supports reference=none or enumeration.')
                    if reference == 'enumeration':
                        ref_start = time.perf_counter()
                        _, optimum, counts = enumerate_optimum(problem, config.get('max_exact_subsets', 200000))
                        meta['reference'] = {'type': 'exhaustive', 'optimum': optimum.tolist(), 'subsets': counts,
                                             'seconds': time.perf_counter() - ref_start}
                    manifest['instances'].append(meta)
                    save_manifest()
                    # Stable pairing ID excludes runtime fields.
                    pairing = {'snapshot_sha256': meta['snapshot_sha256'], 'config': asdict(cfg),
                               'anchors': meta['anchor_indices'], 'pools': meta['pool_indices']}
                    instance_id = hashlib.sha256(json.dumps(pairing, sort_keys=True).encode()).hexdigest()[:16]
                    for seed in seeds:
                        for method in methods:
                            search_start = time.perf_counter()
                            result = optimize(problem, method, seed, budget)
                            seconds = time.perf_counter() - search_start
                            assert result.evaluations == (1 if method in ('topk', 'window_topk') else budget)
                            assert (result.selection.sum(-1) == cfg.num_negatives).all()
                            assert not (result.selection.bool() & problem.mask).any()
                            print(f"{Path(snapshot).stem} P={cfg.pool_size} K={cfg.num_negatives} seed={seed} {method}: fitness={result.fitness.mean():.6f}, {seconds:.3f}s", flush=True)
                            for a in range(anchors):
                                bits = result.selection[a].bool()
                                value = float(result.fitness[a])
                                optimal_value = None if optimum is None else float(optimum[a])
                                if optimal_value is not None and value < optimal_value - 1e-8:
                                    raise AssertionError('Optimizer beat exhaustive optimum; inconsistent objectives.')
                                history, last_eval = [], -20
                                for entry in result.history:
                                    if entry['evaluations'] - last_eval >= 20 or entry is result.history[-1]:
                                        history.append({'evaluations': entry['evaluations'], 'best_fitness': entry['best_fitness'][a]})
                                        last_eval = entry['evaluations']
                                row = {
                                    'level': 'A', 'stage': stage, 'method': method, 'seed': seed,
                                    'instance_id': instance_id, 'anchor_index': meta['anchor_indices'][a],
                                    'dataset': meta['dataset'], 'snapshot_epoch': meta['snapshot_epoch'],
                                    'snapshot_sha256': meta['snapshot_sha256'], 'snapshot_git_commit': meta['snapshot_git_commit'],
                                    'git_commit': provenance['git_commit'], 'source_dirty': provenance['source_dirty'],
                                    'source_sha256': provenance['source_sha256'], 'config': asdict(cfg),
                                    'fitness': value, 'reference_type': 'exhaustive' if optimum is not None else None,
                                    'reference_fitness': optimal_value,
                                    'optimality_gap': None if optimum is None else relative_gap(value, optimal_value),
                                    'fnr_selected': float((candidate_labels[a, bits] == anchor_labels[a]).double().mean()),
                                    'mean_hardness': float(problem.similarities[a, bits].mean()),
                                    'mean_collision': float(problem.collisions[a, bits].mean()),
                                    'selected_pool_positions': bits.nonzero().flatten().tolist(),
                                    'mask_relaxed': meta['mask_relaxed'][a], 'allowed_candidates': meta['allowed_candidates'][a],
                                    'budget_limit': budget, 'fitness_evaluations': result.evaluations,
                                    'search_seconds_for_anchor_batch': seconds, 'anchors_in_batch': anchors,
                                    'device': 'cpu', 'convergence': history,
                                }
                                log.write(json.dumps(row, allow_nan=False) + '\n')
                                rows_written += 1
                            log.flush()
        expected = len(config['snapshots']) * len(config['cases']) * len(seeds) * len(methods) * anchors
        assert rows_written == expected
        manifest.update(status='complete', rows=rows_written, elapsed_seconds=time.perf_counter() - started)
        save_manifest()
    except BaseException as error:
        manifest.update(status='incomplete', rows=rows_written, error=str(error))
        save_manifest()
        raise
    print(f'PASS: {stage} completed, {rows_written} rows saved to {output}.', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stage', choices=('pilot', 'benchmark'), default='pilot')
    parser.add_argument('--seed', type=int, help='Run just this optimizer seed.')
    parser.add_argument('--method', choices=METHODS, help='Run just this method.')
    parser.add_argument('--snapshot', help='Run just this snapshot path.')
    args = parser.parse_args()
    with open(args.config) as stream:
        config = yaml.safe_load(stream)
    if args.seed is not None:
        config['seeds'] = [args.seed]
    if args.method is not None:
        config['methods'] = [args.method]
    if args.snapshot is not None:
        if args.snapshot not in config['snapshots']:
            parser.error(f'{args.snapshot} is not listed in the config.')
        config['snapshots'] = [args.snapshot]
    run(config, args.output, args.stage)


if __name__ == '__main__':
    main()
