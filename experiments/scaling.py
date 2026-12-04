"""Isolated online-selector scaling; CPU RSS is never labeled GPU memory."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
from pathlib import Path
import platform
import resource
import time

import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives
from experiments.level_a import digest, load_snapshot, source_provenance
from experiments.studies import atomic_json, canonical_hash, read_json


def scaling_cases(config):
    scaling = config['scaling']
    return [{'snapshot': p, 'batch_size': b, 'pool_size': pool,
             'num_negatives': scaling['negatives_by_pool'][pool]}
            for p in scaling['snapshots'] for b in scaling['batch_sizes']
            for pool in scaling['pool_sizes'] if pool <= 2 * b - 2]


def scaling_case(payload):
    case, config, provenance, output = payload
    s = config['scaling']
    torch.set_num_threads(s['cpu_threads'])
    if source_provenance()['source_sha256'] != provenance['source_sha256']:
        raise ValueError('Source changed during scaling.')
    signature = canonical_hash({'case': case, 'config': config, 'source': provenance['source_sha256'],
                                'snapshot_sha256': digest(case['snapshot'])})
    directory = Path(output) / 'cases' / canonical_hash(case)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        result = read_json(directory / 'complete.json')
        if result['signature'] != signature:
            raise ValueError('Scaling source/config/snapshot changed.')
        for seed in config['seeds']:
            row = read_json(directory / f'seed{seed:03d}.json')
            if row['signature'] != signature:
                raise ValueError('Scaling shard signature mismatch.')
        return result
    device = torch.device(s['device'])
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested scaling device is unavailable.')
    state, _, _ = load_snapshot(case['snapshot'])
    b = case['batch_size']
    if b > len(state['z1']):
        raise ValueError('Scaling batch exceeds snapshot length.')
    z = torch.cat((state['z1'][:b], state['z2'][:b])).float().to(device)
    cfg = BPSOConfig(**{**config['bpso'], 'pool_size': case['pool_size'],
                       'num_negatives': case['num_negatives'], 'num_iters': s['num_iters']})
    total_epochs = 100 if state['dataset'] == 'cifar100' else 50
    torch.manual_seed(999)
    select_negatives(z, state['epoch'], total_epochs, cfg)  # one unmeasured warmup
    rows = []
    for seed in config['seeds']:
        path = directory / f'seed{seed:03d}.json'
        if path.exists():
            row = read_json(path)
            if row['signature'] != signature:
                raise ValueError('Scaling shard signature mismatch.')
        else:
            torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            selected, stats = select_negatives(z, state['epoch'], total_epochs, cfg)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            anchor = torch.arange(2 * b, device=device)[:, None]
            assert selected.shape == (2 * b, cfg.num_negatives)
            assert not (selected == anchor).any() and not (selected == (anchor + b) % (2*b)).any()
            assert all(len(torch.unique(v)) == cfg.num_negatives for v in selected)
            row = {'signature': signature, **case, 'seed': seed, 'dataset': state['dataset'],
                   'snapshot_epoch': state['epoch'], 'snapshot_sha256': digest(case['snapshot']),
                   'source_sha256': provenance['source_sha256'], 'git_commit': provenance['git_commit'],
                   'source_dirty': provenance['source_dirty'], 'device': str(device),
                   'torch_version': torch.__version__, 'processor': platform.processor(),
                   'cpu_threads': s['cpu_threads'], 'config': asdict(cfg), 'runtime_seconds': elapsed,
                   'anchors': 2*b, 'timing_context': 'one isolated case process; one warmup; online selector including preparation',
                   'process_peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   'rss_scope': 'cumulative process peak including imports, snapshot loading, warmup and earlier repetitions of this case',
                   'peak_gpu_memory_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
                   'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                   'stats': stats}
            atomic_json(path, row)
        rows.append(row)
    summary = {'signature': signature, 'case': case, 'status': 'complete', 'rows': len(rows),
               'mean_runtime_seconds': sum(r['runtime_seconds'] for r in rows) / len(rows),
               'peak_process_rss_mb': max(r['process_peak_rss_mb'] for r in rows)}
    atomic_json(directory / 'complete.json', summary)
    return summary


def run_scaling(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = source_provenance()
    cases = scaling_cases(config)
    signature = canonical_hash({'config': config, 'source': provenance['source_sha256'],
                                'snapshots': {p: digest(p) for p in config['scaling']['snapshots']}})
    manifest_path = output / 'study_manifest.json'
    if manifest_path.exists() and read_json(manifest_path)['signature'] != signature:
        raise ValueError('Existing scaling study source/configuration changed.')
    manifest = {'study': 'scaling', 'signature': signature, 'status': 'running', 'config': config,
                'expected_cases': len(cases), 'expected_rows': len(cases) * len(config['seeds']),
                'gpu_memory_measured': config['scaling']['device'].startswith('cuda'),
                **provenance, 'completed_cases': []}
    atomic_json(manifest_path, manifest)
    # A fresh process per case prevents another batch size's RSS peak leaking
    # into this case. Only one worker runs, so timings have no study contention.
    try:
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            for case in cases:
                result = pool.submit(scaling_case, (case, config, provenance, str(output))).result()
                manifest['completed_cases'].append(result)
                atomic_json(manifest_path, manifest)
                print(f"scaling: {len(manifest['completed_cases'])}/{len(cases)} cases complete", flush=True)
        manifest['status'] = 'complete'
        atomic_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status='incomplete', error=str(error))
        atomic_json(manifest_path, manifest)
        raise
    return manifest


if __name__ == '__main__':
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run_scaling(yaml.safe_load(Path(args.config).read_text()), args.output)
