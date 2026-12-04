"""Validate study coverage and export summaries across independent seeds."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from cnpm.baselines.optimizers import METHODS
from experiments.studies import atomic_json, read_json


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    root = Path(root)
    verification = {'status': 'complete', 'studies': {},
                    'uncertainty_unit': 'seed means over the fixed sampled anchors; not individual anchors',
                    'gpu_scaling_completed': False}
    for study in ('benchmark', 'ablation', 'sensitivity'):
        directory = root / study
        manifest = read_json(directory / 'study_manifest.json')
        assert manifest['status'] == 'complete'
        cfg = manifest['config']
        totals, summaries = 0, []
        for completed in manifest['completed_cases']:
            case_dir = directory / 'cases' / completed['case_id']
            data = case_dir / 'results.jsonl.gz'
            assert hashlib.sha256(data.read_bytes()).hexdigest() == completed['results_sha256']
            groups, seen = defaultdict(list), set()
            with gzip.open(data, 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row['method'], row['seed'], row['anchor_row']
                    assert key not in seen
                    seen.add(key)
                    assert row['seed'] in cfg['seeds'] and 0 <= row['anchor_row'] < cfg['anchors']
                    expected = 1 if row['method'] in ('topk', 'window_topk') else cfg['budget']
                    assert row['fitness_evaluations'] == expected
                    assert len(set(row['selected_pool_positions'])) == row['config']['num_negatives']
                    assert row['source_sha256'] == manifest['source_sha256']
                    groups[(row['method'], row['seed'])].append(row)
                    totals += 1
            methods = METHODS if study == 'benchmark' else ['bpso_cnpm']
            assert len(seen) == len(methods) * len(cfg['seeds']) * cfg['anchors'] == completed['rows']
            for method in methods:
                seed_rows = [groups[(method, seed)] for seed in cfg['seeds']]
                assert all(len(rows) == cfg['anchors'] for rows in seed_rows)
                first = seed_rows[0][0]
                summary = {k: first[k] for k in ('dataset', 'snapshot_epoch', 'setting', 'method', 'variant')}
                summary.update(pool_size=first['config']['pool_size'], num_negatives=first['config']['num_negatives'],
                               seeds=len(seed_rows), anchors=cfg['anchors'], reference_type=first['reference_type'])
                for metric in ('fitness', 'common_objective_fitness', 'fnr_selected', 'mean_hardness', 'reference_gap'):
                    means = [statistics.mean(r[metric] for r in rows) for rows in seed_rows
                             if all(r[metric] is not None for r in rows)]
                    summary[metric + '_mean'] = statistics.mean(means) if means else None
                    summary[metric + '_std_across_seeds'] = statistics.stdev(means) if len(means) > 1 else None
                runtimes = [rows[0]['search_seconds_for_anchor_batch'] for rows in seed_rows]
                summary['batch_runtime_seconds_mean'] = statistics.mean(runtimes)
                summary['batch_runtime_seconds_std'] = statistics.stdev(runtimes) if len(runtimes) > 1 else None
                summaries.append(summary)
        assert totals == manifest['expected_rows']
        assert len(manifest['completed_cases']) == manifest['expected_cases']
        write_csv(root / f'{study}_summary.csv', summaries)
        verification['studies'][study] = {'cases': manifest['expected_cases'], 'rows': totals,
                                           'source_sha256': manifest['source_sha256']}
    directory = root / 'scaling'
    manifest = read_json(directory / 'study_manifest.json')
    assert manifest['status'] == 'complete'
    rows = [read_json(p) for p in sorted(directory.glob('cases/*/seed*.json'))]
    assert len(rows) == manifest['expected_rows']
    groups = defaultdict(list)
    for row in rows:
        assert row['source_sha256'] == manifest['source_sha256']
        if row['device'] == 'cpu':
            assert row['peak_gpu_memory_mb'] is None
        groups[(row['dataset'], row['batch_size'], row['pool_size'])].append(row)
    summaries = []
    for (dataset, batch, pool), group in sorted(groups.items()):
        assert sorted(r['seed'] for r in group) == sorted(manifest['config']['seeds'])
        runtimes = [r['runtime_seconds'] for r in group]
        summaries.append({'dataset': dataset, 'batch_size': batch, 'pool_size': pool,
                          'num_negatives': group[0]['num_negatives'], 'device': group[0]['device'],
                          'repetitions': len(group), 'runtime_seconds_mean': statistics.mean(runtimes),
                          'runtime_seconds_std': statistics.stdev(runtimes) if len(runtimes) > 1 else None,
                          'process_peak_rss_mb': max(r['process_peak_rss_mb'] for r in group),
                          'peak_gpu_memory_mb': max(r['peak_gpu_memory_mb'] for r in group) if group[0]['device'] != 'cpu' else None})
    write_csv(root / 'scaling_summary.csv', summaries)
    verification['studies']['scaling'] = {'cases': len(groups), 'rows': len(rows)}
    verification['gpu_scaling_completed'] = manifest['gpu_memory_measured']
    atomic_json(root / 'verification.json', verification)
    return verification


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    print(json.dumps(summarize(parser.parse_args().output), indent=2))
