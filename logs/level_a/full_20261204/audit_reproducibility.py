"""Independently compare identical default runs across the three studies."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ('snapshot_sha256', 'source_sha256', 'anchor_index', 'selected_pool_positions',
          'fitness', 'common_objective_fitness', 'fnr_selected', 'mean_hardness', 'convergence')


def default_cases(study):
    manifest = json.loads((ROOT / study / 'study_manifest.json').read_text())
    assert manifest['status'] == 'complete'
    found = {}
    for completed in manifest['completed_cases']:
        case = completed['case']
        if study == 'benchmark':
            include = case['pool_size'] == 128 and case['num_negatives'] == 16
        else:
            include = case['setting'] == ('full' if study == 'ablation' else 'default')
        if not include:
            continue
        rows = {}
        path = ROOT / study / 'cases' / completed['case_id'] / 'results.jsonl.gz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == completed['results_sha256']
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row['method'] == 'bpso_cnpm':
                    key = row['seed'], row['anchor_row']
                    assert key not in rows
                    rows[key] = {field: row[field] for field in FIELDS}
        assert len(rows) == len(manifest['config']['seeds']) * manifest['config']['anchors']
        found[case['snapshot']] = rows
    assert len(found) == len(manifest['config']['snapshots'])
    return found


if __name__ == '__main__':
    baseline = default_cases('benchmark')
    comparisons = {}
    for study in ('ablation', 'sensitivity'):
        actual = default_cases(study)
        assert actual.keys() == baseline.keys()
        for snapshot, expected in baseline.items():
            assert actual[snapshot] == expected, (study, snapshot)
        comparisons[study] = sum(len(rows) for rows in actual.values())
    report = {'status': 'complete', 'exact_default_run_matches': comparisons,
              'fields_compared': FIELDS,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (ROOT / 'cross_study_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
