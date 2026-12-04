"""Run the full CPU experiment suite, then validate and summarize its outputs."""
import argparse
import json
import importlib.metadata
import platform
from pathlib import Path

import yaml

from experiments.scaling import run_scaling
from experiments.studies import run_study, atomic_json
from experiments.summarize_studies import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/level_a_full.yaml')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.output)
    atomic_json(root / 'environment.json', {'python': platform.python_version(), 'platform': platform.platform(),
                'packages': {p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'ortools', 'pyyaml')},
                'note': 'CPU scaling only; this suite does not establish GPU runtime or GPU memory.'})
    for study in ('benchmark', 'ablation', 'sensitivity'):
        run_study(config, study, root / study)
    run_scaling(config, root / 'scaling')
    print('PASS: full study verification\n' + json.dumps(summarize(root), indent=2), flush=True)


if __name__ == '__main__':
    main()
