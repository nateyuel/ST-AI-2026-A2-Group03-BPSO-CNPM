import json
from pathlib import Path

import pytest
import yaml

from experiments.revision_configs import VARIANTS, all_configs, method_of

FINAL = Path("logs/final")


def test_committed_files_match_generator():
    committed = {p.name: yaml.safe_load(p.read_text()) for p in Path("configs/revision").glob("*.yaml")}
    assert committed == all_configs()


@pytest.mark.parametrize("log", sorted(FINAL.glob("*/*.jsonl")), ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_matches_final_run_settings(log):
    first = json.loads(log.open().readline())
    cfg = all_configs()[f"{log.parent.name}_{first['dataset']}.yaml"]
    assert VARIANTS[log.parent.name][0] == first["method"]
    assert cfg["epochs"] == first["total_epochs"]
    for key, value in first["config"].items():
        assert cfg.get(key, value) == value, key


def test_topk_and_long_runs():
    cfgs = all_configs()
    assert cfgs["topk_w16_cifar100.yaml"]["neg_weight"] == 16.0
    assert method_of("topk_w16_cifar100.yaml") == "topk"
    assert method_of("swarm_off_stl10.yaml") == "bpso_cnpm"
    long = cfgs["bpso_ep200_cifar100.yaml"]
    assert long["epochs"] == 200 and long["log_dir"] == "logs/revision/bpso_ep200"
    assert {k: v for k, v in long.items() if k not in ("epochs", "log_dir", "ckpt_dir")} == \
        {k: v for k, v in cfgs["bpso_cifar100.yaml"].items() if k not in ("epochs", "log_dir", "ckpt_dir")}
