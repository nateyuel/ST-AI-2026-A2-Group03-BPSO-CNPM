import json

import pytest
import torch

from experiments.swarm_screen import run, screen_batch, whole_batch_pools


def fixture_config():
    return {"batch_size": 8, "anchors": 3, "anchor_chunk_size": 2,
            "num_negatives": [2, 4], "seeds": [0, 1], "store_indices": True,
            "cpu_threads": 1, "bpso": {"objective": "debiased_dpp", "lambda_div": 0.05,
                                       "swarm_size": 3, "num_iters": 2, "knn_k": 3}}


def embeddings():
    g = torch.Generator().manual_seed(55)
    return torch.nn.functional.normalize(torch.randn(16, 8, generator=g, dtype=torch.float64), dim=-1)


def test_pool_includes_every_negative_including_tail():
    anchors = torch.tensor([0, 1, 255, 256, 511])
    pools = whole_batch_pools(512, anchors)
    assert pools.shape == (5, 510)
    for anchor, pool in zip(anchors.tolist(), pools.tolist()):
        assert pool == sorted(set(range(512)) - {anchor, (anchor+256) % 512})


def test_chunking_does_not_change_pairing_scores_or_selected_indices():
    cfg = fixture_config()
    z = embeddings()
    labels = torch.arange(8).repeat(2) % 3
    first = list(screen_batch(z, labels, cfg))
    again = list(screen_batch(z, labels, {**cfg, "anchor_chunk_size": 1}))
    index = lambda rows: {(r["anchor"], r["K"], r["seed"]): r for r in rows}
    assert len(first) == 3 * 2 * 2
    for key, row in index(first).items():
        other = index(again)[key]
        assert row["swarm_indices"] == other["swarm_indices"]
        assert row["swarm_fitness"] == pytest.approx(other["swarm_fitness"], abs=1e-12)
        assert row["swarm_fitness"] <= row["greedy_fitness"] + 1e-12
        assert len(set(row["swarm_indices"])) == row["K"]
        assert row["anchor"] not in row["swarm_indices"]
        assert row["anchor"] + 8 not in row["swarm_indices"]
        assert row["evaluations_including_final"] >= 3 * 3 + 1


def test_screen_manifest_and_no_overwrite(tmp_path):
    z = embeddings().float()
    path = tmp_path / "cifar100_simclr_seed0_ep010.pt"
    torch.save({"z1": z[:8], "z2": z[8:], "labels": torch.arange(8) % 3,
                "dataset": "cifar100", "seed": 0, "epoch": 10, "git_commit": "synthetic"}, path)
    cfg = {**fixture_config(), "snapshots": [str(path)]}
    output = tmp_path / "screen.jsonl"
    result = run(cfg, output)
    assert result["status"] == "complete" and result["rows"] == 12
    assert len(result["screen"]) == 2
    assert len(output.read_text().splitlines()) == 12
    assert json.loads(output.with_suffix(".manifest.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError):
        run(cfg, output)


def test_partial_failure_never_marked_complete(tmp_path):
    output = tmp_path / "failed.jsonl"
    with pytest.raises(FileNotFoundError):
        run({**fixture_config(), "snapshots": [str(tmp_path / "missing.pt")]}, output)
    assert json.loads(output.with_suffix(".manifest.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("override", [{"seeds": [0, 0]}, {"num_negatives": [15]},
                                      {"anchor_chunk_size": 0}, {"anchors": 9}])
def test_invalid_screen_configuration_rejected(override):
    with pytest.raises(ValueError):
        list(screen_batch(embeddings(), torch.arange(16), {**fixture_config(), **override}))
