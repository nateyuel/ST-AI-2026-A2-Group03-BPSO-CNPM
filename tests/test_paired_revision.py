import itertools
import json

import numpy as np
import pytest
from scipy.stats import rankdata

from analysis.paired_revision import analyze, bootstrap_means, exact_signed_rank, holm


@pytest.mark.parametrize("diffs", [[1, 2, 3, 4, 5], [1, -1, 2, -2, 0],
                                  [0, 0, 0], [-1, -2, -3], [1, 2, -4, 7]])
def test_exact_dp_agrees_with_bruteforce_including_ties_and_zeros(diffs):
    d = np.array([v for v in diffs if v])
    ranks = rankdata(abs(d))
    plus = ranks[d > 0].sum()
    cutoff = min(plus, ranks.sum()-plus)
    values = [sum(r * s for r, s in zip(ranks, signs))
              for signs in itertools.product([0, 1], repeat=len(d))]
    expected = min(1, 2 * sum(v <= cutoff for v in values)/len(values))
    assert exact_signed_rank(diffs)["p_value"] == expected


def test_five_pairs_cannot_pass_point_zero_five():
    result = exact_signed_rank([1, 2, 3, 4, 5])
    assert result["p_value"] == result["minimum_p"] == 0.0625
    assert result["rank_biserial"] == 1
    assert exact_signed_rank([-1, -2, -3])["rank_biserial"] == -1
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_bootstrap_stream_chunks_are_deterministic():
    d = np.array([1., 4., -2.])
    first = bootstrap_means(d, np.random.default_rng(5), 300, chunk_size=7)
    second = bootstrap_means(d, np.random.default_rng(5), 300, chunk_size=300)
    np.testing.assert_array_equal(first, second)


def manifest_fixture(tmp_path):
    runs = []
    for dataset, delta in (("cifar100", 1), ("stl10", -2)):
        for method in ("reference", "baseline"):
            for seed in range(5):
                path = tmp_path / f"{dataset}_{method}_{seed}.jsonl"
                rows = [{"dataset": dataset, "method": method, "seed": seed, "epoch": epoch,
                         "total_epochs": 2, "git_commit": "fixture",
                         "config": {"batch_size": 8, "val_split": False},
                         "linear_probe_top1": 50 + seed + (delta if method == "reference" else 0)}
                        for epoch in (1, 2)]
                path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
                runs.append({"dataset": dataset, "method": method, "seed": seed, "path": path.name})
    return {"datasets": ["cifar100", "stl10"], "seeds": list(range(5)),
            "reference_method": "reference", "baselines": ["baseline"], "runs": runs,
            "bootstrap_repetitions": 200}


def test_analysis_preserves_pairs_and_equal_dataset_weight(tmp_path):
    manifest = manifest_fixture(tmp_path)
    result = analyze(manifest, tmp_path)
    assert [r["mean_difference"] for r in result["per_dataset"]] == [1, -2]
    assert all(r["p_value"] == 0.0625 for r in result["per_dataset"])
    assert result["overall"][0]["mean_difference"] == -0.5
    assert result["overall"][0]["p_value"] is None
    assert result["overall"][0]["ci95_percentile"] == [-0.5, -0.5]
    assert any("five pairs" in note for note in result["notes"])
    manifest["overall_resampling"] = "aligned_seeds"
    assert analyze(manifest, tmp_path)["overall"][0]["mean_difference"] == -0.5


def test_explicit_patterns_and_configuration_expectations(tmp_path):
    manifest = manifest_fixture(tmp_path)
    del manifest["runs"]
    manifest["run_patterns"] = [{"method": method, "path": f"{{dataset}}_{method}_{{seed}}.jsonl",
                                 "expected_config": {"batch_size": 8}}
                                for method in ("reference", "baseline")]
    assert len(analyze(manifest, tmp_path)["provenance"]) == 20
    manifest["run_patterns"][0]["expected_config"]["batch_size"] = 32
    with pytest.raises(ValueError, match="configuration"):
        analyze(manifest, tmp_path)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "identity", "incomplete", "protocol", "nonfinite", "commit"])
def test_bad_run_matrix_fails_closed(tmp_path, problem):
    manifest = manifest_fixture(tmp_path)
    if problem == "missing":
        manifest["runs"].pop()
    elif problem == "duplicate":
        manifest["runs"].append(manifest["runs"][0])
    elif problem == "commit":
        manifest["allowed_commits"] = ["other"]
    else:
        path = tmp_path/manifest["runs"][0]["path"]
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if problem == "identity":
            rows[-1]["seed"] = 99
        elif problem == "incomplete":
            rows.pop()
        elif problem == "protocol":
            for row in rows:
                row["config"]["batch_size"] = 16
        else:
            rows[-1]["linear_probe_top1"] = float("nan")
        path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        analyze(manifest, tmp_path)
