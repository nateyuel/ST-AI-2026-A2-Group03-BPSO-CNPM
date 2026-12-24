"""Compatibility with pinned final-run code on the current platform/runtime.

PyTorch does not promise identical RNG states or search trajectories across OSes.
Compare against the historical implementation on this machine, not Linux outputs.
The historical sources are hash-checked and never imported into the test process.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments import c9_regression
from experiments.c9_regression import FIXTURE, REFERENCE, collect_probes
from cnpm.ssl.losses import ContrastiveLoss


def _materialize_reference(saved, directory):
    bundle = json.loads(FIXTURE.with_name("c9_reference_sources.json").read_text(encoding="utf-8"))
    assert bundle["reference_commit"] == saved["reference_commit"] == REFERENCE
    assert set(bundle["files"]) == set(saved["source_sha256"])
    for name, source in bundle["files"].items():
        data = source.encode("utf-8")
        assert hashlib.sha256(data).hexdigest() == saved["source_sha256"][name], name
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["reference_commit"] == REFERENCE
    directory = tmp_path_factory.mktemp("c9 historical reference")
    _materialize_reference(saved, directory)
    # Use the same interpreter/dependencies, one CPU thread, and the exact same
    # probe inputs. The subprocess imports cnpm only from the historical tree.
    env = {**os.environ, "PYTHONPATH": str(directory),
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, str(Path(c9_regression.__file__).resolve()), "--probe"],
        cwd=directory, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, f"Historical C9 probe failed:\n{result.stderr}"
    old = json.loads(result.stdout)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            current = collect_probes()
    finally:
        torch.set_num_threads(threads)
    assert old["torch_version"] == current["torch_version"]
    assert old["bpso_defaults"] == saved["reference"]["bpso_defaults"]
    assert old["loss_defaults"] == saved["reference"]["loss_defaults"]
    assert [p["name"] for p in old["probes"]] == [p["name"] for p in saved["reference"]["probes"]]
    return old, current


def test_c9_reference_sources_reject_tampering(tmp_path):
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    saved["source_sha256"]["cnpm/ssl/losses.py"] = "0" * 64
    with pytest.raises(AssertionError, match="cnpm/ssl/losses.py"):
        _materialize_reference(saved, tmp_path)


def test_c9_existing_defaults_are_unchanged(comparison):
    old, new = comparison
    for key in ("bpso_defaults", "loss_defaults"):
        for name, value in old[key].items():
            assert new[key][name] == value, f"Existing default changed: {name}"


@pytest.mark.parametrize("index", range(16))
def test_c9_final_losses_gradients_selectors_and_rng(comparison, index):
    old, new = (c["probes"][index] for c in comparison)
    assert old["name"] == new["name"]
    assert new["loss"] == pytest.approx(old["loss"], abs=2e-6, rel=2e-6)
    torch.testing.assert_close(torch.tensor(new["gradient"]), torch.tensor(old["gradient"]),
                               atol=2e-6, rtol=2e-5)
    assert new["selected"] == old["selected"]
    assert new["rng_after"] == old["rng_after"]
    for key, value in old["metrics"].items():
        assert new["metrics"][key] == pytest.approx(value, abs=2e-6, rel=2e-5)


@pytest.mark.parametrize("method", ["simclr", "random_k", "topk", "dcl", "hcl"])
def test_c9_full_negative_limit_matches_independent_infonce(method):
    g = torch.Generator().manual_seed(17)
    z = torch.nn.functional.normalize(torch.randn(12, 8, generator=g), dim=-1).requires_grad_()
    positives = (torch.arange(12) + 6) % 12
    logits = z @ z.T / 0.2
    expected = (torch.logsumexp(logits.masked_fill(torch.eye(12, dtype=torch.bool), -torch.inf), 1)
                - logits[torch.arange(12), positives]).mean()
    actual, _ = ContrastiveLoss(method, num_negatives=10, tau_plus=0, hcl_beta=0)(z[:6], z[6:])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, z, retain_graph=True)[0],
                               torch.autograd.grad(expected, z)[0])
