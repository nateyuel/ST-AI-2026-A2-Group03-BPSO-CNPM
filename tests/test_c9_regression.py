"""Compatibility with final-run code, including real selectors and gradients."""
import json

import pytest
import torch

from experiments.c9_regression import FIXTURE, REFERENCE, collect_probes
from cnpm.ssl.losses import ContrastiveLoss


@pytest.fixture(scope="module")
def comparison():
    saved = json.loads(FIXTURE.read_text())
    assert saved["reference_commit"] == REFERENCE
    with torch.random.fork_rng(devices=[]):
        current = collect_probes()
    return saved["reference"], current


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
