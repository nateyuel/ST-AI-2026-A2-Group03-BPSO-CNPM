"""Contract test for the end-to-end BPSO-CNPM negative selector."""

from __future__ import annotations

import time

import pytest
import torch

from cnpm.engine.bpso_cnpm import BPSOConfig, select_negatives


def test_select_negatives_contract() -> None:
    B, d = 256, 128
    two_b = 2 * B
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(two_b, d), dim=-1)

    start = time.perf_counter()
    try:
        selected, stats = select_negatives(
            z, epoch=1, total_epochs=100, cfg=BPSOConfig()
        )
    except NotImplementedError:
        pytest.skip("engine not implemented yet")
    elapsed = time.perf_counter() - start

    assert selected.shape == (two_b, 32)
    assert selected.dtype == torch.long
    assert torch.all(selected >= 0) and torch.all(selected < two_b)
    assert isinstance(stats, dict)
    assert elapsed < 20.0

    idx = torch.arange(two_b)
    positives = (idx + B) % two_b
    for i in range(two_b):
        row = selected[i]
        unique = torch.unique(row)
        assert unique.numel() == 32
        assert i not in unique
        assert positives[i] not in unique
