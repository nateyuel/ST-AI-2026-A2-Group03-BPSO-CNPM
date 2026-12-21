import numpy as np
import pytest
from scipy.stats import wilcoxon

from analysis.final_results import exact_wilcoxon


def test_exact_wilcoxon_matches_scipy_without_ties():
    rng = np.random.default_rng(0)
    for shift in (0.0, 0.4, 1.5):
        d = rng.normal(shift, 1, 9)
        assert exact_wilcoxon(d.tolist()) == pytest.approx(wilcoxon(d, method="exact").pvalue)


def test_exact_wilcoxon_edge_cases():
    assert exact_wilcoxon([1, 2, 3, 4, 5, 6, 7, 8, 9]) == pytest.approx(2 / 2**9)
    assert exact_wilcoxon([0.0, 0.0]) == 1.0
    assert exact_wilcoxon([0.0, 1, 2, 3]) == exact_wilcoxon([1, 2, 3]) == 0.25
    assert exact_wilcoxon([1, -1, 1, -1]) == 1.0
