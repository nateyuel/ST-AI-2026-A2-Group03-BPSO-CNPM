import torch
import torch.nn.functional as F

from experiments.selector_cost import FINAL, cases, check, make_call


def test_grid_respects_distinct_pool_limit():
    grid = cases([1024, 512, 256], [(24, 4), (128, 32), (255, 32), (511, 32)])
    assert all(p <= b - 1 for b, p, _ in grid)
    assert (256, 255, 32) in grid and (512, 511, 32) in grid and (256, 511, 32) not in grid
    assert len(grid) == 3 + 4 + 4


def test_every_method_returns_valid_negatives():
    torch.manual_seed(0)
    b, p, k = 40, 24, 4
    z = F.normalize(torch.randn(2 * b, 16), dim=1)
    for method in ("bpso", "greedy", "topk", "random_k"):
        fn, cfg = make_call(method, z, p, k, epoch=50, total=100)
        check(fn(), 2 * b, k)
        if cfg is not None:
            assert cfg.objective == FINAL["objective"] and cfg.pool_mode == "distinct"
            assert cfg.num_iters == (0 if method == "greedy" else 15)


def test_topk_picks_most_similar():
    z = F.normalize(torch.randn(20, 8), dim=1)
    fn, _ = make_call("topk", z, 0, 3, 1, 1)
    sim = z @ z.T
    i = 0
    sim[i, i] = sim[i, 10] = -1e9
    assert set(fn()[i].tolist()) == set(sim[i].topk(3).indices.tolist())
