"""Monte Carlo arithmetic (`roundoff.MonteCarloArithmetic`) against roundoff known in closed form."""
import torch

from tensor_engine.roundoff import MonteCarloArithmetic

UNIT = torch.finfo(torch.float64).eps / 2


def runs(f, x, count=8):
    out = []
    for seed in range(count):
        with MonteCarloArithmetic(seed):
            out.append(f(x))
    return torch.stack(out)


def test_a_well_conditioned_result_spreads_at_the_unit_roundoff():
    """x * 3 then + 1 on x in [1, 2]: each op's result moved by at most one ulp (2u relative), the product's carried
    into the sum at weight below one."""
    x = 1 + torch.rand(64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    plain = x * 3 + 1
    deviation = ((runs(lambda v: v * 3 + 1, x) - plain) / plain).abs()
    assert 0 < deviation.max() <= 4 * UNIT * (1 + 4 * UNIT)


def test_cancellation_amplifies_the_spread_by_the_condition_number():
    """((1 + x) - 1) / x at x = 1e-10: an ulp of 1 + x (2u) is divided by x. The plain evaluation is off by at most
    u / x (its rounding of 1 + x), so a run moving 1 + x by an ulp is off by at least u / x and at most 3u / x."""
    x = torch.full((1,), 1e-10, dtype=torch.float64)
    deviation = (runs(lambda v: ((1 + v) - 1) / v, x, count=32) - 1).abs()
    assert UNIT / 1e-10 <= deviation.max() <= 3 * UNIT / 1e-10 + 8 * UNIT


def test_the_global_rng_and_exact_ops_are_untouched():
    """Draws from the global generator are those of a run without the mode; a view and a factory are exact."""
    torch.manual_seed(0)
    expected = torch.randn(3, dtype=torch.float64)
    torch.manual_seed(0)
    x = torch.arange(6, dtype=torch.float64)
    with MonteCarloArithmetic(0):
        drawn = torch.randn(3, dtype=torch.float64)
        view, ones = x.view(2, 3), torch.ones(4, dtype=torch.float64)
    assert torch.equal(view.reshape(-1), x) and torch.equal(ones, torch.ones(4, dtype=torch.float64))
    assert torch.equal(drawn, expected)
