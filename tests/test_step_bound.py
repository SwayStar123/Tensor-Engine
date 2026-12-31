"""`core.step_bound` (`Core/StepBound.lean`) at base betas of symbolic filters, and its verdicts on the executed steps
(`Transform.step_bounds`, `calculus.check_betas`)."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import core
from tensor_engine.calculus import executed_transforms
from tensor_engine.linear_filter import Filter
from tensor_engine.symbolic_betas import Gaps

B1, B2 = Gaps.betas()


def adam(b1, b2):
    return core.step_bound((b1, b2), Filter.ema(B1), Filter.ema(B2))


def test_adam_with_slower_second_moment_is_bounded_by_the_cauchy_schwarz_constant():
    """Adam's step (EMA of the gradient over EMA of its square) has the exact constant the engine's rules assume."""
    b1, b2 = Fraction(0.9), Fraction(0.99)
    expected = (1 - b1) ** 2 / ((1 - b2) * (1 - b1 ** 2 / b2))
    assert adam(0.9, 0.99) == core.StepBound("bounded", constant=expected)


def test_a_second_moment_forgetting_slower_than_the_squared_first_has_no_bound():
    """beta2 <= beta1^2 makes the step's second-moment normalisation grow with the history; the ratios are certified."""
    assert adam(0.9, 0.5) == core.StepBound("growing", ratios=(Fraction(0.9), Fraction(0.5)))
    assert adam(0.75, 0.5625) == core.StepBound("growing", ratios=(Fraction(0.75), Fraction(0.5625)))


def test_a_memoryless_second_moment_cannot_support_a_first_moment_with_memory():
    """beta2 = 0 leaves one denominator weight, so the first moment's lag-1 weight has no denominator."""
    assert adam(0.9, 0.0) == core.StepBound("unsupported", lag=1)


def test_an_unsupported_verdict_needs_a_supported_lag():
    """`stepBound_unsupported_unbounded` holds the history at unit scale on a lag the denominator weighs: a delayed
    second moment is refused, an all-zero one is undecided."""
    assert core.step_bound((0.9, 0.99), Filter.ema(B1), Filter((0.0, 1.0))) == core.StepBound("unsupported", lag=0)
    assert core.step_bound((0.9, 0.99), Filter.ema(B1), Filter((0.0,))).verdict == "undecided"


def test_memoryless_filters_give_the_unit_constant():
    """beta1 = beta2 = 0 is the sign-like step (one weight each), bounded with constant 1."""
    assert adam(0.0, 0.0) == core.StepBound("bounded", constant=Fraction(1))


def _witness_steps(transform, numerator, denominator, betas, T):
    """The executed 1 x 1 step at count T on the history attaining the constant: the gradient at lag k is a_k / b_k,
    scaled so sum_k b_k g_k^2 = 1 (then |N| / V^e = sqrt S_T as eps -> 0 for every exponent e; eps = 1e-150 keeps an
    all-zero history's 0 / 0 out). T is 1 mod 10 so Shampoo's roots (refreshed every 10 steps) are fresh there."""
    lags = range(T)
    ratio = [numerator(k) / denominator(k) for k in lags]
    scale = math.sqrt(sum(denominator(k) * r * r for k, r in zip(lags, ratio)))
    state, step = {}, None
    for t in range(1, T + 1):
        g = torch.tensor([[ratio[T - t] / scale]], dtype=torch.float64)
        step = transform.execute(g, state, t, betas, 1e-150).item()
    return abs(step), math.sqrt(sum(numerator(k) * r for k, r in zip(lags, ratio)))


def _decided(betas, verdict):
    """(transform, numerator, denominator) for each executed transform's step-bound pair on the gradient itself (its
    numerator the momentum filter; a pair on a transformed sequence, MARS's or a post-moment's, reads that sequence)
    with that core verdict, over the transforms `check_betas` holds to it (not those fixing their step's size)."""
    for transform in executed_transforms():
        if transform.step_size_fixed:
            continue
        for symbolic, (numerator, denominator) in zip(transform.step_bounds(Gaps.betas()),
                                                      transform.step_bounds(betas)):
            bound = core.step_bound(betas, *symbolic)
            if bound.verdict == verdict and numerator == transform.momentum_filter(betas):
                yield transform, numerator, denominator, bound


@pytest.mark.parametrize("betas, T, names", [((0.9, 0.5), 61, {"adam", "soap", "shampoo"}),
                                             ((0.75, 0.5625), 801, {"adam", "soap", "shampoo"}),
                                             ((0.9, 0.999), 12001, {"ademamix_adam"})],
                         ids=["geometric", "linear", "ademamix"])
def test_each_growing_refusal_is_attained_on_the_executed_step(betas, T, names):
    """`check_betas`' growing refusals (claim `step_bound` (e)): on the history a_k / b_k the executed step tracks sqrt
    S_T, which grows without bound (geometrically past b2 < b1^2, like sqrt(T) at b2 = b1^2; AdEMAMix's slow EMA at
    the paper's beta3 = 0.9999 > sqrt(0.999))."""
    refused = list(_decided(betas, "growing"))
    assert {t.name for t, *_ in refused} >= names
    for transform, numerator, denominator, _ in refused:
        step, attained = _witness_steps(transform, numerator, denominator, betas, T)
        early, _ = _witness_steps(transform, numerator, denominator, betas, T // 40 * 10 + 1)
        assert step >= 0.99 * attained and step > 1.9 * early, transform.name


def test_each_bounded_constant_is_attained_on_the_executed_step():
    """The core's constant is sharp on the executed step (claim `step_bound` (b)): at the attaining history the step
    reaches sqrt(constant) as the bias corrections fade, which also checks each `second_moment_filter` against the
    executed state."""
    bounded = list(_decided((0.9, 0.99), "bounded"))
    assert {t.name for t, *_ in bounded} >= {"adam", "soap", "shampoo"}
    for transform, numerator, denominator, bound in bounded:
        step, _ = _witness_steps(transform, numerator, denominator, (0.9, 0.99), 3001)
        assert step == pytest.approx(math.sqrt(bound.constant), rel=1e-6), transform.name


def test_a_growing_verdict_does_not_rest_on_lag_zero():
    """Claim step_bound (e)'s diverging disjunct reads no b_0: the core calls a lag-0-free EMA pair growing."""
    lagged = core.step_bound((0.99, 0.5), Filter((0.0,), ((1.0, 0.99),)), Filter((0.0,), ((1.0, 0.5),)))
    assert lagged.verdict == "growing"
