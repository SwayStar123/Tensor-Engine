"""`core.step_bound` (`Core/StepBound.lean`): the Lean verdict read at base betas of symbolic EMA filters."""
from fractions import Fraction

from tensor_engine import core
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


def test_memoryless_filters_give_the_unit_constant():
    """beta1 = beta2 = 0 is the sign-like step (one weight each), bounded with constant 1."""
    assert adam(0.0, 0.0) == core.StepBound("bounded", constant=Fraction(1))
