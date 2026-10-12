from fractions import Fraction

from tensor_engine import Mono


def test_mono_arithmetic_merges_axes_and_drops_zero_powers():
    left = Mono.of(width=1, batch=-1)
    right = Mono.of(width=-1, depth=Fraction(1, 2))

    assert left + right == Mono.of(batch=-1, depth=Fraction(1, 2))
    assert left - right == Mono.of(batch=-1, depth=Fraction(-1, 2), width=2)
    assert -left == Mono.of(batch=1, width=-1)
    assert left * 0 == Mono()


def test_mono_order_compares_union_of_axes():
    assert Mono.of(batch=-1, width=-1).le(Mono.of(width=-1))
    assert not Mono.of(batch=1).le(Mono.of(width=1))
