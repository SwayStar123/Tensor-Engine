from fractions import Fraction

from tensor_engine import Mono


def as_dict(mono):
    return dict(mono.powers)


def oracle_combine(left, right, op):
    axes = left.keys() | right.keys()
    return {axis: value for axis in axes if (value := op(left.get(axis, 0), right.get(axis, 0))) != 0}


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


def test_mono_constructor_canonicalizes_powers():
    mono = Mono((("width", 1), ("batch", Fraction(2)), ("width", -1), ("depth", 0), ("batch", "1/2")))

    assert mono.powers == (("batch", Fraction(5, 2)),)
    assert mono.get("batch") == Fraction(5, 2)
    assert mono + Mono.of(batch=Fraction(1, 2)) == Mono.of(batch=3)


def test_mono_arithmetic_matches_dictionary_semantics():
    inputs = (
        Mono(),
        Mono((("width", 1),)),
        Mono((("depth", Fraction(-1, 2)), ("batch", 2))),
        Mono((("tokens", Fraction(2, 3)), ("width", -1), ("batch", Fraction(1, 2)))),
        Mono((("width", 1), ("batch", -2), ("width", -1))),
    )
    operations = (
        (lambda left, right: left + right, lambda x, y: x + y),
        (lambda left, right: left - right, lambda x, y: x - y),
        (lambda left, right: left.min(right), min),
        (lambda left, right: left.max(right), max),
    )

    for left in inputs:
        left_dict = as_dict(left)
        for right in inputs:
            right_dict = as_dict(right)
            for operation, oracle in operations:
                assert as_dict(operation(left, right)) == oracle_combine(left_dict, right_dict, oracle)
            assert left.le(right) == all(
                left_dict.get(axis, 0) <= right_dict.get(axis, 0)
                for axis in left_dict.keys() | right_dict.keys()
            )
            assert right.le(left) == all(
                right_dict.get(axis, 0) <= left_dict.get(axis, 0)
                for axis in left_dict.keys() | right_dict.keys()
            )

        for scalar in (0, -2, Fraction(1, 3)):
            expected = {axis: power * scalar for axis, power in left_dict.items() if power * scalar != 0}
            assert as_dict(left * scalar) == expected
