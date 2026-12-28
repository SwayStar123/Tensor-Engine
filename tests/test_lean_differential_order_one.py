"""Case helpers of the certificate checker differentials (`test_lean_differential_two_step.py`): random intervals of
`tools/order_one_cert/dyadic.py`, their Lean literals, and the bit-exact comparison."""
import random

from tools.order_one_cert import dyadic as dy
from tools.order_one_cert.dyadic import Ival

BLOCK = 40


def rand_ival(rng: random.Random, a: float, b: float) -> Ival:
    """A random interval starting in [a, b]: a point, one ulp, or a width up to ~(b − a)·2^-2."""
    lo = rng.randint(int(a * (1 << dy.P)), int(b * (1 << dy.P)))
    width = rng.choice([0, 1, rng.randrange(1 << 20), int((b - a) * (1 << dy.P) * rng.random()) >> rng.randint(2, 30)])
    return Ival(lo, lo + width)


def typed(i: Ival) -> str:
    """An Ival literal with its type (dy.lean_ival is the bare anonymous constructor)."""
    return f"({dy.lean_ival(i)} : Ival)"


def fmt_list(xs) -> str:
    return "none" if xs is None else " ".join(f"{i.lo} {i.hi}" for i in xs)


def assert_equal(cases: list[tuple[str, str]], lines: list[str]) -> None:
    bad = [f"{e}\n  lean   {got}\n  python {want}" for (e, want), got in zip(cases, lines) if got.strip() != want]
    assert not bad, f"{len(bad)}/{len(cases)} differ:\n" + "\n".join(bad[:10])
