"""The two-step certificate generator (tools/order_one_cert/two_step.py) encloses the true moments: every enclosure of
the shipped run contains the float oracle's value (tools/order_one_cert/two_step_reference.py, Gauss-Hermite
quadrature of the integrals as defined in TwoStep.lean), at both ends of the interval check J, and every gate passes;
the derivative programs compute the parameter derivatives. The shipped run takes about 3 minutes."""
from fractions import Fraction

import pytest

from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import two_step as ts
from tools.order_one_cert.program import PROGRAMS, deriv_prog, eval_ival
from tools.order_one_cert.two_step_reference import moments

ORACLE = {"v0": "sigmaSq"}


def contains(i: dy.Ival, x: float) -> bool:
    return i.lo / (1 << dy.P) <= x <= i.hi / (1 << dy.P)


@pytest.fixture(scope="module")
def run():
    return ts.build(lambda *_: None)


def test_base_contains_oracle(run):
    bs, _, _ = run
    ref = moments(1.0, 48)
    for k in ("q", "beta", "alpha", "chi", "K"):
        assert contains(getattr(bs, k), ref[k]), k


def test_every_gate_passes(run):
    bs, checks, ok = run
    assert ts.k_gates(bs.K) == {"K bracket": True, "1/K inside J": True}
    assert {ch.name: [k for k, v in ch.gates.items() if not v] for ch in checks} == {n: [] for n in ts.CHECKS}
    assert ok


@pytest.mark.parametrize("name", list(ts.CHECKS))
def test_check_contains_oracle(run, name):
    ch = next(c for c in run[1] if c.name == name)
    for s in sorted(set(ts.CHECKS[name])):
        ref = moments(float(s), 48)
        missed = [k for k in ts.ORDER if not contains(ch.m[k], ref[ORACLE.get(k, k)])]
        assert missed == [], (float(s), {k: (ts.fl(ch.m[k]), ref[ORACLE.get(k, k)]) for k in missed})


@pytest.mark.parametrize("prog,wide,point", [
    ("rowProg", ts.ROW_WIDE, [Fraction(7, 5), Fraction(3943, 10000), Fraction(358, 1000), Fraction(536, 1000),
                              Fraction(33, 100), Fraction(11, 10)]),
    ("colXProg", ts.COL_WIDE, [Fraction(7, 5), Fraction(3943, 10000), Fraction(6365, 10000), Fraction(358, 1000),
                               Fraction(536, 1000), Fraction(33, 100), Fraction(675, 1000), Fraction(2265, 10000),
                               Fraction(2478, 10000), Fraction(1393, 10000), Fraction(-1785, 10000), Fraction(-7, 10),
                               Fraction(3, 10)]),
])
def test_deriv_prog_is_the_parameter_derivative(prog, wide, point):
    """Central differences of the program at step h agree with deriv_prog to O(h²) (last entry: the variable)."""
    p = PROGRAMS[prog]
    dp = deriv_prog(p, wide)
    box, x = [dy.rat(c) for c in point[:-1]], dy.rat(point[-1])
    mid = lambda i: (i.lo + i.hi) / 2 / (1 << dy.P)
    got = [mid(v) for v in eval_ival(dp, box, x)]
    h = Fraction(1, 1 << 12)
    n = len(p[1])
    for j, i in enumerate(wide):
        up = eval_ival(p, ts.set_at(box, i, dy.rat(point[i] + h)), x)
        dn = eval_ival(p, ts.set_at(box, i, dy.rat(point[i] - h)), x)
        for k in range(n):
            fd = (mid(up[k]) - mid(dn[k])) / (2 * float(h))
            assert abs(fd - got[j * n + k]) < 1e-5, (prog, i, k, fd, got[j * n + k])
