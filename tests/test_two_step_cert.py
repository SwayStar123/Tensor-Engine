"""The two-step certificate generator (tools/order_one_cert/two_step.py) encloses the true moments: every enclosure of
the shipped run contains the float oracle's value (tools/order_one_cert/two_step_reference.py, Gauss-Hermite
quadrature of the integrals as defined in TwoStep.lean), at both ends of each check and the midpoint of J, and every gate passes;
the derivative programs compute the parameter derivatives. The shipped run takes about 3 minutes."""
from fractions import Fraction

import pytest

from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import two_step as ts
from tools.order_one_cert.program import ALL_PROGRAMS as PROGRAMS, deriv_prog, eval_ival
from tools.order_one_cert.two_step_reference import moments

ORACLE = {"v0": "sigmaSq"}


def contains(i: dy.Ival, x: float) -> bool:
    return i.lo / (1 << dy.P) <= x <= i.hi / (1 << dy.P)


@pytest.fixture(scope="module")
def run():
    return ts.build(lambda *_: None)


def test_base_contains_oracle(run):
    bs, _, _ = run
    ref = moments(1.0, 48)  # computes the s-dependent moments too (0.2 s); the oracle has no base-only path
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
    lo, hi = ts.CHECKS[name]
    for s in sorted({lo, (lo + hi) / 2, hi}):  # 48 Gauss-Hermite nodes err far below the enclosure widths
        ref = moments(float(s), 48)
        missed = [k for k in ts.ORDER if not contains(ch.m[k], ref[ORACLE.get(k, k)])]
        assert missed == [], (float(s), {k: (ts.fl(ch.m[k]), ref[ORACLE.get(k, k)]) for k in missed})


F = Fraction
ROW = [F(7, 5), F(3943, 10000), F(358, 1000), F(536, 1000), F(33, 100)]  # s, q, C, Q, D
FIRST = [F(7, 5), F(3943, 10000), F(6365, 10000), F(358, 1000), F(536, 1000), F(33, 100), F(675, 1000),
         F(2265, 10000), F(2478, 10000)]  # s, q, β, C, Q, D, F, ϱ, S₁₁ (ω, v₀ > 0)
COL = FIRST + [F(1393, 10000), F(-1785, 10000)]  # τ, ε
FIN = FIRST + [F(15, 100), F(1, 10), F(1, 2), F(-5, 100), F(8, 100)]  # k₀, k_h, Q₂, m_B, m_N
VAR = [F(-7, 10), F(3, 10)]


@pytest.mark.parametrize("prog,wide,params", [
    ("rowProg", ts.ROW_WIDE, ROW), ("colXProg", ts.COL_WIDE, COL + [F(3, 10)]),
    ("colYProg", ts.COL_WIDE, COL + [F(3, 10)]), ("finXProg", ts.FIN_WIDE, FIN + [F(3, 10)]),
    ("finYProg", ts.FIN_WIDE, FIN + [F(3, 10)])])
@pytest.mark.parametrize("x", VAR)
def test_deriv_prog_is_the_parameter_derivative(prog, wide, params, x):
    """deriv_prog agrees with central differences of the program in each wide parameter. The points are arbitrary (a
    derivative check, not moments); the tolerance covers the truncation h²·max|f‴|/6 at h = 2^-12 (|f‴| of order 10)."""
    p = PROGRAMS[prog]
    dp = deriv_prog(p, wide)
    box, xi = [dy.rat(c) for c in params], dy.rat(x)
    mid = lambda i: (i.lo + i.hi) / 2 / (1 << dy.P)
    got = [mid(v) for v in eval_ival(dp, box, xi)]
    h = Fraction(1, 1 << 12)
    n = len(p[1])
    for j, i in enumerate(wide):
        up = eval_ival(p, box[:i] + [dy.rat(params[i] + h)] + box[i + 1:], xi)
        dn = eval_ival(p, box[:i] + [dy.rat(params[i] - h)] + box[i + 1:], xi)
        for k in range(n):
            fd = (mid(up[k]) - mid(dn[k])) / (2 * float(h))
            assert abs(fd - got[j * n + k]) < 1e-6, (prog, i, k, fd, got[j * n + k])
