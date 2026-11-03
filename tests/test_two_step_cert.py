"""The two-step certificate generator (tools/order_one_cert/two_step.py) encloses the true moments: every enclosure of
the shipped run contains the float oracle's value (tools/order_one_cert/two_step_reference.py, Gauss-Hermite
quadrature of the integrals as defined in TwoStep.lean), at both ends of each check and the midpoint of J, and every
gate passes; the forward- and reverse-mode derivative programs compute the parameter derivatives, the 4-jets the Taylor
coefficients, the prelude split changes no enclosure, and Check/Programs.lean is current. The shipped run takes about
1 minute."""
from fractions import Fraction

import pytest

from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import two_step as ts
from tools.order_one_cert import two_step_cert as cert
from tools.order_one_cert.program import ALL_PROGRAMS as PROGRAMS, adjoint_prog, deriv_prog, eval_ival, eval_jet4, \
    eval_jxy, hoist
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


CASES = [("rowProg", ts.ROW_WIDE, ROW), ("colProg", ts.COL_WIDE, COL + [F(3, 10)]),
         ("finProg", ts.FIN_WIDE, FIN + [F(3, 10)])]
mid = lambda i: (i.lo + i.hi) / 2 / (1 << dy.P)


@pytest.mark.parametrize("prog,wide,params", CASES)
@pytest.mark.parametrize("mode", [deriv_prog, adjoint_prog])
@pytest.mark.parametrize("x", VAR)
def test_derivative_programs_are_the_parameter_derivatives(prog, wide, params, mode, x):
    """Both derivative programs agree with central differences of the program in each wide parameter. The points are
    arbitrary (a derivative check, not moments); the tolerance covers the truncation h²·max|f‴|/6 at h = 2^-12 (|f‴| of
    order 10)."""
    p = PROGRAMS[prog]
    dp = mode(p, wide)
    box, xi = [dy.rat(c) for c in params], dy.rat(x)
    got = [mid(v) for v in eval_ival(dp, box, xi)]
    h = Fraction(1, 1 << 12)
    n = len(p[1])
    for j, i in enumerate(wide):
        up = eval_ival(p, box[:i] + [dy.rat(params[i] + h)] + box[i + 1:], xi)
        dn = eval_ival(p, box[:i] + [dy.rat(params[i] - h)] + box[i + 1:], xi)
        for k in range(n):
            fd = (mid(up[k]) - mid(dn[k])) / (2 * float(h))
            assert abs(fd - got[j * n + k]) < 1e-6, (prog, mode.__name__, i, k, fd, got[j * n + k])


@pytest.mark.parametrize("prog,wide,params", CASES)
def test_prelude_split_is_exact(prog, wide, params):
    """The prelude and main parts give bit for bit the program's interval enclosures, on a box with widths."""
    fixed = len(params) - (prog != "rowProg")
    box = [dy.Ival(dy.rat(c).lo - (1 << 50), dy.rat(c).hi + (1 << 52)) for c in params]
    for p in (PROGRAMS[prog], deriv_prog(PROGRAMS[prog], wide)):
        pre, main = hoist(p, fixed)
        mbox = eval_ival(pre, box[:fixed], dy.ZERO)
        for x in VAR:
            assert eval_ival(main, mbox + box[fixed:], dy.rat(x)) == eval_ival(p, box, dy.rat(x))


@pytest.mark.parametrize("prog,wide,params", CASES)
@pytest.mark.parametrize("x", VAR)
def test_jets_are_the_taylor_coefficients(prog, wide, params, x):
    """At a point, the 4-jet's coefficients c₁ … c₄ agree with central differences (step 2^-5, truncation
    O(h²·f⁽⁶⁾)); and the x-jet of the jet pair is the 4-jet with y boxed, its y-jet the 4-jet in y likewise."""
    p = PROGRAMS[prog]
    box = [dy.rat(c) for c in params]
    h = 1 / 32
    at = lambda t: [mid(v) for v in eval_ival(p, box, dy.rat(Fraction(t)))]
    fs = [at(x + k * h) for k in range(-3, 4)]
    diffs = [lambda f: (f[4] - f[2]) / (2 * h), lambda f: (f[4] - 2 * f[3] + f[2]) / h ** 2 / 2,
             lambda f: (f[5] - 2 * f[4] + 2 * f[2] - f[1]) / (2 * h ** 3) / 6,
             lambda f: (f[5] - 4 * f[4] + 6 * f[3] - 4 * f[2] + f[1]) / h ** 4 / 24]
    jets = eval_jet4(p, box, dy.rat(x))
    for k, jet in enumerate(jets):
        col = [f[k] for f in fs]
        for order in range(1, 5):
            fd, got = diffs[order - 1](col), mid(jet.c[order])
            assert abs(fd - got) < 2e-3 * (1 + abs(got)), (prog, k, order, fd, got)
    if prog != "rowProg":
        xi, yi = dy.Ival(dy.rat(x).lo, dy.rat(x).lo + (1 << 56)), dy.Ival(box[-1].lo, box[-1].lo + (1 << 56))
        pair = eval_jxy(p, box[:-1], xi, yi)
        assert [jx for jx, _ in pair] == eval_jet4(p, box[:-1] + [yi], xi)
        swap = {"var": ("param", len(box) - 1)}
        q = ([swap.get(i[0], ("var",) if i == ("param", len(box) - 1) else i) for i in p[0]], p[1])
        assert [jy for _, jy in pair] == eval_jet4(q, box[:-1] + [xi], yi)


def test_programs_file_is_current():
    """formal/.../Instance/TwoStep/Check/Programs.lean is what `two_step_cert --programs` emits."""
    assert (cert.ROOT / "Check/Programs.lean").read_text(encoding="utf-8") == cert.programs_file()
