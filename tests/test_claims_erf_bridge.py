"""Area ErfBridge (tensor_engine/claims/erf_bridge.py): the Float erf algorithm of the executable exact GELU
(`Ops.floatErf`: Maclaurin series on |t| < 1, Laplace's continued fraction on 1 <= |t| < 6, +-1 beyond) against Real erf.

The Lean statements are about the SAME generic code evaluated over the reals (`ErfBridge.realErf`, exact
arithmetic). This test transcribes that code in mpmath (45 digits, standing in for exact arithmetic) and checks:
  * it is the algorithm the Float path executes: the float64 emulation of the same code agrees with `realErf` to
    rounding, and the Lean-executed Float GELU / GELU backward (`primcheck_elementwise`, the shipped Lean ops on
    Float) agree with the transcribed `Ops.gelu` / `Ops.geluVjp` over `realErf`;
  * the claimed bounds hold on a dense grid: |realErf x - erf x| <= 1/(2e16) (<= 1e-18 for |x| < 6), the branch
    bounds, the Maclaurin brackets, the truncation bound of the continued fraction and its rational constant, the
    moment recurrences behind Laplace's representation, and the GELU / backward bounds.
"""
from __future__ import annotations

import math
from fractions import Fraction

import mpmath as mp
import pytest
import torch

from tests.lean_runner import floats, requires_lean, runner

mp.mp.dps = 45          # for the module-level constants below; each test runs at 45 digits (`_precision`)
N_CF = 300
SQRT_PI = mp.sqrt(mp.pi)
DELTA = mp.mpf(1) / (2 * 10 ** 16)


@pytest.fixture(autouse=True)
def _precision():
    """mpmath's precision is process-global: another module in the same worker may have lowered it (e.g. to 30
    digits), and these checks need 45. Set it per test and restore it afterwards."""
    with mp.workdps(45):
        yield


def real_taylor(t):
    """`ErfBridge.taylorLoop` over the reals."""
    t2 = t * t
    a = t
    s = t
    for n in range(1, 40):
        a = -a * t2 / n
        s = s + a / (2 * n + 1)
    return s


def real_cf(t, depth=N_CF):
    """`ErfBridge.cfLoop` over the reals: f = t, then f <- t + (k/2)/f for k = depth, ..., 1."""
    f = t
    for i in range(depth):
        f = t + mp.mpf(depth - i) / 2 / f
    return f


def real_erf_pos(t):
    """`ErfBridge.erfPos`."""
    if t < 1:
        return 2 / SQRT_PI * real_taylor(t)
    if t < 6:
        return 1 - mp.exp(-(t * t)) / SQRT_PI / real_cf(t)
    return mp.mpf(1)


def real_erf(x):
    """`ErfBridge.realErf`."""
    x = mp.mpf(x)
    return -real_erf_pos(abs(x)) if x < 0 else real_erf_pos(abs(x))


def real_gelu(x):
    """`Ops.gelu` over the reals with the algorithm's erf: x (1/2) (1 + e(x sqrt(1/2)))."""
    x = mp.mpf(x)
    return x * mp.mpf(1) / 2 * (1 + real_erf(x * mp.sqrt(mp.mpf(1) / 2)))


def real_gelu_vjp(dy, x):
    """`Ops.geluVjp` over the reals with the algorithm's erf: dy ((1/2)(1 + e(.)) + x (2/sqrt(pi) sqrt(1/2)/2 exp(-x x/2)))."""
    x, dy = mp.mpf(x), mp.mpf(dy)
    half = mp.mpf(1) / 2
    cdf = half * (1 + real_erf(x * mp.sqrt(half)))
    pdf = 2 / SQRT_PI * mp.sqrt(half) * half * mp.exp(x * x * -half)
    return dy * (cdf + x * pdf)


def float_erf(x: float) -> float:
    """The float64 emulation of `Ops.floatErf` (same code, Python floats)."""
    if math.isnan(x):
        return x
    t = abs(x)
    if t < 1:
        t2 = t * t
        a = t
        s = t
        for n in range(1, 40):
            a = -a * t2 / n
            s = s + a / (2.0 * n + 1)
        r = 2 / math.sqrt(math.pi) * s
    elif t < 6:
        f = t
        for i in range(300):
            f = t + float(300 - i) / 2 / f
        r = 1 - math.exp(-(t * t)) / math.sqrt(math.pi) / f
    else:
        r = 1.0
    return -r if x < 0 else r


def grid(n=240, lo=-8.0, hi=8.0):
    xs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    edges = [0.0, 0.5, 0.999, 1.0, 1.001, 2.0, 5.5, 5.999, 6.0, 6.001, 7.0]
    return sorted(set(xs + edges + [-e for e in edges]))


def test_real_algorithm_against_true_erf():
    worst_all, worst_lt6 = mp.mpf(0), mp.mpf(0)
    worst_small = mp.mpf(0)
    for x in grid():
        err = abs(real_erf(x) - mp.erf(mp.mpf(x)))
        worst_all = max(worst_all, err)
        if abs(x) < 6:
            worst_lt6 = max(worst_lt6, err)
        if abs(x) < 1:
            worst_small = max(worst_small, err)
    print(f"max |realErf - erf|: all {mp.nstr(worst_all, 3)}, |x| < 6 {mp.nstr(worst_lt6, 3)}, "
          f"|x| < 1 {mp.nstr(worst_small, 3)}")
    assert worst_all <= DELTA
    assert worst_lt6 <= mp.mpf(10) ** -18
    assert worst_small <= mp.mpf(10) ** -40
    # the bound is attained in order of magnitude only by the +-1 branch just above 6 (erfc(6) = 2.15e-17)
    assert abs(real_erf(6.0) - mp.erf(6)) > 1e-17


def test_float_emulation_is_the_same_algorithm():
    """The float64 run of the same code differs from the exact-arithmetic run by rounding only (a few ulp), and
    from the true erf by the same."""
    worst = 0.0
    for x in grid(300):
        worst = max(worst, abs(float_erf(x) - float(real_erf(x))))
    print(f"max |float algorithm - real algorithm|: {worst:.2e}")
    assert worst <= 1.5e-15


def test_float_emulation_ulp_error():
    """Max ulp error of the float64 emulation of the algorithm (the code the Lean Float path runs; the Lean Float erf
    is not exposed in isolation, only through GELU in the next test) against mpmath's erf on a dense grid of [-7, 7]."""
    worst = 0.0
    for i in range(2801):
        x = -7.0 + 14.0 * i / 2800
        ref = mp.erf(mp.mpf(x))
        ulp = math.ulp(float(ref)) if ref != 0 else 5e-324
        worst = max(worst, float(abs(mp.mpf(float_erf(x)) - ref) / ulp))
    print(f"max ulp error of the float64 algorithm on [-7, 7]: {worst:.2f}")
    assert worst <= 6.0


@requires_lean
def test_lean_float_gelu_is_the_transcribed_algorithm():
    """The shipped Lean ops on Float (Ops.gelu / Ops.geluVjp with floatErf) against `Ops.gelu` / `Ops.geluVjp`
    transcribed over the reals with `realErf`."""
    lean = runner("primcheck_elementwise")
    gen = torch.Generator().manual_seed(7)
    x = torch.cat([torch.randn(200, generator=gen, dtype=torch.float64) * 3.0,
                   torch.tensor([-12.0, -8.4, -8.5, -5.0, -1.0, -0.7, 0.0, 0.7, 1.0, 1.4, 1.5, 8.4, 8.5, 12.0],
                                dtype=torch.float64)])
    dy = torch.randn(x.numel(), generator=gen, dtype=torch.float64)
    (fwd,) = lean([["act", "gelu", str(x.numel()), *floats(x)]])
    (bwd,) = lean([["act_vjp", "gelu", str(x.numel()), *floats(dy), *floats(x)]])
    ref_f = torch.tensor([float(real_gelu(float(v))) for v in x], dtype=torch.float64)
    ref_b = torch.tensor([float(real_gelu_vjp(float(d), float(v))) for d, v in zip(dy, x)], dtype=torch.float64)
    err_f = ((fwd - ref_f).abs() / (1 + ref_f.abs())).max().item()
    err_b = ((bwd - ref_b).abs() / (1 + ref_b.abs())).max().item()
    print(f"Lean Float vs transcribed real algorithm: gelu {err_f:.2e}, backward {err_b:.2e}")
    assert err_f <= 2e-15 and err_b <= 2e-15


def test_maclaurin_brackets():
    """(2/sqrt(pi)) T_{2m}(t) <= erf t <= (2/sqrt(pi)) T_{2m+1}(t) for t >= 0 (the alternating partial sums)."""
    def tpoly(t, n):
        return sum((-1) ** k * t ** (2 * k + 1) / (mp.factorial(k) * (2 * k + 1)) for k in range(n))

    for t in [mp.mpf(i) / 7 for i in range(0, 22)]:
        for m in (1, 2, 5, 12, 20):
            lo = 2 / SQRT_PI * tpoly(t, 2 * m)
            hi = 2 / SQRT_PI * tpoly(t, 2 * m + 1)
            assert lo - mp.mpf(10) ** -40 <= mp.erf(t) <= hi + mp.mpf(10) ** -40, (t, m)
    # the loop is T_40, and the gap to the next term is below 1e-40 on [0, 1)
    t = mp.mpf("0.999")
    assert abs(real_taylor(t) - tpoly(t, 40)) < mp.mpf(10) ** -50
    assert tpoly(t, 41) - tpoly(t, 40) < mp.mpf(10) ** -40


def _cf_constant() -> Fraction:
    """((N+1)/2) prod_i c_i / D_N(1)^2 in exact rationals (`Numeric.qstate`): c_i = (N - i)/2, D_0 = D_1 = 1,
    D_{j+2} = D_{j+1} + c_j D_j."""
    d0, d1, prod = Fraction(1), Fraction(1), Fraction(1)
    for j in range(N_CF):
        c = Fraction(N_CF - j, 2)
        d0, d1, prod = d1, d1 + c * d0, prod * c
    return Fraction(N_CF + 1, 2) * prod / (d0 * d0)


def test_continued_fraction_truncation_bound():
    const = _cf_constant()
    print(f"cf constant {float(const):.3e}")
    assert const <= Fraction(1, 10 ** 18)
    assert const >= Fraction(1, 10 ** 20)            # not vacuous: the true error is of this size at t = 1
    worst = mp.mpf(0)
    for i in range(0, 101):
        t = mp.mpf(1) + mp.mpf(i) / 20              # 1 .. 6
        k_exact = mp.exp(-t * t) / (SQRT_PI * mp.erfc(t))         # t + rho_0
        v = real_cf(t)
        worst = max(worst, abs(k_exact - v))
        assert v >= t and k_exact >= t
    print(f"max |t + rho_0 - cfLoop| on [1, 6]: {mp.nstr(worst, 3)}")
    assert worst <= mp.mpf(const.numerator) / const.denominator
    # at t = 1 the bound is within a modest factor of the truth (both use the worst point t = 1)
    t = mp.mpf(1)
    assert abs(mp.exp(-t * t) / (SQRT_PI * mp.erfc(t)) - real_cf(t)) > mp.mpf(10) ** -25


def test_moebius_form_of_the_loop():
    """cfFrom t N p n = D_{n+1}/D_n for D_0 = 1, D_1 = p, D_{j+2} = t D_{j+1} + c_j D_j (`Chain.cfFrom_eq`) and
    the determinant identity D_{j+1}(p) D_j(q) - D_{j+1}(q) D_j(p) = (p - q) prod (-c_i) (`Chain.Dq_det`)."""
    t, N = mp.mpf("1.7"), 40

    def dseq(p):
        d = [mp.mpf(1), p]
        for j in range(N):
            d.append(t * d[j + 1] + mp.mpf(N - j) / 2 * d[j])
        return d

    def loop(p, n):
        f = p
        for i in range(n):
            f = t + mp.mpf(N - i) / 2 / f
        return f

    p, q = mp.mpf("2.3"), mp.mpf("1.7")
    dp, dq = dseq(p), dseq(q)
    prod = mp.mpf(1)
    for j in range(N + 1):
        assert abs(loop(p, j) - dp[j + 1] / dp[j]) < mp.mpf(10) ** -40
        assert abs((dp[j + 1] * dq[j] - dq[j + 1] * dp[j]) - (p - q) * prod) <= mp.mpf(10) ** -30 * abs(dp[j + 1] * dq[j])
        if j < N:
            prod *= -mp.mpf(N - j) / 2


def test_moments_and_laplace_representation():
    """J_m(t) = int_0^inf u^m exp(-u^2 - 2 t u) du: 2 J_1 + 2 t J_0 = 1, (n+1) J_n = 2 J_{n+2} + 2 t J_{n+1}, and
    1 - erf t = exp(-t^2) / (sqrt(pi) (t + J_1/J_0))  (`Moments`, `Erfc`)."""
    mp.mp.dps = 30
    try:
        for t in (mp.mpf(0), mp.mpf("0.3"), mp.mpf(1), mp.mpf("2.5"), mp.mpf(6)):
            def j(m):
                return mp.quad(lambda u: u ** m * mp.exp(-u * u - 2 * t * u), [0, 1, 5, mp.inf])
            js = [j(m) for m in range(6)]
            assert abs(2 * js[1] + 2 * t * js[0] - 1) < mp.mpf(10) ** -20
            for n in range(4):
                assert abs((n + 1) * js[n] - 2 * js[n + 2] - 2 * t * js[n + 1]) < mp.mpf(10) ** -18
            rho0 = js[1] / js[0]
            assert abs((1 - mp.erf(t)) - mp.exp(-t * t) / (mp.sqrt(mp.pi) * (t + rho0))) < mp.mpf(10) ** -20
    finally:
        mp.mp.dps = 45


def test_gelu_bounds():
    """|gelu(realErf) - x Phi(x)| <= (|x|/2) delta (<= 4e-18 for |x| < 8); backward within (|dy|/2) delta."""
    worst_lin, worst_small, worst_b = mp.mpf(0), mp.mpf(0), mp.mpf(0)
    for x in grid(160, -12.0, 12.0):
        xm = mp.mpf(x)
        phi_cdf = mp.ncdf(xm)
        phi_pdf = mp.npdf(xm)
        err = abs(real_gelu(x) - xm * phi_cdf)
        assert err <= abs(xm) / 2 * DELTA, x
        worst_lin = max(worst_lin, err)
        if abs(x) < 8:
            assert err <= 4 * mp.mpf(10) ** -18, x
            worst_small = max(worst_small, err)
        dy = mp.mpf("-1.3")
        errb = abs(real_gelu_vjp(dy, x) - dy * (phi_cdf + xm * phi_pdf))
        assert errb <= abs(dy) / 2 * DELTA, x
        worst_b = max(worst_b, errb)
    print(f"gelu: max error {mp.nstr(worst_lin, 3)} overall, {mp.nstr(worst_small, 3)} for |x| < 8; "
          f"backward {mp.nstr(worst_b, 3)}")


def test_tail_branch_constant():
    """exp(36) >= 4e15 and, for t >= 6, 0 <= 1 - erf t <= exp(-t^2)/(sqrt(pi) t) <= 1/(24e15) (`Total.erfPos_large`)."""
    assert mp.exp(36) >= 4 * 10 ** 15
    for t in (6, 6.5, 8, 12):
        t = mp.mpf(t)
        tail = mp.erfc(t)
        assert 0 <= tail <= mp.exp(-t * t) / (SQRT_PI * t) <= mp.mpf(1) / (24 * 10 ** 15)
