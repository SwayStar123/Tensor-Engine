"""Decisions made on floats, against an independent reference: exact `Fraction` arithmetic or mpmath at 60 digits.
Inputs are drawn at extremes (near ties built exactly, tiny and huge magnitudes, betas near 1); each test asserts the
exact decision, and records in its docstring the input the earlier float code got wrong."""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import mpmath as mp
import numpy as np
import pytest

from tensor_engine import lipschitz as L, lipschitz_growth as G
from tensor_engine.calculus import Identity, MomentStatistic, _meeting
from tensor_engine.compounding import Holds, Base, GroupExponents, flush_gradient, onsets
from tensor_engine.crossover import BaseCount
from tensor_engine.exponents import Mono
from tensor_engine.formats import FP16, FP32
from tensor_engine.lag_enclosure import LagLift
from tensor_engine.linear_filter import Filter
from tensor_engine.max_norm import bound, solves
from tensor_engine.min_width import _residual_shape
from tensor_engine.netsor import MatMul, Nonlin
from tensor_engine.param_geometry import ParamNorm
from tensor_engine.precision.stagnation import StepLaw, stall_ratio, unchanged_fraction
from tensor_engine.sde import CertificateStatus, Exposure, TrainingScale, Undetermined, schedule
from tensor_engine.seeded import EscapeScaling, momentum_log_growth
from tensor_engine.step_constants import chi_mean, gamma_ratio, gamma_root_var
from tensor_engine.unit_ball import UnitBall
from tensor_engine.tp.nulltest import FIRST_BUDGET, GROWTH, threshold
from tensor_engine.use_kernels import Uses, coherence, equicorrelated

DIGITS = 60


@pytest.fixture(autouse=True)
def _precision():
    """The references' precision, whatever another test file in this worker set mpmath's global one to."""
    with mp.workdps(DIGITS):
        yield


def _nearest_float(x: Fraction, step: int = 0) -> float:
    f = float(x)
    for _ in range(abs(step)):
        f = math.nextafter(f, math.inf if step > 0 else -math.inf)
    return f


def test_offset_verdict_is_exact():
    """Earlier code: rho3 = 0.1, one tap, constant 1, D = 9, B = 3, eps_bias = 0.2: the float lhs 0.20000000000000004
    gave FAILED, the exact 2 Fraction(0.1) = Fraction(0.2) <= eps_bias is PASSED."""
    rng = random.Random(1)
    for _ in range(300):
        a, b = rng.choice([(3.0, 4.0), (5.0, 12.0), (8.0, 15.0), (7.0, 24.0), (1.0, 0.0)])
        s2 = Fraction(a) ** 2 + Fraction(b) ** 2
        s3 = Fraction(a) ** 3 + Fraction(b) ** 3
        root = Fraction(math.isqrt(int(s2)))
        tau = s3 / root ** 3
        rho3 = rng.choice([0.1, 0.3, 0.7, rng.random()]) * 10.0 ** rng.randint(-3, 1)
        batch, k = rng.randint(1, 9), rng.randint(1, 9)
        constant, root_constant = rng.choice([(Fraction(1), 1), (Fraction(4), 2), (Fraction(1, 4), Fraction(1, 2))])
        lhs = 2 * Fraction(rho3) * tau * root_constant * k / (constant * batch)
        eps = _nearest_float(lhs, rng.choice([-1, 0, 0, 1]))
        scale = TrainingScale(Mono.of(batch="-1/2"), innovations=None, rho3=rho3, eps_bias=eps,
                              axis_ranges=(("batch", batch, batch), ("tokens", k * k, k * k)))
        with mock.patch.object(Identity, "momentum_filter", return_value=Filter((a, b))):
            result = schedule(Identity(memory_class="fixed"), scale, betas=(0.9, 0.99),
                              exposure=Exposure(Mono(), constant))
        status = result.offset_certificate_status
        expected = CertificateStatus.PASSED if lhs <= Fraction(eps) else CertificateStatus.FAILED
        assert status is expected, (a, b, rho3, batch, k, constant, eps)


def _corner_signs(r, powers, points):
    denominator = math.lcm(*(p.denominator for p in powers.values()), 1)
    signs = []
    for at in points:
        value = Fraction(r) ** denominator
        for axis, p in powers.items():
            value *= Fraction(at[axis]) ** int(p * denominator)
        signs.append((value > 1) - (value < 1))
    return signs


def test_dominance_is_exact():
    """Earlier code: A/sigma = nextafter(m) against batch^(-1/2) at batch = m^2 sits one ulp from 1, inside its 1e-12
    log tolerance, so it reported 'meet at a boundary' where the ratio is exactly above (or below) 1."""
    rng = random.Random(2)
    for _ in range(300):
        m = rng.randint(1, 3000)
        r = _nearest_float(Fraction(m), rng.choice([-2, -1, 0, 1, 2]))
        low = float(m * m) if rng.random() < 0.5 else float(rng.randint(1, m * m))
        axes = (("batch", low, float(m * m)), ("tokens", 1.0, 1.0))
        scale = TrainingScale(Mono.of(batch=Fraction(-1, 2)), axis_ranges=axes, mean_noise_ratio=r)
        picked, error, _ = scale._dominant("x", Mono())
        points = [{"batch": x, "tokens": 1.0} for x in (low, float(m * m))]
        signs = _corner_signs(r, {"batch": Fraction(-1, 2)}, points)
        if 0 in signs:
            assert picked is None and "boundary" in error
        elif min(signs) < 0 < max(signs):
            assert picked is None and "cross" in error
        else:
            assert error is None and picked == (scale.mean_gradient if signs[0] > 0 else Mono())


def test_second_moment_atoms_are_decided_exactly():
    """Earlier code: gain 0.12945911622973139 and eps = 7.356716261841702e-23 in fp32 gave eps / flush = 1.0 (not > 1)
    though eps^2 > tiny / (2 gain) exactly; the onsets are rounded outward once (the platform's float pow is not)."""
    rng = random.Random(3)
    tiny = FP32.min_subnormal
    statistic = MomentStatistic("v", Mono(), Mono(), Mono(), (1, 1), damped=True)
    width = Mono.of(width=1)
    for _ in range(200):
        gain = rng.uniform(0.01, 0.9)
        flush_squared = tiny / (2 * Fraction(gain))
        eps = _nearest_float(flush_squared, rng.choice([-1, 0, 1]))
        e = GroupExponents(Mono(), Mono(), width, width, Mono(), statistic)
        base = Base(update=1e-3, micro_batches=1, one_minus_beta2=gain, gradient_rms=1e-3, eps=eps)
        found = onsets(e, base, {"width": 64.0}, FP32, 0.5)["flush"]["width"]
        assert (found is Holds.NEVER) == (Fraction(eps) > flush_squared), (gain, eps)
    for _ in range(200):
        gain, power = rng.uniform(1e-4, 0.9), rng.choice([Fraction(-1), Fraction(-1, 2), Fraction(2, 3), Fraction(3)])
        eps, size = 10.0 ** rng.uniform(-30, -5), rng.uniform(1, 1e4)
        e = GroupExponents(Mono(), Mono(), width, Undetermined("x"), Mono.of(width=power))
        base = Base(update=1e-3, micro_batches=1, one_minus_beta2=gain, gradient_rms=1e-3, eps=eps)
        got = onsets(e, base, {"width": size}, FP32, 0.5)["eps"]["width"]
        flush = mp.sqrt(mp.mpf(tiny.numerator) / tiny.denominator / (2 * mp.mpf(gain)))
        onset = mp.mpf(size) * (flush / mp.mpf(eps)) ** (mp.mpf(power.denominator) / power.numerator)
        nearest = float(onset)      # rounded into where the condition fails: up for a falling value, else down
        up = power < 0
        if (mp.mpf(nearest) < onset) == up:
            nearest = math.nextafter(nearest, math.inf if up else 0)
        assert got == nearest, (gain, power, eps, size)
    assert flush_gradient(0.12945911622973139, tiny) == float(mp.sqrt(mp.mpf(tiny.numerator) / tiny.denominator
                                                                      / (2 * mp.mpf(0.12945911622973139))))


def test_structural_zero_of_a_use_trace_is_exact():
    """Earlier code: S = equicorrelated(4, 1), G = equicorrelated(4, -1/3 + 1e-10): tr(G S) = 1.2e-9 > 0 was zeroed (its
    1e-9 K tolerance), and a clearly negative -1.2e-11 was zeroed instead of refused."""
    rng = random.Random(4)
    s_matrix = equicorrelated(4, 1.0)
    for _ in range(100):
        d = rng.choice([-1, 1]) * 10.0 ** rng.uniform(-11.5, -3)
        g_matrix = equicorrelated(4, -1 / 3 + d)
        exact = sum(Fraction(x) * Fraction(y) for x, y in zip(g_matrix.ravel(), s_matrix.ravel()))
        s, g = Uses(s_matrix, 0.0), Uses(g_matrix, 0.0)
        if exact < 0:
            with pytest.raises(ValueError, match="negative variance"):
                coherence(s, g, 1)
        else:
            assert abs(coherence(s, g, 1).effective_uses - float(exact)) < 1e-14 < float(exact)
    zero = coherence(Uses(s_matrix, 0.0), Uses(equicorrelated(4, -1 / 3), 0.0), 1)      # float(-1/3): within the band
    assert zero.effective_uses == 0.0 and zero.rounded


def test_a_use_trace_zeroed_in_the_band_is_reported():
    """The 2^-48 band zeroes an exact positive trace: all-ones S, unit-diagonal G with off-diagonal -1 + 2^-51 has
    tr(G S) = 2^-50 (the earlier code returned 0.0 silently); it is read as 0 and flagged, and the first-step context
    states `USE_TRACE_ROUNDING`; an exact zero is not flagged."""
    from tensor_engine.assumptions import USE_TRACE_ROUNDING
    from tensor_engine.step_constants import StepContext
    s = Uses(np.ones((2, 2)), 0.0)
    g = Uses(np.array([[1.0, -1 + 2.0 ** -51], [-1 + 2.0 ** -51, 1.0]]), 0.0)
    assert sum(Fraction(x) for x in g.within.ravel()) == Fraction(1, 2 ** 50)
    found = coherence(s, g, 1)
    assert found.effective_uses == 0.0 and found.rounded
    exact = coherence(s, Uses(equicorrelated(2, -1.0), 0.0), 1)
    assert exact.effective_uses == 0.0 and not exact.rounded
    stated = {}
    context = SimpleNamespace(uses_of=lambda stat: stat.uses, batch=1, state=lambda a: stated.setdefault(a))
    found = StepContext.coherence(context, None, SimpleNamespace(uses=s), SimpleNamespace(uses=g, loss_kernel=g,
                                                                                          gram=None))
    assert found.rounded and USE_TRACE_ROUNDING in stated


def test_the_cross_coherence_consumes_the_decided_template_trace():
    """Regression: two positions with a loss-kernel off-diagonal -1 + 2^-51 have tr(S Gamma) = 2^-50, zeroed by the
    band in `coherence`, yet `cross_shared` reread the raw trace and returned 2^52 into `ParamStep.cross_factor`."""
    from tensor_engine import use_kernels as K
    from tensor_engine.step_constants import ParamStep
    s = Uses(np.ones((2, 2)), 0.0)
    kernel = Uses(np.array([[1.0, -1 + 2.0 ** -51], [-1 + 2.0 ** -51, 1.0]]), 0.0)
    found = coherence(s, Uses(np.eye(2), 0.0), 1, gamma=kernel)       # i.i.d. signals, M = I
    assert found.template.trace == 0.0 and found.rounded
    weights, sm = found.template.weights, found.template.sm
    assert 2 * (weights @ K.Block(sm.e.T, sm.f.T, 1)).trace() / weights.trace() ** 2 == 2.0 ** 52   # the raw reread
    steps = [SimpleNamespace(name=n, share=1.0, template=found.template) for n in "ab"]
    assert ParamStep.cross_factor(steps[0], steps[1], 2) == 1.0


def test_the_float_filter_of_a_use_trace_agrees_with_the_exact_decision(monkeypatch):
    """`_variance` decides by the float trace only where it is past the band by more than its rounding bound; on
    random equicorrelated structures against all-ones, including the sum-zero edge and 2^-60 .. 2^-40 beside it, its
    answer equals the decision on exact rationals throughout, and the fast path fires on the clear cases."""
    from tensor_engine import use_kernels as K
    rng = random.Random(11)
    block, calls = K._block, []
    monkeypatch.setattr(K, "_block", lambda u, batch, absolute, exact: calls.append(exact) or block(u, batch, absolute,
                                                                                                      exact))

    def exact_decision(trace, a, b, batch):
        value = (block(a, batch, False, True) @ block(b, batch, False, True)).trace()
        band = (block(a, batch, True, True) @ block(b, batch, True, True)).trace() / 2 ** 48
        return "refused" if value < -band else (0.0, value != 0) if value <= band else (float(value), False)
    fast = 0
    for _ in range(400):
        t, batch = rng.randint(1, 6), rng.randint(1, 9)
        edge = -1 / max(t - 1, 1)          # a sum-zero structure against all-ones: an exact zero trace
        for rho in (rng.uniform(edge, 1), edge, edge + rng.choice([1, -1]) * 2.0 ** rng.randint(-60, -40)):
            a, b = Uses(equicorrelated(t, rho), 0.0), Uses(np.ones((t, t)), 0.0)
            trace = (K.Block.of(a, batch) @ K.Block.of(b, batch)).trace()
            calls.clear()
            try:
                found = K._variance(trace, a, b, batch, "t")
            except ValueError:
                found = "refused"
            fast += calls == [False, False]
            expected = exact_decision(trace, a, b, batch)
            if calls == [False, False]:     # past the band by more than the float's rounding: the float value
                assert expected[0] > 0 and found == (pytest.approx(expected[0], rel=1e-12), False), (t, batch, rho)
            else:
                assert found == expected, (t, batch, rho)
    assert fast > 100


def test_one_sigma_is_exact():
    """Earlier code: two blocks whose sigma differ by one ulp (relative 1e-16, inside isclose's 1e-12) were accepted as
    the same sigma by `_residual_shape`."""
    rng = random.Random(5)
    phi = Nonlin("relu", Fraction(1), 0.0)

    def read(name, std, reads):
        return SimpleNamespace(step=SimpleNamespace(op=SimpleNamespace(output=SimpleNamespace(name=name))),
                               matrix=MatMul(name, std, 64, (), ()), reads=reads)
    for _ in range(100):
        std = rng.uniform(0.01, 1.0)
        shift = rng.choice([0, 0, 1, -1, 3])
        other = _nearest_float(Fraction(std), shift)
        reads = [read("W0", std, ("input", "x")), read("W1", std, ("act", {0: Fraction(1)}, phi, 1.0)),
                 read("W2", other, ("act", {0: Fraction(1), 1: Fraction(1)}, phi, 1.0))]
        found = _residual_shape(reads, {2: 1})
        assert isinstance(found, tuple) == (other == std), (std, other)


def _momentum_reference(growth: float, beta: float, decay: float):
    """`momentum_log_growth` at 400 digits from the float inputs (x = expm1 of the exact growth)."""
    with mp.workdps(400):
        x, e, dec = mp.expm1(mp.mpf(growth)), 1 - mp.mpf(beta), mp.mpf(decay)
        y, d = x - e - dec, x - e * dec
        if y * y + 4 * d < 0:
            return mp.log(mp.mpf(beta) * (1 - dec)) / 2
        return mp.log1p((y + mp.sqrt(y * y + 4 * d)) / 2)


def test_momentum_log_growth_sign_and_value():
    """Earlier code: momentum_log_growth(1e-17, 0.0) returned 0.0 (exact growth 1e-17 > 0), so escape_steps raised; it
    rounded x = expm1(growth) to a float first: (2^-60, 0, 2^-60) returned 0.0 (true ~2^-121), and many draws were an
    ulp off."""
    rng = random.Random(6)
    cases = [(2.0 ** -60, 0.0, 2.0 ** -60), (2.0 ** -1074, 0.0, 2.0 ** -1074), (1e-17, 0.0, 0.0), (0.0, 0.5, 0.1)]
    for _ in range(400):
        growth = rng.choice((10.0 ** rng.uniform(-17, -1), 0.0))      # 0: exactly no growth (review: was refused)
        beta = rng.choice([0.0, 10.0 ** rng.uniform(-17, -1), 1 - 10.0 ** rng.uniform(-9, -1), rng.random()])
        decay = rng.choice([0.0, 10.0 ** rng.uniform(-17, -2),
                            float(Fraction(math.expm1(growth)) / (1 - Fraction(beta)))])     # x ~ e decay: d ~ 0
        cases.append((growth, beta, decay if decay < 1 else 0.0))
    for growth, beta, decay in cases:
        expected = _momentum_reference(growth, beta, decay)
        got = momentum_log_growth(growth, beta, decay)
        assert (got > 0) == (expected > 0) and (got == 0) == (expected == 0), (growth, beta, decay)
        assert got == float(expected), (growth, beta, decay)
    assert momentum_log_growth(2.0 ** -60, 0.0, 2.0 ** -60) > 0
    with pytest.raises(ValueError, match="x >= 0"):       # s < 0: outside the derived law (review: looped to CAP)
        momentum_log_growth(-3.0, 0.0, 0.5)


def test_escape_steps_decide_growth_on_the_exact_coupling():
    """Regression: `EscapeScaling.steps` rounded log1p(coupling) before deciding growth, so at unit ratios with
    beta = 0 and coupling = lr wd = 0.01 (growth factor exactly 1) it returned ~1.58e19 steps; with irrational factors
    on that boundary (x = e c = 0.01 / sqrt 2) the decision is a product identity, not an enclosure. Random rational
    couplings, ratios and decays against mpmath on the exact inputs."""
    scaling = EscapeScaling(Mono.of(width=-1), Mono(), Mono.of(width=Fraction(-1, 2)), Mono.of(width=-1),
                            gradient_regimes=())
    with pytest.raises(ValueError, match="positive finite log growth"):
        scaling.steps(0.01, 1e-6, {"width": 1}, decay=0.01)
    irrational = EscapeScaling(Mono.of(width=Fraction(-1, 2)), Mono(), Mono.of(width=Fraction(-1, 2)), Mono(),
                               gradient_regimes=())
    with pytest.raises(ValueError, match="positive finite log growth"):     # x = e c = 0.01 / sqrt 2: decided, not looped
        irrational.steps(0.01, 1e-6, {"width": 2}, decay=0.01)
    rng = random.Random(11)
    for _ in range(200):
        n, coupling, beta = rng.choice((1, 3, 16, 1000)), rng.choice((0.01, 0.3, 10.0 ** rng.uniform(-9, -1))), 0.0
        decay = rng.choice((coupling, 0.0, rng.uniform(0, 0.5)))       # coupling: d = 0 at n = 1, beta = 0
        if rng.random() < 0.5:
            beta = rng.uniform(0, 0.99)
        with mp.workdps(400):
            x = mp.mpf(coupling) / n        # mpf of a float is exact
            e, c = (1 - mp.mpf(beta)) / mp.sqrt(n), mp.mpf(decay) / n
            y, d = x - e - c, x - e * c
            lam = mp.log(((1 - e) * (1 - c))) / 2 if y * y + 4 * d < 0 else mp.log1p((y + mp.sqrt(y * y + 4 * d)) / 2)
        if lam <= 0:
            with pytest.raises(ValueError, match="positive finite log growth"):
                scaling.steps(coupling, 1e-6, {"width": n}, beta=beta, decay=decay)
        else:
            expected = math.log(1 / 1e-6) / float(lam)
            assert scaling.steps(coupling, 1e-6, {"width": n}, beta=beta, decay=decay) == expected


def test_gamma_ratio_is_accurate_at_large_and_small_shape():
    """Earlier code: gamma_root_var(1e4, 1e-9) = 103.375 (mpmath 99.99999999999875): the log-gamma difference
    cancels."""
    rng = random.Random(7)
    for _ in range(300):
        s = 10.0 ** rng.uniform(-322, 18)
        exact = mp.exp(mp.loggamma(mp.mpf(s) + mp.mpf(1) / 2) - mp.loggamma(mp.mpf(s))) / mp.sqrt(s)
        assert abs(gamma_ratio(s) / float(exact) - 1) <= 1e-14, s
    for _ in range(100):
        k, nu = 10.0 ** rng.uniform(0, 9), 10.0 ** rng.uniform(-12, 3)
        shape = mp.mpf(k) / nu
        exact = mp.sqrt(nu) * mp.exp(mp.loggamma(shape + mp.mpf(1) / 2) - mp.loggamma(shape))
        assert abs(gamma_root_var(k, nu) / float(exact) - 1) <= 1e-14, (k, nu)
        exact = mp.sqrt(2) * mp.exp(mp.loggamma((mp.mpf(k) + 1) / 2) - mp.loggamma(mp.mpf(k) / 2))
        assert abs(chi_mean(k) / float(exact) - 1) <= 1e-14, k


def test_an_unreachable_stall_level_is_refused():
    """Earlier code: stall_ratio(FP16, 3e4, GAUSSIAN, 0.99) (the largest stalled fraction is 0.971) returned the
    bracket's 1e-30."""
    rng = random.Random(8)
    for _ in range(10):
        weight = 10.0 ** rng.uniform(4.5, 5)       # an overflow mass keeps the largest stalled fraction below 1
        most = unchanged_fraction(FP16, weight, lambda x: 1.0)
        assert most < 0.99
        with pytest.raises(ValueError, match="not reached"):
            stall_ratio(FP16, weight, StepLaw.GAUSSIAN, most + (1 - most) / 2)
        level = most * rng.uniform(0.3, 0.9)
        r = stall_ratio(FP16, weight, StepLaw.GAUSSIAN, level)
        # the |step| CDF at x / (r w) formed exactly: the fraction `stall_ratio` searches
        scale = Fraction(r) * Fraction(weight)
        assert unchanged_fraction(FP16, weight, lambda x: StepLaw.GAUSSIAN.cdf(x / scale)) >= level


def test_the_null_threshold_is_an_upper_bound():
    """Earlier code: epoch 7 (budget 4096 16^7) returned 8.597667604762504, below z = 8.59766760476250..5."""
    rng = random.Random(9)
    for k in list(range(40)) + [rng.randint(0, 200) for _ in range(40)]:
        alpha = rng.choice([0.05, rng.uniform(1e-9, 0.5)]) / 2 ** (k + 1)
        tests = FIRST_BUDGET * GROWTH ** k
        z = mp.sqrt(2 * mp.log(2 * mp.mpf(tests) / mp.mpf(alpha)))
        got = threshold(tests, alpha)
        assert Fraction(got) >= Fraction(str(z)) > Fraction(math.nextafter(got, -math.inf)), (k, alpha)


def test_a_crossover_meeting_is_correctly_rounded():
    """Earlier code: (b / a) ** (1 / dp) in floats is off by an ulp for many draws."""
    rng = random.Random(10)
    for _ in range(400):
        a, b = rng.randint(1, 10 ** 6), rng.randint(1, 10 ** 6)
        pa, pb = Fraction(rng.randint(-9, 9), rng.randint(1, 6)), Fraction(rng.randint(-9, 9), rng.randint(1, 6))
        if pa == pb:
            continue
        counts = [BaseCount("x", "x", Mono.of(width=p), n) for p, n in ((pa, a), (pb, b))]
        exact = (mp.mpf(b) / a) ** (1 / mp.mpf((pa - pb).numerator) * (pa - pb).denominator)
        assert _meeting(counts[0], counts[1], "width") == float(exact), (a, b, pa, pb)


def test_a_filter_has_memory_exactly():
    """Earlier code: a lag amplitude of 1e-30 (L = 1 + 1e-60) was read as sup L = 1 by `math.isclose`. A lift is
    constant (L = 1, `read_rank`'s rank one) only where no lag past the first carries weight, as a tap or a tail."""
    rng = random.Random(11)
    for _ in range(50):
        first, lag = rng.uniform(0.1, 10), rng.choice([0.0, 10.0 ** rng.uniform(-300, -1)])
        # Test the filter's structure, not the rounding of its squared lag weights.
        for filt in (Filter((first, lag)), Filter((first,), ((lag, 0.5),))):
            assert LagLift(filt, None).constant == (lag == 0.0)


def test_a_block_factor_is_one_exactly():
    """Earlier code: constant parts summing to 1 - 2^-53 (49 * float(1/49)) or 1 + 2^-52 were taken as 1 (isclose
    1e-12)."""
    rng = random.Random(12)
    stack = L.Stack("s", Mono.of(depth=1), 4, None, None, frozenset(), {})
    leaf = {"w": G.power(0)}.__getitem__
    per_block = L.const(0.3, Mono.of(depth=-1))
    for _ in range(200):
        c1 = rng.uniform(0.5, 1.0)
        c2 = _nearest_float(1 - Fraction(c1), rng.choice([-1, 0, 0, 1]))
        factor = L.const(c1) + L.const(c2, Mono.of(width=1)) + per_block
        got = G.blocks_product(factor, stack, {"depth": 1}, leaf)
        total = Fraction(c1) + Fraction(c2)
        if total == 1:
            assert got == G.power(0)
        elif total > 1:
            assert got.kind == "faster"
        else:
            assert "contract" in got.why


def test_a_log_bound_is_at_most_one_exactly():
    """Earlier code: `max_norm.solves` read a log bound as 0 below 1e-12; the sign of sum q_i log n_i is now decided
    exactly (ties by the integers' powers, the rest by the reference's 60 digits)."""
    rng = random.Random(13)
    slice_ = (Fraction(0), Fraction(1))
    for kinds in itertools.permutations(("spectral", "sign", "columns", "rows"), 2):
        uses = tuple(ParamNorm(kind, "r", governs=i == 0, slice=slice_) for i, kind in enumerate(kinds))
        balls = [UnitBall.of(kind, False) for kind in kinds]
        for _ in range(60):
            rows = rng.choice([rng.randint(1, 4096), rng.randint(1, 64) ** 2])
            cols = rng.choice([rows, rng.randint(1, 4096), rng.randint(1, 64) ** 2])
            view = (mp.log(rows), mp.log(cols))
            span = max(bound(ball, balls[0], view, view) for ball in balls)
            assert solves(uses, rows, cols) == (span > mp.mpf(10) ** -40), (kinds, rows, cols)


def test_a_sum_of_deterministic_parts_is_deterministic():
    """Earlier code: deterministic parts of RMS 0.67, 1.32, 1.49, one with an explicit (zero) covariance, summed to mean
    0.9999999999999999 and a covariance of 2.2e-16, so `fluctuation` read -2.25e15 for a deterministic sum."""
    from tensor_engine.along import Along, fluctuation, summed
    rng = random.Random(9)
    for _ in range(500):
        size = rng.randint(1, 4)
        parts = [(Along(rng.choice((1.0, -1.0)), rng.choice((None, np.zeros((size, size))))), rng.uniform(0.01, 3))
                 for _ in range(rng.randint(2, 5))]
        exact = sum(Fraction(a.mean) * Fraction(r) for a, r in parts)
        if exact == 0:
            continue
        found = summed(parts, size)
        assert found.mean == (1.0 if exact > 0 else -1.0) and not np.any(found.fluctuation_cov(size)), parts
        assert fluctuation(0.5, found.mean) == 1.0


def test_a_summand_is_oblique_exactly_where_its_cross_term_is_nonzero():
    """Earlier code: parts (mean 0.5, RMS 2) and (mean 1e-17, RMS 1) read the first summand as not oblique ((1 + 1e-17)
    - 1 rounds to 0); the cross term m_i r_i sum_{j != i} m_j r_j is decided exactly, and cos^2 rounded once from the
    exact moments (earlier code: float, refused only past 1 + 1e-9)."""
    from tensor_engine.along import Along, summand_cosines
    rng = random.Random(10)
    for _ in range(1000):
        parts = [(Along(rng.choice((0.0, 0.5, 1e-17, -0.5, rng.uniform(-1, 1)))), rng.choice((1.0, 2.0, rng.random())))
                 for _ in range(rng.randint(2, 4))]
        shares = [Fraction(a.mean) * Fraction(r) for a, r in parts]
        if sum(s != 0 for s in shares) <= 1:
            continue
        found = summand_cosines(parts)
        assert [oblique for _, oblique in found] == [s * (sum(shares) - s) != 0 for s in shares], parts
        assert all(0 <= c <= 1 for c, _ in found), parts      # Cauchy-Schwarz holds exactly: never refused
    # hand-computed: deterministic equal parts align (cos^2 1); means 1/2, RMS 2 each: (4 + 1)^2 / (4 * 10) = 5/8
    assert summand_cosines([(Along(1.0), 1.0), (Along(1.0), 1.0)]) == [(1.0, True), (1.0, True)]
    assert summand_cosines([(Along(0.5), 2.0), (Along(0.5), 2.0)]) == [(0.625, True), (0.625, True)]


def test_a_sum_mean_ratio_is_exact_at_extreme_rms():
    """Earlier code: Along(1.0) at RMS 2^-600 summed to mean ratio 0.0 (its square underflows; the ratio is exactly 1),
    and the RMS of the sum read 0.0; with a covariance, two parts of RMS 2^-600 read as independent zero-mean
    entries."""
    from tensor_engine.along import Along, sum_rms, summed
    rng = random.Random(14)
    for _ in range(300):
        parts = [(Along(rng.choice((1.0, -1.0, 0.5, rng.uniform(-1, 1)))), 2.0 ** rng.randint(-1074, 1023)
                  * rng.uniform(1, 2)) for _ in range(rng.randint(1, 4))]
        mean = sum(Fraction(a.mean) * Fraction(r) for a, r in parts)
        ms = sum(Fraction(r) ** 2 * (1 - Fraction(a.mean) ** 2) for a, r in parts) + mean ** 2
        with mp.workdps(1000):
            ratio = mp.mpf(mean.numerator) / mean.denominator / mp.sqrt(mp.mpf(ms.numerator) / ms.denominator)
            rms = mp.sqrt(mp.mpf(ms.numerator) / ms.denominator)
            assert summed(parts, 1).mean == float(ratio), parts
            assert sum_rms(parts) == float(rms), parts
    assert summed([(Along(1.0), 2.0 ** -600)], 1).mean == 1.0
    cov = 0.75 * np.eye(2)
    for r in (2.0 ** -600, 2.0 ** 600, 1.0):
        found = summed([(Along(0.5, cov), r), (Along(0.5, cov), r)], 2)
        assert abs(found.mean - math.sqrt(0.4)) < 1e-15, r      # means 1/2, 1/2 of RMS r: ratio 1 / sqrt(1 + 3/2)


def test_a_sum_keeps_fluctuations_under_cancelling_means():
    """Regression: unit-RMS means 1 and -1 + 2^-53, the second with covariance diagonal 2^-52 and off-diagonal
    2^-53, normalised to off-diagonal 1.0 (true 0.5): the small covariance was added to the mean terms before they
    cancelled. Random cancelling sums against exact rationals."""
    from tensor_engine.along import Along, summed
    near = -1 + 2.0 ** -53
    cov = np.array([[2.0 ** -52, 2.0 ** -53], [2.0 ** -53, 2.0 ** -52]])
    found = summed([(Along(1.0, np.zeros((2, 2))), 1.0), (Along(near, cov), 1.0)], 2)
    assert found.cov[0, 1] / found.cov[0, 0] == 0.5
    rng = random.Random(16)
    for _ in range(200):
        k = rng.randint(-53, -1)
        mean = 1 - 2.0 ** k
        diag, off = (1 - Fraction(mean) ** 2), Fraction(rng.uniform(-1, 1)) * (1 - Fraction(mean) ** 2)
        cov = np.array([[float(diag), float(off)], [float(off), float(diag)]])
        found = summed([(Along(1.0), 1.0), (Along(-mean, cov), 1.0)], 2)
        total = 1 - Fraction(mean)
        ms = Fraction(float(diag)) + total ** 2
        with mp.workdps(200):
            ratio = mp.mpf(total.numerator) / total.denominator / mp.sqrt(mp.mpf(ms.numerator) / ms.denominator)
        assert found.mean == float(ratio), k
        assert found.cov[0, 1] == pytest.approx(float(Fraction(float(off)) / ms), rel=1e-15), k


def test_the_flush_level_bounds_the_chi_square_quantile():
    """The earlier code froze the float `gammaincinv(1/2, level)` into the level: below the quantile for some draws (the
    flush region then too small), 0 at level 1e-300 (a ZeroDivisionError). The level is over / (2 x), x a certified
    lower bound on x* = erfinv(level)^2 (one square), within a relative 2^-64 of it."""
    from tensor_engine.compounding import _flush_level
    statistic = MomentStatistic("v", Mono(), Mono(), Mono(), (1, 1), damped=False)
    rng = random.Random(15)
    levels = [0.5, 1e-300, 5e-324, 1 - 2.0 ** -53] + [rng.random() for _ in range(40)]
    levels += [10.0 ** rng.uniform(-300, -1) for _ in range(10)]
    for level in levels:
        x = 1 / (2 * _flush_level(statistic, level))
        with mp.workdps(60):
            def cdf(at):
                return mp.erf(mp.sqrt(mp.mpf(at.numerator) / at.denominator))
            assert cdf(x) < level < cdf(x * (1 + Fraction(1, 2 ** 64))), level
