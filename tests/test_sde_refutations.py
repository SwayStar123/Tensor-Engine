"""P47's counterexamples to the batch / duration assumptions as first stated, run through the executed steps
(`Transform.execute`) where they have one, against values computed here; each pins the corrected statement or the
refusal in `tensor_engine.sde`."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import integrate, special

from tensor_engine import LION
from tensor_engine.calculus import Elementwise, MemoryClocks, transform_rule_data
from tensor_engine.sde import (CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, FIXED_MEMORY_RESPONSE,
                               OPTIMUM_TRANSFER, H, Innovations, TrainingScale, Undetermined, schedule)

FIXED_ADAM = Elementwise(memory_class="fixed")
WEAK = TrainingScale.weak_force()


def _paths(values, probs, steps):
    """Every path of ``steps`` iid draws as the columns of a (steps, N) array, and each path's probability."""
    paths = list(itertools.product(range(len(values)), repeat=steps))
    x = torch.tensor([[values[i] for i in path] for path in paths], dtype=torch.float64).T
    return x, torch.tensor([math.prod(probs[i] for i in path) for path in paths], dtype=torch.float64)


def _executed_mean(transform, x, weights, betas, eps, r):
    """E u at the last step of the executed step run on every path, each gradient shifted by the force r."""
    state = {}
    for t, row in enumerate(x):
        u = transform.execute((row + r).reshape(1, -1), state, t + 1, betas, eps)
    return float((weights * u.reshape(-1)).sum())


def _adam_susceptibility(x, weights, betas, eps):
    """J = dE u/dr at r = 0 for the bias-corrected Adam step over the paths: u = M / (sqrt(V) + e) with M, V the
    corrected EMAs of g = r + X, so u' = 1 / (sqrt(V) + e) - M A / (sqrt(V) (sqrt(V) + e)^2), A = sum b X."""
    steps = x.shape[0]
    a, b = ((1 - beta) * beta ** torch.arange(steps - 1, -1, -1, dtype=torch.float64) / (1 - beta ** steps)
            for beta in betas)
    m, v, slope = a @ x, b @ x ** 2, b @ x
    root = v.sqrt()
    return float((weights * (1 / (root + eps) - m * slope / (root * (root + eps) ** 2))).sum())


THREE_POINT = ([1.0, 10.0, -1000.0], [8990 / 10010, 1001 / 10010, 19 / 10010])     # centred, E X^2 = 1909


def test_a_centred_three_point_law_makes_the_executed_adam_susceptibility_negative():
    """P47 5(a): X in {1, 10, -1000}, betas (1/5, 1e-5), eps 1e-3 has J < -2/25 (an exact rational certificate on the
    stationary law); eight executed steps carry every weight but 5^-8 of it. Sign symmetry or equal betas restore
    J > 0. The engine states the positivity it needs unless the Gaussian claims derive it."""
    values, probs = THREE_POINT
    assert sum(v * p for v, p in zip(values, probs)) == pytest.approx(0, abs=1e-12)
    symmetric = (values + [-v for v in values], [p / 2 for p in probs] * 2)
    tau = math.sqrt(sum(v * v * p for v, p in zip(values, probs)))
    eps, delta = 1e-3, 1e-5
    for law, betas, check in ((THREE_POINT, (0.2, 1e-5), lambda j: j < -2 / 25),
                              (symmetric, (0.2, 1e-5), lambda j: j >= eps / (tau + eps) ** 2),
                              (THREE_POINT, (0.2, 0.2), lambda j: j > 0)):
        x, weights = _paths(*law, steps=8 if law is THREE_POINT else 6)
        exact = _adam_susceptibility(x, weights, betas, eps)
        executed = (_executed_mean(FIXED_ADAM, x, weights, betas, eps, delta)
                    - _executed_mean(FIXED_ADAM, x, weights, betas, eps, -delta)) / (2 * delta)
        assert executed == pytest.approx(exact, rel=1e-6, abs=1e-9)
        assert check(exact), (law, betas, exact)
    stated = schedule(FIXED_ADAM, replace(WEAK, innovations=None), betas=(0.2, 1e-5))
    derived = schedule(FIXED_ADAM, WEAK, betas=(0.2, 1e-5))
    assert CENTRED_RESPONSE_SUSCEPTIBILITY in stated.assumes and CENTRED_RESPONSE_SUSCEPTIBILITY not in derived.assumes
    assert "negative" in CENTRED_RESPONSE_SUSCEPTIBILITY.statement


@pytest.mark.parametrize("values, probs, betas, response", [
    # Rademacher under Lion's argument at beta1 = 1/4: |0.75 g + 0.25 m| > 1/2, a gap: R flat on |r| < 1/2
    ([1.0, -1.0], [0.5, 0.5], (0.25, 0.5), lambda r: 0.0),
    # the batch mean of two Rademacher draws read without memory: an atom of 1/2 at 0, R(r) = sign(r) / 2
    ([1.0, 0.0, -1.0], [0.25, 0.5, 0.25], (0.0, 0.5), lambda r: math.copysign(0.5, r) if r else 0.0),
], ids=["gap", "atom"])
def test_the_executed_sign_response_has_no_susceptibility_without_a_density_at_zero(values, probs, betas, response):
    """P47 5(b): R(r) = 1 - F(-r) - F(-r-) has R'(0) in (0, inf) iff F'(0) is; a gap makes R flat and an atom makes it
    jump, so the sign certificate is refused for any law but the Gaussian one."""
    x, weights = _paths(values, probs, steps=8)
    for r in (-0.1, -1e-3, 0.0, 1e-3, 0.1):
        assert _executed_mean(LION.transform, x, weights, betas, 0.0, r) == pytest.approx(response(r), abs=1e-12)
    refused = schedule(LION.transform, replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC), betas=(0.9, 0.99))
    assert isinstance(refused.lr, Undetermined) and "needs Gaussian innovations" in refused.lr.reason


def test_a_centred_degree_zero_readout_can_respond_cubically():
    """P47 4: Q(x) = cos(3 arg x) of a 2-d standard Gaussian state is centred, bounded and degree 0, yet
    E Q(Z + r e1) = exp(-r^2/2) int rho exp(-rho^2/2) I_3(r rho) drho = c3 r^3 + c5 r^5 + O(r^7) with
    c3 = E|Z|^3 / 48, c5 = E|Z|^5 / 768 - E|Z|^3 / 96 (I_3's series times exp(-r^2/2); E|Z|^3 = 3 sqrt(pi/2),
    E|Z|^5 = 15 sqrt(pi/2)), whose r^7 coefficient is below 1/100: no linear susceptibility, so
    `CENTRED_RESPONSE_LAW` is an assumption, not a consequence of the grade."""
    def response(r):
        value, _ = integrate.quad(lambda rho: rho * math.exp(-rho * rho / 2) * special.iv(3, r * rho), 0, np.inf,
                                  epsabs=1e-16, epsrel=1e-12)
        return math.exp(-r * r / 2) * value
    root = math.sqrt(math.pi / 2)
    cubic, quintic = 3 * root / 48, root * (15 / 768 - 3 / 96)
    for r in (1e-2, 3e-2, 1e-1):
        assert abs(response(r) / r ** 3 - cubic - quintic * r * r) <= r ** 4 / 100
    assert "does not imply it" in CENTRED_RESPONSE_LAW.statement


def test_the_executed_fixed_adam_carries_a_corrector_drift_under_symmetric_noise():
    """P47 (C): F = 0, g = (2 + tanh theta) zeta with Rademacher zeta, betas (1/2, 1/2), e = 1, lr sqrt(h): the
    executed step's mean drift per unit time tends to B(0) = -c^2 s' s^2 b (1 - q) / ((1 + b)(1 - b q)(s + e)^3) =
    -8/243 although each frozen step's offset is exactly zero (sign symmetry); every path is enumerated."""
    b = q = Fraction(1, 2)
    sigma, slope = 2, 1
    drift = -sigma * sigma * slope * b * (1 - q) / ((1 + b) * (1 - b * q) * (sigma + 1) ** 3)
    assert drift == Fraction(-8, 243)
    steps, h = 18, 1e-10
    index = torch.arange(2 ** steps)
    theta = torch.zeros(2 ** steps, dtype=torch.float64)
    state = {}
    for t in range(steps):
        zeta = ((index >> t) & 1).to(torch.float64) * 2 - 1
        u = FIXED_ADAM.execute(((2 + torch.tanh(theta)) * zeta).reshape(1, -1), state, t + 1, (0.5, 0.5), 1.0)
        step = -math.sqrt(h) * u.reshape(-1)
        theta = theta + step
    assert float(step.mean()) / h == pytest.approx(float(drift), rel=1e-4)
    rule = schedule(FIXED_ADAM, replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC), betas=(0.5, 0.5))
    assert rule.offset_certificate_status.value == "passed" and FIXED_MEMORY_RESPONSE in rule.assumes
    assert "Poisson-corrector drift B, not zero in general" in FIXED_MEMORY_RESPONSE.statement


def test_the_executed_hybrid_step_reads_its_second_moment_over_its_bias_correction():
    """P47 2: under constant-magnitude Rademacher noise the corrected V / g2(t) is sigma^2 at every step, so the
    divisor is sigma + e from step one; the uncorrected sqrt(V) + e of the first statement starts at sqrt(1 - b2)
    sigma + e."""
    sigma, eps, betas = 3.0, 0.5, (0.9, 0.999)
    hybrid = Elementwise(memory_class="hybrid")
    state = {}
    for t, sign in enumerate((1, -1, -1, 1, 1, 1, -1), start=1):
        _, divisor = hybrid.moments(torch.full((1, 1), sign * sigma, dtype=torch.float64), state, betas, eps)
        assert float(divisor) == pytest.approx(sigma + eps, rel=1e-12)
        assert float(state["v"].sqrt()) + eps == pytest.approx(math.sqrt(1 - betas[1] ** t) * sigma + eps, rel=1e-12)


@pytest.mark.parametrize("p1, p2, refused", [
    (Fraction(1, 4), 1, True),                  # P47 4: the limit is coloured (proved)
    (Fraction(1, 3), Fraction(5, 4), True),     # a tail beyond the run carries the sum: a parameter-only limit unproved
    (Fraction(1, 4), Fraction(1, 2), False),    # a tail faster than the run averages out
    (Fraction(3, 4), 1, False),                 # v = B/D: the slow OU class
])
def test_a_run_clock_tail_carrying_the_dc_gain_is_refused(p1, p2, refused):
    """Lion's argument (1 - b1) g + b1 m with 1 - b1 = c1 h^p1, 1 - b2 = c2 h^p2. At p2 = 1, p1 < 1/2, v = 2 p1 < 1
    yet the parameter's limit is d theta = -(c / c1) sqrt(2/pi) M dt with M an OU on the run's clock (P47 4): no
    parameter-only diffusion. Beyond the run (p2 > 1) none is proved either, so the same refusal stands as unproved."""
    clocks = MemoryClocks(H * p1, H * p2)
    data = transform_rule_data(Elementwise(damped=False, memory_class="slow"), memory_clocks=clocks)
    rule = schedule(data, WEAK)
    assert isinstance(rule.lr, Undetermined) == refused
    if refused:
        assert "a parameter-only diffusion is not established" in rule.lr.reason


def test_a_converging_adam_run_can_have_a_divergent_terminal_eighth_moment():
    """P47 7: zeta = 0 w.p. 1/2, else +-Y with P(Y > y) = (a/y)^5, a = sqrt(6/5) (E zeta^2 = 1, E zeta^4 = 18/5);
    betas (0.9, 0.1), e = 1, lr z / sqrt(K). On E_K = {zeta_0 in [R, 2R], then zeros}, R = q^-(K-1)/2, of probability
    31 a^5 / 128 2^-(K-1) q^(5(K-1)/2), the executed steps share a sign and grow in zeta_0, so E theta_K^8 >=
    P(E_K) theta_K(R)^8 >= C z^8 K^-4 (b^8 / (2 q^(3/2)))^(K-1), C = 31 a^5 / 128 ((1 - b) / 3)^8, base > 6.8: checked
    on the executed steps at every K, so risk transfer needs uniform integrability the parameter's limit does not give
    (`OPTIMUM_TRANSFER`)."""
    a, b, q, z = math.sqrt(6 / 5), 0.9, 0.1, 1.0

    def log_bound(steps):
        radius = q ** (-(steps - 1) / 2)
        state, theta = {}, 0.0
        for t in range(steps):
            g = torch.tensor([[radius if t == 0 else 0.0]], dtype=torch.float64)
            u = float(FIXED_ADAM.execute(g, state, t + 1, (b, q), 1.0))
            assert u > 0
            theta -= z / math.sqrt(steps) * u
        log_p = math.log(31 * a ** 5 / 128) - (steps - 1) * math.log(2) + 5 * (steps - 1) / 2 * math.log(q)
        return log_p + 8 * math.log(abs(theta))

    rate = math.log(b ** 8 / (2 * q ** 1.5))
    assert rate > math.log(6.8)
    constant = math.log(31 * a ** 5 / 128 * ((1 - b) / 3) ** 8 * z ** 8)
    for steps in range(2, 61):
        assert log_bound(steps) >= constant - 4 * math.log(steps) + (steps - 1) * rate
    assert "uniformly integrable" in OPTIMUM_TRANSFER.statement
