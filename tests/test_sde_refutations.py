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
from scipy import integrate, special, stats

from tensor_engine import LION
from tensor_engine.calculus import Elementwise, MemoryClocks, transform_rule_data
from tensor_engine.sde import (CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, FIXED_MEMORY_RESPONSE,
                               OPTIMUM_TRANSFER, H, HYBRID_LIMIT, Innovations, TrainingScale, Undetermined,
                               _filter_constant, _rule_data, schedule)

FIXED_ADAM = Elementwise(memory_class="fixed")
WEAK = TrainingScale.weak_force()


def _paths(values, probs, steps):
    """Every path of ``steps`` iid draws as the columns of a (steps, N) array, and each path's probability."""
    paths = list(itertools.product(range(len(values)), repeat=steps))
    x = torch.tensor([[values[i] for i in path] for path in paths], dtype=torch.float64).T
    return x, torch.tensor([math.prod(probs[i] for i in path) for path in paths], dtype=torch.float64)


def _executed_mean(transform, x, weights, betas, eps, r):
    """E u at the last step of the executed step run on every path, each gradient shifted by the force r (a float or a
    tensor, whose derivative the autograd of the executed step then gives exactly)."""
    state = {}
    for t, row in enumerate(x):
        u = transform.execute((row + r).reshape(1, -1), state, t + 1, betas, eps)
    return (weights * u.reshape(-1)).sum()


def _adam_susceptibility(x, weights, betas, eps):
    """J = dE u/dr at r = 0 for the bias-corrected Adam step over the paths: u = M / (sqrt(V) + e) with M, V the
    corrected EMAs of g = r + X, so u' = 1 / (sqrt(V) + e) - M A / (sqrt(V) (sqrt(V) + e)^2), A = sum b X. Returns
    J and the sum of the probability-weighted magnitudes of the two terms (the scale of its rounding)."""
    steps = x.shape[0]
    a, b = ((1 - beta) * beta ** torch.arange(steps - 1, -1, -1, dtype=torch.float64) / (1 - beta ** steps)
            for beta in betas)
    m, v, slope = a @ x, b @ x ** 2, b @ x
    root = v.sqrt()
    direct, memory = 1 / (root + eps), m * slope / (root * (root + eps) ** 2)
    return float((weights * (direct - memory)).sum()), float((weights * (direct + memory.abs())).sum())


THREE_POINT = ([1.0, 10.0, -1000.0], [8990 / 10010, 1001 / 10010, 19 / 10010])     # centred, E X^2 = 1909


def test_a_centred_three_point_law_makes_the_executed_adam_susceptibility_negative():
    """P47 5(a): X in {1, 10, -1000}, betas (1/5, 1e-5), eps 1e-3 has J < -2/25 (an exact rational certificate on the
    stationary law); eight executed steps carry every weight but 5^-8 of it. Sign symmetry or equal betas restore
    J > 0. The engine states the positivity it needs unless the Gaussian claims derive it."""
    values, probs = THREE_POINT
    assert 8990 * 1 + 1001 * 10 + 19 * -1000 == 0       # weights 8990, 1001, 19 over 10010: centred exactly
    symmetric = (values + [-v for v in values], [p / 2 for p in probs] * 2)
    tau = math.sqrt(sum(v * v * p for v, p in zip(values, probs)))
    eps = 1e-3
    for law, betas, check in ((THREE_POINT, (0.2, 1e-5), lambda j: j < -2 / 25),
                              (symmetric, (0.2, 1e-5), lambda j: j >= eps / (tau + eps) ** 2),
                              (THREE_POINT, (0.2, 0.2), lambda j: j > 0)):
        steps = 8 if law is THREE_POINT else 6
        x, weights = _paths(*law, steps=steps)
        exact, scale = _adam_susceptibility(x, weights, betas, eps)
        shift = torch.zeros((), dtype=torch.float64, requires_grad=True)
        _executed_mean(FIXED_ADAM, x, weights, betas, eps, shift).backward()     # dE u / dr at r = 0, no differencing
        # both sides evaluate the same smooth expression: rounding only, <= (12 flops per step + the sum over paths)
        # unit roundoffs of the weighted magnitude of the terms
        assert float(shift.grad) == pytest.approx(exact, rel=0, abs=(12 * steps + len(weights)) * 2 ** -53 * scale)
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
        # signs and the dyadic path weights are exact: only the sum over paths rounds, one unit roundoff per path
        assert float(_executed_mean(LION.transform, x, weights, betas, 0.0, r)) == pytest.approx(
            response(r), rel=0, abs=len(weights) * 2 ** -53)
    # A/sigma 1/2 over Lion's filter factor at (0.9, 0.99): its state noise dominated, where the certificate is read
    factor, _ = _filter_constant(_rule_data(LION.transform), (0.9, 0.99))
    noise_side = replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC, mean_noise_ratio=1 / (2 * factor))
    refused = schedule(LION.transform, noise_side, betas=(0.9, 0.99))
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
    steps = 18
    index = torch.arange(2 ** steps)
    root_h = torch.zeros((), dtype=torch.float64, requires_grad=True)       # lr = sqrt(h): the drift is the h^0 term
    theta = torch.zeros(2 ** steps, dtype=torch.float64)
    state = {}
    for t in range(steps):
        zeta = ((index >> t) & 1).to(torch.float64) * 2 - 1
        u = FIXED_ADAM.execute(((2 + torch.tanh(theta)) * zeta).reshape(1, -1), state, t + 1, (0.5, 0.5), 1.0)
        theta = theta - root_h * u.reshape(-1)
    u.mean().backward()
    # the mean step per unit time is -lr E u / h = -dE u / d sqrt(h) at sqrt(h) = 0: exact, no step size. At sqrt(h) = 0
    # g = 2 zeta, V_hat = 4, u_n = m_hat_n / 3 and (equal betas, so one weight w_{n,i} = 2^-(n-i+1) / (1 - 2^-n) for
    # m_hat and V_hat) dE u_n / d sqrt(h) = (4/27) sum_{i <= k < j <= n} w_{n,j} w_{n,i} w_{k,i} =: D_n, exactly
    def weight(n, i, norm=True):
        return Fraction(1, 2 ** (n - i + 1)) / (1 - Fraction(1, 2 ** n) if norm else 1)

    triples = [(i, k, j) for j in range(1, steps + 1) for k in range(1, j) for i in range(1, k + 1)]
    exact = Fraction(4, 27) * sum(weight(steps, j) * weight(steps, i) * weight(k, i) for i, k, j in triples)
    kept = Fraction(4, 27) * sum(weight(steps, j, False) * weight(steps, i, False) * weight(k, i, False)
                                 for i, k, j in triples)
    # Truncation, exactly: the stationary sum over all lags is -B = 8/243 (sum_d 4^-d, sum_k 2^-(n-k), sum_a 4^-a),
    # D_n is the same terms over the run's lags only with every weight divided by its bias correction (>= 1 each), so
    # `kept` (the run's lags, no correction) is below both D_n and B and |D_n - B| <= max(D_n - kept, B - kept)
    assert -drift == Fraction(4, 27) * Fraction(1, 6) * Fraction(4, 3) and kept <= min(exact, -drift)
    truncation = float(max(exact - kept, -drift - kept))
    # rounding of the executed float step: 2^18 paths at one unit roundoff on the unit-scale sum
    assert float(root_h.grad) == pytest.approx(float(exact), rel=0, abs=2 ** steps * 2 ** -53)
    assert -float(root_h.grad) == pytest.approx(float(drift), rel=0, abs=truncation + 2 ** steps * 2 ** -53)
    rule = schedule(FIXED_ADAM, replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC), betas=(0.5, 0.5))
    assert rule.offset_certificate_status.value == "passed" and FIXED_MEMORY_RESPONSE in rule.assumes
    text = " ".join(FIXED_MEMORY_RESPONSE.statement.split())
    assert "Poisson-corrector drift B (not zero in general" in text
    assert "not `Transform.weight_relative`" in text and "parameter-independent symmetric innovations" in text
    assert "Theta(1) in normalised time" not in text      # B = 0 is a valid limit


def test_the_executed_hybrid_step_is_the_corrected_limits_linear_numerator_over_its_denominator():
    """P47 2: the executed hybrid step is m_hat / (sqrt(V / g2) + e) with m_hat the bias-corrected first moment (the
    linear numerator of `HYBRID_LIMIT`), V the running second moment and g2 = 1 - beta2^t its bias correction,
    exactly (Fraction weights; the executed float step is within its rounding); the uncorrected sqrt(V) + e of the
    first statement is a different divisor. Constant-magnitude noise makes V / g2 = sigma^2 from step one."""
    beta1, beta2, eps = Fraction(9, 10), Fraction(999, 1000), Fraction(1, 2)
    hybrid = Elementwise(memory_class="hybrid")
    gradients = [Fraction(n, 4) for n in (3, -7, 2, 11, -5, 4, 9)]
    state, seen = {}, []
    for t, g in enumerate(gradients, start=1):
        seen.append(g)
        m_hat = sum((1 - beta1) * beta1 ** (t - j) * h for j, h in enumerate(seen, start=1)) / (1 - beta1 ** t)
        v = sum((1 - beta2) * beta2 ** (t - j) * h * h for j, h in enumerate(seen, start=1))
        divisor = math.sqrt(v / (1 - beta2 ** t)) + float(eps)
        u = hybrid.execute(torch.full((1, 1), float(g), dtype=torch.float64), state, t, (float(beta1), float(beta2)),
                           float(eps))
        # the executed float step: <= 4 flops per history entry on the numerator and the divisor, each at one unit
        # roundoff of the larger of a term's magnitude, here bounded by max|g| / e
        budget = 8 * t * 2 ** -53 * max(abs(h) for h in seen) / float(eps) * 2
        assert float(u) == pytest.approx(float(m_hat) / divisor, rel=0, abs=budget)
        uncorrected = float(m_hat) / (math.sqrt(v) + float(eps))
        assert abs(float(m_hat) / divisor - uncorrected) > 1e-3 * abs(float(m_hat) / divisor)
    sigma, eps = 3.0, 0.5
    state = {}
    for t, sign in enumerate((1, -1, -1, 1, 1, 1, -1), start=1):
        _, divisor = hybrid.moments(torch.full((1, 1), sign * sigma, dtype=torch.float64), state, (0.9, 0.999), eps)
        assert float(divisor) == pytest.approx(sigma + eps, rel=8 * 2 ** -53 * t)       # sqrt(V / g2) = sigma
    assert "Q = 1 / (sqrt(V / g2) + e)" in HYBRID_LIMIT.statement and "e > 0" in HYBRID_LIMIT.statement
    assert "g2 = 1 - exp(-c2 t)" in HYBRID_LIMIT.statement and "adds no correction drift" in HYBRID_LIMIT.statement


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


def test_the_executed_lion_step_at_a_mixed_clock_follows_the_slow_state_not_a_parameter_only_diffusion():
    """P47 4 at p1 = 1/4, p2 = 1 (c1 = c2 = 1, h = 1e-8, lr = h^(1/2 + p1)). Given the slow EMA m, the executed
    update sign((1 - b1) g + b1 m) has mean erf(b1 m / ((1 - b1) sqrt 2)) over Gaussian g, which is linear in m at
    these scales: the parameter integrates the OU state, Var = (2/pi) Var int M dt = Theta(1), while the per-step
    noise's own variance N lr^2 = h^(2 p1) is negligible. A fast Adam with the same clocks (its slow denominator
    carries no DC gain) is not refused."""
    h, p1, steps = 1e-8, 0.25, 10 ** 8
    b1, b2 = 1 - h ** p1, 1 - h
    nodes = 200_000
    g = torch.tensor(stats.norm.ppf((np.arange(nodes) + 0.5) / nodes)).reshape(1, -1)
    kappa = math.sqrt(2 / math.pi) * b1 / (1 - b1)
    sd = math.sqrt(h / (2 - h))                                                     # stationary sd of m
    for multiple in (-2, -1, 0.5, 1, 2):
        m0 = multiple * sd
        state = {}
        LION.transform._new_state(g, state)
        state["m"] = torch.full_like(g, m0)
        executed = float(LION.transform.execute(g, state, 1, (b1, b2), 0.0).mean())
        # midpoint quantiles put the sign's count within one node, mean within 2/nodes, and ppf rounding may flip one
        # more node: 4/nodes; the linear law's cubic remainder is |erf y - 2 y / sqrt pi| <= 2 y^3 / (3 sqrt pi)
        x = b1 * m0 / (1 - b1)
        assert executed == pytest.approx(special.erf(x / math.sqrt(2)), rel=0, abs=4 / nodes)
        cubic = 2 * abs(x / math.sqrt(2)) ** 3 / (3 * math.sqrt(math.pi))
        assert executed == pytest.approx(kappa * m0, rel=0, abs=4 / nodes + cubic)
        assert abs(executed) > 100 / nodes               # a signal well above the quadrature budget
    lr = h ** (0.5 + p1)
    q, d = b2, 1 - b2
    # S = sum_{n=1}^{N} (1 - q^n)^2 in closed form (m's coefficient on the noise n steps back, summed over the run)
    qn, q2n = -math.expm1(steps * math.log1p(-d)), -math.expm1(2 * steps * math.log1p(-d))
    drift_variance = (lr * kappa) ** 2 * (steps - 2 * q * qn / d + q * q * q2n / (1 - q * q))
    ou = 1 - 2 * (1 - math.exp(-1)) + (1 - math.exp(-2)) / 2
    limit = 2 / math.pi * ou
    # budget: Riemann error of a monotone summand <= h per unit time, (1-d)^n vs exp(-n d) <= n d^2 / 2 per factor
    # (twice for the square), and b1 = 1 - h^p1 in the coefficient (relative 2 h^p1)
    budget = limit * 2 * h ** p1 + h * (1 + 1)
    assert drift_variance == pytest.approx(limit, rel=0, abs=budget)
    assert steps * lr ** 2 < 1e-2 * limit              # the per-step noise's own variance (|u| <= 1) is negligible
    refused = schedule(transform_rule_data(Elementwise(damped=False, memory_class="slow"),
                                           memory_clocks=MemoryClocks(H * Fraction(1, 4), H)), WEAK)
    assert isinstance(refused.lr, Undetermined) and "not established" in refused.lr.reason
    control = schedule(transform_rule_data(Elementwise(memory_class="slow"),
                                           memory_clocks=MemoryClocks(H * Fraction(1, 4), H)), WEAK)
    assert not isinstance(control.lr, Undetermined)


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


def test_a_weight_relative_step_has_a_nonzero_corrector_drift_under_symmetric_noise():
    """`FIXED_MEMORY_RESPONSE`'s zero drift needs a step that is a function of the gradient history alone. Relative
    (Identity, fixed memory, not normalised) at beta1 = 1/2, no decay, w_0 = 1, Rademacher gradients, lr delta: the
    executed w_2 = w_1 (1 - delta m_2) has E w_2 = 1 + delta^2 / 2 (every path enumerated), while the same step with
    no weight dependence has E w_2 = 1. So the zero-drift reading is gated on `weight_relative`."""
    from tensor_engine.calculus import Identity
    from tensor_engine.relative import Relative
    relative = Relative(Identity(memory_class="fixed"), normalised=False)
    plain = Identity(memory_class="fixed")
    assert relative.weight_relative and not plain.weight_relative
    delta = 2.0 ** -6

    def mean_weight(transform):
        total = 0.0
        for xi1, xi2 in itertools.product((-1.0, 1.0), repeat=2):
            w, state = torch.ones(1, 1, dtype=torch.float64), {}
            for t, xi in enumerate((xi1, xi2), 1):
                step = transform.execute(torch.full((1, 1), xi, dtype=torch.float64), state, t, (0.5, 0.5), 0.0,
                                         weight=w)
                w = w - delta * step
            total += w.item() / 4
        return total

    assert mean_weight(relative) == pytest.approx(1 + delta ** 2 / 2, rel=0, abs=1e-15)
    assert mean_weight(plain) == pytest.approx(1.0, rel=0, abs=1e-15)
    text = " ".join(FIXED_MEMORY_RESPONSE.statement.split())
    assert "B(w) = 4 w / 3 at beta1 = 1/2" in text
