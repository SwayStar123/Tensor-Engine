"""Area Schedules: `sde.py` computes its batch / duration rules from the claims in
tensor_engine/claims/schedules.py, and the closed forms behind `torch_optim.py`'s scalar formulas hold.

(a) tests pass today: each claim's reading equals what `sde.schedule` / `sde.anytime` compute, the iso-horizon
    invariants hold for every optimizer degree (e, p) and regime, and the executed `torch_optim` functions agree
    with the claims' closed forms (momentum walk, polynomial averaging recursion, null spread);
(b) tests marked ``# needs rule integration`` fail until `sde.py` reads the coefficients from the claims
    (changing a claim's coefficient must change the rule's output); they patch the claim name in the
    `tensor_engine.sde` namespace.

The scalar schedule helpers are checked against their claims; the confinement detector's executed per-matrix
spread is routed through its claim formula."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Mono, sde, walk
from tensor_engine.calculus import Elementwise, Identity, MemoryClass, TransformRuleData
from tensor_engine.claims import (ANYTIME_RULE, AREAS,
                                  CONFINEMENT_NULL_SPREAD,
                                  MOMENTUM_WALK_EMA_COVARIANCE, MOMENTUM_WALK_VARIANCE, POLYNOMIAL_AVERAGE_POWER_LAW,
                                  POLYNOMIAL_AVERAGE_WEIGHTS, SPHERE_WALK_COSINE,
                                  SDE_FIXED_INTEGRATED_COVARIANCE, SDE_FIXED_MATCHING,
                                  SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE,
                                  SDE_MOMENT_CANDIDATE, SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from tensor_engine.linear_filter import Filter
from tensor_engine.sde import TrainingScale, anytime, schedule
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk
from tests.patching import patch_claim

F = Fraction
B = Mono.of(batch=1)
D = Mono.of(tokens=1)
SCHEDULES = AREAS["Schedules"]


def test_steps_come_from_the_claim(monkeypatch):
    from tensor_engine.calculus import Elementwise
    scale = TrainingScale(Mono.of(tokens=-1), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                          mean_noise_ratio=1)
    assert schedule(Elementwise(), scale).steps == D - B
    patch_claim(monkeypatch, sde, "SDE_STEPS", _with_terms(SDE_STEPS, ((("tokens", F(2)), ("batch", F(-1))),)))
    assert schedule(Elementwise(), scale).steps == D * 2 - B


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


@pytest.mark.parametrize("name, claim, field", [
    ("SDE_TRANSFORM_RESPONSE", SDE_TRANSFORM_RESPONSE, "lr"),
    ("SDE_HORIZON_RESPONSE", SDE_HORIZON_RESPONSE, "lr"),
])
def test_slow_schedule_arithmetic_comes_from_claims(monkeypatch, name, claim, field):
    from tensor_engine.calculus import Identity
    scale = TrainingScale(Mono.of(tokens="-1/2"),
                          axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                          mean_noise_ratio=0.5)
    before = getattr(schedule(Identity(), scale), field)
    terms = tuple(tuple((axis, coefficient * 2) for axis, coefficient in term) for term in claim.terms)
    patch_claim(monkeypatch, sde, name, _with_terms(claim, terms))
    assert getattr(schedule(Identity(), scale), field) != before


FIXED_OUTPUTS = ("lr", "eps", "weight_decay", "weight_decay_decoupled",
                 "one_minus_beta1", "one_minus_beta2", "response_source")


def _fixed_data():
    transform = Elementwise(memory_class="fixed")
    return TransformRuleData(transform, MemoryClass.FIXED, (1, 0), (1, 1), True, 1, True)


def _assert_fixed_outputs(actual, expected):
    for field, value in zip(FIXED_OUTPUTS, expected):
        assert getattr(actual, field) == value, field


FIXED_CLAIM_COORDINATES = [
    (name, claim, coordinate)
    for name, claim in (("SDE_TRANSFORM_RESPONSE", SDE_TRANSFORM_RESPONSE),
                        ("SDE_FIXED_MEAN_RESPONSE", SDE_FIXED_MEAN_RESPONSE),
                        ("SDE_FIXED_INTEGRATED_COVARIANCE", SDE_FIXED_INTEGRATED_COVARIANCE),
                        ("SDE_FIXED_MATCHING", SDE_FIXED_MATCHING),
                        ("SDE_HORIZON_RESPONSE", SDE_HORIZON_RESPONSE))
    for coordinate, _ in claim.terms[0]
]


def _mutate_coordinate(claim, coordinate):
    terms = (tuple((axis, coefficient + (axis == coordinate))
                   for axis, coefficient in claim.terms[0]),)
    return _with_terms(claim, terms)


def _expected_fixed(claims, source):
    b = Mono.of(batch="-1/2", tokens="-1/2")
    eps = claims["SDE_TRANSFORM_RESPONSE"].exponent(
        first_contribution=b, second_contribution=b)[0]
    if source == "underived":
        unknown = sde.Undetermined("root second moment b: A/sigma at the base point is not stated")
        return (unknown, unknown, unknown, unknown, Mono(), Mono(), "moment dominance")
    if source == "derived":
        m = claims["SDE_FIXED_MEAN_RESPONSE"].exponent(
            mean_gradient=-D, response_adjustment=Mono())[0]
        gamma = claims["SDE_FIXED_INTEGRATED_COVARIANCE"].exponent(degree_root=b)[0]
        response_source = "transform_declared"
    else:
        m = Mono.of(batch="1/2", tokens="-1/2")
        gamma = Mono()
        response_source = "stated"
    matching = claims["SDE_FIXED_MATCHING"].exponent(
        mean_response=m, integrated_covariance=gamma)[0]
    if matching != B - D:
        unknown = sde.Undetermined(sde.NO_JOINT_DRIFT_DIFFUSION_SCALING)
        return (unknown, unknown, unknown, unknown, Mono(), Mono(), response_source)
    lr = claims["SDE_HORIZON_RESPONSE"].exponent(horizon=B - D, response=m)[0]
    decay = m
    decoupled = B - D
    return (lr, eps, decay, decoupled, Mono(), Mono(), response_source)


@pytest.mark.parametrize("name,claim,coordinate", FIXED_CLAIM_COORDINATES)
@pytest.mark.parametrize("source", ["derived", "stated", "underived"])
def test_fixed_schedule_claim_coordinates_are_composed_independently(monkeypatch, name, claim, coordinate, source):
    scale = TrainingScale(Mono.of(tokens=-1), Mono.of(tokens="-1/2"),
                          axis_ranges=(("batch", 4, 4), ("tokens", 16, 16)),
                          mean_noise_ratio=None if source == "underived" else 1,
                          stationary_mean_response=(Mono.of(batch="1/2", tokens="-1/2")
                                                    if source == "stated" else None),
                          integrated_covariance=Mono() if source == "stated" else None)
    mutated = _mutate_coordinate(claim, coordinate)
    patch_claim(monkeypatch, sde, name, mutated)
    claims = {claim_name: getattr(sde, claim_name)
              for claim_name, _, _ in FIXED_CLAIM_COORDINATES}
    _assert_fixed_outputs(schedule(_fixed_data(), scale), _expected_fixed(claims, source))


def test_moment_candidates_come_from_the_claim(monkeypatch):
    scale = TrainingScale(Mono.of(tokens=-10), axis_ranges=(("batch", 4, 4), ("tokens", 16, 16)),
                          mean_noise_ratio=1)
    before = scale.moments()[:2]
    patch_claim(monkeypatch, sde, "SDE_MOMENT_CANDIDATE",
                _with_terms(SDE_MOMENT_CANDIDATE, ((('source', F(1)), ('axis', F(-1))),)))
    assert scale.moments()[:2] != before


def test_anytime_exponent_comes_from_the_claim(monkeypatch):
    from tensor_engine.calculus import Elementwise
    scale = TrainingScale(Mono.of(tokens=-1), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                          mean_noise_ratio=1)
    exps = schedule(Elementwise(), scale)
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.5)
    term = ((("tokens", ANYTIME_RULE.coef(0, "tokens") * 2),),)
    patch_claim(monkeypatch, sde, "ANYTIME_RULE", _with_terms(ANYTIME_RULE, term))
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.25)


# ------------------------------------------------------------------ (a) torch_optim: momentum walk

def _double_sum(t, beta):
    return sum(beta ** abs(i - j) for i in range(t) for j in range(t))


@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.9, 0.95, 0.99])
def test_momentum_walk_squared_is_the_double_sum_of_the_claim(beta):
    for t in (1, 2, 3, 10, 57, 200):
        assert momentum_walk(t, beta) ** 2 == pytest.approx(_double_sum(t, beta), rel=1e-9)
        closed = t * (1 + beta) / (1 - beta) - 2 * beta * (1 - beta ** t) / (1 - beta) ** 2
        assert closed == pytest.approx(_double_sum(t, beta), rel=1e-9)
    assert MOMENTUM_WALK_VARIANCE.terms == ()


def test_momentum_walk_is_the_stationary_unit_variance_filter_not_a_zero_initialised_ema():
    """The model behind `momentum_walk` (see the claim): the EMA of unit white noise has autocovariance
    (1 - beta) / (1 + beta) beta^|d| (claim `momentum_walk_ema_covariance`), so the walk S(t) is that of the
    STATIONARY filter normalised to unit step variance. A zero-initialised EMA (and Adam's bias-corrected
    m_hat / sqrt(v)) starts below it: at t << 1 / (1 - beta) the real walk is much smaller than S(t)."""
    import numpy as np

    beta = 0.9
    tau = (1 + beta) / (1 - beta)
    lags = np.arange(0, 30)
    # autocovariance of the infinite-history EMA: sum_l w_l w_{l+d}
    long = (1 - beta) * beta ** np.arange(4000)
    for d in lags:
        assert float(long[:4000 - d] @ long[d:]) == pytest.approx((1 - beta) / (1 + beta) * beta ** d, rel=1e-9)

    def walk_variance(t, zero_init):
        coef = np.zeros(t)
        for k in range(1, t + 1):
            for l in range(1, k + 1):
                coef[l - 1] += (1 - beta) * beta ** (k - l)
        return float((coef ** 2).sum()) * tau if zero_init else momentum_walk(t, beta) ** 2

    assert walk_variance(1, True) == pytest.approx(1 - beta ** 2)               # one step: (1 - beta)^2 tau
    assert walk_variance(10, True) < 0.6 * momentum_walk(10, beta) ** 2         # transient: far below S(t)
    assert walk_variance(1000, True) == pytest.approx(momentum_walk(1000, beta) ** 2, rel=0.01)   # t >> tau: equal
    assert MOMENTUM_WALK_EMA_COVARIANCE.terms == ()


# ------------------------------------------------------------------ (a) torch_optim: polynomial averaging

def _poly_weights(r, T):
    """w_{s,T} = c_s prod_{u=s+1..T} (1 - c_u), c_t = (r + 1) / (t + r), straight from the claim."""
    w = []
    for s in range(1, T + 1):
        value = (r + 1) / (s + r)
        for u in range(s + 1, T + 1):
            value *= 1 - (r + 1) / (u + r)
        w.append(value)
    return w


def _rising(a, n):
    out = 1.0
    for i in range(n):
        out *= a + i
    return out


def _average_optimizer(powers):
    sphere = torch.nn.Parameter(torch.randn(4, 6))
    plain = torch.nn.Parameter(torch.zeros(3))
    opt = EngineOptimizer([{"params": [sphere], "lr": 1.0, "sphere": True, "out_ndim": 1, "direction": "adam"},
                           {"params": [plain], "lr": 1.0, "direction": "adam"}],
                          lr_free=True, anytime=True, average_power=tuple(powers), window=10, check_every=5)
    opt.t0 = 1                      # the average update returns before the confinement detector
    return opt, plain


@pytest.mark.parametrize("r", [0.0, 1.0, 2.0, 8.0, 2.5])
def test_executed_polynomial_average_equals_the_claims_weights(r):
    """`EngineOptimizer._anytime_update` (executed) averages a non-sphere parameter exactly as the claim's
    closed form: a_T = sum_s w_{s,T} x_s with w_{s,T} = c_s prod (1 - c_u); for natural r, w = (r + 1) (s)_r /
    (T)_{r+1}; the weights sum to 1."""
    opt, plain = _average_optimizer([r])
    index = [i for i, p in enumerate(opt.params) if p is plain][0]
    gen = torch.Generator().manual_seed(0)
    xs = []
    for T in range(1, 31):
        x = torch.randn(3, generator=gen, dtype=torch.float32)
        xs.append(x)
        plain.data.copy_(x)
        opt.t = T
        opt._anytime_update(0.0)
        w = _poly_weights(r, T)
        assert sum(w) == pytest.approx(1.0)
        assert all(wi >= 0 for wi in w)
        expected = sum(wi * xi for wi, xi in zip(w, xs))
        torch.testing.assert_close(opt.averages[r][index], expected, atol=1e-5, rtol=1e-5)
        if float(r).is_integer():
            rr = int(r)
            for s in (1, T // 2 + 1, T):
                closed = (rr + 1) * _rising(s, rr) / _rising(T, rr + 1)
                assert w[s - 1] == pytest.approx(closed, rel=1e-9)
                assert s ** rr <= _rising(s, rr) <= math.factorial(rr) * s ** rr
    assert POLYNOMIAL_AVERAGE_WEIGHTS.terms == ()
    assert POLYNOMIAL_AVERAGE_POWER_LAW.coef(0, "power") == 1


# ------------------------------------------------------------------ (a) torch_optim: confinement null spread

def test_detector_spread_reads_the_per_matrix_claim(monkeypatch):
    """The executed walk evaluates the claim for that matrix's Gram derivative and number of entries."""
    calls = []
    original = CONFINEMENT_NULL_SPREAD

    class RecordingClaim:
        def evaluate(self, *, a, derivative, numel, mean):
            calls.append((a.copy(), derivative.copy(), numel, mean))
            return original.evaluate(a=a, derivative=derivative, numel=numel, mean=mean)

    monkeypatch.setattr(walk, "CONFINEMENT_NULL_SPREAD", RecordingClaim())
    gram = walk.step_gram(Filter.ema(0.9), lambda rho: rho, 0, 12)
    mean, rel_var, _ = walk.sphere_walk_null(gram, np.full(12, 0.01), 8, 6, 24)
    a, derivative, numel, claimed_mean = calls.pop()
    assert claimed_mean == mean
    assert rel_var == original.evaluate(a=a, derivative=derivative, numel=numel, mean=claimed_mean)
    changed_shape = original.evaluate(a=a, derivative=derivative, numel=25, mean=claimed_mean)
    assert changed_shape == pytest.approx(rel_var * 24 / 25)


def test_confinement_spread_non_diagonal_analytic_fixture():
    """A non-diagonal fixture independently checks both covariance contractions and their coefficient."""
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    derivative = np.array([[0.3, -0.2], [-0.2, 0.7]])
    actual = CONFINEMENT_NULL_SPREAD.evaluate(a=a, derivative=derivative, numel=40, mean=1.3)
    # tr(M A M A) = 0.615, calculated by expanding all four matrix indices.
    assert actual == pytest.approx(2 * 0.615 / (40 * 1.3 ** 2))


def test_confinement_spread_rejects_invalid_size_through_walk():
    gram = walk.step_gram(Filter.ema(0.9), lambda rho: rho, 0, 12)
    with pytest.raises(ValueError, match="positive matrix size, got 0"):
        walk.sphere_walk_null(gram, np.full(12, 0.01), 8, 6, 0)


def test_confinement_spread_rejects_indefinite_population_gram():
    with pytest.raises(ValueError, match="positive semidefinite"):
        CONFINEMENT_NULL_SPREAD.evaluate(
            a=np.array([[1.0, 2.0], [2.0, 1.0]]), derivative=np.eye(2), numel=8, mean=1.0
        )


def test_confinement_spread_projects_tolerance_sized_negative_eigenvalue():
    a = np.diag([-1e-14, 1.0])
    derivative = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert CONFINEMENT_NULL_SPREAD.evaluate(a=a, derivative=derivative, numel=8, mean=1.0) == 0.0


def test_confinement_aggregation_reports_independence_for_correlated_matrices():
    """Shared gradients expose the stated cross-matrix independence used by the detector."""
    from tensor_engine.torch_optim import EngineOptimizer

    generator = torch.Generator().manual_seed(4)
    initial = torch.randn(8, 8, generator=generator)
    parameters = [torch.nn.Parameter(initial.clone()) for _ in range(2)]
    optimizer = EngineOptimizer(
        [{"params": [parameter], "lr": 1.0, "sphere": True, "direction": "lion"}
         for parameter in parameters],
        lr_free=True, anytime=True, window=10, check_every=5,
    )
    for _ in range(10):
        gradient = torch.randn(initial.shape, generator=generator)
        for parameter in parameters:
            parameter.grad = gradient.clone()
        optimizer.step()
    assert torch.equal(parameters[0], parameters[1])
    null = optimizer.confinement_null()
    assert null[0] == pytest.approx(null[1])
    assert optimizer.checks[0][2] == pytest.approx(math.sqrt(null[0][1] / 2))
    assert optimizer.checks[0][2] < math.sqrt(null[0][1])


def test_confinement_aggregation_weights_unequal_null_variances():
    """The statistic and stated-independent spread use inverse variances for unequal nulls."""
    from tensor_engine.assumptions import INDEPENDENT_CONFINEMENT_RATIOS
    from tensor_engine.torch_optim import EngineOptimizer

    class UnequalNull:
        @staticmethod
        def confinement_null():
            return [(2.0, 0.25), (4.0, 0.04)]

    statistic, spread = EngineOptimizer.confinement_statistic(UnequalNull(), [3.0, 2.0])
    assert statistic == pytest.approx((4.0 * 3.0 / 2.0 + 25.0 * 2.0 / 4.0) / 29.0)
    assert spread == pytest.approx(1 / math.sqrt(29.0))
    arbitrary_covariance_bound = (4.0 * 0.5 + 25.0 * 0.2) / 29.0
    assert spread < arbitrary_covariance_bound
    assert EngineOptimizer.confinement_assumptions == (INDEPENDENT_CONFINEMENT_RATIOS,)


def test_confinement_aggregation_rejects_degenerate_first_order_variance():
    """A zero first-order term is not evidence that the nonlinear statistic is deterministic."""
    from tensor_engine.torch_optim import EngineOptimizer

    class DegenerateNull:
        @staticmethod
        def confinement_null():
            return [(2.0, 0.0), (4.0, 0.25), (5.0, 0.0)]

    with pytest.raises(ValueError, match=r"positive finite first-order relative variance.*indices \[0, 2\]"):
        EngineOptimizer.confinement_statistic(DegenerateNull(), [1.0, 100.0, 5.0])


# ------------------------------------------------------------------ (a) torch_optim: sphere random walk

def test_sphere_walk_mean_cosine_is_the_product_of_step_cosines_and_below_the_exponential():
    """Claim `sphere_walk_cosine`: independent tangent directions on the unit sphere, steps of angle e_k along
    the great circle: E cos(theta_T) = prod cos(e_k) <= exp(-sum e_k^2 / 2) (torch_optim's null uses the
    exponential form, Theta = sum e_k^2 under independent increments)."""
    gen = torch.Generator().manual_seed(0)
    dim, trials = 3000, 400
    steps = [0.5, 0.3, 0.45, 0.2, 0.5, 0.35]
    x0 = torch.randn(trials, dim, generator=gen, dtype=torch.float64)
    x0 /= x0.norm(dim=1, keepdim=True)
    x = x0.clone()
    for e in steps:
        n = torch.randn(trials, dim, generator=gen, dtype=torch.float64)
        n -= (n * x).sum(dim=1, keepdim=True) * x               # tangent at x_k
        n /= n.norm(dim=1, keepdim=True)
        x = math.cos(e) * x + math.sin(e) * n
    mean_cos = float((x * x0).sum(dim=1).mean())
    product = math.prod(math.cos(e) for e in steps)
    assert mean_cos == pytest.approx(product, abs=0.01)
    assert product <= math.exp(-sum(e * e for e in steps) / 2)
    assert SPHERE_WALK_COSINE.terms == ()


# ------------------------------------------------------------------ round 3: momentum sphere walk, detector tails

def _momentum_sphere_walk(D, T, e, beta, paths, seed):
    """Walks x_{k+1} = cos(e) x_k + sin(e) n_k with n_k the unit tangent part of a stationary EMA of Gaussian noise."""
    gen = torch.Generator().manual_seed(seed)
    x0 = torch.randn(paths, D, generator=gen, dtype=torch.float64)
    x0 = x0 / x0.norm(dim=1, keepdim=True)
    m = torch.randn(paths, D, generator=gen, dtype=torch.float64) * math.sqrt((1 - beta) / (1 + beta))
    x, xs, ns = x0.clone(), [x0.clone()], []
    for _ in range(T):
        m = beta * m + (1 - beta) * torch.randn(paths, D, generator=gen, dtype=torch.float64)
        tang = m - (m * x).sum(1, keepdim=True) * x
        n = tang / tang.norm(dim=1, keepdim=True)
        ns.append(n)
        x = math.cos(e) * x + math.sin(e) * n
        xs.append(x)
    return xs, ns


def test_momentum_sphere_walk_second_order():
    """`sphere_walk_cosine` (round 3): for momentum-correlated tangent directions, per path
    |cos theta_T - (1 - ||a||^2 / 2)| <= E2 (2 ||a|| + E2) / 2 with a = sum_k e n_k (deterministic), cos theta_T =
    1 - ||x_T - x_0||^2 / 2 exactly; in expectation E cos theta_T is within E2 (2 sqrt(sum_ij e^2 E<n_i, n_j>) + E2) / 2
    of 1 - e^2 sum_ij E<n_i, n_j> / 2, and close to torch_optim's exp(-e^2 S / 2) with S = momentum_walk(T, beta)^2."""
    D, T, e, beta, paths = 100, 40, 0.02, 0.8, 600
    xs, ns = _momentum_sphere_walk(D, T, e, beta, paths, 41)
    x0, xT = xs[0], xs[-1]
    cos_T = (xT * x0).sum(1)
    assert torch.allclose(cos_T, 1 - (xT - x0).pow(2).sum(1) / 2, atol=1e-12)
    a = e * torch.stack(ns).sum(0)
    E2 = T * e ** 2
    an = a.norm(dim=1)
    assert torch.all((cos_T - (1 - an ** 2 / 2)).abs() <= E2 * (2 * an + E2) / 2 + 1e-12)
    N = torch.stack(ns)                                       # (T, paths, D)
    G = torch.einsum("ipd,jpd->ij", N, N) / paths             # empirical E<n_i, n_j>
    main = 1 - e ** 2 * G.sum().item() / 2
    bound = E2 * (2 * math.sqrt(e ** 2 * G.sum().item()) + E2) / 2
    assert abs(cos_T.mean().item() - main) <= bound
    S = momentum_walk(T, beta) ** 2
    lag1 = torch.diagonal(G, 1).mean().item()
    assert abs(lag1 - beta) < 0.02                            # normalised EMA directions: correlation ~ beta^|i-j|
    theta2 = e ** 2 * S
    model_bound = T * e ** 2 * (2 * e * math.sqrt(S) + T * e ** 2) / 2 + theta2 ** 2 / 8
    assert abs(cos_T.mean().item() - math.exp(-theta2 / 2)) <= model_bound + 0.02 * theta2   # + correlation-model slack


def test_confinement_detector_tails():
    """`confinement_null_spread` (round 3): under the Gaussian null the detector's threshold sum v (1 - 3 sqrt(2/D)) is
    crossed with probability <= exp(-9 D_eff / (2 D)) (<= e^(-9/2) for equal variances; Chernoff lower tail
    exp(-t^2 / (4 sum v^2))), and P(|X|^2 >= sum v + delta) <= 2 sum v^2 / delta^2 (Chebyshev); torch_optim's
    the diagonal case remains the proved Gaussian fourth-moment special case of the per-matrix claim."""
    gen = torch.Generator().manual_seed(42)
    n = 100000
    for D, unequal in ((8, False), (50, False), (50, True)):
        v = torch.ones(D, dtype=torch.float64)
        if unequal:
            v[: D // 5] = 25.0                                # a few coordinates dominate: D_eff < D
        X2 = (torch.randn(n, D, generator=gen, dtype=torch.float64) * v.sqrt()).pow(2).sum(1)
        mu, v2 = v.sum().item(), v.pow(2).sum().item()
        D_eff = mu ** 2 / v2
        thr = mu * (1 - 3 * math.sqrt(2 / D))
        p = (X2 <= thr).double().mean().item()
        assert p <= math.exp(-9 * D_eff / (2 * D)) + 3 * math.sqrt(p / n) + 1e-4
        for t in (0.5, 1.0, 2.0):
            t_abs = t * math.sqrt(2 * v2)
            q = (X2 <= mu - t_abs).double().mean().item()
            assert q <= math.exp(-t_abs ** 2 / (4 * v2)) + 1e-3
        for delta_sd in (1.5, 3.0):
            delta = delta_sd * math.sqrt(2 * v2)
            r = (X2 >= mu + delta).double().mean().item()
            assert r <= 2 * v2 / delta ** 2 + 1e-3
        if not unequal:
            assert math.isclose(D_eff, D)
        else:
            assert D_eff < D / 2                             # torch_optim's sqrt(2/D) then understates the spread


@pytest.mark.parametrize("direction", ["lion", "muon"])
def test_shipped_detector_decisions_for_sign_and_orthogonal_steps(direction):
    """The shipped anytime detector keeps a fixed-seed null walk in the signal regime and switches at the first
    check for a strongly confined walk, for both sign and orthogonalised directions."""
    from tensor_engine.torch_optim import EngineOptimizer

    def run(restoring: bool):
        generator = torch.Generator().manual_seed(0)
        parameters = [torch.nn.Parameter(torch.randn(32, 32, generator=generator)),
                      torch.nn.Parameter(torch.randn(32, 24, generator=generator))]
        initial = [parameter.detach().clone() for parameter in parameters]
        groups = [{"params": [parameter], "lr": 1.0, "direction": direction, "sphere": True}
                  for parameter in parameters]
        optimizer = EngineOptimizer(groups, lr_free=True, anytime=True, window=10, check_every=5)
        for _ in range(50):
            for parameter, anchor in zip(parameters, initial):
                noise = torch.randn(parameter.shape, generator=generator)
                parameter.grad = noise + 10 * (parameter.detach() - anchor) if restoring else noise
            optimizer.step()
            if optimizer.t0 is not None:
                break
        return optimizer

    null = run(False)
    assert null.t0 is None
    assert [step for step, statistic, spread in null.checks
            if statistic < 1 - 3 * math.hypot(spread, null.confinement_floor())] == []
    assert null.checks[0][0] == 10
    assert null.checks[-1][0] == 50

    confined = run(True)
    assert confined.t0 == 10
    step, statistic, spread = confined.checks[0]
    assert step == confined.window + confined.first_start
    assert statistic < 1 - 3 * math.hypot(spread, confined.confinement_floor())


def test_moving_beta_step_bound_is_stated_when_beta2_moves_and_differs_from_beta1():
    from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
    from tensor_engine.calculus import MemoryClocks, transform_rule_data
    scale = TrainingScale(Mono.of(tokens=-1))

    def stated(transform, **kwargs):
        return MOVING_BETA_STEP_BOUND in schedule(transform, scale, **kwargs).assumes

    def clocked(first, second):
        return transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(tokens=first),
                                                                             Mono.of(tokens=second)))

    assert stated(Elementwise())                                     # slow: both clocks scale, betas not declared equal
    assert stated(Elementwise(), betas=(0.9, 0.95))
    assert not stated(Elementwise(), betas=(0.9, 0.9))               # proved: adam_direction_bound (c)
    assert stated(Elementwise(memory_class="hybrid"), betas=(0.9, 0.9))   # b1 fixed, b2 moving: a spike after zeros
    assert not stated(Elementwise(memory_class="fixed"), betas=(0.9, 0.95))   # b2 fixed: no moving second moment
    assert stated(clocked(-2, -1), betas=(0.9, 0.9))                 # equal base betas, different clocks
    assert not stated(clocked(-2, -2), betas=(0.9, 0.9))             # equal clocks and base betas
    assert not stated(Elementwise(damped=False))                     # no second moment
    assert not stated(Identity())                                    # no normalising second moment
