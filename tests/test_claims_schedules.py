"""Area Schedules: `sde.py` computes its batch / duration rules from the claims in
tensor_engine/claims/schedules.py, and the closed forms behind `torch_optim.py`'s scalar formulas hold.

(a) tests pass today: each claim's reading equals what `sde.schedule` / `sde.anytime` compute, the iso-horizon
    invariants hold for every optimizer degree (e, p) and regime, and the executed `torch_optim` functions agree
    with the claims' closed forms (momentum walk, polynomial averaging recursion, null spread);
(b) tests marked ``# needs rule integration`` fail until `sde.py` reads the coefficients from the claims
    (changing a claim's coefficient must change the rule's output); they patch the claim name in the
    `tensor_engine.sde` namespace.

`torch_optim.py` is deliberately NOT routed through the claims (it must not change), so its claims
(`momentum_walk_*`, `polynomial_average_*`, `confinement_null_spread`) are checked here only against the executed
code, never "needs rule integration"."""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, sde, walk
from tensor_engine.claims import (ANYTIME_INJECTED_NOISE, ANYTIME_RULE, AREAS, CONFINEMENT_NULL_SPREAD, GRADIENT_NOISE_SCALE,
                                  MOMENTUM_WALK_EMA_COVARIANCE, MOMENTUM_WALK_VARIANCE, POLYNOMIAL_AVERAGE_POWER_LAW,
                                  POLYNOMIAL_AVERAGE_WEIGHTS, SPHERE_WALK_COSINE, SDE_EMA_COMPLEMENT, SDE_EPS, SDE_GRADIENT_NOISE,
                                  SDE_INJECTED_VARIANCE, SDE_LEARNING_RATE, SDE_NORMALISER, SDE_STEPS,
                                  SDE_WEIGHT_DECAY, SDE_WEIGHT_DECAY_DECOUPLED)
from tensor_engine.sde import ISO_HORIZON, Regime, TrainingScale, anytime, regime, schedule
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk
from tests.patching import patch_claim

F = Fraction
B = Mono.of(batch=1)
D = Mono.of(tokens=1)
SCHEDULES = AREAS["Schedules"]
UPDATE_POWERS = (1, 0, -1, F(1, 2))            # SGD, Adam / sign / Muon, Shampoo^2, a made-up degree
EPS_POWERS = (None, 1, 2, F(3, 2))
NOISE = TrainingScale("noise")
SIGNAL = TrainingScale("signal")


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _scaled(claim, name, factor):
    """The claim's single term with the coefficient of input ``name`` multiplied by ``factor``."""
    term = [(n, c * factor if n == name else c) for n, c in claim.terms[0]]
    return _with_terms(claim, (tuple(term),))


def _compose(e, p):
    """`sde.schedule` in the noise regime, written out from the claims (the composition the rule performs)."""
    steps = SDE_STEPS.exponent(tokens=D, batch=B)[0]
    sigma = SDE_GRADIENT_NOISE.exponent(batch=B)[0]
    s = SDE_NORMALISER.exponent(gradient=sigma, update_gain=sigma * e)[0]
    lr = SDE_LEARNING_RATE.exponent(steps=steps, sigma=sigma, normaliser=s)[0]
    tau = SDE_INJECTED_VARIANCE.exponent(lr=lr, sigma=sigma, normaliser=s)[0]
    return dict(
        steps=steps, lr=lr,
        eps=None if p is None else SDE_EPS.exponent(damped=sigma * p)[0],
        weight_decay=SDE_WEIGHT_DECAY.exponent(tau=tau, lr=lr)[0],
        weight_decay_decoupled=SDE_WEIGHT_DECAY_DECOUPLED.exponent(tau=tau)[0],
        one_minus_beta=SDE_EMA_COMPLEMENT.exponent(tau=tau)[0])


def test_every_claim_of_the_area_is_covered_here():
    names = {c.name for c in SCHEDULES.CLAIMS}
    assert names == {"sde_steps", "sde_gradient_noise", "sde_normaliser", "sde_learning_rate",
                     "sde_injected_variance", "sde_eps", "sde_weight_decay", "sde_weight_decay_decoupled",
                     "sde_ema_complement", "anytime_rule", "anytime_injected_noise", "momentum_walk_variance",
                     "momentum_walk_ema_covariance", "polynomial_average_weights",
                     "polynomial_average_power_law", "confinement_null_spread", "sphere_walk_cosine",
                     "gradient_noise_scale", "weight_decay_equilibrium"}


# ------------------------------------------------------------------ (a) sde: the claims equal what the rule computes

@pytest.mark.parametrize("e,p", list(itertools.product(UPDATE_POWERS, EPS_POWERS)))
def test_schedule_equals_the_composition_of_the_claims(e, p):
    got = schedule(scale=NOISE, update_power=e, eps_power=p)
    for name, mono in _compose(e, p).items():
        assert getattr(got, name) == mono, name


@pytest.mark.parametrize("e,p", list(itertools.product(UPDATE_POWERS, EPS_POWERS)))
def test_iso_horizon_invariants_hold_for_every_optimizer_degree(e, p):
    """What the principle fixes is constant in B and D (exact exponent algebra): K tau = 1, lr * wd / tau = 1,
    wd_decoupled / tau = 1, tau / (1 - beta) = 1, eps / sigma^p = 1; and tau = (eta sigma / s)^2."""
    s = schedule(scale=NOISE, update_power=e, eps_power=p)
    sigma = B * F(-1, 2)
    normaliser = sigma * (1 - e)
    tau = (s.lr + sigma - normaliser) * 2                    # (eta sigma / s)^2
    assert s.steps + tau == Mono()                           # K tau fixed
    assert s.lr + s.weight_decay - tau == Mono()
    assert s.weight_decay_decoupled - tau == Mono()
    assert tau - s.one_minus_beta == Mono()
    if p is not None:
        assert s.eps - sigma * p == Mono()
    assert s.lr.get("tokens") == F(-1, 2)                    # the duration exponent is -1/2 for every degree e
    assert s.lr.get("batch") == F(1 + e, 2)                  # SGD (e = 1): linear, Adam (e = 0): sqrt


def test_iso_horizon_is_an_explicit_assumption_of_noise_schedule():
    assert schedule(scale=NOISE).assumes == (ISO_HORIZON,)
    assert schedule(scale=SIGNAL).assumes == ()


@pytest.mark.parametrize("e", UPDATE_POWERS)
def test_invariants_numerically_on_concrete_ratios(e):
    s = schedule(scale=NOISE, update_power=e)
    for b, d in itertools.product((0.25, 1.0, 3.0, 64.0), (0.5, 1.0, 7.0, 1000.0)):
        ratios = {"batch": b, "tokens": d}
        K = s.steps.value(ratios)
        eta = s.lr.value(ratios)
        sigma, normaliser = b ** -0.5, b ** (-0.5 * (1 - e))
        tau = (eta * sigma / normaliser) ** 2
        assert K * tau == pytest.approx(1.0)
        assert eta * s.weight_decay.value(ratios) / tau == pytest.approx(1.0)
        assert s.weight_decay_decoupled.value(ratios) / tau == pytest.approx(1.0)
        assert s.one_minus_beta.value(ratios) / tau == pytest.approx(1.0)


def test_signal_regime_is_the_explicit_stability_limit_input():
    """In the signal regime every rule but the step count is flat (the regime itself is an input, stated or derived
    from a measured noise scale by `sde.regime`)."""
    s = schedule(scale=SIGNAL)
    assert s.lr == s.eps == s.weight_decay == s.weight_decay_decoupled == s.one_minus_beta == Mono()
    assert s.steps == SDE_STEPS.exponent(tokens=D, batch=B)[0]


# ------------------------------------------------------------------ (a) gradient noise scale (McCandlish et al.)

def _quadratic_problem(d=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    G = torch.randn(d, generator=gen, dtype=torch.float64)
    A = torch.randn(d, d, generator=gen, dtype=torch.float64)
    H = A @ A.T / d + 0.1 * torch.eye(d, dtype=torch.float64)            # positive definite
    M = torch.randn(d, d, generator=gen, dtype=torch.float64)
    return G, H, M


def test_one_sgd_step_on_a_quadratic_matches_the_claim():
    """Monte Carlo of the executed minibatch SGD step on an exactly quadratic loss, with non-Gaussian per-sample noise
    (centred exponentials mixed by M, covariance Sigma = M M^T): E[Delta L] = -eps |G|^2 + eps^2/2 (G^T H G +
    tr(H Sigma) / B), and the best eps on a grid is eps_max / (1 + B_noise / B)."""
    G, H, M = _quadratic_problem()
    d, batch, n = G.numel(), 3, 400_000
    gen = torch.Generator().manual_seed(1)
    z = torch.empty(n, batch, d, dtype=torch.float64).exponential_(generator=gen) - 1.0     # mean 0, variance 1
    g = G + (z @ M.T).mean(dim=1)                                                           # minibatch gradient
    sigma = M @ M.T
    a, c, T = float(G @ G), float(G @ H @ G), float(torch.trace(H @ sigma))
    noise_scale = T / c

    def expected_change(eps):
        step = -eps * g
        return float((step @ G + 0.5 * ((step @ H) * step).sum(dim=1)).mean())

    for eps in (0.05, 0.2, 0.5):
        claim = -eps * a + eps ** 2 / 2 * (c + T / batch)
        assert expected_change(eps) == pytest.approx(claim, rel=0.02, abs=0.02 * a * eps)
    eps_star = a / c / (1 + noise_scale / batch)
    grid = [eps_star * f for f in (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)]
    closed = [-e * a + e ** 2 / 2 * (c + T / batch) for e in grid]
    assert min(range(len(grid)), key=closed.__getitem__) == 3
    assert closed[3] == pytest.approx(-a ** 2 / (2 * c) / (1 + noise_scale / batch))


def test_steps_examples_hyperbola():
    """(S / S_min - 1)(E / E_min - 1) = 1 with S = S_min (1 + B_noise / B), E = B S, E_min = B_noise S_min."""
    s_min, noise = 1000.0, 64.0
    for batch in (1.0, 8.0, 64.0, 512.0, 1e5):
        steps = s_min * (1 + noise / batch)
        examples = batch * steps
        assert (steps / s_min - 1) * (examples / (noise * s_min) - 1) == pytest.approx(1.0)
    assert s_min * (1 + noise / noise) == 2 * s_min                      # at B = B_noise: twice the minimum of both


def test_regime_boundary_is_the_noise_scale():
    assert regime(32, 1024) is Regime.NOISE
    assert regime(1024, 32) is Regime.SIGNAL
    assert regime(64, 64) is Regime.SIGNAL                                # equal terms: the constant (first) one
    assert TrainingScale.measured(32, 1024) == NOISE and TrainingScale.measured(4096, 1024) == SIGNAL
    with pytest.raises(ValueError):
        regime(0, 10)
    for value in (float("nan"), float("-nan")):
        with pytest.raises(ValueError):
            regime(value, 10)
        with pytest.raises(ValueError):
            regime(10, value)
    assert regime(10, float("inf")) is Regime.NOISE
    assert regime(float("inf"), 10) is Regime.SIGNAL


def test_mccandlish_agrees_with_the_sde_rule_for_sgd():
    """Cross-check of two independent derivations: at fixed tokens the SDE rule's SGD (e = 1) learning rate has batch
    exponent 1 in the noise regime and 0 in the signal regime; the claim's eps* = eps_max / max(1, B_noise / B) has
    batch exponent -(batch coefficient of the dominant term): 1 for B << B_noise, 0 for B >> B_noise."""
    reads_batch = [GRADIENT_NOISE_SCALE.coef(k, "batch") != 0 for k in range(len(GRADIENT_NOISE_SCALE.terms))]
    noise_term, signal_term = reads_batch.index(True), reads_batch.index(False)
    for scale, term in ((NOISE, noise_term), (SIGNAL, signal_term)):
        sgd = schedule(scale=scale, update_power=1)
        assert sgd.lr.get("batch") == -GRADIENT_NOISE_SCALE.coef(term, "batch"), scale


# needs rule integration
def test_regime_comes_from_the_claim(monkeypatch):
    """Patching the claim's noise term to B_noise^2 / B moves the boundary to B = B_noise^2."""
    assert regime(100, 50) is Regime.SIGNAL
    patched = _with_terms(GRADIENT_NOISE_SCALE, ((), (("noise_scale", F(2)), ("batch", F(-1)))))
    patch_claim(monkeypatch, sde, "GRADIENT_NOISE_SCALE", patched)
    assert regime(100, 50) is Regime.NOISE and regime(3000, 50) is Regime.SIGNAL


# ------------------------------------------------------------------ (a) anytime

def test_anytime_rendering_is_the_planned_length_power_law():
    for e in UPDATE_POWERS:
        exps = schedule(scale=NOISE, update_power=e)
        for t, t0 in ((4000, 1000), (1000, 1000), (123456, 789)):
            got = anytime(exps, t, t0)
            ratio = t / t0
            p = ANYTIME_RULE.coef(0, "tokens")
            assert got["lr"] == pytest.approx(ratio ** (p * float(exps.lr.get("tokens"))))
            assert got["lr"] == pytest.approx(ratio ** -0.5)
            assert got["weight_decay"] == pytest.approx(ratio ** (p * float(exps.weight_decay.get("tokens"))))
            assert got["one_minus_beta"] == pytest.approx(ratio ** -1)
    assert anytime(schedule(scale=NOISE), 500, 1000)["lr"] == 1.0                    # before the start: unchanged


def test_anytime_injected_noise_grows_like_log_not_fixed():
    """The audit's correction: sum_s eta_s^2 of the anytime lr grows like log(T / t0) (claim bounds), unlike the
    iso-horizon invariant K tau = const at a planned length."""
    exps = schedule(scale=NOISE)
    eta0, t0 = 0.37, 20
    k = float(ANYTIME_INJECTED_NOISE.value("lr_tokens"))
    assert k == float(exps.lr.get("tokens")) == -0.5
    previous = 0.0
    for T in (20, 21, 100, 1000, 20000):
        total = sum((eta0 * anytime(exps, s, t0)["lr"]) ** 2 for s in range(t0, T + 1))
        assert total == pytest.approx(sum((eta0 * (s / t0) ** k) ** 2 for s in range(t0, T + 1)))
        assert eta0 ** 2 * t0 * math.log((T + 1) / t0) <= total * (1 + 1e-12)
        assert total <= eta0 ** 2 * (1 + t0 * math.log(T / t0)) * (1 + 1e-12)
        assert total > previous
        previous = total
    assert ANYTIME_INJECTED_NOISE.coef(0, "lr") == 2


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

def test_null_spread_is_the_relative_std_of_a_gaussian_squared_norm():
    """torch_optim's null_spread = sqrt(2 / D) with D the number of sphere parameters: sqrt of the claim's
    Var(|X|^2) / E|X|^2 ^ 2 for X ~ N(0, I_D); checked on the executed constructor and by Monte Carlo."""
    torch.manual_seed(0)
    shapes = ((4, 6), (3, 5))
    params = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    opt = EngineOptimizer([{"params": [p], "lr": 1.0, "sphere": True, "out_ndim": 1, "direction": "adam"} for p in params],
                          lr_free=True)
    n = sum(p.numel() for p in params)
    assert opt.null_spread == pytest.approx(math.sqrt(float(CONFINEMENT_NULL_SPREAD.value("numerator")) / n))
    x = torch.randn(200_000, 24, dtype=torch.float64)
    sq = (x ** 2).sum(dim=1)
    assert float(sq.var() / sq.mean() ** 2) == pytest.approx(float(CONFINEMENT_NULL_SPREAD.value("numerator")) / 24,
                                                              rel=0.03)
    # unequal variances (the engine's sphere matrices move at different `ratio * eta`): the ratio is larger,
    # 2 sum v^2 / (sum v)^2 >= 2 / D, so sqrt(2 / D) underestimates the null spread
    v = torch.tensor([1.0, 1.0, 4.0, 0.25], dtype=torch.float64)
    y = torch.randn(400_000, 4, dtype=torch.float64) * v.sqrt()
    sq = (y ** 2).sum(dim=1)
    assert float(sq.var() / sq.mean() ** 2) == pytest.approx(float(2 * (v ** 2).sum() / v.sum() ** 2), rel=0.03)
    assert float(2 * (v ** 2).sum() / v.sum() ** 2) > 2 / 4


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


# ------------------------------------------------------------------ (b) needs rule integration

# needs rule integration
def test_steps_come_from_the_claim(monkeypatch):
    assert schedule().steps == D - B
    patch_claim(monkeypatch, sde, "SDE_STEPS", _with_terms(SDE_STEPS, ((("tokens", F(2)), ("batch", F(-1))),)))
    assert schedule().steps == D * 2 - B


# needs rule integration
def test_gradient_noise_exponent_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    patch_claim(monkeypatch, sde, "SDE_GRADIENT_NOISE", _scaled(SDE_GRADIENT_NOISE, "batch", 2))   # sigma ~ B^-1
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")          # Adam: -(D - B)/2 - sigma + s, sigma = s
    assert schedule(False).lr == Mono.of(batch="3/2", tokens="-1/2")         # SGD: s = 1, so -sigma = B
    assert schedule(True).eps == Mono.of(batch=-1)                           # eps ~ sigma ~ B^-1


# needs rule integration
def test_normaliser_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    patch_claim(monkeypatch, sde, "SDE_NORMALISER", _with_terms(SDE_NORMALISER, ((("gradient", F(2)),
                                                                                  ("update_gain", F(-1))),)))
    assert schedule(True).lr != Mono.of(batch="1/2", tokens="-1/2")


# needs rule integration
def test_learning_rate_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    patch_claim(monkeypatch, sde, "SDE_LEARNING_RATE", _scaled(SDE_LEARNING_RATE, "steps", 2))
    assert schedule(True).lr == Mono.of(batch=1, tokens=-1)                  # -(D - B) - sigma + s, sigma = s


# needs rule integration
def test_injected_variance_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    patch_claim(monkeypatch, sde, "SDE_INJECTED_VARIANCE", _scaled(SDE_INJECTED_VARIANCE, "lr", 2))
    got = schedule(True)
    assert got.one_minus_beta != base.one_minus_beta
    assert got.weight_decay_decoupled != base.weight_decay_decoupled


# needs rule integration
def test_eps_comes_from_the_claim(monkeypatch):
    assert schedule(True).eps == Mono.of(batch="-1/2")
    patch_claim(monkeypatch, sde, "SDE_EPS", _scaled(SDE_EPS, "damped", 3))
    assert schedule(True).eps == Mono.of(batch="-3/2")


# needs rule integration
def test_weight_decay_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    patch_claim(monkeypatch, sde, "SDE_WEIGHT_DECAY", _scaled(SDE_WEIGHT_DECAY, "lr", 2))
    assert schedule(True).weight_decay != base.weight_decay
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled


# needs rule integration
def test_decoupled_weight_decay_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    patch_claim(monkeypatch, sde, "SDE_WEIGHT_DECAY_DECOUPLED", _scaled(SDE_WEIGHT_DECAY_DECOUPLED, "tau", 2))
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled * 2
    assert schedule(True).weight_decay == base.weight_decay


# needs rule integration
def test_ema_complement_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    patch_claim(monkeypatch, sde, "SDE_EMA_COMPLEMENT", _scaled(SDE_EMA_COMPLEMENT, "tau", 3))
    assert schedule(True).one_minus_beta == base.one_minus_beta * 3
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled


# needs rule integration
def test_anytime_exponent_comes_from_the_claim(monkeypatch):
    exps = schedule(True)
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.5)
    patch_claim(monkeypatch, sde, "ANYTIME_RULE", _scaled(ANYTIME_RULE, "tokens", 2))
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.25)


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
    crossed with probability <= exp(-3 D_eff / D) (<= e^-3 for equal variances; Chernoff lower tail
    exp(-t^2 / (6 sum v^2))), and P(|X|^2 >= sum v + delta) <= 2 sum v^2 / delta^2 (Chebyshev); torch_optim's
    null_spread reads numerator 2."""
    assert CONFINEMENT_NULL_SPREAD.value("numerator") == 2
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
        assert p <= math.exp(-3 * D_eff / D) + 3 * math.sqrt(p / n) + 1e-4
        for t in (0.5, 1.0, 2.0):
            t_abs = t * math.sqrt(2 * v2)
            q = (X2 <= mu - t_abs).double().mean().item()
            assert q <= math.exp(-t_abs ** 2 / (6 * v2)) + 1e-3
        for delta_sd in (1.5, 3.0):
            delta = delta_sd * math.sqrt(2 * v2)
            r = (X2 >= mu + delta).double().mean().item()
            assert r <= 2 * v2 / delta ** 2 + 1e-3
        if not unequal:
            assert math.isclose(D_eff, D)
        else:
            assert D_eff < D / 2                             # torch_optim's sqrt(2/D) then understates the spread


def test_shipped_detector_null_statistic_and_effective_dimension():
    """`confinement_null_spread` on the SHIPPED path (EngineOptimizer lr_free + anytime, HyperP, small model, pure-noise
    gradients): (i) D_eff = (sum_m Theta_m^2)^2 / sum_m (Theta_m^4 / D_m) computed from the optimizer's own anchors /
    derived walk scales / sphere_ratio is <= D = sum_m D_m, with sqrt(2 / D) = null_spread; (ii) the executed statistic
    moved / noise has mean ~1 (calibration within a few %) and a spread not above the Gaussian model's sqrt(2 / D_eff)
    by more than a loose factor (measured on HyperP width 1: mean 0.9957, sd 0.0034 < sqrt(2/D) = 0.0042).
    Loose assertions: a short run on a small model."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.geometry import PRESETS
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import _angle
    from tensor_engine.model_zoo.models import deep_transformer
    g = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, g.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, g.optimizer, g.gauge)
    torch.manual_seed(0)
    base = {"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
    model = GraphModel(graph, d, rules, Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    opt = EngineOptimizer(param_groups(model, 1.0, 1e-12, optimizer=g.optimizer), lr_free=True, anytime=True,
                          window=40, check_every=10)
    sphere = [p for p, _ in opt.anchors]
    D = sum(p.numel() for p in sphere)
    assert math.isclose(opt.null_spread, math.sqrt(2 / D), rel_tol=1e-12)
    walk_scales = [scale * walk.filter_walk(opt.calibration, kappa, r)
                   for scale, kappa, r in opt.walk_filters]
    th2 = [math.acos(math.exp(-(2 ** -7 * ratio * w) ** 2 / 2)) ** 2
           for ratio, w in zip(opt.sphere_ratio, walk_scales)]
    D_eff = sum(th2) ** 2 / sum(t * t / p.numel() for t, p in zip(th2, sphere))
    assert D_eff <= D * (1 + 1e-12)
    gen = torch.Generator().manual_seed(3)
    ratios = []
    for _ in range(opt.window + 15 * opt.check_every):
        for p in opt.params:
            p.grad = torch.randn(p.shape, generator=gen, dtype=p.dtype)
        opt.step()
        opt.t0, opt.eta0 = None, None                        # keep measuring after a (spurious) trigger
        # the stationary formula below holds once the first steps are over: windows from step check_every on (the
        # window from step 0, which the shipped null models with Adam's early steps, `adam_noise`, is checked below)
        if opt.t % opt.check_every == 0 and opt.t >= opt.window + opt.check_every:
            past = next((snap for s, snap in opt.snapshots if s == opt.t - opt.window), None)
            if past is None:
                continue
            moved = sum(_angle(p, q) ** 2 for p, q in zip(sphere, past))
            eta_rms = math.sqrt(sum(e * e for e in opt.etas[-opt.window:]) / opt.window)
            noise = sum(math.acos(math.exp(-(eta_rms * ratio * w) ** 2 / 2)) ** 2
                        for ratio, w in zip(opt.sphere_ratio, walk_scales))
            ratios.append(moved / noise)
    r = torch.tensor(ratios, dtype=torch.float64)
    assert len(ratios) >= 10
    assert abs(r.mean().item() - 1) < 0.1                    # calibrated to a few % (bias -0.44% measured at D = 1e5)
    assert r.std().item() < 3 * math.sqrt(2 / D_eff)          # the Gaussian model's spread is not exceeded by much
    # the shipped statistic (its null follows the steps from the init, first window from step first_start) is
    # calibrated from its first check (measured: 0.995 at the window from step 0, where the stationary formula gives 0.74)
    shipped = torch.tensor([s for _, s, _ in opt.checks], dtype=torch.float64)
    assert opt.checks[0][0] == opt.window + opt.first_start
    assert abs(shipped.mean().item() - 1) < 0.02
    assert ((shipped - 1).abs() < torch.tensor([3 * sp for _, _, sp in opt.checks])).all()


@pytest.mark.parametrize("terms, count", [
    (((),), 0),
    (((), (("batch", F(-1)),), (("batch", F(-2)),)), 2),
])
def test_regime_rejects_ambiguous_batch_terms(monkeypatch, terms, count):
    patched = _with_terms(GRADIENT_NOISE_SCALE, terms)
    patch_claim(monkeypatch, sde, "GRADIENT_NOISE_SCALE", patched)
    with pytest.raises(ValueError, match=f"exactly one batch-reading term, got {count}"):
        regime(32, 64)
