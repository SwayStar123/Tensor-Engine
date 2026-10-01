"""Area Schedules: `sde.py` computes its batch / duration rules from the claims in
tensor_engine/claims/schedules.py, and the closed forms behind `torch_optim.py`'s scalar formulas hold.

(a) tests pass today: each claim's reading equals what `sde.schedule` / `sde.anytime` compute, the iso-horizon
    invariants hold for every optimizer degree (e, p) and regime, and the executed `torch_optim` functions agree
    with the claims' closed forms (momentum walk, polynomial averaging recursion, null spread);
(b) tests marked ``# needs rule integration`` fail until `sde.py` reads the coefficients from the claims
    (changing a claim's coefficient must change the rule's output); they patch the claim name in the
    `tensor_engine.sde` namespace (raising=False).

`torch_optim.py` is deliberately NOT routed through the claims (it must not change), so its claims
(`momentum_walk_*`, `polynomial_average_*`, `confinement_null_spread`) are checked here only against the executed
code, never "needs rule integration"."""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, sde
from tensor_engine.claims import (ANYTIME_INJECTED_NOISE, ANYTIME_RULE, AREAS, CONFINEMENT_NULL_SPREAD,
                                  MOMENTUM_WALK_EMA_COVARIANCE, MOMENTUM_WALK_VARIANCE, POLYNOMIAL_AVERAGE_POWER_LAW,
                                  POLYNOMIAL_AVERAGE_WEIGHTS, SPHERE_WALK_COSINE, SDE_EMA_COMPLEMENT, SDE_EPS, SDE_GRADIENT_NOISE,
                                  SDE_INJECTED_VARIANCE, SDE_LEARNING_RATE, SDE_NORMALISER, SDE_STEPS,
                                  SDE_WEIGHT_DECAY, SDE_WEIGHT_DECAY_DECOUPLED)
from tensor_engine.sde import TrainingScale, anytime, schedule
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk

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
                     "polynomial_average_power_law", "confinement_null_spread", "sphere_walk_cosine"}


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
    """The regime switch is an input (not derived): every rule but the step count is flat."""
    s = schedule(scale=SIGNAL)
    assert s.lr == s.eps == s.weight_decay == s.weight_decay_decoupled == s.one_minus_beta == Mono()
    assert s.steps == SDE_STEPS.exponent(tokens=D, batch=B)[0]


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
    opt = EngineOptimizer([{"params": [sphere], "lr": 1.0, "sphere": True, "out_ndim": 1},
                           {"params": [plain], "lr": 1.0}],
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
    opt = EngineOptimizer([{"params": [p], "lr": 1.0, "sphere": True, "out_ndim": 1} for p in params], lr_free=True)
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
    monkeypatch.setattr(sde, "SDE_STEPS", _with_terms(SDE_STEPS, ((("tokens", F(2)), ("batch", F(-1))),)),
                        raising=False)
    assert schedule().steps == D * 2 - B


# needs rule integration
def test_gradient_noise_exponent_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    monkeypatch.setattr(sde, "SDE_GRADIENT_NOISE", _scaled(SDE_GRADIENT_NOISE, "batch", 2), raising=False)   # sigma ~ B^-1
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")          # Adam: -(D - B)/2 - sigma + s, sigma = s
    assert schedule(False).lr == Mono.of(batch="3/2", tokens="-1/2")         # SGD: s = 1, so -sigma = B
    assert schedule(True).eps == Mono.of(batch=-1)                           # eps ~ sigma ~ B^-1


# needs rule integration
def test_normaliser_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    monkeypatch.setattr(sde, "SDE_NORMALISER", _with_terms(SDE_NORMALISER, ((("gradient", F(2)),
                                                                             ("update_gain", F(-1))),)),
                        raising=False)
    assert schedule(True).lr != Mono.of(batch="1/2", tokens="-1/2")


# needs rule integration
def test_learning_rate_comes_from_the_claim(monkeypatch):
    assert schedule(True).lr == Mono.of(batch="1/2", tokens="-1/2")
    monkeypatch.setattr(sde, "SDE_LEARNING_RATE", _scaled(SDE_LEARNING_RATE, "steps", 2), raising=False)
    assert schedule(True).lr == Mono.of(batch=1, tokens=-1)                  # -(D - B) - sigma + s, sigma = s


# needs rule integration
def test_injected_variance_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    monkeypatch.setattr(sde, "SDE_INJECTED_VARIANCE", _scaled(SDE_INJECTED_VARIANCE, "lr", 2), raising=False)
    got = schedule(True)
    assert got.one_minus_beta != base.one_minus_beta
    assert got.weight_decay_decoupled != base.weight_decay_decoupled


# needs rule integration
def test_eps_comes_from_the_claim(monkeypatch):
    assert schedule(True).eps == Mono.of(batch="-1/2")
    monkeypatch.setattr(sde, "SDE_EPS", _scaled(SDE_EPS, "damped", 3), raising=False)
    assert schedule(True).eps == Mono.of(batch="-3/2")


# needs rule integration
def test_weight_decay_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    monkeypatch.setattr(sde, "SDE_WEIGHT_DECAY", _scaled(SDE_WEIGHT_DECAY, "lr", 2), raising=False)
    assert schedule(True).weight_decay != base.weight_decay
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled


# needs rule integration
def test_decoupled_weight_decay_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    monkeypatch.setattr(sde, "SDE_WEIGHT_DECAY_DECOUPLED", _scaled(SDE_WEIGHT_DECAY_DECOUPLED, "tau", 2),
                        raising=False)
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled * 2
    assert schedule(True).weight_decay == base.weight_decay


# needs rule integration
def test_ema_complement_comes_from_the_claim(monkeypatch):
    base = schedule(True)
    monkeypatch.setattr(sde, "SDE_EMA_COMPLEMENT", _scaled(SDE_EMA_COMPLEMENT, "tau", 3), raising=False)
    assert schedule(True).one_minus_beta == base.one_minus_beta * 3
    assert schedule(True).weight_decay_decoupled == base.weight_decay_decoupled


# needs rule integration
def test_anytime_exponent_comes_from_the_claim(monkeypatch):
    exps = schedule(True)
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.5)
    monkeypatch.setattr(sde, "ANYTIME_RULE", _scaled(ANYTIME_RULE, "tokens", 2), raising=False)
    assert anytime(exps, 4000, 1000)["lr"] == pytest.approx(0.25)
