"""The routed product's correlation rho: `route.ALIGNED_ROUTED_PRODUCT`'s regimes, verified on the shipped
`torch_ops.route`. rho_0 = E sum_{e != f} <X_e, X_f> / ((k - 1) E sum_e |X_e|^2) for X_e = ds_e dv_e, the first-order
change of one sign step (a jvp, eta -> 0) of a block with scores sqrt(softplus(R x)), values B (silu(G x) U x),
selection held, loss = cross-entropy of the stream plus the routed sum through W; the count is 1 + rho_0 (k - 1)."""
import functools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import integrate, stats
from scipy.special import expit
from torch.func import jvp

from tensor_engine import ADAM, Graph, derive_for, parameterize, torch_ops
from tests import bands

DTYPE = torch.float64
HALF_NORMAL = math.sqrt(2 / math.pi)         # E|u| for u ~ N(0, 1)
GROUPS = ("E", "R", "G", "U", "B", "W")


def _phi(z):
    return F.softplus(z).sqrt()


def _members(theta, toks):
    """Scores (S, P, N) and values (S, P, N, D) of every member, S seeds at once."""
    x = torch.gather(theta["E"].transpose(1, 2), 1, toks[..., None].expand(-1, -1, theta["E"].shape[1]))
    hidden = (F.silu(torch.einsum("snfd,spd->spnf", theta["G"], x))
              * torch.einsum("snfd,spd->spnf", theta["U"], x))
    return _phi(torch.einsum("snd,spd->spn", theta["R"], x)), torch.einsum("sndf,spnf->spnd", theta["B"], hidden)


def _batch(cfg, seeds, gen):
    """Per seed of a batch: (sum over positions of |sum_e X_e|^2 - sum_e |X_e|^2, sum_e |X_e|^2)."""
    D, V, P, k, N, F_ = (cfg[key] for key in ("D", "V", "P", "k", "N", "F"))
    shapes = dict(E=(D, V), R=(N, D), G=(N, F_, D), U=(N, F_, D), B=(N, D, F_), W=(V, D))
    theta = {name: torch.randn(seeds, *shapes[name], generator=gen, dtype=DTYPE) * cfg["sig"][name] for name in GROUPS}
    toks = torch.randint(V, (seeds, P), generator=gen)
    labels = torch.randint(V, (seeds, P), generator=gen)
    index = _members(theta, toks)[0].topk(k, dim=-1).indices

    def loss(t):        # the seeds' losses summed: each seed's gradient is its own (times P, which a sign drops)
        scores, values = _members(t, toks)
        x = torch.gather(t["E"].transpose(1, 2), 1, toks[..., None].expand(-1, -1, D))
        out = x + torch_ops.route(scores, values, k, normalize=False, index=index)
        return F.cross_entropy(torch.einsum("svd,spd->spv", t["W"], out).reshape(-1, V), labels.reshape(-1),
                               reduction="sum")

    leaves = {name: value.clone().requires_grad_() for name, value in theta.items()}
    grads = torch.autograd.grad(loss(leaves), list(leaves.values()))
    step = {name: -cfg["rates"][name] * torch.sign(grad) for name, grad in zip(leaves, grads)}
    _, (ds, dv) = jvp(lambda t: _members(t, toks), (theta,), (step,))
    total = torch_ops.route(ds, dv, k, normalize=False, index=index)             # sum_e ds_e dv_e
    diagonal = torch_ops.route(ds * ds, (dv * dv).sum(-1), k, normalize=False, index=index).sum(-1)
    return (total * total).sum((-2, -1)) - diagonal, diagonal


def _rho(cfg, seeds, start):
    """rho_0 as a ratio of expectations (not a mean of per-seed ratios) and its delta-method standard error; ``start``
    seeds the run (distinct runs take distinct starts, so they are independent)."""
    gen = torch.Generator().manual_seed(start)
    batch = max(1, 2_000_000 // (cfg["N"] * cfg["D"] * cfg["F"] * cfg["P"]))
    draws = [_batch(cfg, min(batch, seeds - done), gen) for done in range(0, seeds, batch)]
    cross, diagonal = (torch.cat(column) for column in zip(*draws))
    ratio = cross.sum() / diagonal.sum()
    error = (cross - ratio * diagonal).std() * math.sqrt(seeds) / diagonal.sum()
    return (ratio / (cfg["k"] - 1)).item(), (error / (cfg["k"] - 1)).item()


def _calibration(null_cfg, seeds, start, tests, replicates=20):
    """The factor on `_rho`'s standard error at an operating point, from replicates of its exact null (rho_0 = 0 at
    every size): the z-scores' root mean square at its upper 95% bound (heavy-tailed draws make the delta method
    understate it; Gaussian z assumed), at least 1. Their mean is within its band of 0 (``tests`` bands in the
    caller): the ratio has no bias."""
    z = np.array([mean / error for mean, error in (_rho(null_cfg, seeds, start + i) for i in range(replicates))])
    assert abs(z.mean()) < bands.mean(z, tests), z
    return max(1.0, math.sqrt((z * z).sum() / stats.chi2.ppf(0.05, replicates)))


def _model(D, V, P, k, kappa, F_, frozen_E=False, sig=None, rates=None):
    """`k / kappa` members; unit-scale init (P78's: stream 1, input weights D^-1/2, outputs F^-1/2, readout D^-1/2)
    unless ``sig``; unit steps unless ``rates`` (per-group step multipliers)."""
    sig = sig or dict(E=1.0, R=D ** -0.5, G=D ** -0.5, U=D ** -0.5, B=F_ ** -0.5, W=D ** -0.5)
    rates = {**dict.fromkeys(GROUPS, 1.0), **(rates or {}), **({"E": 0.0} if frozen_E else {})}
    return dict(D=D, V=V, P=P, k=k, N=round(k / kappa), F=F_, sig=sig, rates=rates)


def _s7_cfg(k, frozen_E=False):
    """P78 section 7: D = P = F = 1, V = 2, kappa = 1, every variance 1."""
    return _model(1, 2, 1, k, 1.0, 1, frozen_E, sig=dict.fromkeys(GROUPS, 1.0))


def _r_star(step=1e-3, radius=9.0):
    """r* = A / B of P78 (56): A = E_x (E[C | x])^2, B = E (O^2 + C^2), by a trapezoid rule on the Gaussian density
    (nodes on the kinks at 0). The (u, b) expectations are exact (O and C are polynomials in |u|, |b|, half-normal
    moments) and r, g enter separately, so per x there are two 1-D integrals, over r and over g."""
    h = HALF_NORMAL
    grid = np.arange(-radius, radius + step / 2, step)
    density = np.exp(-grid ** 2 / 2) / math.sqrt(2 * math.pi) * step
    r = grid[:, None]
    g = grid[None, :]
    numerator = total_both = 0.0
    for x, wx in zip(grid, density):
        gate = expit(g * x)
        psi, dpsi = g * x * gate, gate * (1 + g * x * (1 - gate))
        s = psi + g * x * dpsi                                               # q = b u s
        sgn = np.sign(x * psi)
        alpha, beta = np.abs(x * psi), x * x * np.abs(dpsi)                  # A = alpha (|u| + |b|) + beta |b u|
        sq_A = alpha ** 2 * (2 + 2 * h ** 2) + 4 * alpha * beta * h + beta ** 2
        gw = density[None, :]
        e_A = (gw * (2 * alpha * h + beta * h ** 2)).sum()
        e_sgn_s = (gw * sgn * s).sum() * h ** 2
        e_sq = (gw * (sq_A + s ** 2)).sum()
        e_cross = (gw * sgn * s * (2 * alpha * h + beta)).sum()
        dphi = expit(r * x) / (2 * np.sqrt(np.logaddexp(0, r * x)))
        rw = density[:, None]
        e_C = (rw * dphi * (r * e_A + abs(x) * e_sgn_s)).sum()
        both = (rw * dphi ** 2 * ((x ** 2 + r ** 2) * e_sq + 4 * r * abs(x) * e_cross)).sum()
        numerator += wx * e_C ** 2
        total_both += wx * both
    return float(numerator / total_both)


@pytest.mark.slow
def test_r_star_is_positive_and_the_count_grows_faster_than_sqrt_k():
    """P78 section 7 (D = P = F = 1, V = 2, kappa = 1, a trained stream): rho_0(k) -> r* = A / B > 0 (57), so the count
    1 + rho_0 (k - 1) grows as k, faster than sqrt(k): count(4k) > 2 count(k) beyond 3 calibrated standard errors from
    k = 128 to 2048 (calibrated on the frozen stream: rho_0 = 0 exactly at D = P = 1, P117 (68)). No finite-k
    tolerance: P78 (60)'s bound is vacuous at every k run here (delta_d >= B to k ~ 6000; below r* only past k ~ 1.6e5),
    and the approach is k^-1/2 only from k ~ 512 (findings 2026-11-16, `experiments/routed_rstar.py`)."""
    r_star = _r_star()
    assert abs(r_star - _r_star(step=2e-3, radius=12.0)) < 1e-7, r_star        # step and radius converged
    assert abs(r_star - 0.0214773) < 1e-6, r_star     # Monte Carlo of (56): 0.021442 +- 0.000077 (routed_rstar mc)
    ks, seeds = (128, 512, 2048), 4000
    count = {}
    for k in ks:
        factor = _calibration(_s7_cfg(k, frozen_E=True), seeds, start=10_000 * k, tests=len(ks))
        mean, error = _rho(_s7_cfg(k), seeds, start=k)
        count[k] = 1 + mean * (k - 1), factor * error * (k - 1)
    for small, large in zip(ks, ks[1:]):
        (low, low_error), (high, high_error) = count[small], count[large]
        assert high - 2 * low > 3 * math.hypot(high_error, 2 * low_error), count


@pytest.mark.slow
def test_rho_is_positive_with_a_trained_stream_and_not_distinguishable_from_zero_frozen():
    """P78 section 6 / 8 (D = 2, P = V = 4, F = 2, kappa = 1/2, k = 64): rho_0 > 0 when the stream is trained (it feeds
    scores and values), indistinguishable from 0 when it is frozen (count -> 1 + C, |C| small). Standard errors
    calibrated on the exact null of P78 (19) (P = 1, V = 2, a frozen stream: rho_0 = 0 at every size) at the same width,
    members and seeds."""
    k, seeds = 64, 1500
    tests = 2      # the calibration's mean band and the frozen stream's
    factor = _calibration(_model(2, 2, 1, k, 0.5, 2, frozen_E=True), seeds, start=1000, tests=tests)
    trained, trained_error = _rho(_model(2, 4, 4, k, 0.5, 2), seeds, start=1)
    frozen, frozen_error = _rho(_model(2, 4, 4, k, 0.5, 2, frozen_E=True), seeds, start=2)
    assert trained > 5 * factor * trained_error, (trained, trained_error, factor)
    assert abs(frozen) < bands.z(tests) * factor * frozen_error, (frozen, frozen_error, factor)
    assert frozen < trained / 5, (frozen, trained)


def _gauss(f):
    return integrate.quad(lambda q: f(q) * stats.norm.pdf(q), -40, 40, limit=400)[0]


def _plateau(V, k, N, gamma, b, samples=2_000_000, batch=200_000):
    """P117 Theorem 4A (eq. 18-23), P = 1, frozen stream, F / D = gamma, rates r_0 / D, 1 / D, 1 / D, b / F (router, G,
    U, B): rho -> K / (K + J) T_V. K, J by quadrature, T_V by Monte Carlo over the top-k scores, the value signs and
    the softmax residual."""
    def silu(q):
        return q * expit(q)

    def dsilu(q):
        return expit(q) * (1 + q * (1 - expit(q)))
    q_a = _gauss(lambda q: silu(q) ** 2)                                    # (18) at sigma = 1, a_G = a_U = 1
    l1 = HALF_NORMAL * _gauss(lambda q: abs(dsilu(q))) + 1 / math.sqrt(2 * math.pi)
    l2 = _gauss(lambda q: dsilu(q) ** 2) + q_a + 2 * HALF_NORMAL * _gauss(lambda q: abs(dsilu(q) * silu(q)))
    a = 1 / math.pi                                                         # A = E|psi(q) u| = sigma^2 / pi
    big_k = ((b * a) ** 2 + 2 * b * a * math.sqrt(gamma) * HALF_NORMAL ** 3 * l1
             + gamma * HALF_NORMAL ** 4 * l1 ** 2)
    big_j = HALF_NORMAL ** 2 * l2
    gen = torch.Generator().manual_seed(0)
    numerators, denominators = [], []
    for _ in range(samples // batch):
        scores, _ = torch.randn(batch, N, generator=gen, dtype=DTYPE).topk(k, dim=1)
        s, d = _phi(scores), torch.sigmoid(scores) / (2 * _phi(scores))
        z = torch.randn(batch, k, V, generator=gen, dtype=DTYPE) * math.sqrt(q_a)
        logits = torch.randn(batch, V, generator=gen, dtype=DTYPE) + (s[..., None] * z).sum(1)
        residual = torch.softmax(logits, -1) - F.one_hot(torch.zeros(batch, dtype=torch.long), V)
        sign = torch.sign((z * residual[:, None, :]).sum(-1))
        numerators.append((d * sign).sum(1) ** 2 - (d * sign).pow(2).sum(1))
        denominators.append((d * d).sum(1))
    num, den = torch.cat(numerators), torch.cat(denominators)
    ratio = num.sum() / den.sum()
    error = (num - ratio * den).std() * math.sqrt(len(num)) / den.sum()
    share = big_k / (big_k + big_j)
    return share * (ratio / (k - 1)).item(), share * (error / (k - 1)).item()


@functools.cache
def _engine_rules():
    """The engine's Adam rules (effective init and lr, by group) on the simulated block with a frozen stream: axes D
    (stream) and F (expert hidden) apart."""
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", D=1), g.dim("ff", F=1)
    experts, topk = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    x = g.linear(g.input("tokens", vocab), d, "E")
    scores = g.act(g.linear(x, experts, "R"), "sqrt_softplus", "scores")
    gate = g.act(g.grouped(x, experts, ff, "G"), "silu", "gate")
    y = g.grouped(g.mul(gate, g.grouped(x, experts, ff, "U"), "glu"), experts, d, "B")
    g.loss(g.linear(g.add(x, g.route(scores, y, experts, topk, "routed", normalize=False), "res"), vocab, "W"))
    g.freeze("E")
    rules = parameterize(derive_for(g, ADAM), ADAM)
    return {name: (rules[name].init_std + rules[name].multiplier,
                   None if rules[name].lr is None else rules[name].lr + rules[name].multiplier) for name in GROUPS}


def _block(D, F_, V, rule):
    """P = 1, k = 2 of N = 4, a frozen stream; init and (``rule`` "mup") per-group rates the engine's, else unit steps.
    The readout's init is P117's N(0, 1 / D) (the engine's D^-1 sends the logits to 0, outside Theorem 4A)."""
    sizes = dict(D=D, F=F_)
    rules = _engine_rules()
    sig = {name: rules[name][0].value(sizes) for name in GROUPS} | dict(W=D ** -0.5)
    rates = {name: rules[name][1].value(sizes) for name in ("R", "G", "U", "B")} if rule == "mup" else None
    return _model(D, V, 1, 2, 0.5, F_, frozen_E=True, sig=sig, rates=rates)


def _limit(cfg):
    """`_plateau` at ``cfg``'s sizes and rates: B's step b = lambda_B F / (lambda_G D) in P117 (17)'s units."""
    rates = cfg["rates"]
    assert rates["G"] == rates["U"], rates                      # (17) with a_G = a_U
    gamma = cfg["F"] / cfg["D"]
    return _plateau(cfg["V"], cfg["k"], cfg["N"], gamma, rates["B"] * cfg["F"] / (rates["G"] * cfg["D"]))


@pytest.mark.slow
def test_mup_rates_keep_rho_where_equal_steps_lose_it():
    """P117 Theorem 4A (P = 1, frozen stream, V = 8, k = 2), one sign step (Adam's first as eps -> 0) at the engine's
    Adam rates (`_engine_rules`; W's rate does not enter X, P117 Thm 2; the readout's init is the theorem's, `_block`)
    and at equal steps: rho_0 -> K / (K + J) T_V as D, F -> inf at F / D = gamma (`_limit`).
    - Compared with the limit (calibrated bands; finite F is an approximation with no derived bound on its
      bias, so only gross errors such as the wrong rates, a factor 2.3 at gamma = 1/4, are caught): the engine's rates
      at F = D / 4, D = 32 and 128 (the theorem's own limit); equal steps at F = 8, D = 32 and 128, whose fixed-F limit
      c(F) / D, c(F) = F c_1 + O(1) (P106) the theorem's small-gamma form carries (P117 (55)).
    - Not compared: the engine's rates at fixed F = 8, D = 128, whose fixed-F level is not derived (no P106 analogue).
    - Equal steps fall from D = 32 to 128 at fixed F; there the engine's rates stay above them, the check that
      separates the two rate choices without the limit (B's common sign term is O(1) under them, O(F / D) equal).
    Standard errors calibrated on V = 2 (T_2 = 0, P117 (24)) at a tenth of the seeds (smaller samples skew more:
    assumed conservative)."""
    runs = (((32, 8, "mup"), 80000, True), ((32, 8, "equal"), 80000, True), ((128, 32, "mup"), 20000, True),
            ((128, 8, "mup"), 40000, False), ((128, 8, "equal"), 40000, True))
    tests = len(runs) + sum(flag for *_, flag in runs) + 2     # calibrations, limit comparisons, the two orderings
    rho = {}
    for start, ((D, F_, rule), seeds, compared) in enumerate(runs, 1):
        factor = _calibration(_block(D, F_, 2, rule), seeds // 10, start=1000 * start, tests=tests)
        value, error = _rho(_block(D, F_, 8, rule), seeds, start=start)
        rho[D, F_, rule] = value, factor * error
        if compared:
            target, target_error = _limit(_block(D, F_, 8, rule))
            band = bands.z(tests) * math.hypot(factor * error, target_error)
            assert abs(value - target) < band, (D, F_, rule, value, target)
    (equal_32, e32), (equal_128, e128) = rho[32, 8, "equal"], rho[128, 8, "equal"]
    mup_128, m128 = rho[128, 8, "mup"]
    assert equal_32 - equal_128 > bands.z(tests) * math.hypot(e32, e128), rho
    assert mup_128 - equal_128 > bands.z(tests) * math.hypot(m128, e128), rho
