"""Area StableDegree (tensor_engine/claims/stable_degree.py): test functions of degree p > 1 in the stable theorems.

Convention (`Limits.PseudoLipschitz f L p`): |f(u) - f(v)| <= L (1 + |u| + |v|)^p |u - v|, growth |u|^(p+1). So ms(h)
and the feature change ms(h_t - h_0) are degree 1 (round 3); degree 2 starts at cubic growth and the fourth moments
(1/n) sum h_i^4 are degree 3.
  * the Lean objects transcribe the code: `clip` is `torch.clamp`, `tailPow q R` the empirical tail
    (1/n) sum |G_i|^q 1{|G_i|^q > R}, and the deterministic estimates of `degree_transfer` hold on random arrays
    (the clip is 1-Lipschitz, `tail_bound`, the bound `avg_diff_le_tail`, the Cauchy-Schwarz step `avg_norm_sq_le`);
  * the exponent convention (degree 1 contains u^2, the fourth power needs degree 3) is measured;
  * why uniform integrability cannot be weakened (`degree_transfer`): a single spike moves ms to 0 and the fourth
    moment by Theta(1);
  * the network of `adam_net_avg_degree` is the engine's muP Adam network in another gauge (same rules as
    tests/test_claims_adam_limit.py), and its degree-2 / degree-3 averages (the fourth moment of h2_t and of the
    feature changes h2_t - h2_0, h1_t - h1_0) converge with the width to the limit rows' expectation, with the
    higher empirical moments (6th, 8th) bounded and the empirical tails small uniformly in the width: the
    uniform integrability hypothesis, observed.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.claims import (ADAM_LOSS_SCALAR_BOUND, ADAM_NET_AVG_DEGREE, ADAM_NET_AVG_DEGREE_FREE, DEGREE_TRANSFER, DEGREE_UPGRADE, MLP_T_STEPS_DEGREE,
                                  STABLE_MASTER_DEGREE, TAILUI_ALGEBRA)

from tensor_engine.model_zoo.models import mlp
from .test_claims_adam_limit import _prog, _run_exec, _steps, T
from .tp_helpers import _limit_m

CLAIMS = (DEGREE_TRANSFER, DEGREE_UPGRADE, STABLE_MASTER_DEGREE, MLP_T_STEPS_DEGREE, ADAM_NET_AVG_DEGREE,
          ADAM_NET_AVG_DEGREE_FREE, ADAM_LOSS_SCALAR_BOUND, TAILUI_ALGEBRA)


def test_tailui_algebra_deterministic_bounds():
    """The pointwise domination used by `tailui_algebra` holds for bounded products and finite sums."""
    rng = np.random.default_rng(41)
    h = rng.standard_normal((97, 4))
    a = -2.3
    product = a * h
    np.testing.assert_allclose(np.abs(product).max(axis=1), 2.3 * np.abs(h).max(axis=1))

    ca, cb = 1.7, 0.8
    direction_a = rng.uniform(-1, 1, h.shape)
    direction_b = rng.uniform(-1, 1, h.shape)
    scale = 1 + np.abs(h).max(axis=1, keepdims=True)
    left = ca * scale * direction_a
    right = cb * scale * direction_b
    assert np.all(np.abs(left + right).max(axis=1) <= (ca + cb + 1) * scale[:, 0])


def test_claims_have_no_exponent_reading():
    for claim in CLAIMS:
        assert claim.terms == () and claim.lean_scaling is None


def _clip(R, u):
    """`Programs.StableDeg.clip`: max (-R) (min R u_c) coordinatewise."""
    return np.maximum(-R, np.minimum(R, u))


def _tail(q, R, G):
    """`Programs.StableDeg.tailPow q R G`: (1/n) sum_i |G_i|^q 1{|G_i|^q > R}, sup norm of the row."""
    nrm = np.abs(G).max(axis=1) ** q
    return float(np.where(R < nrm, nrm, 0.0).sum() / len(G))


def test_clip_is_torch_clamp_and_lipschitz():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((1000, 3)) * 4
    v = u + rng.standard_normal((1000, 3)) * 0.3
    assert np.allclose(_clip(2.5, u), torch.clamp(torch.tensor(u), -2.5, 2.5).numpy())
    d_clip = np.abs(_clip(2.5, u) - _clip(2.5, v)).max(axis=1)
    assert np.all(d_clip <= np.abs(u - v).max(axis=1) + 1e-15)               # 1-Lipschitz in the sup norm
    R = 2.5                                                                   # the identity inside the ball
    inside = np.abs(u).max(axis=1) <= R
    assert np.array_equal(_clip(R, u)[inside], u[inside])


@pytest.mark.parametrize("p", [1, 2, 3])
def test_tail_bound_and_clipped_lipschitz(p):
    """`tail_bound`: |f u - f (clip_R u)| <= |L| 3^p |u|^(p+1) 1{|u| > R} (R >= 1), and f o clip_R is Lipschitz with
    constant |L| (1 + 2R)^p, for f(u) = |u_0|^(p+1) (pseudo-Lipschitz of degree p with L = p + 1)."""
    rng = np.random.default_rng(1)
    L = p + 1.0
    f = lambda u: np.abs(u[:, 0]) ** (p + 1) + 0.3 * u[:, 1]
    L_eff = L + 0.3                                                            # the linear part adds 0.3 to L
    for R in (1.0, 1.7, 4.0):
        u = rng.standard_normal((20000, 2)) * rng.choice([0.5, 2.0, 6.0], size=(20000, 1))
        nrm = np.abs(u).max(axis=1)
        lhs = np.abs(f(u) - f(_clip(R, u)))
        rhs = np.where(R < nrm, L_eff * 3.0 ** p * nrm ** (p + 1), 0.0)
        assert np.all(lhs <= rhs + 1e-9), (p, R)
        v = u + rng.standard_normal(u.shape) * 0.2
        lip = np.abs(f(_clip(R, u)) - f(_clip(R, v))) / np.maximum(np.abs(u - v).max(axis=1), 1e-300)
        assert lip.max() <= L_eff * (1 + 2 * R) ** p + 1e-9


@pytest.mark.parametrize("p", [1, 2, 3])
def test_degree_transfer_estimate(p):
    """`avg_diff_le_tail` and `avg_norm_sq_le` on random arrays (the deterministic core of `degree_transfer`)."""
    rng = np.random.default_rng(2 + p)
    n, k, L = 400, 2, p + 1.0 + 0.3
    f = lambda G: np.abs(G[:, 0]) ** (p + 1) + 0.3 * G[:, 1]
    for trial in range(40):
        g = rng.standard_t(df=4, size=(n, k))
        g2 = g + rng.standard_normal((n, k)) * 10 ** rng.uniform(-3, 0)
        s1 = np.abs(g - g2).max(axis=1).sum() / n
        delta = sum(np.mean((g[:, s] - g2[:, s]) ** 2) for s in range(k))
        assert s1 ** 2 <= delta + 1e-15                                       # Cauchy-Schwarz step
        q = p + 1
        for R in (1.0, 2.0, 5.0):
            lhs = abs(f(g2).mean() - f(g).mean())
            rhs = L * (1 + 2 * R) ** p * s1 + L * 3.0 ** p * (_tail(q, R ** q, g) + _tail(q, R ** q, g2))
            assert lhs <= rhs + 1e-9, (p, trial, R)


def test_exponent_convention():
    """Degree 1 contains u^2 (so ms and inner products), the fourth power needs degree 3 (growth |u|^(p+1))."""
    rng = np.random.default_rng(5)
    u = rng.uniform(-1, 1, 400_000) * 10 ** rng.uniform(0, 4, 400_000)
    v = u + rng.standard_normal(u.shape) * 10 ** rng.uniform(-3, 2, u.shape)

    def sup_ratio(f, p):
        return np.max(np.abs(f(u) - f(v)) / ((1 + np.abs(u) + np.abs(v)) ** p * np.abs(u - v)))
    assert sup_ratio(lambda x: x ** 2, 1) <= 1.0 + 1e-9
    assert sup_ratio(lambda x: x ** 4, 3) <= 4.0 + 1e-9
    assert sup_ratio(lambda x: x ** 4, 2) > 1e3                               # not degree 2
    assert sup_ratio(lambda x: x ** 4, 1) > 1e6                               # nor degree 1


def test_uniform_integrability_cannot_be_dropped():
    """`degree_transfer`: mean-square closeness controls no higher moment. A spike of size n^(1/(p+1)) in one row
    moves ms by n^(2/(p+1) - 1) -> 0 (p >= 2) and (1/n) sum |G_i|^(p+1) by 1: the degree-p average of |u|^(p+1)
    does not transfer, while the degree-1 average ms does."""
    p = 3
    d_ms_list = []
    for n in (10 ** 3, 10 ** 5, 10 ** 7):
        G = np.zeros((n, 1))
        G2 = G.copy()
        G2[0, 0] = n ** (1.0 / (p + 1))                                       # one spiked row
        d_ms = float(np.mean((G2 - G) ** 2))                                  # ms(G' - G)
        d_p = float(np.mean(np.abs(G2) ** (p + 1)) - np.mean(np.abs(G) ** (p + 1)))
        assert math.isclose(d_p, 1.0)
        assert d_ms == pytest.approx(n ** (2.0 / (p + 1) - 1), rel=1e-9)
        d_ms_list.append(d_ms)
    assert d_ms_list[0] > d_ms_list[1] > d_ms_list[2] and d_ms_list[2] < 5e-4


def test_engine_adam_rules_are_the_network():
    """The engine's muP Adam rules for mlp(depth=2) are the network of `adam_net_avg_degree` in another gauge
    (lr, eps exponents of tests/test_claims_adam_limit.py)."""
    rules = parameterize(derive_for(mlp(depth=2, act="tanh", biases=False), ADAM), ADAM)
    val = lambda mono, n: mono.value({"width": float(n)})
    n = 128
    for name, init, lr, eps in (("W_in", 0, 0, -1), ("W_h1", -0.5, -1, -1), ("W_out", -1, -1, 0)):
        r = rules[name]
        assert math.isclose(val(r.init_std, n), n ** init) and math.isclose(val(r.lr, n), n ** lr)
        assert math.isclose(val(r.eps, n), n ** eps)


def _moments(st):
    """(ms, 4th, 6th, 8th moment of h2_t, 4th moment of h2_t - h2_0, 4th moment of h1_t - h1_0) for t = 0..T."""
    out = {}
    for t in range(T + 1):
        h2, h1 = st[t]["h2"], st[t]["h1"]
        out[t] = np.array([np.mean(h2 ** 2), np.mean(h2 ** 4), np.mean(h2 ** 6), np.mean(h2 ** 8),
                           np.mean((h2 - st[0]["h2"]) ** 4), np.mean((h1 - st[0]["h1"]) ** 4)])
    return out


def test_degree_p_averages_of_the_trained_network_converge():
    """`adam_net_avg_degree`: fourth moments (degree 3) of h2_t and of the feature changes of the executed Adam network
    approach the limit rows' values with the width, with bounded higher moments and uniformly small empirical
    tails (the uniform integrability hypothesis, observed)."""
    _, _, z, m = _limit_m(_prog(), samples=3000, seed=0)
    lim_st = _steps([np.asarray(v) for v in z], m, np)
    lim = _moments(lim_st)
    widths = (128, 256, 512, 1024)
    mean, tails, tails1, high = {}, {}, {}, {}
    for n in widths:
        runs = []
        for seed in range(5):
            g, mm, _ = _run_exec(n, torch.Generator().manual_seed(7000 + seed + n))
            st = _steps([x.numpy() for x in g], [float(x) for x in mm], np)
            runs.append(_moments(st))
            if seed == 0:
                tails1[n] = max(_tail(4, 3.0 ** 4, (st[t]["h1"] - st[0]["h1"])[:, None]) for t in range(T + 1))
                tails[n] = max(_tail(4, 3.0 ** 4, st[t]["h2"][:, None]) for t in range(T + 1))
                high[n] = max(float(np.mean(st[t]["h2"] ** 8)) for t in range(T + 1))
        mean[n] = {t: np.mean([r[t] for r in runs], axis=0) for t in range(T + 1)}
    for col, name in ((0, "ms(h2_t)"), (1, "mean h2_t^4"), (4, "mean (h2_t - h2_0)^4"), (5, "mean (h1_t - h1_0)^4")):
        err = {n: max(abs(mean[n][t][col] - lim[t][col]) / (abs(lim[t][col]) + 0.02) for t in (1, 2)) for n in widths}
        assert err[widths[-1]] < err[widths[0]] + 0.02, (name, err)
        assert err[widths[-1]] < 0.15, (name, err)                              # relative to the limit's value
    assert lim[T][4] > 0.05                                                      # the feature change is Theta(1)
    # higher moments stay bounded (no growth with n) and the tails are small uniformly in n
    assert max(high.values()) < 4 * lim[T][3] + 5.0, high
    lim_tail = max(_tail(4, 3.0 ** 4, lim_st[t]["h2"][:, None]) for t in range(T + 1))
    assert max(tails.values()) < lim_tail + 0.05, (tails, lim_tail)
    # the first-layer drift h1_t - h1_0 is bounded (Adam's update is), so its tails vanish at every order
    assert max(tails1.values()) == 0.0, tails1


def test_loss_derivative_fixed_threshold_event_vanishes():
    """A Lipschitz loss derivative of outputs approaching a fixed limit eventually stays below one threshold."""
    limit = 0.7
    widths = np.array([16, 64, 256, 1024], dtype=float)
    output_errors = 2.0 / np.sqrt(widths)
    dl = lambda value: value - 3.0
    threshold = abs(dl(limit)) + 1.0
    exceedances = np.abs(dl(limit + output_errors)) > threshold
    assert exceedances.tolist() == [False, False, False, False]
    assert abs(dl(limit + output_errors[-1])) < threshold
