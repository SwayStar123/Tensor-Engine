"""Area PreNormLimit, round 6 (tensor_engine/claims/prenorm_limit.py): depth alpha in [1/2, 1) and epsilon = 0 in training.

Numerical validation (float64, CPU) of what the new Lean theorems state, on the executed pre-norm network of
`tests/test_claims_prenorm_limit.py` (unit gauge, x_(l+1) = x_l + c W_l act(a_l)/sqrt(n), a_l = gamma x_l/sqrt(ms(x_l) + eps)):
  * `prenorm_init_depth_theta`: the limit recursion's increment over the whole depth is Theta(L^(1-2 alpha)) (the stated
    constants bound it; relu is exact at eps = 0); alpha = 1/2: constant in L; alpha > 1/2: q_L -> s0^2; and the executed
    stream's mean square follows it;
  * `prenorm_t_steps_eps0`: at eps = 0 the executed norm's output has mean square exactly gamma^2 at every block and every
    SGD step, the norm moments stay above a positive level along training (the hypothesis HPOS, here checked on small runs),
    and the eps = 0 run is the limit eps -> 0 of the eps > 0 runs;
  * `prenorm_depth_incoherence`: the exact split Delta_j = Delta_0 + c sum P_l + sum own_l of one SGD step, the theorem's bound
    (deterministic: it must hold for the measured kappa and D), and the measured incoherence factor kappa =
    ||sum P_l||^2 / sum ||P_l||^2, which is 1-1.5 at every alpha in {1/2, 3/4, 1} and every depth (orthogonal propagated
    changes), not the coherent L.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from .test_claims_prenorm_limit import ACT, _dact, _dl, _Fsq, _norm, _params, _preq

pytestmark = pytest.mark.on_change("tensor_engine/claims/prenorm_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

N_TEST = 128
DEPTH_ALPHAS = (0.5, 0.75, 1.0)


def _exp(x):
    return math.exp(x) if x < 700 else float("inf")


def test_claims_registered():
    from tensor_engine.claims import prenorm_limit
    names = {c.name for c in prenorm_limit.CLAIMS}
    assert {"prenorm_init_depth_theta", "prenorm_t_steps_eps0", "prenorm_depth_incoherence"} <= names
    for c in prenorm_limit.CLAIMS:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name


# ----- the forward depth exponent --------------------------------------------------------------------------------------

def _relu_F(q):
    return 0.5 * q


@pytest.mark.parametrize("eps", [0.0, 0.7])
def test_increment_is_theta_L_to_the_one_minus_two_alpha(eps):
    """Constants of `prenorm_init_depth_theta` (1) for relu (C = C' = 1/2): c0^2 C' g^2 s0^2/(s0^2+eps) L^e <= q_L - s0^2 <=
    c0^2 C g^2 L^e, e = 1 - 2 alpha; exact at eps = 0 (4); constant at alpha = 1/2 (2); -> 0 for alpha > 1/2 (3)."""
    gamma, s0, c0 = 1.3, 0.9, 0.8

    def q(L, alpha):
        c = c0 * L ** -alpha
        x = s0 ** 2
        for _ in range(L):
            x = x + c ** 2 * _relu_F(gamma ** 2 * x / (x + eps)) if x + eps > 0 else x
        return x

    lo = c0 ** 2 * 0.5 * gamma ** 2 * s0 ** 2 / (s0 ** 2 + eps)
    hi = c0 ** 2 * 0.5 * gamma ** 2
    for alpha in (0.5, 0.75, 1.0, 0.3):
        for L in (1, 2, 5, 17, 64, 256):
            inc = q(L, alpha) - s0 ** 2
            e = L ** (1 - 2 * alpha)
            assert lo * e - 1e-12 <= inc <= hi * e + 1e-12, (alpha, L, inc)
            if eps == 0.0:
                assert abs(inc - c0 ** 2 * gamma ** 2 / 2 * e) <= 1e-12 * max(1.0, e), (alpha, L)
    inc_half = [q(L, 0.5) - s0 ** 2 for L in (4, 16, 64, 256)]
    assert max(inc_half) - min(inc_half) <= 0.15 * max(inc_half)          # alpha = 1/2: O(1), no growth with L
    assert q(4096, 0.75) - s0 ** 2 < 0.2 * (q(16, 0.75) - s0 ** 2)         # alpha > 1/2: the increment fades
    slope = np.polyfit(np.log([16, 64, 256]), np.log([q(L, 0.75) - s0 ** 2 for L in (16, 64, 256)]), 1)[0]
    assert abs(slope - (1 - 2 * 0.75)) < 0.02


@pytest.fixture(scope="module")
def depth_stream_errors():
    """Advance each alpha's stream on the same initial vector and layer weights at each depth."""
    n, gamma, s0, c0 = 3000, 1.0, 1.0, 1.0
    rng = np.random.default_rng(3)
    errors = {alpha: [] for alpha in DEPTH_ALPHAS}
    for L in (4, 16, 64):
        scales = {alpha: c0 * L ** -alpha for alpha in DEPTH_ALPHAS}
        u = s0 * rng.standard_normal(n)
        streams = dict.fromkeys(DEPTH_ALPHAS, u)
        for _ in range(L):
            w = rng.standard_normal((n, n))
            for alpha, x in streams.items():
                a = gamma * x / math.sqrt(np.mean(x ** 2))
                streams[alpha] = x + scales[alpha] * (w @ np.maximum(a, 0.0)) / math.sqrt(n)
            del w
        for alpha, x in streams.items():
            pred = s0 ** 2 + c0 ** 2 * gamma ** 2 / 2 * L ** (1 - 2 * alpha)
            errors[alpha].append(abs(np.mean(x ** 2) / pred - 1))
    return errors


@pytest.mark.parametrize("alpha", DEPTH_ALPHAS)
def test_executed_stream_follows_the_depth_exponent(alpha, depth_stream_errors):
    """At eps = 0 with ReLU, ms(x_L) is close to the limit s0^2 + c0^2 gamma^2 L^(1-2 alpha)/2."""
    errs = depth_stream_errors[alpha]
    assert max(errs) < 0.12, errs


# ----- epsilon = 0 in training ---------------------------------------------------------------------------------------------

def _run_states(P, u, v, W, n):
    """Per step t: the stream states xs[t][l], the branch inputs, the executed outputs (as `_executed_run`)."""
    L, T, c, eu, eW, ev, g, eps = P["L"], P["T"], P["c"], P["eu"], P["eW"], P["ev"], P["gamma"], P["eps"]
    u, v, W = u.copy(), v.copy(), [w.copy() for w in W]
    xs_hist, outs = [], []
    for t in range(T + 1):
        xs, aa = [u], []
        for l in range(L):
            a = _norm(P, xs[-1])
            aa.append(a)
            xs.append(xs[-1] + c * (W[l] @ ACT(a)) / math.sqrt(n))
        f = v @ xs[-1] / n
        xs_hist.append((xs, aa))
        outs.append(f)
        if t == T:
            break
        d = [None] * (L + 1)
        d[L] = _dl(f) * v
        for l in reversed(range(L)):
            w = c * _dact(aa[l]) * (W[l].T @ d[l + 1]) / math.sqrt(n)
            r = math.sqrt(np.mean(xs[l] ** 2) + eps)
            d[l] = d[l + 1] + g * w / r - xs[l] * g * (w @ xs[l]) / (n * r ** 3)
        W = [W[l] - eW * c * np.outer(d[l + 1], ACT(aa[l])) / math.sqrt(n) for l in range(L)]
        u = u - eu * d[0]
        v = v - ev * _dl(f) * xs[L]
    return xs_hist, outs


def test_eps0_norm_output_exact_and_moments_stay_positive():
    """`prenorm_t_steps_eps0` (4), (5) and the hypothesis HPOS: at eps = 0 the executed norm output has mean square gamma^2
    EXACTLY at every (t, l); the norm moments ms(x_l^t) stay above s0^2/2 = delta along training (the hypothesis, checked on
    small runs, not proved); the eps = 0 run is the eps -> 0 limit of the eps > 0 runs (here eps = 1e-12)."""
    n, L, T, gamma, s0 = 200, 6, 3, 1.4, 2.0
    c0, eta0, alpha = 0.9, 0.7, 0.75
    rng = np.random.default_rng(11)
    u, v = s0 * rng.standard_normal(n), rng.standard_normal(n)
    W = [rng.standard_normal((n, n)) for _ in range(L)]
    c = c0 * L ** -alpha
    runs = {}
    for eps in (0.0, 1e-12):
        P = _params(L, T, c, eta0, eta0 * L ** (2 * alpha - 1), eta0, gamma=gamma, eps=eps)
        runs[eps] = _run_states(P, u, v, W, n)
    xs_hist, outs = runs[0.0]
    delta = np.mean(u ** 2) / 2
    for t in range(T + 1):
        xs, aa = xs_hist[t]
        for l in range(L):
            assert abs(np.mean(aa[l] ** 2) - gamma ** 2) < 1e-12
            assert np.mean(xs[l] ** 2) > delta                              # HPOS at (t, l)
    assert np.allclose(outs, runs[1e-12][1], rtol=1e-9, atol=1e-12)
    xs0, xs1 = runs[0.0][0], runs[1e-12][0]
    assert np.allclose(xs0[T][0][L], xs1[T][0][L], rtol=1e-9, atol=1e-11)


# ----- the incoherence factor ----------------------------------------------------------------------------------------------

def _step_decomposition(n, L, alpha, seed, c0=0.3, eta0=0.5, gamma=1.0, eps=0.5, s0=1.0):
    """One SGD step of the unit-gauge network; returns Delta_L, the propagated parts P_l = W_l (z1 - z0)/sqrt(n) (z the
    branch inputs of the stepped / base stream), the own updates, the backward signals delta_k and the incoherence factor."""
    c = c0 * L ** -alpha
    P = _params(L, 1, c, eta0, eta0 * L ** (2 * alpha - 1), eta0, gamma=gamma, eps=eps)
    rng = np.random.default_rng(seed)
    u, v = s0 * rng.standard_normal(n), rng.standard_normal(n)
    W = [rng.standard_normal((n, n)) for _ in range(L)]
    hist, outs = _run_states(P, u, v, W, n)
    (xs0, aa0), (xs1, aa1) = hist
    # the backward signals at the base weights (delta_(L-k) is netDk k) and the stepped network's own updates
    d = [None] * (L + 1)
    d[L] = _dl(outs[0]) * v
    for l in reversed(range(L)):
        w = c * _dact(aa0[l]) * (W[l].T @ d[l + 1]) / math.sqrt(n)
        r = math.sqrt(np.mean(xs0[l] ** 2) + eps)
        d[l] = d[l + 1] + gamma * w / r - xs0[l] * gamma * (w @ xs0[l]) / (n * r ** 3)
    prop, own = [], []
    for l in range(L):
        z0, z1 = ACT(aa0[l]), ACT(aa1[l])
        prop.append(W[l] @ (z1 - z0) / math.sqrt(n))
        ip = float(np.mean(z0 * z1))
        own.append(-c * (P["eW"] * c * ip) * d[l + 1])
    nrm = lambda z: float(np.sqrt(np.mean(z ** 2)))    # noqa: E731
    delta = xs1[L] - xs0[L]
    d0 = xs1[0] - xs0[0]
    assert np.allclose(delta, d0 + c * sum(prop) + sum(own), atol=1e-9, rtol=1e-9)          # `delta_eq`
    kappas = []
    for j in range(1, L + 1):
        diag = sum(nrm(p) ** 2 for p in prop[:j])
        kappas.append(nrm(sum(prop[:j])) ** 2 / diag)
    return dict(c=c, P=P, delta=delta, kappa=max(kappas), D=max(nrm(x) for x in d), eps=eps, gamma=gamma,
                eta_u=P["eu"], eta_W=P["eW"], n=n)


@pytest.mark.parametrize("alpha", [0.5, 0.75, 1.0])
def test_incoherence_bound_holds_and_kappa_is_order_one(alpha):
    """`oneStep_incoherent` is deterministic: with the measured kappa and D the bound holds. The measured kappa is order one
    (orthogonal propagated changes) at every depth, so the ray bound of `oneStep_incoherent_ray` with kappa0 = max kappa /
    L^(2 alpha - 1) is a bound uniform in L when kappa0 does not grow; for alpha = 1 kappa = L is the free coherent choice."""
    A, K = 1.0, 2 * 1.0 / math.sqrt(0.5)             # tanh: 1-Lipschitz, |act'| <= 1, |l'| <= 1; gamma = 1, eps = 0.5
    kappas, changes = [], []
    for L in (4, 8, 16, 32):
        rows = [_step_decomposition(N_TEST, L, alpha, seed) for seed in range(2)]
        for r in rows:
            c, kap, D = r["c"], r["kappa"], r["D"]
            lhs = float(np.mean(r["delta"] ** 2))
            kown = abs(c) * (abs(r["eta_W"]) * abs(c)) * (A * A * r["gamma"] ** 2) * D
            bound = 2 * (abs(r["eta_u"]) * D + L * kown) ** 2 * _exp(L * (128 * c ** 2 * kap * A ** 2 * K ** 2))
            assert lhs <= bound
            # the trivial coherent reading kappa = L also bounds it (`hinc_trivial`)
            bound_L = 2 * (abs(r["eta_u"]) * D + L * kown) ** 2 * _exp(L * (128 * c ** 2 * L * A ** 2 * K ** 2))
            assert lhs <= bound_L and kap <= L + 1e-9
            kappas.append((L, kap))
            changes.append(lhs)
    for L, kap in kappas:
        assert kap < 2.5, (alpha, L, kap)                                  # nowhere near the coherent kappa = L
    assert max(changes) < 6 * min(changes)                                 # the measured change is O(1) in L


def test_ray_bound_is_depth_free_given_kappa0():
    """`oneStep_incoherent_ray`: with kappa <= kappa0 L^(2 alpha - 1) the exponent is 128 kappa0 c0^2 A^2 K^2 whatever L is."""
    c0, A, K = 0.3, 1.0, 2.0 / math.sqrt(0.5)
    for alpha in (0.5, 0.75, 1.0):
        for L in (2, 8, 64, 1024):
            c = c0 * L ** -alpha
            kappa0 = 1.5
            kappa = kappa0 * L ** (2 * alpha - 1)
            assert abs(L * 128 * c ** 2 * kappa * A ** 2 * K ** 2 - 128 * kappa0 * c0 ** 2 * A ** 2 * K ** 2) < 1e-9
