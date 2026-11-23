"""P_eff of a first sign step from declared inputs only (pure numpy): a unigram table p, batch B, sequence length S
and a declared target-dependence law. One function per matrix kind of the dense Llama: `collision` (matrices reading a
token-determined input: block 0's Q/K/V/w1/w3, and w2), `mixed` (any input Gram alpha C + rho 11' + chi K), `value`
(wv), `wo`, `head`, `embedding`. Each returns a `Reading(inv, h, secant)`: 1/P_eff, the meeting fan h = pi P_eff/2 - 1
and the secant slope of log(lr A) on fans 256 -> 2048 at lr ~ n^-1 (P300 (8)).

Law (P300 (8), Gaussian coordinates, cotangents independent of them):
    1/P_eff = mean over rows of E[d'S^2 d / d'S d] / (P <s>).
"exact" below is that expectation of the ratio (a 1-D Laplace quadrature); "roe" the ratio of expectations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

C0 = 2 / math.pi


# ----------------------------------------------------------------------------------------------------- the law
def action(n, inv, s=1.0):
    return math.sqrt(n * s * (1 + C0 * (n - 1) * inv))


def meeting(inv):
    return math.inf if inv <= 0 else 1 / (C0 * inv) - 1


def secant(inv, n0=256, n1=2048, lr_exponent=-1.0):
    return lr_exponent + math.log(action(n1, inv) / action(n0, inv)) / math.log(n1 / n0)


@dataclass(frozen=True)
class Reading:
    inv: float

    @property
    def p_eff(self):
        return math.inf if self.inv <= 0 else 1 / self.inv

    @property
    def h(self):
        return meeting(self.inv)

    @property
    def secant(self):
        return secant(self.inv)

    @property
    def transfer(self):
        """The first step at fan 2048 over the proxy's (256), lr ~ n^-1."""
        return 8 ** secant(self.inv)


# ---------------------------------------------------------------------------------------------- the token law
def zipf(s, V):
    w = np.arange(1, V + 1, dtype=np.float64) ** -float(s)
    return w / w.sum()


@dataclass(frozen=True)
class Counts:
    """Moments of the multiplicities c_v ~ multinomial(P, p): M_k = E sum_v c_v^k, exactly."""
    P: int
    pi2: float
    pi3: float

    @classmethod
    def of(cls, p, P):
        p = np.asarray(p, dtype=np.float64)
        return cls(int(P), float((p ** 2).sum()), float((p ** 3).sum()))

    @property
    def M2(self):
        return self.P + self.P * (self.P - 1) * self.pi2

    @property
    def M3(self):
        P = self.P
        return P + 3 * P * (P - 1) * self.pi2 + P * (P - 1) * (P - 2) * self.pi3

    @property
    def k1(self):
        """E c at a position (the mean multiplicity a position sees) = P / P_coll."""
        return self.M2 / self.P

    @property
    def pair(self):
        """E[c_p 1(tok_p = tok_q)] for p != q."""
        return 2 * self.pi2 + (self.P - 2) * self.pi3


def token_moments(p, P):
    """E c, E c^2, E c^3 per token (binomial(P, p_v))."""
    p = np.asarray(p, dtype=np.float64)
    e1 = P * p
    e2 = e1 + P * (P - 1) * p ** 2
    e3 = e1 + 3 * P * (P - 1) * p ** 2 + P * (P - 1) * (P - 2) * p ** 3
    return e1, e2, e3


# -------------------------------------------------------------------------- collision Gram: exact expected ratio
def _poisson(lam):
    """Nodes and weights of c ~ Poisson(lam): the pmf up to lam + 12 sqrt(lam) + 12, or Gauss-Hermite above 200."""
    if lam > 200:
        x, w = np.polynomial.hermite_e.hermegauss(24)
        return np.maximum(lam + math.sqrt(lam) * x, 0.0), w / w.sum()
    k = np.arange(0, int(lam + 12 * math.sqrt(lam) + 13), dtype=np.float64)
    logw = k * math.log(lam) - lam - np.array([math.lgamma(i + 1) for i in k])
    w = np.exp(logw)
    return k, w / w.sum()


def _bins(lam, cols, width):
    """Tokens grouped by log rate (bins of ``width``): rate, multiplicity and rate-weighted mean of each column."""
    keep = lam > 0
    lam, cols = lam[keep], [np.broadcast_to(c, keep.shape)[keep] for c in cols]
    key = np.floor(np.log(lam) / width).astype(np.int64)
    uniq, inverse = np.unique(key, return_inverse=True)
    count = np.bincount(inverse).astype(np.float64)
    mass = np.bincount(inverse, lam)
    return mass / count, count, [np.bincount(inverse, lam * c) / mass for c in cols]


def modulation(kind, var=1 / 3, nodes=16):
    """Nodes and weights of f^2, f the token-determined factor a row's cotangent carries [declared per matrix kind]:
    "w1": f = silu'(a) b (cotangent of w1's output), "w3": f = silu(a), "softmax": f = e^l (a head row absent from
    the targets), a, b, l ~ N(0, var); normalised to E f^2 = 1 and compressed to equal-weight groups."""
    x = np.linspace(-8, 8, 801)
    w = np.exp(-x ** 2 / 2)
    a, w = math.sqrt(var) * x, w / w.sum()
    sig = 1 / (1 + np.exp(-a))
    if kind == "w1":
        f2 = np.outer((sig * (1 + a * (1 - sig))) ** 2, a ** 2).ravel()
        w = np.outer(w, w).ravel()
    elif kind == "w3":
        f2 = (a * sig) ** 2
    elif kind == "softmax":
        f2 = np.exp(2 * a)
    else:
        raise ValueError(kind)
    order = np.argsort(f2)
    f2, w = f2[order], w[order]
    group = np.minimum((np.cumsum(w) - w / 2) * nodes, nodes - 1).astype(int)
    mass, value = np.bincount(group, w, nodes), np.bincount(group, w * f2, nodes)
    mass, value = mass[mass > 0], value[mass > 0] / mass[mass > 0]
    return value / (mass * value).sum(), mass


def expected_ratio_tokens(p, P, mu2=0.0, tau2=0.0, sig2=1.0, f2=None, width=0.02, points=3000):
    """E[sum_v c_v D_v^2 / sum_v D_v^2] for D_v | c_v, f_v ~ f_v N(c_v mu_v, c_v^2 tau_v^2 + c_v sig_v^2), c_v
    independent Poisson(P p_v): the exact per-row estimand on a collision Gram, by 1/u = int_0^inf e^{-tu} dt.
    mu2, tau2, sig2: scalars or per-token arrays (global mean^2, per-token mean variance, residual variance).
    ``f2``: (nodes, weights) of an iid per-token factor f_v^2 (`modulation`); None = 1."""
    lam, count, (mu2, tau2, sig2) = _bins(P * np.asarray(p, dtype=np.float64), [mu2, tau2, sig2], width)
    nodes, weights = (np.ones(1), np.ones(1)) if f2 is None else f2
    den0 = float((count * ((lam ** 2 + lam) * (mu2 + tau2) + lam * sig2)).sum())
    floor = float((mu2 + tau2 + sig2).min()) * float(nodes.min())
    u = np.linspace(math.log(1e-9 / den0), math.log(1e10 / max(floor, 1e-300)), points)
    t = np.exp(u)
    log_prod, numer = np.zeros_like(t), np.zeros_like(t)
    for i in range(len(lam)):
        c, w = _poisson(lam[i])
        c, w = c[:, None], w[:, None]
        e_phi, e_psi = np.zeros_like(t), np.zeros_like(t)
        for f, wf in zip(nodes, weights):
            b, m = f * (c ** 2 * tau2[i] + c * sig2[i]), f * c ** 2 * mu2[i]
            q = 1 + 2 * t * b
            phi = wf * w * np.exp(-t * m / q) / np.sqrt(q)
            e_phi += phi.sum(0)
            e_psi += (phi * c * (b / q + m / q ** 2)).sum(0)
        e_phi = np.maximum(e_phi, 1e-300)
        log_prod += count[i] * np.log(e_phi)
        numer += count[i] * e_psi / e_phi
    f = numer * np.exp(log_prod) * t
    return float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())


def collision(p, B, S, beta=None, exact=True, f2=None):
    """A matrix reading a token-determined input (Gram S_pq = 1[tok_p = tok_q]): block 0's Q/K/V/w1/w3, and w2.
    ``beta``: beta_v = sum_y q(y|v)^2 of the declared bigram law (scalar or per token); None = cotangents
    independent across positions (uniform or absent targets), beta = pi2 = targets drawn independently from the
    unigram. The summed cotangent of token v has variance c^2 (beta_v - 1/V) + c (1 - beta_v):
    ``f2``: the rows' token-determined cotangent factor (`modulation`), exact only.
    roe:  1/P_eff = sum_v [E c^3 g_v + E c^2 (1 - beta_v)] / (P sum_v [E c^2 g_v + E c (1 - beta_v)]), g = beta - 1/V."""
    p = np.asarray(p, dtype=np.float64)
    P = B * S
    if beta is None:
        g, rest = np.zeros_like(p), np.ones_like(p)
    else:
        beta = np.broadcast_to(np.asarray(beta, dtype=np.float64), p.shape)
        g, rest = np.maximum(beta - 1 / len(p), 0.0), 1 - beta
    if exact:
        return Reading(expected_ratio_tokens(p, P, tau2=g, sig2=rest, f2=f2, **({} if f2 is None else dict(width=0.05, points=1500))) / P)
    e1, e2, e3 = token_moments(p, P)
    return Reading(float((e3 * g + e2 * rest).sum() / (e2 * g + e1 * rest).sum()) / P)


def shared_limit(p, B, S):
    """A fully shared cotangent on a collision Gram: 1/P_eff = E sum c^3 / (P E sum c^2) -> pi3/pi2."""
    c = Counts.of(p, B * S)
    return Reading(c.M3 / (c.P * c.M2))


# --------------------------------------------------------------------------- causal attention at init: kernels
def participation(S, logit_var=1.0, second=False):
    """k_t = E sum_s a_ts^2 for t keys with iid N(0, logit_var) logits (QK-norm: logit_var = 1), exactly:
    E[sum w^2 / (sum w)^2] = t int_0^inf u E[w^2 e^{-uw}] (E e^{-uw})^(t-1) du, w lognormal (Gauss-Hermite).
    ``second``: also E (sum_s a_ts^2)^2, from 1/x^4 = int u^3 e^{-ux} du / 6."""
    x, wx = np.polynomial.hermite_e.hermegauss(80)
    w, wx = np.exp(math.sqrt(logit_var) * x), wx / wx.sum()
    lu = np.linspace(-14, 12, 1400)
    u = np.exp(lu)
    e = np.exp(-np.outer(u, w))
    phi, psi2, psi4 = e @ wx, e @ (wx * w ** 2), e @ (wx * w ** 4)
    t = np.arange(1, S + 1, dtype=np.float64)[:, None]
    integral = lambda f: ((f[:, 1:] + f[:, :-1]) / 2 * np.diff(lu)).sum(1)
    log_phi = np.log(phi)[None, :]
    first = t[:, 0] * integral(u[None, :] ** 2 * psi2[None, :] * np.exp((t - 1) * log_phi))
    if not second:
        return first
    both = t * psi4[None, :] * np.exp((t - 1) * log_phi) + t * (t - 1) * psi2[None, :] ** 2 * np.exp((t - 2) * log_phi)
    return first, integral(u[None, :] ** 4 * both) / 6


def attention_kernel(S, logit_var=1.0):
    """Gram, per unit value variance and without token collisions, of a causal attention average at init:
    K0(p, q) = sum_s E[a_ps a_qs] = 1/max(p, q) off the diagonal (E a_ps = 1/p, rows independent), kappa_p/p on it."""
    pos = np.arange(1, S + 1, dtype=np.float64)
    K = 1 / np.maximum(pos[:, None], pos[None, :])
    K[np.diag_indices(S)] = participation(S, logit_var)
    return K


def attention_kernel_spread(S, heads, logit_var=1.0):
    """sum_r Var(K_pr) of the realised kernel K = mean over ``heads`` independent attention patterns of
    sum_s a_ps a_rs: the attention weights' own fluctuation, which the expected kernel K0 leaves out of tr K^2.
    Rows independent, E a_ps^2 = k_p/p, E a_ps a_ps' = (1 - k_p)/(p (p - 1))."""
    pos = np.arange(1, S + 1, dtype=np.float64)
    k, k2 = participation(S, logit_var, second=True)
    m = np.minimum(pos[:, None], pos[None, :])
    same = (k / pos)[:, None] * (k / pos)[None, :]
    off = np.where(pos > 1, (1 - k) / (pos * np.maximum(pos - 1, 1)), 0.0)
    var = m * same + m * (m - 1) * off[:, None] * off[None, :] - (m / (pos[:, None] * pos[None, :])) ** 2
    var[np.diag_indices(S)] = k2 - k ** 2
    return var.sum(1) / heads


def value_cotangent(S, logit_var=1.0):
    """wv's cotangent d_s = sum_{p >= s} a_ps (wo' delta_p): mean profile g_s = sum_{p >= s} 1/p and, per unit
    stream-cotangent variance, covariance Gamma(s, s') = sum_{p >= max(s, s')} E[a_ps a_ps'] (1/p^2, kappa_p/p^2)."""
    pos = np.arange(1, S + 1, dtype=np.float64)
    tail = lambda x: np.cumsum(x[::-1])[::-1]
    g, off, diag = tail(1 / pos), tail(1 / pos ** 2), tail(participation(S, logit_var) / pos)
    Gamma = off[np.maximum(np.arange(S)[:, None], np.arange(S)[None, :])]
    Gamma[np.diag_indices(S)] = diag
    return g, Gamma


def silu_moments(var=1 / 3):
    """E silu(a)^2 and E silu'(a) for a ~ N(0, var)."""
    x, w = np.polynomial.hermite_e.hermegauss(120)
    a, w = math.sqrt(var) * x, w / w.sum()
    sig = 1 / (1 + np.exp(-a))
    return float((w * (a * sig) ** 2).sum()), float((w * sig * (1 + a * (1 - sig))).sum())


def stream_parts(p, S, blocks, after_attention=False, n=None, gain_v=1 / 3, gain_o=1 / 3, gain_1=1 / 3, gain_2=1 / 3,
                 logit_var=1.0):
    """(alpha, rho, chi, K) of the normed residual stream at init, Gram = alpha C + rho 11' + chi (I_B x K): after
    ``blocks`` whole pre-norm blocks (and the next block's attention if ``after_attention``), i.e. the input of
    block ``blocks``'s Q/K/V (or of its w1/w3), or of the head when ``blocks`` is the depth. [heuristic recursion]
    - embedding: unit variance, collision Gram.
    - an attention branch maps the normed stream's sequence Gram G to gain_o gain_v A G A' (A the causal mean,
      A_ps = 1/p; its diagonal carries the participation k_p instead of 1/p): the token part becomes the causal
      kernel 1/max(p, q), a level shared by all positions (pi2 of the token part: the unigram-mean value) stays shared.
    - an MLP branch is token-determined to this order: variance gain_2 gain_1 E silu^2 on the token part, plus the
      shared direction gain_2 (E silu')^2 gain_1^2 / n of the SwiGLU product at fan-in n (None: left out).
    gain_x = fan_in Var(W_x); 1/3 is torch's default Linear init (the model as constructed)."""
    pi2 = float((np.asarray(p) ** 2).sum())
    pos = np.arange(1, S + 1, dtype=np.float64)
    A = np.tril(np.ones((S, S))) / pos[:, None]
    k = participation(S, logit_var)
    silu2, slope = silu_moments(gain_1)
    token, shared, X = 1.0, 0.0, np.zeros((S, S))
    for block in range(blocks + int(after_attention)):
        total = token + shared + float(np.trace(X)) / S
        seq = (token * (1 - pi2) * np.eye(S) + X) / total            # the normed stream's Gram inside a sequence
        Y = A @ seq @ A.T
        Y[np.diag_indices(S)] += (k - 1 / pos) * (A @ np.diag(seq))
        X = X + gain_o * gain_v * Y
        shared += gain_o * gain_v * (token * pi2 + shared) / total
        if block < blocks:
            total = token + shared + float(np.trace(X)) / S
            token += gain_2 * gain_1 * silu2 * token / total
            shared += 0.0 if n is None else gain_2 * slope ** 2 * gain_1 ** 2 / n
    chi = float(np.trace(X)) / S
    total = token + shared + chi
    return token / total, shared / total, chi / total, (X / chi if chi else X)


# --------------------------------------------------------------------------------- general Gram, ratio of expectations
def mixed_moments(p, B, S, alpha=1.0, rho=0.0, chi=0.0, K=None, g=None, Gamma=None, spread=None):
    """Expected quadratic forms of the Gram  S = alpha C + rho 11' + chi (I_B x K)  (C the collision Gram, K a
    per-sequence kernel of mean diagonal 1) against a cotangent  d = mu g + a_tok + e:  g a per-sequence mean profile
    (default 1), a_tok a per-token mean, e a residual with per-sequence covariance Gamma (default I). Returns
    {mean, token, noise: (d'S d, d'S^2 d) per unit mu^2, tau^2, sig^2} under multinomial tokens independent of the
    positions. ``spread``: sum_r Var(K_pr) per position (`attention_kernel_spread`, in K's units), the kernel's own
    fluctuation, added to the diagonal of E K^2 (its off-diagonal part is neglected)."""
    c = Counts.of(p, B * S)
    P, pi2, k1, pair = c.P, c.pi2, c.k1, c.pair
    one = np.ones(S)
    g = one if g is None else np.asarray(g, dtype=np.float64)
    K = np.zeros((S, S)) if K is None else K
    Gamma = np.eye(S) if Gamma is None else Gamma
    Kg, K1 = K @ g, K @ one
    G1, G2 = B * g.sum(), B * (g ** 2).sum()
    spread = np.zeros(S) if spread is None else spread
    gKg, oneKg, oneK1 = B * (g @ Kg), B * Kg.sum(), B * K1.sum()
    KgKg = B * (Kg @ Kg + g ** 2 @ spread)
    mean_s = alpha * ((1 - pi2) * G2 + pi2 * G1 ** 2) + rho * G1 ** 2 + chi * gKg
    mean_s2 = (alpha ** 2 * ((k1 - pair) * G2 + pair * G1 ** 2) + rho ** 2 * P * G1 ** 2 + chi ** 2 * KgKg
               + 2 * alpha * rho * k1 * G1 ** 2 + 2 * alpha * chi * ((1 - pi2) * gKg + pi2 * G1 * oneKg)
               + 2 * rho * chi * G1 * oneKg)
    tG, sG = B * np.trace(Gamma), B * Gamma.sum()
    GK = Gamma @ K
    tGK, sGK = B * np.trace(GK), B * GK.sum()
    tGK2 = B * (np.einsum("ij,ji->", GK, K) + np.diag(Gamma) @ spread)
    noise_s = alpha * ((1 - pi2) * tG + pi2 * sG) + rho * sG + chi * tGK
    noise_s2 = (alpha ** 2 * ((k1 - pair) * tG + pair * sG) + rho ** 2 * P * sG + chi ** 2 * tGK2
                + 2 * alpha * rho * k1 * sG + 2 * alpha * chi * ((1 - pi2) * tGK + pi2 * sGK) + 2 * rho * chi * sGK)
    tK2, oneK2 = B * (np.einsum("ij,ji->", K, K) + spread.sum()), B * (K1 @ K1 + spread.sum())
    tCK = (1 - pi2) * B * np.trace(K) + pi2 * oneK1
    token_s = (alpha + rho) * c.M2 + chi * tCK
    token_s2 = (alpha ** 2 * c.M3 + rho ** 2 * P * c.M2 + chi ** 2 * ((1 - pi2) * tK2 + pi2 * oneK2)
                + 2 * alpha * rho * c.M3 + 2 * alpha * chi * ((k1 - pair) * B * np.trace(K) + pair * oneK1)
                + 2 * rho * chi * k1 * oneK1)
    return dict(mean=(mean_s, mean_s2), token=(token_s, token_s2), noise=(noise_s, noise_s2),
                trace=P * (alpha + rho + chi))


def _rows(moments, mu2, tau2, sig2, row_mean):
    """1/P_eff from `mixed_moments`. ``row_mean``: the global mean is a row-dependent N(0, mu2) draw (rows are stream
    coordinates: wo, w2), averaged over rows by Gauss-Hermite; otherwise every row has mean^2 = mu2."""
    (ms, ms2), (ts, ts2), (ns, ns2) = moments["mean"], moments["token"], moments["noise"]
    ratio = lambda m2: (m2 * ms2 + tau2 * ts2 + sig2 * ns2) / (m2 * ms + tau2 * ts + sig2 * ns)
    if not row_mean or mu2 == 0:
        return ratio(mu2) / moments["trace"]
    x, w = np.polynomial.hermite_e.hermegauss(64)
    return float((w / w.sum() * ratio(mu2 * x ** 2)).sum()) / moments["trace"]


def mixed(p, B, S, alpha=1.0, rho=0.0, chi=0.0, K=None, mu2=0.0, tau2=0.0, sig2=1.0, g=None, Gamma=None,
          row_mean=False):
    """Any position-mixed read, ratio of expectations [heuristic]:
    1/P_eff = (mu2 m'S^2 m + tau2 tr(C S^2) + sig2 tr(Gamma S^2)) / (P <s> (mu2 m'S m + tau2 tr(C S) + sig2 tr(Gamma S)))."""
    return Reading(_rows(mixed_moments(p, B, S, alpha, rho, chi, K, g, Gamma), mu2, tau2, sig2, row_mean))


def target_shares(p, b1=None):
    """(mu2, tau2, sig2) of the stream cotangent W'(1/V - onehot(y)) at init per unit head-row variance: the mean
    shared by all positions |p - 1/V|^2 = pi2 - 1/V, the mean shared by positions with the same input token
    b1 - pi2 (b1 = sum_v p_v beta_v, the bigram collision probability; None = independent targets), the rest 1 - b1."""
    p = np.asarray(p, dtype=np.float64)
    pi2 = float((p ** 2).sum())
    b1 = pi2 if b1 is None else b1
    return pi2 - 1 / len(p), b1 - pi2, 1 - b1


def value(p, B, S, alpha=1.0, rho=0.0, chi=0.0, K=None, mu2=0.0, sig2=1.0, logit_var=1.0):
    """wv: cotangent d_s = sum_{p >= s} a_ps (wo' delta_p). The global mean keeps its sign under the causal sum
    (profile g_s ~ 1 + ln(S/s)); the residual is averaged down to ~ (kappa/s - 1/S) and is correlated in a sequence."""
    g, Gamma = value_cotangent(S, logit_var)
    return mixed(p, B, S, alpha, rho, chi, K, mu2=mu2, sig2=sig2, g=g, Gamma=Gamma, row_mean=True)


def wo(p, B, S, mu2=0.0, sig2=1.0, logit_var=1.0, patterns=4, exact=True):
    """wo reads the mixer's output: Gram = gain_v [pi2 11' + (1 - pi2) (I_B x K)], K the causal kernel
    (`attention_kernel` in expectation; `attention_kernel_spread` its fluctuation over ``patterns`` independent
    attention patterns, GQA at 4 query heads on one kv head: 4). Rows are stream coordinates: a global mean of
    variance ``mu2`` across rows, a white residual ``sig2``.
    exact: the Laplace quadrature on the Gram's spectrum (B - 1 copies of K's, and the sequence-symmetric sector
    K + B pi2 11' carrying the mean); otherwise the ratio of expectations with the kernel's spread."""
    pi2 = float((np.asarray(p) ** 2).sum())
    K0 = attention_kernel(S, logit_var)
    kbar = float(np.trace(K0)) / S
    if not exact:
        spread = attention_kernel_spread(S, patterns, logit_var) / kbar ** 2
        moments = mixed_moments(p, B, S, 0.0, pi2, (1 - pi2) * kbar, K0 / kbar, spread=spread)
        return Reading(_rows(moments, mu2, 0.0, sig2, True))
    one = np.ones(S)
    lam_sym, vec = np.linalg.eigh((1 - pi2) * K0 + B * pi2 * np.outer(one, one))
    lam = np.concatenate([lam_sym, np.clip(np.linalg.eigvalsh((1 - pi2) * K0), 0, None)])
    mult = np.concatenate([np.ones(S), np.full(S, B - 1.0)])
    proj = np.concatenate([B * (vec.T @ one) ** 2, np.zeros(S)])       # (e_k . mean)^2 per unit mean^2
    x, w = np.polynomial.hermite_e.hermegauss(24) if mu2 else (np.zeros(1), np.ones(1))
    ratio = sum(wi * expected_ratio_modes(lam, mult, mu2 * xi ** 2 * proj, sig2) for xi, wi in zip(x, w / w.sum()))
    return Reading(ratio / (B * S * (pi2 + (1 - pi2) * kbar)))


def expected_ratio_modes(lam, mult, nu2, sig2=1.0, points=3000):
    """E[d'S^2 d / d'S d] for d with independent N(nu_k, sig2) coordinates in S's eigenbasis; eigenvalue lam_k has
    multiplicity mult_k (the mean on one copy)."""
    keep = lam > 1e-13 * lam.max()
    lam, mult, nu2 = lam[keep], mult[keep], nu2[keep]
    scale = float((mult * lam * sig2 + lam * nu2).sum())
    u = np.linspace(math.log(1e-9 / scale), math.log(1e12 / (lam.min() * max(sig2, 1e-300))), points)
    t = np.exp(u)
    f = np.empty_like(t)
    for i in range(0, len(t), 100):
        ti = t[i:i + 100, None]
        q = 1 + 2 * ti * sig2 * lam[None, :]
        log_phi = (-0.5 * mult * np.log(q) - ti * lam * nu2 / q).sum(1)
        num = (lam ** 2 * (mult * sig2 / q + nu2 / q ** 2)).sum(1)
        f[i:i + 100] = num * np.exp(log_phi) * ti[:, 0]
    return float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())


def expected_ratio_spectrum(lam, points=4000):
    """E[z'S^2 z / z'S z], z ~ N(0, I), from S's eigenvalues (P161 row 6)."""
    lam = np.asarray(lam, dtype=np.float64)
    lam = lam[lam > 1e-14 * lam.max()]
    u = np.linspace(math.log(1e-9 / lam.sum()), math.log(1e12 / lam.min()), points)
    t = np.exp(u)
    f = np.empty_like(t)
    for i in range(0, len(t), 200):
        q = 1 + 2 * t[i:i + 200, None] * lam[None, :]
        f[i:i + 200] = (lam ** 2 / q).sum(1) * np.exp(-0.5 * np.log(q).sum(1)) * t[i:i + 200]
    return float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())


def expected_ratio(S, mean=None, Gamma=None, points=1500):
    """E[d'S^2 d / d'S d] for d ~ N(mean, Gamma) (dense, small P): the exact estimand, for checks."""
    P = S.shape[0]
    mean = np.zeros(P) if mean is None else mean
    if Gamma is None:
        root, z0 = np.eye(P), mean
    else:
        ev, evec = np.linalg.eigh(Gamma)
        keep = ev > 1e-12 * ev.max()
        root = evec[:, keep] * np.sqrt(ev[keep])
        z0 = (evec[:, keep] / np.sqrt(ev[keep])).T @ mean
        if not np.allclose(root @ z0, mean, atol=1e-8 * (1 + np.abs(mean).max())):
            raise ValueError("the mean must lie in Gamma's range")
    L = root.T @ S @ root
    lam, Q = np.linalg.eigh((L + L.T) / 2)
    lam = np.maximum(lam, 0.0)
    J = Q.T @ (root.T @ S @ S @ root) @ Q
    nu = Q.T @ z0
    scale = lam.sum() + (lam * nu ** 2).sum()
    u = np.linspace(math.log(1e-9 / scale), math.log(1e12 / lam[lam > 1e-12 * lam.max()].min()), points)
    t = np.exp(u)
    f = np.empty_like(t)
    diagJ = np.diag(J)
    for i, ti in enumerate(t):
        q = 1 + 2 * ti * lam
        a = nu / q
        log_phi = -0.5 * np.log(q).sum() - ti * (lam * nu ** 2 / q).sum()
        f[i] = ((diagJ / q).sum() + a @ J @ a) * math.exp(log_phi) * ti
    return float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())


# ------------------------------------------------------------------------------------------------------- head
def head(p, B, S, A=None, Bq=None, logit_var=0.0, n=None, shared=None, mixture=40.0, exact=True):
    """The head (V x n): row y's cotangent over positions is softmax - 1[y_p = y], softmax = 1/V at init; on a
    collision Gram its token sums are D_u = c_u / V - N_uy, N_uy | c_u ~ Binomial(c_u, q(y|u)).
    ``A``, ``Bq``: (3, V) arrays A_k(y) = sum_u p_u^k q(y|u), B_k(y) = sum_u p_u^k q(y|u)^2, k = 1, 2, 3 (None =
    targets independent of the input token: q(y|u) = p_y).
    ``logit_var``, ``n``: the init logits' variance and the fan-in, for the rows absent from the targets, whose
    cotangent (1/V) e^{logit} is aligned with the row itself (self term P^2/n; ``exact``: and the expected ratio
    under the token-determined factor e^{logit}, taken on the collision part). ``shared``: (1'S1, 1'S^2 1) of the
    input Gram when it is not a pure collision Gram (`mixed_moments(...)["mean"]`).
    Returns (uniform-row reading, target-weighted reading, absent rows', fraction of rows absent)."""
    p = np.asarray(p, dtype=np.float64)
    V, P = len(p), B * S
    c = Counts.of(p, P)
    pis = np.array([1.0, c.pi2, c.pi3])
    if A is None:
        A, Bq = np.outer(pis, p), np.outer(pis, p ** 2)
    one_s, one_s2 = (c.M2, c.M3) if shared is None else shared
    self_s = logit_var * (c.M2 + (P ** 2 / n if n else 0.0))
    self_s2 = logit_var * (c.M3 + (2 * P * c.M2 / n if n else 0.0))
    absent = (one_s2 + self_s2) / (P * (one_s + self_s))
    if exact and logit_var:        # the expected ratio under the lognormal token factor, on the collision part
        f2 = modulation("softmax", logit_var)
        absent *= expected_ratio_tokens(p, P, mu2=1.0, sig2=0.0, f2=f2, width=0.05, points=1500) / (c.M3 / c.M2)
    lam = P * A[0]
    # rows with many target occurrences: ratio of expectations over (c, N)
    G = Bq - 2 * A / V + pis[:, None] / V ** 2                       # sum_u p_u^k (q - 1/V)^2
    f1, f2, f3 = P, P * (P - 1), P * (P - 1) * (P - 2)
    var1, var2 = f1 * (A[0] - Bq[0]), f1 * (A[0] - Bq[0]) + f2 * (A[1] - Bq[1])
    num = f1 * G[0] + 3 * f2 * G[1] + f3 * G[2] + var2
    den = f1 * G[0] + f2 * G[1] + var1
    frequent = num / np.maximum(den, 1e-300) / P
    if exact:      # expected ratio / ratio of expectations at the row's mean-energy share, from the unigram family
        share = (f1 * G[0] + f2 * G[1]) / np.maximum(den, 1e-300)
        frequent = frequent * _correction(p, P, share)
    # rows with few: a Poisson mixture over the number k of occurrences, each a ratio of conditional expectations
    safe = np.where(A[0] > 0, A[0], 1.0)
    once = 1 + (P - 1) * A[1] / safe                                 # E c of the input token before an occurrence
    same, same_c = Bq[1] / safe ** 2, (2 * Bq[1] + (P - 2) * Bq[2]) / safe ** 2
    kmax = int(mixture + 12 * math.sqrt(mixture) + 12)
    rare, rare_k, logw = np.zeros(V), np.zeros(V), -lam.copy()
    for k in range(0, kmax + 1):
        if k:
            logw = logw + np.log(np.maximum(lam, 1e-300)) - math.log(k)
        w = np.exp(logw)
        ratio = absent if k == 0 else (c.M3 / V ** 2 + k * once + k * (k - 1) * same_c) / (
            c.M2 / V ** 2 + k + k * (k - 1) * same) / P
        rare += w * ratio
        rare_k += w * k * ratio
    few = lam <= mixture
    rows = np.where(A[0] > 0, np.where(few, rare, frequent), absent)                  # a row drawn uniformly
    hit = np.where(few, rare_k / np.maximum(lam, 1e-300), frequent)                   # a row drawn as a target
    return (Reading(float(rows.mean())), Reading(float((A[0] * hit).sum() / A[0].sum())), Reading(float(absent)),
            float(np.exp(-lam).mean()))


def _correction(p, P, share, points=14):
    """Expected ratio over ratio of expectations for a cotangent with a global mean (energy share ``share`` of the
    token sums) and a white residual on the collision Gram of ``p``: tabulated on the share, interpolated."""
    c = Counts.of(p, P)
    grid = np.linspace(0.02, 0.98, points)
    table = []
    for w in grid:
        r = w * c.P / ((1 - w) * c.M2)
        roe = (c.M3 * r + c.M2) / (c.M2 * r + c.P)
        table.append(expected_ratio_tokens(p, P, mu2=r, sig2=1.0, width=0.05, points=1200) / roe)
    return np.interp(share, grid, table)


# -------------------------------------------------------------------------------------------------- embedding
def embedding(p, B, S, beta=None):
    """The embedding has no fan-in sum: a sign step moves every coordinate of a present token's row by exactly lr
    and leaves an absent row unmoved, at any width. No crossover. Returned: the fraction of rows moved, the held-out
    coverage sum_v p_v (1 - (1 - p_v)^P), the mean multiplicity a position sees, and the alignment E[delta_j sign(G_vj)]
    / E|delta_j| = sqrt((r + 1/c) / (r + 1)) averaged over positions (Gaussian cotangent sums; r = (beta - 1/V) /
    (1 - beta) the per-token mean share; 1/sqrt(c) for independent cotangents)."""
    p = np.asarray(p, dtype=np.float64)
    P = B * S
    moved = float(-np.expm1(P * np.log1p(-p)).mean())
    coverage = float((p * -np.expm1(P * np.log1p(-p))).sum())
    beta = np.broadcast_to(0.0 if beta is None else np.asarray(beta, dtype=np.float64), p.shape)
    g = np.where(beta > 0, np.maximum(beta - 1 / len(p), 0.0), 0.0)
    lam, count, (g, rest) = _bins((P - 1) * p, [g, 1 - beta], 0.05)
    mass = count * lam / (P - 1)                                     # the bins' unigram mass
    align = 0.0
    for i in range(len(lam)):
        k, w = _poisson(lam[i])
        align += mass[i] * float((w * np.sqrt((g[i] + rest[i] / (1 + k)) / (g[i] + rest[i]))).sum())
    return dict(rows_moved=moved, coverage=coverage, multiplicity=Counts.of(p, P).k1, alignment=align)
