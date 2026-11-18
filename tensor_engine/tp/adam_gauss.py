"""Gaussian readout elimination through Adam's first coordinatewise step, per head (P118 Th 2, Th 11; P119 §3-§4).

With frozen residuals r_i = 1/K - e_{c_i} and a Gaussian readout, a coordinate's gradient G_p and every held-out logit
tangent are jointly Gaussian given the hidden tape, so E[J psi_e(G)] = Cov(J, G) L_e(Var G) (Stein): psi never acts on
a sampled readout. A projection coordinate p = (head, channel j, input coordinate x ~ N(0, C)) has Var G = x'A_j x and
Cov = x'B x (P119 (2.3)); its input integral is one Laplace integral per eigenvalue of C^1/2 A_j C^1/2 ((3.1)-(3.2)),
range-projected ((3.5)) so that sign descent stays finite. Gain and curvature read a head's source Q ((4.4)) through
the tangent transport T only after the training labels are contracted (tau U = T(Q) U, (4.5)): single tau_ai diverge
under sign. P119's alpha^2 in (2.1)-(2.9), (4.3)-(4.7) counts the residual multiplier twice (referee): it lives in T's
injection alone.

Units: covariances at the n^2 scale and the width-scale damping e (P119 §2.2). A source sums one head's channels and
excludes the learning rate and the coordinate count: a scales linearly, b quadratically in them. Every value carries a
certified error (the Laplace quadrature's convex bracket plus the (3.3) tail, as a bound relative to the source,
propagated through the positive map T; float rounding excluded). Jacobians are per sequence (B, T, T); a later block
(`Layer`) is any set of units' channel Jacobians, position-diagonal ones folded into a Hadamard kernel. Inputs are taken as exact: population C, P and T (the engine's head-law estimates of them
carry the nested bias of `KAPPA_PARTICLE_BIAS`), backward isotropy (P119 (2.2)) and frozen residuals (P118 §3.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import special

_CSTAR = 2 * np.sqrt(2) / np.pi
_EPS = np.finfo(float).eps
_ASYMPTOTIC = 40.0   # mu: sici below (cancellation < 3e-12 relative); from here 12 terms of the alternating Stieltjes
                     # series, truncation below the first omitted term 26! / z^26 (< 1e-12 relative)
_SERIES = [(-1) ** k * math.factorial(2 * k + 2) for k in range(12)]
_MAX_PANELS = 1 << 14


def mu(z: np.ndarray) -> np.ndarray:
    """mu(z) = int_0^inf e^-w w^2 / (w^2 + z^2) dw (P119 §3.1), via mu = 1 - z f(z), f the auxiliary sine integral."""
    z = np.asarray(z, float)
    out = np.ones_like(z)
    mid = (z > 0) & (z < _ASYMPTOTIC)
    si, ci = special.sici(z[mid])
    out[mid] = 1 - z[mid] * (ci * np.sin(z[mid]) - (si - np.pi / 2) * np.cos(z[mid]))
    w = z[z >= _ASYMPTOTIC] ** -2
    out[z >= _ASYMPTOTIC] = w * np.polyval(_SERIES[::-1], w)
    return out


def _lobatto(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n-point Gauss-Lobatto nodes and weights on [-1, 1]."""
    inner = np.sort(np.polynomial.legendre.Legendre.basis(n - 1).deriv().roots().real)
    nodes = np.concatenate([[-1.0], inner, [1.0]])
    return nodes, 2 / (n * (n - 1) * np.polynomial.legendre.legval(nodes, np.eye(n)[n - 1]) ** 2)


# Per panel, n-point Gauss errs by +c h^(2n+1) g^(2n) and n+1-point Lobatto by -c' h^(2n+1) g^(2n): for a completely
# monotone g (g^(2n) >= 0) they bracket the integral.
_GAUSS = np.polynomial.legendre.leggauss(6)
_LOBATTO = _lobatto(7)


def _laplace(profile: Callable[[np.ndarray], np.ndarray], e: float, s_head: float, t_tail: float,
             rtol: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half-width of int_0^sqrt(t_tail) c* mu(sqrt2 e s) profile(s^2) ds, profile completely monotone in t.

    In t = s^2 the integrand c* mu(sqrt(2t) e) profile(t) / (2 sqrt t) is completely monotone, so per panel Gauss is a
    lower and Lobatto an upper bound; panels are bisected until the bracket meets rtol. [0, s_head] is bracketed by
    monotonicity in s.
    """
    g = lambda t: _CSTAR * (mu(np.sqrt(2 * t) * e) / (2 * np.sqrt(t)))[:, None] * profile(t)
    f0 = _CSTAR * profile(np.zeros(1))[0]
    f_head = _CSTAR * mu(np.array([np.sqrt(2) * e * s_head]))[0] * profile(np.array([s_head ** 2]))[0]
    head, head_err = s_head * (f0 + f_head) / 2, s_head * (f0 - f_head) / 2
    edges = np.geomspace(s_head ** 2, t_tail, 4 * max(1, int(np.log10(t_tail / s_head ** 2))) + 1)

    def rule(nodes, weights, lo, hi):
        t = (lo[:, None] + hi[:, None]) / 2 + np.outer((hi - lo) / 2, nodes)
        return np.einsum("p,pq,pqk->pk", (hi - lo) / 2, np.tile(weights, (len(lo), 1)), g(t.ravel()).reshape(*t.shape, -1))

    while True:
        lo, hi = edges[:-1], edges[1:]
        low, high = rule(*_GAUSS, lo, hi), rule(*_LOBATTO, lo, hi)
        width = np.abs(high - low)
        value = head + (low + high).sum(0) / 2
        budget = rtol * np.abs(value)
        err = head_err + width.sum(0) / 2
        split = (width > 2 * budget / len(lo)).any(1)
        if (err <= budget).all():
            return value, err
        if not split.any() or len(lo) + split.sum() > _MAX_PANELS:
            raise ArithmeticError(f"Laplace quadrature misses its relative budget {rtol:g} at {len(lo)} panels")
        edges = np.insert(edges, np.flatnonzero(split) + 1, (lo[split] + hi[split]) / 2)


def damped_gain(v: float, e: float, rtol: float = 1e-8) -> tuple[float, float]:
    """L_e(v) = E[e / (e + sqrt(v)|Z|)^2] for v > 0 (P118 (2.3)) and its certified error, by the Laplace form (3.1)."""
    if v <= 0:
        raise ValueError(f"L_e needs a positive variance, got {v}")
    if e == 0:
        return float(np.sqrt(2 / np.pi / v)), 0.0
    scale = 1 / np.sqrt(v)
    lower = 1 / (e + 2 * np.sqrt(2 * v / np.pi))  # P118 (2.5)
    tail = lambda u: _CSTAR * mu(np.array([np.sqrt(2) * e * u]))[0] * np.exp(-v * u * u) / (2 * v * u)
    cut = scale
    while tail(cut) > rtol * lower / 4:
        cut *= 1.25
    value, err = _laplace(lambda t: np.exp(-v * t)[:, None], e, scale * rtol / (10 * (1 + e * scale)), cut * cut,
                          rtol / 2)
    return float(value[0]), float(err[0] + tail(cut))


@dataclass(frozen=True)
class RangeMoment:
    """M_A^+ = factor diag(weights) factor' = E[x+ x+' L_e(x'Ax)], x ~ N(0, C), x+ its part in A's range (P119 (3.5))."""

    factor: np.ndarray   # (m, r): C^1/2 V+, V+ the eigenvectors of C^1/2 A C^1/2 with nonzero eigenvalue
    weights: np.ndarray  # (r,) c* int mu(sqrt2 e s) det(I + 2 s^2 M)^-1/2 / (1 + 2 s^2 lambda_k) ds
    err: np.ndarray      # (r,) certified |weights - exact|: quadrature bracket plus tail
    tail: np.ndarray     # (r,) the (3.3) bound on the integral beyond the cutoff, included in err
    cutoff: float        # U: the quadrature covers s in [0, U]


def _null(lam: np.ndarray) -> float:
    """Eigenvalues at most this are zero to the symmetric eigensolver's backward error (~ m eps ||M||)."""
    return 8 * len(lam) * _EPS * max(np.abs(lam).max(), 0.0)


def sqrt_psd(c: np.ndarray) -> np.ndarray:
    """C^1/2 of a covariance; an eigenvalue below -`_null` (an indefinite estimate) raises. One numpy eigh for check
    and root (`tp.gaussian.sqrt_psd` is torch and clips silently)."""
    lam, vec = np.linalg.eigh((c + c.T) / 2)
    if lam.min() < -_null(lam):
        raise ValueError(f"covariance is indefinite (eigenvalue {lam.min():.3g}); pass a PSD (e.g. population) Gram")
    return (vec * np.sqrt(np.clip(lam, 0, None))) @ vec.T


def range_moment(a: np.ndarray, root: np.ndarray, damping: float, rtol: float = 1e-8) -> RangeMoment:
    """The range-projected determinant integral of a PSD quadratic form A under x ~ N(0, C), ``root`` = C^1/2."""
    lam, vec = np.linalg.eigh(root @ ((a + a.T) / 2) @ root)
    keep = lam > _null(lam)
    lam, factor = lam[keep], root @ vec[:, keep]
    r = len(lam)
    if r == 0:
        return RangeMoment(factor, np.zeros(0), np.zeros(0), np.zeros(0), 0.0)
    log_det = lambda t: -0.5 * np.log1p(2 * np.outer(t, lam)).sum(1)
    profile = lambda t: np.exp(log_det(t))[:, None] / (1 + 2 * np.outer(t, lam))
    scale = 1 / np.sqrt(2 * lam.sum())
    lower = scale * _CSTAR * mu(np.array([np.sqrt(2) * damping * scale]))[0] * profile(np.array([scale ** 2]))[0]
    # (3.3) per eigenvalue: det^-1/2 <= prod (2 lambda_l s^2)^-1/2, resolvent <= (2 lambda_k s^2)^-1, mu decreasing
    log_tail = np.log(_CSTAR / (r + 1)) - 0.5 * np.log(2 * lam).sum() - np.log(2 * lam)
    cut = np.exp(np.max(log_tail - np.log(rtol * lower / 4)) / (r + 1))
    tail = mu(np.array([np.sqrt(2) * damping * cut]))[0] * np.exp(log_tail - (r + 1) * np.log(cut))
    value, err = _laplace(profile, damping, scale * rtol / (10 * (1 + damping * scale)), cut * cut, rtol / 2)
    return RangeMoment(factor, value, err + tail, tail, float(cut))


@dataclass(frozen=True)
class Site:
    """The covariance state where a parameter group acts; joint rows are B sequences x T positions (row b T + t)."""
    gram: np.ndarray     # C: covariance of the group's input coordinate N(x^l)_beta over joint rows
    adjoint: np.ndarray  # P = T*(U U'): the training-label seed pulled back to the block output (P119 (4.2))
    out_var: float       # sigma_o^2: Var(W_o) times its fan-in (units' outputs)
    head_width: float    # n / H, the stream width per unit (d_h when H = n / d_h)
    d_v: int             # outputs per unit
    damping: float       # e: effective Adam damping at width scale (0: sign descent)

    @property
    def head_var(self) -> float:
        """n Var(W_o) = sigma_o^2 (n / H) / d_v: a unit's backward isotropy constant (P119 (2.2), W_o fan-in H d_v)."""
        return self.out_var * self.head_width / self.d_v

    @cached_property
    def root(self) -> np.ndarray:
        return sqrt_psd(self.gram)


@dataclass(frozen=True)
class Source:
    """A unit's tangent covariance source Q at its block output (PSD), within a relative bound: -rel Q <= Q - exact
    <= rel Q (each certified weight's error over the weight, at most ``rel``: the errors share the weights' PSD factors)."""
    q: np.ndarray
    rel: float


def mean(sources: Sequence[Source]) -> Source:
    """The sources' mean (over sampled units: unbiased for the unit law's)."""
    return Source(np.mean([s.q for s in sources], 0), max(s.rel for s in sources))


def _live(j: np.ndarray) -> np.ndarray:
    """A channel's (B, T, T, d) Jacobian on the output columns it reaches."""
    return j[..., np.abs(j).reshape(-1, j.shape[-1]).max(0) > 0]


def gradient_variance(jac: np.ndarray, site: Site) -> np.ndarray:
    """A_j = n Var(W_o) sum_c J_c' P J_c (P119 (4.3)) per channel j; jac (d, B, T, T, d_v): do_{b,s,c} / da_{b,u,j},
    each sequence's own."""
    _, b, t, _, _ = jac.shape
    p = site.adjoint.reshape(b, t, b * t)
    out = []
    for j in jac:
        live = _live(j)
        c = live.shape[-1]
        y = live.transpose(0, 2, 3, 1).reshape(b, t * c, t) @ p                           # (b, (u, c), (B, t))
        y = y.reshape(b, t, c, b, t).transpose(3, 0, 1, 2, 4).reshape(b, b * t, c * t)    # (B, (b, u), (c, t))
        a = (y @ live.transpose(0, 3, 1, 2).reshape(b, c * t, t)).transpose(1, 0, 2).reshape(b * t, b * t)
        out.append(site.head_var * (a + a.T) / 2)
    return np.array(out)


def _through(j: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """(B T, columns r): sum_u J_{b,s,u,c} F_{(b,u), r} stacked over the live output columns c."""
    b, t, _, _ = j.shape
    live = _live(j)
    c = live.shape[-1]
    out = live.transpose(0, 1, 3, 2).reshape(b, t * c, t) @ factor.reshape(b, t, -1)     # (b, (s, c), r)
    return out.reshape(b * t, -1)


def projection_source(jac: np.ndarray, site: Site, rtol: float = 1e-8) -> Source:
    """Q = n Var(W_o) sum_{j,c} J_c M_{A_j}^+ J_c' (P119 (4.4)) for one unit of a projection group."""
    _, b, t, _, _ = jac.shape
    q, rel = np.zeros((b * t, b * t)), 0.0
    for j, a in zip(jac, gradient_variance(jac, site)):
        rm = range_moment(a, site.root, site.damping, rtol)
        if not len(rm.weights):
            continue
        g = _through(j, rm.factor * np.sqrt(rm.weights))
        q += site.head_var * g @ g.T
        rel = max(rel, float(np.max(rm.err / rm.weights)))
    return Source(q, rel)


def tangent_source(tangents: np.ndarray, weight: float, site: Site, rtol: float = 1e-8) -> Source:
    """Q = sum_k g T_k T_k' L_e(g tr(P T_k T_k')) (P119 (4.6)-(4.7)) for coordinates with no input integral.

    tangents (k, M, m): each coordinate's unit tangent; g = 1 for W_o (T_k = o_c), `Site.head_var` for a per-unit
    parameter. A coordinate whose gradient variance is zero to rounding contributes nothing (T(T T')U = 0 when
    tr(P T T') = 0); any larger variance counts, however small (under sign it moves tau U by O(1)).
    """
    m = tangents.shape[1]
    q, rel = np.zeros((m, m)), 0.0
    for t in tangents:
        tt = weight * t @ t.T
        v = float(np.sum(site.adjoint * tt))
        # forming tt and summing P o tt err by at most (m + size) eps sum |P| (weight |t||t|') (rounding to first order)
        if v <= 2 * (t.shape[1] + tt.size) * _EPS * np.sum(np.abs(site.adjoint) * (weight * np.abs(t) @ np.abs(t).T)):
            continue
        gain, gain_err = damped_gain(v, site.damping, rtol)
        q += gain * tt
        rel = max(rel, gain_err / gain)
    return Source(q, rel)


_CHUNK = 128    # Jacobian blocks per batched product (`Layer._dense`): (chunk B T, B T) intermediates


@dataclass(frozen=True)
class Layer:
    """A later branch's step Q -> Q + K o (D Q D) + sum_k w_k J_k (D Q D) J_k' (P119 (4.9)): J_k its units' channel
    Jacobians to one output coordinate each, per sequence; the position-diagonal ones (J_k = diag d_k) folded into the
    Hadamard kernel K = sum w_k d_k d_k'."""
    blocks: np.ndarray   # (k, B, T, T): do_{b,s} / da_{b,u}
    weight: np.ndarray   # (k,): sigma_b^2 sigma_o^2 / (units' outputs) per block
    kernel: np.ndarray   # (B T, B T)
    scale: np.ndarray    # (B T,) (C_tt + eps)^-1/2: the branch's input norm on its population Gram

    def _dense(self, x: np.ndarray, adjoint: bool) -> np.ndarray:
        k, b, t, _ = self.blocks.shape
        x, out = x.reshape(b, t, b * t), np.zeros((b, b * t, t))
        for lo in range(0, k, _CHUNK):
            j = self.blocks[lo:lo + _CHUNK]
            j = j.swapaxes(-1, -2) if adjoint else j
            n = len(j)
            z = (j.transpose(1, 0, 2, 3).reshape(b, n * t, t) @ x).reshape(b, n, t, b, t)     # (b, k, s, B, v)
            z = z.transpose(3, 0, 2, 1, 4).reshape(b, b * t, n * t)                        # (B, (b, s), (k, v))
            w = (self.weight[lo:lo + _CHUNK, None, None, None] * j).transpose(1, 0, 3, 2).reshape(b, n * t, t)
            out += z @ w
        return out.reshape(b, b, t, t).transpose(1, 2, 0, 3).reshape(b * t, b * t)

    def __call__(self, q: np.ndarray) -> np.ndarray:
        y = self.scale[:, None] * q * self.scale[None, :]
        return q + self.kernel * y + self._dense(y, False)

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        return x + self.scale[:, None] * (self.kernel * x + self._dense(x, True)) * self.scale[None, :]


def layer(units: Iterable[np.ndarray], weight: np.ndarray, scale: np.ndarray, shape: tuple[int, int]) -> Layer:
    """The `Layer` of sampled units' Jacobians, each (channels, B, T, T, d) on ``shape`` = (B, T), channel j weighted
    ``weight[j]``: blocks zero to the last bit are dropped, position-diagonal ones go to the kernel."""
    b, t = shape
    off = ~np.eye(t, dtype=bool)
    blocks, weights, kernel = [], [], np.zeros((b * t, b * t))
    for jac in units:
        for j, w in zip(jac, weight):
            for c in np.moveaxis(j, -1, 0):
                if not c.any():
                    continue
                if c[:, off].any():
                    blocks.append(c)
                    weights.append(w)
                else:
                    d = np.diagonal(c, axis1=1, axis2=2).reshape(-1)
                    kernel += w * np.outer(d, d)
    return Layer(np.array(blocks).reshape(-1, b, t, t), np.array(weights, dtype=float), kernel, scale)


@dataclass(frozen=True)
class Transport:
    """T: a tangent covariance injected at a block's output (y before alpha) -> the final normalised stream (P119 (4.1)).

    It never forms Pi. Any object with `__call__` (T) and `adjoint` (T*) serves in its place, e.g. an explicit Pi.
    """

    alpha: float               # the injecting block's residual multiplier
    layers: tuple[Layer, ...]  # the later blocks, in forward order
    scale: np.ndarray          # (M,) (C^L_tt + eps)^-1/2: the final RMSNorm (P119 (4.8))

    def __call__(self, q: np.ndarray) -> np.ndarray:
        q = self.alpha ** 2 * q
        for later in self.layers:
            q = later(q)
        return self.scale[:, None] * q * self.scale[None, :]

    def adjoint(self, x: np.ndarray) -> np.ndarray:
        x = self.scale[:, None] * x * self.scale[None, :]
        for later in reversed(self.layers):
            x = later.adjoint(x)
        return self.alpha ** 2 * x


@dataclass(frozen=True)
class Moved:
    """T(Q) of a source and its relative bound (T positive: -rel T(Q) <= T(Q - exact) <= rel T(Q))."""
    t: np.ndarray
    rel: float


def move(source: Source, transport) -> Moved:
    return Moved(transport(source.q), source.rel)


@dataclass(frozen=True)
class Readout:
    """Frozen-residual labels of one sampled training-label pattern (sampling the pattern is unbiased, P118 §7)."""

    rows: int                 # M, the joint rows
    train: np.ndarray         # (N_T,) joint-row indices of the training loss rows
    held: np.ndarray          # (N_H,) joint-row indices of the held-out loss rows
    train_weight: np.ndarray  # (N_T,) loss weights w_i
    held_weight: np.ndarray   # (N_H,) loss weights omega_a
    train_class: np.ndarray   # (N_T,) the sampled training labels
    held_prob: np.ndarray     # (N_H, len(classes)): P(held label = classes[c]); the rest falls on unseen classes
    vocab: int                # K

    def __post_init__(self):
        if np.intersect1d(self.train, self.held).size:
            raise ValueError("training and held-out loss rows must be distinct")
        if not len(self.train) == len(self.train_weight) == len(self.train_class):
            raise ValueError("training rows, weights and labels differ in length")
        if self.held_prob.shape != (len(self.held), len(self.classes)) or len(self.held_weight) != len(self.held):
            raise ValueError("held_prob must be (held rows, observed classes) and held_weight one per held row")
        total = self.held_prob.sum(1)
        tol = 1e-12 * self.held_prob.shape[1]
        if (self.held_prob < 0).any() or (total > 1 + tol).any() or (
                len(self.classes) == self.vocab and (np.abs(total - 1) > tol).any()):
            raise ValueError("held_prob rows must be probabilities (summing to 1 when every class is observed)")

    @property
    def classes(self) -> np.ndarray:
        return np.unique(self.train_class)

    def class_sum(self) -> np.ndarray:
        """(N_T, classes): w_i on its class's column, so z = T(Q)[held, train] @ this (P119 (4.10))."""
        return self.train_weight[:, None] * (self.train_class[:, None] == self.classes[None, :])

    def _embed(self, rows: np.ndarray, cols: np.ndarray, block: np.ndarray) -> np.ndarray:
        out = np.zeros((self.rows, self.rows))
        out[np.ix_(rows, cols)] = block
        return out

    def seed(self) -> np.ndarray:
        """U U': w_i w_j (delta_{c_i c_j} - 1/K) on the training rows (P119 (4.2))."""
        same = self.train_class[:, None] == self.train_class[None, :]
        return self._embed(self.train, self.train, np.outer(self.train_weight, self.train_weight) * (same - 1 / self.vocab))

    def gain_form(self) -> np.ndarray:
        """Symmetric X with a = tr(T(Q) X): omega_a w_i (P(c_a = c_i) - 1/K) / 2 on held x train (P118 (2.4))."""
        prob = self.held_prob[:, np.searchsorted(self.classes, self.train_class)]
        y = np.outer(self.held_weight, self.train_weight) * (prob - 1 / self.vocab) / 2
        return self._embed(self.held, self.train, y) + self._embed(self.train, self.held, y.T)


def gain(moved: Moved, readout: "Readout") -> tuple[float, float]:
    """E a = tr(T(Q) X) over the units' law (``moved`` of the units' mean source) and its certified error.

    |tr(T(E) X)| <= tr(F |X|) for -F <= T(E) <= F, F = rel T(Q).
    """
    x = readout.gain_form()
    w, v = np.linalg.eigh(x)
    return float(np.sum(moved.t * x)), moved.rel * float(np.sum(moved.t * ((v * np.abs(w)) @ v.T)))


@dataclass(frozen=True)
class ClassTangent:
    """z_ac = sum_{i: c_i = c} w_i T(Q)_ai of one head (P119 (4.10)), with ||z_a - exact|| <= err_a."""

    z: np.ndarray  # (N_H, len(classes))
    err: np.ndarray  # (N_H,)
    readout: Readout


def class_tangent(moved: Moved, readout: Readout) -> ClassTangent:
    """Contract a source's T(Q) with the training labels (tau U, P119 (4.5)); never one label at a time.

    For -F <= E' <= F (F = rel T(Q)): |e_a' E' g| <= sqrt(F_aa g'F g), so ||dz_a||^2 <= F_aa tr(F sum_c g_c g_c').
    """
    t, bound = moved.t, moved.rel * moved.t
    sums = readout.class_sum()
    z = t[np.ix_(readout.held, readout.train)] @ sums
    spread = np.sum(bound[np.ix_(readout.train, readout.train)] * (sums @ sums.T))
    return ClassTangent(z, np.sqrt(np.clip(np.diag(bound)[readout.held] * spread, 0, None)), readout)


def curvature(tangents: Sequence[ClassTangent]) -> tuple[float, float]:
    """E b by the distinct-head U-statistic (P118 Th 11) of b(z, z') = sum_a omega_a z_a' H0 z'_a, and its error.

    Unbiased for i.i.d. heads given exact P and T; all copies share one label pattern (P118 §7.2). |x'H0 y| <=
    ||x|| ||y|| / K bounds the error.
    """
    readout = tangents[0].readout
    if len(tangents) < 2 or any(t.readout is not readout for t in tangents):
        raise ValueError("the U-statistic needs at least two heads on one label pattern")
    k, omega = readout.vocab, readout.held_weight
    pair = lambda x, y: np.sum(omega * ((x * y).sum(1) - x.sum(1) * y.sum(1) / k)) / k
    total, acc = 0.0, np.zeros_like(tangents[0].z)
    for t in tangents:
        total += 2 * pair(t.z, acc)
        acc = acc + t.z
    norm = np.array([np.linalg.norm(t.z, axis=1) for t in tangents])
    err = np.array([t.err for t in tangents])
    cross = lambda x, y: x.sum(0) * y.sum(0) - (x * y).sum(0)
    bound = np.sum(omega * (2 * cross(err, norm) + cross(err, err))) / k
    pairs = len(tangents) * (len(tangents) - 1)
    return total / pairs, float(bound / pairs)
