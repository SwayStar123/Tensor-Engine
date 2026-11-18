"""Gaussian readout elimination through a coordinatewise first step, at fixed head dimension (P118 Th 2, P119 §3-4).

One step theta_p -= eta_p psi_e(G_p), psi_e(g) = g / (|g| + e) (e = 0: sign; e the effective damping, P118 §1.1, in the
O(1) units below), with a BP-like Gaussian readout R and frozen residuals r_i = 1/K - e_{c_i}. Given the hidden tape R
makes (G_p, a held tangent) jointly Gaussian, so psi never acts on a sampled readout: E_R[tangent_a] =
-sum_i w_i r_i tau_ai with tau_ai = sum_p eta_p S_ai^p L_e(Gamma_p) (P118 (2.2)-(2.3)), L_e(v) = E psi_e'(sqrt(v) Z),
S_ai^p = <D_ap, D_ip> and Gamma_p = sum_ij w_i w_j r_i.r_j S_ij^p (n^2-scaled: O(1)).

Inputs: torch float64, leading axes batch heads; M joint positions (held and training rows' tokens), K classes.
* C (M, M): covariance of the projection's stream input coordinate x_u = N(x_u)_beta (PSD, any rank).
* P (M, M) = T*(U U^T): T(Q)_ai = sum_ss' Pi_(a,s),(i,s') Q_ss' transports a tangent covariance at the block output y
  to the final normalised rows, U U^T = `Labels.gram` on the training rows. Pi is taken w.r.t. y before its residual
  factor, so it carries alpha^2 and nothing else does (P119's extra alpha^2 in (2.1)-(4.7) is a double count).
* J (H, j, c, M, M): a head's local Jacobian J[h, j, c, s, u] = d o_{s,c} / d a_{u,j} (projection channel j, output
  channel c), from the head's own primitives (attention or delta rule alike).
* iso = n Var(W_o entry) = sigma_o^2 d_h / d_v (P119 (2.2) at W_o's fan-in H d_v).

Sources Q (M, M) per head live in the transport's input space: tau U = T(mean_h Q_h) U per unit rate and coordinate
count (P119 (4.5)); z = (tau restricted to held x training rows) @ `Labels.weights` feeds `gain` and `curvature`
(class sums (4.10): no K-sized array). Projection sources are range-projected (3.5), so T(Q) entries are not tau_ai
(under sign those diverge), only their label contraction tau U is: contract labels before reading them. (tau U is z's
1/K sum_c z_c - z on the observed classes; with every class observed, z is fixed up to a constant over classes, which
gain and curvature do not read.)

Exact: every identity, given C, P and the heads. Certified (`Certified.error`): the one-dimensional quadratures, as the
trapezoid rule on s = e^u (Trefethen & Weideman 2014, Thm 5.1, with strip bounds from |1 + a e^{2iy}| >= (1 + a) cos y
per factor), discarded nodes by explicit envelopes and float64 summation, given the computed eigendecompositions
(eigensolver rounding is not enclosed; eigenvalues below `_rank_cut` count as zero). A source's error is a Loewner
bound: the exact Q is in [Q - E, Q + E], so |T(Q - Q~)_ai| <= sqrt(T(E)_aa T(E)_ii). Sampling error (heads, label
pattern) is not in it: a call on independent heads is one unbiased replica given C and P. Assumed: `BACKWARD_ISOTROPY`
(sources), `TANGENT_SELF_AVERAGING` (curvature).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import special

from ..assumptions import Stated
from ..errors import LimitRefusal

TOL = 1e-10                                 # target relative quadrature error (the returned bound is what holds)
CHUNK = 256                                 # quadrature nodes per pass
_CSTAR = 2 * math.sqrt(2) / math.pi         # P119 (3.1)
_EPS = torch.finfo(torch.float64).eps
_MU_SERIES = 40.0                           # `_mu` switches to its asymptotic series here
_MU_REL = 2.0 ** 16 * _EPS                  # `_mu`'s relative error: (pi/2) 40 eps + rounding over mu(40) > 1.2e-3
_ATOM = ("sign step on a coordinate whose frozen-residual gradient is identically zero: a sign atom, decided by "
         "subleading terms (P118 §3.1)")

BACKWARD_ISOTROPY = Stated(
    "head backward isotropy",
    "P119 (2.2)-(2.3), (2.9): a head's output block sees the backward kernel isotropically, W_oh^T K_as^T K_is' W_oh -> "
    "n Var(W_o) Pi_(a,s),(i,s') I (one output coordinate's diagonal -> Pi), and the head's stream input coordinate is "
    "N(0, C) independently of the head. Not derived (P119 referee: deviation ~ n^-1/2 at depth 2).")
TANGENT_SELF_AVERAGING = Stated(
    "tangent self-averaging",
    "P118 (3.2)-(3.3): a group's held logit tangent concentrates on its mean over the readout (a mean of independent "
    "head terms of finite second moment), so its curvature is the square of the mean tangent. Not derived for "
    "attention or delta-rule groups.")


@dataclass(frozen=True)
class Certified:
    value: torch.Tensor
    error: torch.Tensor             # bound on |exact - value| (a Loewner bound for a source matrix)
    stated: tuple[Stated, ...] = ()


@dataclass(frozen=True)
class Labels:
    """A training-label pattern over its observed classes."""
    classes: torch.Tensor           # (m,) observed class ids
    weights: torch.Tensor           # (N_T, m): w_i [c_i = c]
    gram: torch.Tensor              # (N_T, N_T): w_i w_j r_i.r_j = w_i w_j ([c_i = c_j] - 1/K)
    vocab: int


def labels(classes: torch.Tensor, w: torch.Tensor, vocab: int) -> Labels:
    observed, index = torch.unique(classes, return_inverse=True)
    weights = w[:, None] * torch.nn.functional.one_hot(index, len(observed)).to(w.dtype)
    return Labels(observed, weights, weights @ weights.T - torch.outer(w, w) / vocab, vocab)


def _mu(z: torch.Tensor) -> torch.Tensor:
    """mu(z) = int_0^inf e^-w w^2 / (w^2 + z^2) dw to relative error below `_MU_REL`: 1 - z f(z), f(z) = Ci(z) sin z -
    (Si(z) - pi/2) cos z, below `_MU_SERIES` (Si - pi/2 cancels to ~ z eps absolute; mu > 1e-3 there); above it the
    series sum_{k=1}^{19} (-1)^(k+1) (2k)! / z^(2k), whose remainder is at most 40! / z^40 (1/(1 + t^2) expanded
    in f = int e^{-zt} / (1 + t^2) dt)."""
    x = z.cpu().numpy()
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        si, ci = special.sici(x)
        near = 1 - x * (ci * np.sin(x) - (si - np.pi / 2) * np.cos(x))
        inv = 1 / np.maximum(x, _MU_SERIES) ** 2
        far = sum((-1) ** (k + 1) * math.factorial(2 * k) * inv ** k for k in range(19, 0, -1))
    mu = np.where(x >= _MU_SERIES, far, np.where(x > 0, near, 1.0))
    return torch.as_tensor(mu, dtype=z.dtype, device=z.device)


def _rounding(count: int, total: torch.Tensor) -> torch.Tensor:
    """Float64 rounding of a sum of ``count`` positive terms totalling ``total``, mu's included (to `_MU_REL`)."""
    return ((32 + math.log2(count)) * _EPS + _MU_REL) * total


def damped_slope(v: torch.Tensor, e: float, tol: float = TOL) -> Certified:
    """L_e(v) = E psi_e'(sqrt(v) Z), L_e(0) = 1/e. For e > 0 by P119 (3.1), c* int mu(sqrt2 e s) e^{-v s^2} ds on
    s = e^u: on |Im u| <= pi/8 the integrand is at most the real one at v cos(pi/4) over cos(pi/8), and
    L_e(v cos 2b) <= L_e(v) / cos 2b."""
    v = torch.as_tensor(v, dtype=torch.float64)
    if (v < 0).any():
        raise ValueError("a gradient variance is negative")
    if e == 0:
        if (v == 0).any():
            raise LimitRefusal(_ATOM)
        value = math.sqrt(2 / math.pi) * v.rsqrt()
        return Certified(value, 4 * _EPS * value)
    pos = v > 0
    v1 = torch.where(pos, v, 1.0)
    b = math.pi / 8
    strip = 1 / (math.cos(b) * math.cos(2 * b))
    h = 2 * math.pi * b / math.log1p(8 * strip / tol)
    low = 1 / (_CSTAR * (e + 2 * torch.sqrt(2 * v1 / math.pi)))            # P118 (2.5), over c*
    lo = torch.log(tol / 4 * low * math.expm1(h) / h)                       # left nodes: F <= e^u
    reach = torch.log(math.sqrt(math.pi) / 2 / v1.sqrt() / (tol / 4 * low)).clamp(min=0.5)
    hi = 0.5 * torch.log(reach / v1)                                        # right nodes: past the peak, F decreasing
    count = int(((hi - lo) / h).ceil().max()) + 1
    u = lo[..., None] + h * torch.arange(count, dtype=torch.float64)
    s = u.exp()
    plain = h * s * torch.exp(-v1[..., None] * s * s)
    q = (_mu(math.sqrt(2) * e * s) * plain).sum(-1)
    tails = (h * lo.exp() / math.expm1(h)
             + math.sqrt(math.pi) / 2 / v1.sqrt() * torch.special.erfc(v1.sqrt() * s[..., -1]))
    disc = 2 * strip / math.expm1(2 * math.pi * b / h)
    error = tails + disc * (q + tails) / (1 - disc) + _rounding(count, q)
    return Certified(torch.where(pos, _CSTAR * q, 1 / e), torch.where(pos, _CSTAR * error, _EPS / e))


def _root(C: torch.Tensor) -> torch.Tensor:
    """R with R R^T = C (eigen-factor, any rank)."""
    lam, vec = torch.linalg.eigh(C)
    if (lam < -C.shape[-1] * _EPS * lam.abs().amax(-1, keepdim=True)).any():
        raise ValueError("the stream covariance is not positive semidefinite")
    return vec * lam.clamp(min=0).sqrt()[..., None, :]


def _rank_cut(lam: torch.Tensor) -> torch.Tensor:
    """Eigenvalues at most this are a numerical null space (`torch.linalg.matrix_rank`'s default)."""
    return lam.shape[-1] * _EPS * lam.amax(-1, keepdim=True).clamp(min=0)


def _range_weights(lam: torch.Tensor, keep: torch.Tensor, e: float, tol: float):
    """g_k = int_0^inf mu(sqrt2 e s) prod_l (1 + 2 lam_l s^2)^-1/2 (1 + 2 lam_k s^2)^-1 ds over the kept range, and
    its error. On s = e^u the integrand F_k is at most cos(b)^-(r/2 + 1 + [e > 0]) times its real value on |Im u| <= b;
    F_k <= e^u, and <= e^u prod_l (2 lam_l s^2)^-1/2 (2 lam_k s^2)^-1; g_k >= L_e(2 lam_k + tr M) / c*."""
    rank = keep.sum(-1)
    if e == 0 and (rank == 0).any():
        raise LimitRefusal(_ATOM)
    lam = torch.where(keep, lam, 0.0)
    order = rank.double() + 1
    power = rank.double() / 2 + 1 + (e > 0)
    b = min(math.pi / 4, 1 / math.sqrt(float(power.max())))
    strip = math.cos(b) ** -power
    h = 2 * math.pi * b / math.log1p(8 * float(strip.max()) / tol)
    low = 1 / (_CSTAR * (e + 2 * torch.sqrt(2 * (2 * lam + lam.sum(-1, keepdim=True)) / math.pi)))
    target = torch.where(keep, tol / 4 * low, math.inf)
    lo = torch.log(target.amin(-1).clamp(max=1.0) * math.expm1(h) / h)
    log2lam = torch.where(keep, torch.log(2 * lam.clamp(min=_EPS)), 0.0)
    envelope = -0.5 * log2lam.sum(-1, keepdim=True) - log2lam                # log of the right envelope's constant
    geometric = torch.log(h / torch.expm1(order * h))[..., None]
    hi = torch.where(keep, (envelope + geometric - torch.log(target.clamp(max=1e300))) / order[..., None], -math.inf)
    count = int(((hi.amax(-1) - lo).clamp(min=h) / h).ceil().max()) + 1
    q = torch.zeros_like(lam)
    for start in range(0, count, CHUNK):
        u = lo[..., None] + h * torch.arange(start, min(start + CHUNK, count), dtype=torch.float64)
        s = u.exp()
        a = 2 * (s * s)[..., None] * lam[..., None, :]                      # (..., nodes, M)
        base = torch.exp(u - 0.5 * (torch.log1p(a) * keep[..., None, :]).sum(-1))
        q += (h * (_mu(math.sqrt(2) * e * s) * base)[..., None] / (1 + a)).sum(-2)
    last = (lo + h * (count - 1))[..., None]
    tails = h * lo.exp()[..., None] / math.expm1(h) + torch.exp(envelope + geometric - order[..., None] * last)
    disc = (2 * strip / math.expm1(2 * math.pi * b / h))[..., None]
    error = tails + disc * (q + tails) / (1 - disc) + _rounding(count, q)
    return torch.where(keep, q, 0.0), torch.where(keep, error, 0.0)


def range_moment(A: torch.Tensor, C: torch.Tensor, e: float, tol: float = TOL) -> Certified:
    """M_A^+ = E[x_+ x_+^T L_e(x^T A x)], x ~ N(0, C), x_+ its part in the range of M = R^T A R (R R^T = C): P119
    (3.2)'s determinant integral restricted to that range, (3.5). The null part, which diverges under sign, is
    dropped; that is exact for every label-contracted tangent (P119 §4.1)."""
    root = _root(C)
    form = root.mT @ A @ root
    lam, vec = torch.linalg.eigh((form + form.mT) / 2)
    weights, error = _range_weights(lam, lam > _rank_cut(lam), e, tol)
    basis = root @ vec
    return Certified(_CSTAR * (basis * weights[..., None, :]) @ basis.mT,
                     _CSTAR * (basis * error[..., None, :]) @ basis.mT)


def variance_form(J: torch.Tensor, P: torch.Tensor, iso: float) -> torch.Tensor:
    """A_j = iso sum_c J_c^T P J_c (H, j, M, M): a projection coordinate's gradient variance is x^T A_j x (P119 (4.3))."""
    return iso * (J.mT @ P @ J).sum(2)


def projection_source(J: torch.Tensor, P: torch.Tensor, C: torch.Tensor, iso: float, e: float,
                      tol: float = TOL) -> Certified:
    """Q_h = sum_j iso sum_c J_c M_{A_j}^+ J_c^T (H, M, M): a head's source, its input coordinate integrated out exactly
    (P119 (4.3)-(4.4))."""
    moment = range_moment(variance_form(J, P, iso), C, e, tol)

    def push(m):
        return iso * (J @ m[:, :, None] @ J.mT).sum((1, 2))
    return Certified(push(moment.value), push(moment.error), (BACKWARD_ISOTROPY,))


def direct_source(T: torch.Tensor, P: torch.Tensor, scale: float, e: float, tol: float = TOL) -> Certified:
    """Q = scale T T^T L_e(scale tr(P T T^T)) (..., M, M) for a parameter with no input coordinate left: a head's
    tangent T (..., M, d) per coordinate (P119 (4.7)), or W_o's head output column o_c with d = 1, scale = 1 (4.6)."""
    gram = T @ T.mT
    slope = damped_slope(scale * (P * gram).sum((-2, -1)), e, tol)
    return Certified(scale * gram * slope.value[..., None, None], scale * gram * slope.error[..., None, None],
                     (BACKWARD_ISOTROPY,))


def coordinate_tangent(S: torch.Tensor, gamma: torch.Tensor, rate: torch.Tensor, e: float,
                       tol: float = TOL) -> Certified:
    """tau_ai = sum_p eta_p S_ai^p L_e(Gamma_p) (N_H, N_T) from explicit coordinates' S (P, N_H, N_T) and Gamma (P,)
    (P118 Th 2)."""
    slope = damped_slope(gamma, e, tol)
    return Certified(torch.einsum("p,pai->ai", rate * slope.value, S),
                     torch.einsum("p,pai->ai", rate.abs() * slope.error, S.abs()))


def gain(z: Certified, held: torch.Tensor, omega: torch.Tensor, vocab: int) -> Certified:
    """E a = sum_a omega_a (sum_c pi_ac z_ac - sum_c z_ac / K), averaged over z's independent sets (S, N_H, m);
    ``held`` (N_H, m): the held rows' label probabilities on the observed classes (P118 (2.4))."""
    coef = omega[:, None] * (held - 1 / vocab)
    return Certified((coef * z.value).sum((-2, -1)).mean(0), (coef.abs() * z.error).sum((-2, -1)).mean(0))


def _pair(x: torch.Tensor, y: torch.Tensor, omega: torch.Tensor, vocab: int, sign: int) -> torch.Tensor:
    """sum_a omega_a / K (sum_c x_ac y_ac + sign x_a. y_a. / K) over trailing (N_H, m)."""
    rows = (x * y).sum(-1) + sign * x.sum(-1) * y.sum(-1) / vocab
    return (omega * rows).sum(-1) / vocab


def curvature(z: Certified, omega: torch.Tensor, vocab: int) -> Certified:
    """E b = sum_a omega_a / K (|z_a|^2 - (sum_c z_ac)^2 / K) (P118 (3.2), P119 (4.10)) by the distinct-set U-statistic
    over z's independent sets (S >= 2, P118 Th 11): unbiased for the square of the mean tangent. Every set must share
    the label pattern, C and P (one replica's)."""
    sets = z.value.shape[0]
    if sets < 2:
        raise ValueError("the curvature U-statistic needs at least two independent head sets")
    total, err = z.value.sum(0), z.error.sum(0)
    size = z.value.abs()

    def distinct(x, y, xs, ys, sign):
        return _pair(x, y, omega, vocab, sign) - _pair(xs, ys, omega, vocab, sign).sum(0)
    value = distinct(total, total, z.value, z.value, -1)
    bound = 2 * distinct(err, size.sum(0), z.error, size, 1) + distinct(err, err, z.error, z.error, 1)
    pairs = sets * (sets - 1)
    return Certified(value / pairs, bound / pairs, (TANGENT_SELF_AVERAGING,))
