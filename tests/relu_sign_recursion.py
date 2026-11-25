"""The refereed limit recursion for one sign step on a pre-norm ReLU-MLP residual stack (results/pro_answers
HARD_rho_dynamics, its `attention/mlp.py`): batch 1, probe = the training input, frozen embedding and scalar readout. A
deterministic recursion over the blocks (Gauss-Legendre quadrature) for the time-1 writes' Gram ratio rho_1. It is the
width limit of the network only if the sign step exchanges with that limit, which is open (the referee's report).

Stack: h_(l+1) = h_l + c W2_l relu(W1_l h_l / rms(h_l)), entries of W1_l, W2_l of variance s1^2 / n, s2^2 / n, the
stream starting at mean square q0; the step moves each entry of W1_l, W2_l by e1 / n, e2 / n against its gradient's
sign."""
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

ROUNDOFF = 1e-12                                    # the only slack a correlation gets past its range
XG, WG = np.polynomial.legendre.leggauss(64)
XMAX = 9.0
_u, _wu = np.polynomial.legendre.leggauss(48)
UN = 4.5 * (_u + 1)                                 # |N(0, 1)| nodes, weights summing to 1/2


def phi(x):
    return np.exp(-0.5 * x * x) / sqrt(2 * pi)


UW = 4.5 * _wu * phi(UN)


def relu_moments(u):
    """E (Z + u)_+ and E (Z + u)_+^2, Z standard normal."""
    return phi(u) + u * ndtr(u), (1 + u * u) * ndtr(u) + u * phi(u)


def in_unit_interval(value, what):
    """``value`` clipped to [0, 1] after roundoff; ValueError if it is not finite or further outside."""
    if not (np.all(np.isfinite(value)) and np.all(value >= -ROUNDOFF) and np.all(value <= 1 + ROUNDOFF)):
        raise ValueError(f"{what} = {value} is outside [0, 1]")
    return np.clip(value, 0.0, 1.0)


def halfplane(t, om):
    """E[1{x>0} (y+t)_+], E[1{x>0} (y+t)_+^2], E[x_+ (y+t)_+] at each t, (x, y) standard normal with correlation om in
    [0, 1] (`in_unit_interval`: past it by at most ROUNDOFF, clipped). Where y's conditional standard deviation
    sqrt(1 - om^2) is below 1e-7 (om within about 5e-15 of 1) its law is taken as a point mass, an approximation of that
    order."""
    t = np.atleast_1d(np.asarray(t, float))
    om = float(in_unit_interval(om, "the cosine om"))
    sd = sqrt(max(1 - om * om, 0.0))
    kink = np.clip(-t / max(om, 1e-300), 0.0, XMAX)     # the x integral split at the ReLU kink
    out = np.zeros((3, t.size))
    for lo, hi in ((np.zeros_like(kink), kink), (kink, np.full_like(kink, XMAX))):
        half = (hi - lo) / 2
        x = lo[:, None] + half[:, None] * (XG[None, :] + 1)
        w = half[:, None] * WG[None, :] * phi(x)
        m = om * x + t[:, None]
        if sd < 1e-7:
            a, b = np.maximum(m, 0), np.maximum(m, 0) ** 2
        else:
            first, second = relu_moments(m / sd)
            a, b = sd * first, sd * sd * second
        out += np.stack([(w * a).sum(1), (w * b).sum(1), (w * x * a).sum(1)])
    return out


def block(om, mu_s, e1th, s1, s2):
    """One block's scalars at input cosine ``om``: the drift coefficient, kappa, the init write's mean square and its
    cross moment with the init stream."""
    tp = (mu_s * UN - e1th) / s1
    fp, fm, f0 = halfplane(tp, om), halfplane(-tp, om), halfplane(np.zeros(1), om)
    kap = s1 * (UW * (fp[0] + fm[0])).sum()
    nbar = -s1 * s2 * (UW * UN * (fp[0] - fm[0])).sum()
    m2 = (UW * (fp[1] + fm[1])).sum() + 0.5 - f0[1, 0]
    c11 = (UW * (fp[2] + fm[2])).sum()
    return nbar, kap, s2 * s2 * s1 * s1 * m2, s2 * s2 * s1 * s1 * c11


def rho_1(L, c, s1, s2, e1, e2, q0):
    """The recursion's time-1 write Gram ratio: off-diagonal over (L - 1) times diagonal."""
    q = q0 + np.arange(L + 1) * c * c * s1 * s1 * s2 * s2 / 2
    nb, kp, hat = np.zeros(L), np.zeros(L), np.zeros(L)
    ed = np.zeros((L, L))
    sum_hat = sum_cov = sum_dd = msum = 0.0
    for l in range(L):
        s = sqrt(q0 + c * c * (sum_hat + sum_dd))
        om = (q0 + c * c * sum_cov) / (s * sqrt(q[l]))
        mu_s = -(c * c * s1 * s1 * s2 / (s * sqrt(q[l]))) * msum / sqrt(q[l + 1])
        nb[l], kp[l], hat[l], cov = block(om, mu_s, e1 * sqrt(2 / pi) * om, s1, s2)
        r = in_unit_interval(np.sqrt(q[1:l + 2] / q[l + 1]), "the stream-gradient correlation r")
        row = (r * nb[:l + 1] * nb[l] + e2 * sqrt(2 / pi) * r * (nb[:l + 1] * kp[l] + nb[l] * kp[:l + 1])
               + e2 * e2 * kp[:l + 1] * kp[l] * (2 / pi) * np.arcsin(r))
        ed[l, :l + 1] = row
        ed[:l + 1, l] = row
        sum_hat += hat[l]
        sum_cov += cov
        sum_dd += 2 * row[:l].sum() + row[l]
        msum += (nb[l] + e2 * sqrt(2 / pi) * kp[l]) * sqrt(q[l + 1])
    rho = (ed.sum() - np.trace(ed)) / ((L - 1) * (hat.sum() + np.trace(ed)))
    if not np.isfinite(rho):
        raise ValueError(f"rho_1 = {rho} is not finite")
    return rho


# The P401 horizon reference (results/pro_answers/verify/P401.md, `P401.d/ref.py`, refereed): the same stack with W1
# frozen and branch c = a / L as a -> 0, batch 1, probe = the training input, a linear loss of slope chi_t at step t,
# Adam (betas, bias-corrected) on W2 at normalized step eta_t and damping eps_hat. Every block's write moves by the
# same F_t(r) of its read coordinate r, so rho_t = V_t / (H0 + V_t), V_t = E F_t(r)^2, H0 = s1^2 s2^2 / 2.

_zx, _zw = np.polynomial.legendre.leggauss(200)
ZN = 4.5 * (_zx + 1)                                    # the active half of a standard normal
ZW = 4.5 * _zw * phi(ZN)


def adam_weights(betas, t):
    """Bias-corrected first- and second-moment weights on gradients 1..t."""
    return [(1 - b) * b ** (t - np.arange(1, t + 1)) / (1 - b ** t) for b in betas]


def horizon_drift(r, chis, etas, betas, s1, s, eps_hat):
    """F_t(r) at t = len(chis) for each read coordinate r (stream RMS s): g_k = r chi_k X / s, X = s1 z_+."""
    r = np.asarray(r, float)[:, None]
    X = s1 * ZN[None, :]
    total = np.zeros(r.shape[0])
    for j in range(1, len(chis) + 1):
        p, q = adam_weights(betas, j)
        P, Q = float(p @ chis[:j]), sqrt(float(q @ np.square(chis[:j])))
        total += etas[j - 1] * (ZW * X * (r * X * P / s) / (np.abs(r) * X * Q / s + eps_hat)).sum(1)
    return total


def horizon_rho(V, s1, s2):
    return V / (s1 * s1 * s2 * s2 / 2 + V)


def cancelling_slope(betas, horizon):
    """k* where slopes +1 then -k (constant lr) return the sign-limit drift sum_j P_j / Q_j to 0 at ``horizon``."""
    def drift(k):
        chis = np.array([1.0] + [-k] * (horizon - 1))
        return sum(float(p @ chis[:j]) / sqrt(float(q @ np.square(chis[:j])))
                   for j in range(1, horizon + 1) for p, q in [adam_weights(betas, j)])
    return brentq(drift, 0.5, 1.5)
