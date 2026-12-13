"""A certified absolute bound on the executed Sinkhorn map's column-sum gradient over i.i.d. N(0, sigma^2) logits.

A cotangent constant along the rows, G_ij = c_j (copied streams), reaches the logits only through the final column
sums C_j = s_j / (s_j + eps): h = sum_j c_j g_j, g_j = dC_j / dZ_ab, exactly 0 at eps = 0 (C = 1 for every Z). With
G = max_j |g_j|, E[h^2 | Z] = g^T Sigma g <= n ||Sigma||_2 G^2, so E h^2 <= ||S||_2 E G^2 (S = 1 1^T (x) Sigma, the
cotangent's second moments over the n^2 entries, has ||S||_2 = n ||Sigma||_2).

E G^2 (results/pro_answers/P477, referee 2026-12-13, sections 3.3-3.6): a monotone bulk recursion bounds G over every Z
whose largest row range omega is at most 2R (Birkhoff contraction tanh R of the marginal defects and log-tangents, a
reweighting bound, the floor of the marginals), for every T >= 20 through a certified Perron majorant past step 38;
shells of width 0.05 in omega, P(omega > w) <= n C(n, 2) erfc(w / 2), up to omega_c = min(60, 3 / sigma); beyond it the
global |g_j| <= C_j max |d log y| <= 4^T (`Sinkhorn.lipschitz`'s chain: the softmax and each of the 2T - 1
normalisations at most double a log-tangent), times P(omega > omega_c). Arithmetic is arb, outward rounded; the
Perron vector is found in float and enters only through inequalities arb verifies.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from flint import arb, ctx

from .errors import FirstStepRefused

STREAMS = 4
MIN_ITERS = 20
TAIL_START = 2 * MIN_ITERS - 2     # the recursion's step at T = 20, from which one majorant covers every T
BULK_RADIUS = arb("1.5")           # the bulk recursion contracts for R <= 1.5
SHELL = arb("0.05")
SHELL_CUT = arb(60)
PREC = 200


def _up(x):
    return arb(x.upper())


def _lo(x):
    return arb(x.lower())


def _max(*xs):
    out = _up(arb(xs[0]))
    for x in xs[1:]:
        if _up(arb(x)) > out:
            out = _up(arb(x))
    return out


def _bulk(radius, eps):
    """max_j |g_j| over every Z with omega <= 2 ``radius``, every T >= 20 (None: the majorant does not certify)."""
    kappa = _up(radius.tanh())
    lam_prev, lam = arb(0), _up(2 * radius)
    floor = _lo((-2 * radius).exp())
    gam_prev, gam = arb(0), _up(eps / (floor + eps))
    t_prev, t, osc, omega = arb(0), arb(1), arb(1), arb(1)
    gammas = [gam]
    for _ in range(TAIL_START):
        lam_new = _up(kappa * lam + gam_prev * lam_prev)
        osc_new = _up(kappa * osc + 2 * kappa * gam * t + 2 * gam_prev * t_prev + 2 * (1 - (-lam).exp()) * omega)
        t_new = _up(gam * t + osc_new)
        omega = _max(omega, 2 + kappa * (1 + omega) + 2 * gam * t)
        floor = _lo(floor / (floor + eps) * (-lam_new).exp())
        lam_prev, lam, gam_prev, gam = lam, lam_new, gam, _up(eps / (floor + eps))
        t_prev, t, osc = t, t_new, osc_new
        gammas.append(gam)
    at_start = _up(gam * t)
    state = [lam, lam_prev, osc, t, t_prev]
    gbar, omega_hat = _max(*gammas, 3 * eps), _up(omega * 2 + 10)
    for _ in range(6):
        m = [[kappa, gbar, 0, 0, 0], [1, 0, 0, 0, 0], [2 * omega_hat, 0, kappa, 2 * kappa * gbar, 2 * gbar],
             [2 * omega_hat, 0, kappa, 2 * kappa * gbar + gbar, 2 * gbar], [0, 0, 0, 1, 0]]
        mf = np.array([[float(arb(x).mid()) for x in row] for row in m])
        rho_float = max(np.linalg.eigvals(mf).real)
        if rho_float >= 1:
            return None
        rho = arb((1 + rho_float) / 2)
        pi = np.linalg.solve((float(rho.mid()) * np.eye(5) - mf).T, np.ones(5))
        if not (pi > 0).all():
            return None
        pia = [arb(float(p)) for p in pi]
        if not all(sum((arb(m[r][c]) * pia[r] for r in range(5)), arb(0)) - rho * pia[c] <= 0 for c in range(5)):
            return None
        level = _up(sum((pia[c] * state[c] for c in range(5)), arb(0)))
        lam_bar, t_hat = _max(lam, level / pia[0]), _max(t, level / pia[3])
        floor_holds = 2 * eps * lam_bar.exp() <= arb("0.5") and floor >= (-lam_bar).exp() / 2
        gam_need = _up(eps / ((-lam_bar).exp() / 2 + eps))
        omega_need = _up((2 + kappa + 2 * gbar * t_hat) / (1 - kappa))
        if floor_holds and gam_need <= gbar and omega_need <= omega_hat and omega <= omega_hat:
            return _max(at_start, gbar * t_hat)
        gbar, omega_hat = _max(gbar, gam_need), _max(omega_hat, omega_need * arb("1.01"))
    return None


def gradient_moment(iters: int, eps: float, sigma: float, power: int = 2) -> float:
    """An upper bound on E max_j |dC_j / dZ_ab|^power (any a, b), refused where the bulk recursion does not certify."""
    if iters < MIN_ITERS:
        raise FirstStepRefused(f"sinkhorn column defect: {iters} iterations; its bound is uniform from {MIN_ITERS}")
    return 0.0 if eps == 0 else _moment(iters, eps, sigma, power)


@functools.cache
def _moment(iters: int, eps: float, sigma: float, power: int) -> float:
    saved = ctx.prec
    ctx.prec = PREC
    try:
        e, s = arb(eps), arb(sigma)
        cut = SHELL_CUT if sigma == 0 or SHELL_CUT < 2 * BULK_RADIUS / s else 2 * BULK_RADIUS / s
        pairs = STREAMS * STREAMS * (STREAMS - 1) // 2

        def tail(w):
            p = _up(pairs * arb(w / 2).erfc())
            return p if p < 1 else arb(1)
        total, w = arb(0), arb(0)
        while w < cut:
            w = w + SHELL if w + SHELL < cut else cut
            bound = _bulk(s * w / 2, e)
            if bound is None:
                raise FirstStepRefused(f"sinkhorn column defect: the bulk recursion does not certify at logit range "
                                       f"{float((s * w).mid()):.3g}")
            total = _up(total + bound ** power * tail(w - SHELL))
        total = _up(total + arb(4) ** (power * iters) * tail(cut))
        return math.nextafter(float(total.upper()), math.inf)     # rounded up, never to 0
    finally:
        ctx.prec = saved
