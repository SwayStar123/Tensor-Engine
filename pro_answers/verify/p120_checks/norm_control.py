"""Answer section 2.8: a finite Gaussian lattice is not a probability measure. E sum p^2 at V = 10^6, sigma = 0.5 with a
deliberately coarse inner step k = 1 (lattice mass A_J - 1 ~ 5e-9), three ways:
  normalised  weights nu_j / A_J, G_0 = 1 - H      (what PR #295 does)
  answer (40) unnormalised weights, G_0 = A_J - H
  wrong       unnormalised weights, G_0 = 1 - H    (the prompt's scheme taken literally)
against the mpmath reference."""
import mpmath as mp
import numpy as np
from scipy.special import logsumexp

import ref

V, SIGMA = 10**6, 0.5


def q(k, mode):
    z = k * np.arange(-int(14 / k), int(14 / k) + 1)
    logw = np.log(k) - z * z / 2 - 0.5 * np.log(2 * np.pi)
    mass = np.exp(logsumexp(logw))
    if mode == "normalised":
        logw = logw - np.log(mass)
    u = np.arange(-60, 20, 1 / 16)
    x = u[:, None] + SIGMA * z[None, :]
    h = (np.exp(logw)[None, :] * -np.expm1(-np.exp(x))).sum(axis=1)
    g0 = {"normalised": 1 - h, "answer": mass - h, "wrong": 1 - h}[mode]
    log_g2 = logsumexp(logw[None, :] + 2 * x - np.exp(x), axis=1)
    if mode == "answer":
        log_g0 = np.log(mass) + np.log1p(-h / mass)
    else:       # past H = 1 the wrong G_0 = 1 - H turns negative: clamp to a tiny positive value to get a number
        log_g0 = np.log1p(-np.minimum(h, 1 - 1e-300))
    return V * np.exp(logsumexp(log_g2 + (V - 1) * log_g0)) / 16, mass


exact = V * ref.moments(V, 0, 0, SIGMA, [((2,), 0)])[(2,), 0]
print(f"reference E sum p^2 = {mp.nstr(exact, 17)}")
for k in (1.0, 0.75, 0.5):
    for mode in ("normalised", "answer", "wrong"):
        val, mass = q(k, mode)
        print(f"k={k} lattice mass-1={mass - 1:.2e} {mode:10s} {val:.15e} rel err {float(abs(val / exact - 1)):.2e}")
