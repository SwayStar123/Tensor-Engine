"""How a gradient spreads over a preconditioner's eigenbasis: random-matrix theory for SOAP's spread.

`calculus.Rotated` (SOAP) rotates the gradient G into the eigenbases of L = EMA(G G^T) and R = EMA(G^T G) and runs
Adam there. Its drift depends on how many rotated coordinates carry the gradient's mass on each side: the
participation ratio of the energy e_i = |q_i^T G|^2 (i over the side's eigenvectors, summed over the other side),
PR = (sum e)^2 / sum e^2, which grows like fan^spread. This module derives PR, and so the spread, from the
gradient's covariance spectra. Nothing here is fitted or measured; the spectra are its structural inputs.

Model (stated assumptions: `GAUSSIAN_GRADIENT`). G_t = P^-1/2 sum_{p <= P} delta_p x_p^T, with the backward signals
delta ~ N(0, S_d) and the layer inputs x ~ N(0, S_x) independent over positions p and steps; the statistics are
L = sum_s c_s G_s G_s^T with c_s ~ beta^(t - s); the gradient measured is a fresh one, independent of L; the
eigenbasis is the exact eigenbasis of L (the refresh interval and the damping are ignored).

Derivation, for the left (output) side with S_d eigenvalues lam_i and S_x eigenvalues mu_j.
1. *One step's samples.* For fixed X (the P x fan_in matrix of inputs) and any orthonormal basis q, the energy is
   e_i = |sum_p z_ip x_p|^2 / P with z_ip = q_i^T delta_p, so given the basis e_i = lam_i z_i^T A z_i for the Gram matrix
   A = X X^T / P. For independent Gaussian z_i, E e_i = d_i tr A and E e_i^2 = d_i^2 ((tr A)^2 + 2 tr A^2) with
   d_i = q_i^T S_d q_i. Moments over X: E (tr A)^2 = Q = t1^2 + 2 t2 / P and E tr A^2 = R = t1^2 / P + (1 + 1 / P) t2
   (t1 = tr S_x, t2 = tr S_x^2). So, as ratios of expectations,

       PR = (u Q + 2 R) / (Q + 2 R),    u = (sum_i d_i)^2 / sum_i d_i^2,    k = Q / R,

   and k, the *effective number of independent samples a step contributes* (1 for one position, P for
   inputs of high participation), is also what the statistics L count: G G^T = sum_{pq} delta_p delta_q^T A_pq
   is a sum of k independent N(0, S_d) outer products (the eigenvectors of A rotate delta_p into independent copies).
2. *Which basis.* The d_i = q_i^T S_d q_i of any orthonormal basis are a doubly stochastic image of the lam_i, so
   they are majorised by them and sum_i d_i^2 is largest in S_d's own eigenbasis (d_i = lam_i): the PR of any
   other basis, a sample eigenbasis included, is never below the population one. The sample eigenbasis of
   L = sum_j c_j w_j w_j^T (w_j ~ N(0, S_d), the k samples of every step weighted by the EMA) mixes the population
   directions. Its overlaps follow from the deterministic equivalent of the resolvent (Silverstein; the
   Ledoit-Peche oracle eigenvalues): with kappa(z) = sum_j c_j / (1 + c_j delta(z)) and
   delta(z) = sum_i lam_i / (kappa lam_i - z), the sample eigenvalue density is Im tr (kappa S_d - z)^-1 / pi and
   the density weighted by d is Im delta(z) / pi, so d(x) = Im delta / Im tr (kappa S_d - z)^-1. With fewer samples
   than dimensions L has a null space: its eigenvectors there are generic, each with d = (energy in the null space) /
   (their number), the energy being sum_i lam_i / (1 + y lam_i) with y solving sum_i y lam_i / (1 + y lam_i) = the
   number of samples.
3. *Exponent.* For lam_i = i^-a and fan n (the left fan growing, a width-independent), sum d = tr S_d ~ n^(1-a)
   (a < 1), and the population basis has sum lam^2 = O(1) when a > 1/2: PR ~ n^(2 (1 - a)); a < 1/2: PR ~ n; a > 1:
   PR = O(1). So spread = clip(2 (1 - a), 0, 1) (`spread_exponent`). The sample basis changes constants, not this
   exponent, as long as it identifies the leading directions: the top direction rises above the noise floor of
   the sample covariance when n_eff lam_1 / tr S_d >~ 1 (`identification`), i.e. n_eff >~ n^(1-a). Where it does not
   (n_eff = O(1) and a < 1) every sample direction is mixed, d_i -> tr S_d / n and PR -> n: spread 1.

Approximations (so a mismatch with a trained network can be traced): Gaussian entries; steps independent (no
gradient signal that persists across steps, no drift of S_d, S_x); fresh gradient independent of the eigenbasis;
equal weights over a step's rounded k samples (the true Gram spectrum of A is not flat); ratios of expectations
(the mean of per-realisation PR is ~10-25% larger, Jensen); exponents from power-law spectra with width-independent
decay. The decay exponents themselves are *not* derived: they are probe-measured structural inputs.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .assumptions import Stated, Unverifiable

GAUSSIAN_GRADIENT = Stated(
    "gaussian_rotated_gradient",
    "SOAP's rotated gradient: the gradient is a sum of Gaussian outer products delta x^T whose covariances have "
    "power-law spectra i^-a with width-independent a, independent over positions and steps, the statistics' "
    "eigenbasis identifies the leading directions (n_eff >~ n^(1-a)), and the spread exponent is that of the "
    "participation ratio of the rotated energy (gradient_spectrum.spread_exponent). The decay exponents are structural "
    "inputs, not derived.", gradient_rank=True, unverifiable=Unverifiable.IDEALISED)


def power_law(n: int, decay: float) -> np.ndarray:
    """Covariance eigenvalues i^-decay, i = 1..n."""
    return np.arange(1, n + 1, dtype=float) ** -float(decay)


def spread_exponent(decay) -> Fraction:
    """The rotated energy's participation ratio grows like fan^spread with spread = clip(2 (1 - a), 0, 1) for
    covariance eigenvalues i^-a (item 3 of the module docstring); a = 1 and a > 1 give 0."""
    a = Fraction(decay)
    if a < 0:
        raise ValueError(f"spectral decay {decay}: a covariance spectrum does not grow (a >= 0)")
    return min(Fraction(1), max(Fraction(0), 2 * (1 - a)))


def step_samples(other: np.ndarray, positions: int) -> tuple[float, float, float]:
    """(k, Q, R) of one step's Gram matrix A = X X^T / P for P = ``positions`` inputs of covariance spectrum
    ``other``: Q = E (tr A)^2, R = E tr A^2, k = Q / R, the effective number of independent samples."""
    t1, t2 = float(other.sum()), float((other ** 2).sum())
    q = t1 ** 2 + 2 * t2 / positions
    r = t1 ** 2 / positions + (1 + 1 / positions) * t2
    return q / r, q, r


def ema_weights(beta: float, steps: int, per_step: int) -> np.ndarray:
    """Weights of the samples in L = sum_s beta^(t - s) ...: ``per_step`` equal samples per step."""
    return np.outer(beta ** np.arange(steps, dtype=float), np.ones(per_step)).ravel()


def sample_overlaps(lam: np.ndarray, weights: np.ndarray, points: int | None = None, rel_eta: float = 2e-3
                    ) -> tuple[float, float]:
    """(sum_i d_i, sum_i d_i^2) for d_i = q_i^T S q_i, q_i the eigenvectors of sum_j c_j w_j w_j^T with w_j ~ N(0, S),
    S = diag(lam), c = ``weights`` (normalised to sum 1): the deterministic equivalent (module docstring, item 2).
    Evaluated at z = x (1 + i rel_eta) on a log grid (``points``: default 300 per e-fold of the spectrum's range); the first sum is renormalised to tr S (its exact value)."""
    lam = np.asarray(lam, dtype=float)
    c = np.asarray(weights, dtype=float)
    c = c / c.sum()
    n, count = len(lam), len(c)
    n_eff = 1 / float((c ** 2).sum())
    ratio = n / n_eff
    top = 1.2 * (lam.max() * (1 + math.sqrt(ratio)) ** 2 * 1.5 + lam.sum() * c.max())
    # the sample spectrum's lower edge (a bulk down to lam_min (1 - sqrt(ratio))^2, or a null space with a tail of
    # small positive eigenvalues); the grid's relative spacing must resolve the spectrum's relative features
    bottom = 0.5 * lam.min() * (1 - math.sqrt(ratio)) ** 2 if ratio < 0.8 else lam.min() * c.min() * 1e-3
    points = int(np.clip(300 * math.log(top / bottom), 400, 6000)) if points is None else points
    grid = np.geomspace(top, bottom, points)
    kappa = 1.0 + 0j                                    # z -> -infinity: kappa = 1, continued towards 0
    trace, density = [], []
    weighted_density = []
    for x in grid:
        z = x * (1 + 1j * rel_eta)
        for _ in range(80):
            den = kappa * lam - z
            delta = np.sum(lam / den)
            denom = 1 + c * delta
            residual = kappa - np.sum(c / denom)
            slope = 1 + np.sum(c * c * (-np.sum(lam * lam / den ** 2)) / denom ** 2)
            step = residual / slope
            kappa -= step
            if abs(step) < 1e-13 * abs(kappa):
                break
        den = kappa * lam - z
        density.append(np.sum(1 / den).imag / math.pi)
        weighted_density.append(np.sum(lam / den).imag / math.pi)
    x = grid[::-1]
    density, weighted_density = np.array(density[::-1]), np.array(weighted_density[::-1])
    total = float(np.trapezoid(weighted_density, x))
    squares = float(np.trapezoid(weighted_density ** 2 / np.maximum(density, 1e-300), x))
    if n > count:                                       # a null space of n - count generic eigenvectors
        def deficit(u):
            y = math.exp(u)
            return float(np.sum(y * lam / (1 + y * lam))) - count
        from scipy.optimize import brentq

        y = math.exp(brentq(deficit, -60, 60, xtol=1e-13))
        energy = float(np.sum(lam / (1 + y * lam)))
        total, squares = total + energy, squares + energy ** 2 / (n - count)
    scale = float(lam.sum()) / total
    return total * scale, squares * scale ** 2


def participation(lam: np.ndarray, other: np.ndarray, positions: int, beta: float, steps: int | None = None,
                  population_basis: bool = False) -> float:
    """PR = (sum e)^2 / sum e^2 (as ratios of expectations) of the fresh gradient's energy over the eigenbasis of
    the side whose covariance spectrum is ``lam``, the other side's being ``other``, from P = ``positions`` per step,
    statistics with EMA ``beta`` over ``steps`` steps (default 8 memories). ``population_basis``: the eigenbasis of
    the covariance itself (infinitely many samples)."""
    k, q, r = step_samples(other, positions)
    if population_basis:
        total, squares = float(lam.sum()), float((lam ** 2).sum())
    else:
        steps = steps if steps is not None else math.ceil(8 / (1 - beta))
        total, squares = sample_overlaps(lam, ema_weights(beta, steps, max(1, round(k))))
    return (total ** 2 / squares * q + 2 * r) / (q + 2 * r)


def identification(lam: np.ndarray, n_samples: float) -> float:
    """n_eff lam_1 / tr S: the leading direction is identified by the sample eigenbasis when this is >~ 1
    (the spiked-covariance transition, a scaling statement, not a sharp threshold)."""
    return float(n_samples * lam[0] / lam.sum())
