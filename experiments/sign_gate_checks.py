"""Checks of the sign gates for release gate 2.1 that stay valid when losses are missing not at random: the exact claims
of their paper proofs (not formalised) in rational arithmetic, the finite steps
exhaustively, then the power of its Bonferroni sign box gate and of its joint sign-flip refinement
against the t-only argmin reach (`t_reach`) on gate 2.1's calibration laws.

``python -m experiments.sign_gate_checks [--reps N]``. Measurement simplification (stated): the compared seeds' block is
W's registered 7-point grid at every width (no seed 1, no extension); a diverged run is an unrestricted completion."""

from __future__ import annotations

import argparse
import itertools
import math
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupled_optimum, verdicts
from experiments.release import analyze

ALPHA = Fraction(1, 20)
WIDTHS = (256, 512, 1024, 2048)
GRID = tuple(verdicts.STEP * np.arange(-3, 4))    # W's registered grid as offsets from its centre
LAWS = ("cubic", "quartic", "edge", "diverge")
X = np.linspace(GRID[0], GRID[-1], 241)    # argmin scan and anchor points (step 1/80 octave)
LAW_OFFSETS = tuple(coupled_optimum.law_offsets())


def not_a_knot(grid):
    """The proofs' object, the not-a-knot spline's cardinal pieces on ``grid``: pieces × ascending power × points."""
    return CubicSpline(grid, np.eye(len(grid))).c[::-1].transpose(1, 0, 2)


def not_a_knot_optimum(grid, curve):
    """The global argmin over the grid's span of the not-a-knot spline through ``curve`` (an end allowed)."""
    spline = CubicSpline(grid, curve)
    return float(min([grid[0], grid[-1], *spline.derivative().roots(extrapolate=False)], key=spline))


def slope_weights(count):
    """a_w for unit-spaced z: (z − z̄) / Σ (z − z̄)²."""
    z = [Fraction(i) for i in range(count)]
    centred = [v - sum(z) / count for v in z]
    return [c / sum(d * d for d in centred) for c in centred]


# ---------------------------------------------------------------------------------------------- exact claims (part 1)

def counterexample_1():
    """The argmin-jump counterexample and its gap arithmetic: failures (empty: verified)."""
    t, u = sp.symbols("t u")
    pieces = [(0, 2, -t * (t - 1) * (t - 2)), (2, 3, (t - 2) * (t - 3) * (5 * (t - 2) + 2)),
              (3, 4, -(t - 3) * (t - 4) * (19 * (t - 3) + 7)), (4, 6, (t - 4) * (t - 5) * (71 * (t - 4) + 26))]
    pieces = [(a, b, sp.expand(e / 336)) for a, b, e in pieces]
    failures = []

    def piece(x):
        return next(e for a, b, e in pieces if a <= x <= b)

    if [piece(j).subs(t, j) for j in range(7)] != [0] * 6 + [1]:
        failures.append("B's grid values")
    for (_, c, left), (_, _, right) in zip(pieces, pieces[1:]):
        if any(sp.diff(left - right, t, d).subs(t, c) != 0 for d in range(3)):
            failures.append(f"B not C² at {c}")
    shipped = not_a_knot(tuple(range(7)))
    for j in range(6):
        local = sp.Poly(piece(j + sp.Rational(1, 2)).subs(t, u + j), u).all_coeffs()[::-1]
        local = [float(Fraction(int(c.p), int(c.q))) for c in local] + [0.0] * (4 - len(local))
        if np.abs(np.array(local) - shipped[j][:, 6]).max() > 1e-12:
            failures.append(f"B's piece {j} differs from the not-a-knot spline's")
    f = [(a, b, sp.expand(t**3 + sp.Rational(9072, 11) * e)) for a, b, e in pieces]
    f0 = f[0][2]
    low = sp.Rational(3, 8)
    if sp.expand(f0 - (-16 * t**3 + 81 * t**2 - 54 * t) / 11) != 0:
        failures.append("f on [0, 2]")
    if sp.expand(sp.diff(f0, t) + sp.Rational(48, 11) * (t - low) * (t - 3)) != 0:
        failures.append("f' on [0, 2]")
    minimum = f0.subs(t, low)
    if minimum != sp.Rational(-621, 704):
        failures.append(f"f(3/8) = {minimum}")
    quotient, remainder = sp.div(sp.Poly(f0 - minimum, t), sp.Poly((t - low) ** 2, t))
    if remainder != 0 or quotient.count_roots(0, 2) or quotient.eval(1) <= 0:
        failures.append("3/8 not the unique minimiser on [0, 2]")
    bounds = [(2, 3, sp.Rational(163, 44)), (3, 4, 27), (4, 5, sp.Rational(489, 22)), (5, 6, 125)]
    for a, b, c in bounds:
        g = sp.Poly(next(e for lo, hi, e in f if lo <= a and b <= hi) - c, t)
        interior = g.count_roots(a, b) - (g.eval(a) == 0) - (g.eval(b) == 0)
        if interior or g.eval(sp.Rational(a + b, 2)) <= 0 or c <= 0:
            failures.append(f"f ≥ {c} on [{a}, {b}]")
    steps = [sp.expand(sp.Rational(1, 4) - u * (1 - u) - (u - sp.Rational(1, 2)) ** 2),
             sp.expand(sp.Rational(4, 27) - u**2 * (1 - u) - (u - sp.Rational(2, 3)) ** 2 * (u + sp.Rational(1, 3))),
             71 * sp.Rational(4, 27) + sp.Rational(26, 4) - sp.Rational(919, 54),
             64 - sp.Rational(27, 11) * sp.Rational(919, 54) - sp.Rational(489, 22),
             8 - sp.Rational(27, 11) * sp.Rational(7, 4) - sp.Rational(163, 44), sp.Rational(9072, 11 * 336) - sp.Rational(27, 11)]
    if any(s != 0 for s in steps):
        failures.append("an interval-bound step")
    drifts = [Fraction(3, 16) * sum(a for a in slope_weights(v) if a > 0) for v in (3, 4, 5)]
    if drifts != [Fraction(3, 32), Fraction(3, 40), Fraction(9, 160)]:
        failures.append(f"drift table {drifts}")
    if Fraction(3) - Fraction(3, 16) != Fraction(45, 16) or not 216 + Fraction(9072, 11) > 216 > 125:
        failures.append("distance / censoring order")
    if 216 - 125 != 91 or 91**2 != 8281:
        failures.append("the argmin-jump gap")
    values = [j**3 for j in range(6)]
    for last, want in ((216, 0.0), (216 + 9072 / 11, 0.375)):
        if abs(not_a_knot_optimum(np.arange(7.0), values + [last]) - want) > 1e-9:
            failures.append(f"the not-a-knot spline's argmin with last value {last}")
    return failures


def all_sign_matrices(n, p):
    return np.array(list(itertools.product((-1, 0, 1), repeat=n * p)), dtype=np.int8).reshape(-1, n, p)


def flips(n):
    return np.array(list(itertools.product((1, -1), repeat=n)), dtype=np.int8)


def p_value_counts(n):
    """2ⁿ p_j as a function of M = max(N⁺, N⁻): min(2ⁿ, 2 · 2ⁿ b_n(M)) (decreasing in M)."""
    return np.array([min(2**n, int(2 * 2**n * verdicts.sign_tail(n, m))) for m in range(n + 1)])


def joint_exhaustive(n, p):
    """The joint-versus-Bonferroni bound p_J ≤ min(1, pT), its marginal step and the orbit step, on every sign matrix in
    {−1, 0, 1}^{n×p}: failures. All p-values are integer counts over 2ⁿ, so the comparisons are exact."""
    signs, pv, failures = flips(n), p_value_counts(n), []
    for chunk in np.array_split(all_sign_matrices(n, p), max(1, 3 ** (n * p) // 20000)):
        flipped = signs[None, :, :, None] * chunk[:, None]    # q × ε × seeds × columns
        plus, minus = (flipped > 0).sum(2), (flipped < 0).sum(2)
        column = pv[np.maximum(plus, minus)]    # 2ⁿ p_j(εq)
        score = column.min(2)    # 2ⁿ T(εq); ε = identity is row 0
        joint = (score <= score[:, :1]).sum(1)    # 2ⁿ p_J(q)
        if np.any(joint > np.minimum(2**n, p * score[:, 0])):
            failures.append(f"p_J ≤ min(1, pT) at n={n}, p={p}")
        marginal = (column[:, :, None, :] <= column[:, None, :, :]).sum(1)    # #{ε: p_j(εq) ≤ p_j(ε'q)} per ε', j
        if np.any(marginal > column):
            failures.append(f"marginal superuniformity at n={n}, p={p}")
        orbit = (score[:, None, :] <= score[:, :, None]).sum(2)    # 2ⁿ p_J(εq) per ε
        if np.any((orbit[:, None, :] <= orbit[:, :, None]).sum(2) > orbit):
            failures.append(f"orbit count at n={n}, p={p}")
    return failures


def sign_counts():
    """The binomial sign tails at n = 16 and the critical counts k(16, η): failures."""
    failures = []
    if verdicts.sign_tail(16, 15) != Fraction(17, 65536) or verdicts.sign_tail(16, 14) != Fraction(137, 65536):
        failures.append("b_16(15), b_16(14)")
    if 2 * verdicts.sign_tail(16, 13) != Fraction(697, 32768) or not 2 * verdicts.sign_tail(16, 12) > ALPHA:
        failures.append("2 b_16(13) or 13's minimality")
    for p, want in ((18, 10), (24, 10), (30, 11)):
        if verdicts.sign_count(16, ALPHA / (2 * p)) != 15:
            failures.append(f"k(16, α/2p) at p={p}")
        if next(n for n in range(1, 64) if Fraction(1, 2**n) <= ALPHA / (2 * p)) != want:
            failures.append(f"Bonferroni discreteness at p={p}")
    joint = next(n for n in range(1, 64) if Fraction(2, 2**n) <= ALPHA)
    ones = np.ones((6, 3), dtype=np.int8)    # attained at n = 6: identical all-positive columns
    score = p_value_counts(6)[np.maximum((flips(6)[:, :, None] * ones > 0).sum(1), (flips(6)[:, :, None] * ones < 0).sum(1))].min(1)
    if joint != 6 or Fraction(int((score <= score[0]).sum()), 64) != Fraction(1, 32):
        failures.append("joint discreteness")
    return failures


def drift_embedding():
    """The lower bound's drift embedding on W's grid in the shipped interpolant: failures (the Neyman-Pearson step is a
    proof check)."""
    widths = len(WIDTHS)
    c = np.arange(widths) - (widths - 1) / 2
    weights = [float(a) for a in slope_weights(widths)]
    x = np.asarray(GRID)
    for lam in (0.0, 0.05, -0.1):
        optima = [verdicts.interpolant_optimum(GRID, x**2 - 2 * (0.1 + lam * cw) * x) for cw in c]
        if abs(np.dot(weights, optima) - lam) > 1e-9:
            return [f"D ≠ λ at λ = {lam}"]
    return []


def telescoping_sum():
    terms = [Fraction(1, n * (n - 1)) for n in range(2, 1001)]
    return [] if sum(terms) == 1 - Fraction(1, 1000) else ["telescoping sum"]


PROOF_CHECKS = {
    "certified-sign test": "pathwise K₊ ≤ #{H_s > c}; P(H_s > c) ≤ ½ under θ ≤ c (Gaussian median), "
                                     "independent seeds; denominator n",
    "robust interval": "A_j > θ_j ⟹ ≥ k lower ends > θ_j ⟹ certified-sign test at c = θ_j; 2p tails at α/(2p)",
    "box gate": "θ ∈ box ⟹ x*_w ∈ X_w (all tied minimisers) ⟹ D₋ ≤ D ≤ D₊; pass under null ⟹ θ ∉ box",
    "whole-seed symmetry": "independent centrally symmetric seed vectors (singular Σ too); signs commute "
                                      "with the flip; per-column flips are not allowed",
    "joint gate": "the true completion is admissible ⟹ p_R(θ) ≥ p_J(true signs), superuniform",
    "median counterexample": "E T = τ, median 0; with prob (1 − ε)ⁿ all seeds equal μ(0): singleton box, D = 0 < τ",
}


def claims():
    """(claim, status, detail) rows."""
    rows = [("argmin-jump counterexample and gap arithmetic", counterexample_1(), "B: grid values, C² at 2,3,4, equals "
             "scipy's not-a-knot pieces; f's closed form, f', f(3/8) = −621/704, unique minimiser (Sturm), interval bounds, "
             "drift table; Chernoff gap 91")]
    rows.append(("orbit count and p_J ≤ min(1, pT), exhaustive", [e for n, p in ((3, 2), (4, 2), (5, 2), (3, 3), (4, 3))
                                                          for e in joint_exhaustive(n, p)],
                 "every q ∈ {−1,0,1}^{n×p}, (n,p) ∈ (3,2),(4,2),(5,2),(3,3),(4,3): p_J ≤ min(1, pT), "
                 "marginal and orbit superuniformity; the dominance step then follows (N₊ ≥ k ⟹ p_j ≤ α/p)"))
    rows.append(("critical sign counts at n = 16", sign_counts(),
                 "b_16(15) = 17/65536, b_16(14) = 137/65536, 2b_16(13) = "
                 "697/32768 (13 minimal), k(16, α/2p) = 15 at p = 18, 24, 30; discreteness 10, 10, 11 / 6 (attained)"))
    rows.append(("drift embedding", drift_embedding(),
                 "x² − 2(a + λc_w)x reproduced by the shipped interpolant, D = λ; "
                 "Neyman-Pearson bound: proof check"))
    rows.append(("telescoping sum", telescoping_sum(), "Σ_{n=2}^{N} 1/(n(n−1)) = 1 − 1/N exactly"))
    rows += [(name, [], f"proof check: {note}") for name, note in PROOF_CHECKS.items()]
    return rows


# ------------------------------------------------------------------------------------------------ measurements (part 2)

class Basis:
    """The cardinal not-a-knot basis b_g on X over GRID, and the pairwise differences for one reference point."""

    def __init__(self, reference):
        pieces = not_a_knot(GRID)
        j = np.minimum(((X - GRID[0]) / verdicts.STEP).astype(int), len(GRID) - 2)
        local = X - np.asarray(GRID)[j]
        self.b = np.einsum("mk,mkg->mg", local[:, None] ** np.arange(4), pieces[j])
        self.columns = [g for g in range(len(GRID)) if g != reference]
        self.reference = reference
        q = self.b[:, None, self.columns] - self.b[None, :, self.columns]    # x × anchor × contrasts
        self.positive = np.maximum(q, 0).reshape(-1, len(self.columns))
        self.negative = np.minimum(q, 0).reshape(-1, len(self.columns))

    def contrasts(self, losses):
        """(seeds × widths × contrasts) of ``losses`` (seeds × widths × grid; inf: diverged), unknown as nan."""
        return losses[:, :, self.columns] - losses[:, :, [self.reference]]

    def feasible(self, i, low, high, objective=None):
        """A ϑ in the box with X[i] no worse than every anchor (None: none), nearest ``objective`` in L1 if given."""
        rows = self.b[i, self.columns] - self.b[:, self.columns]
        bounds = [(a if np.isfinite(a) else None, b if np.isfinite(b) else None) for a, b in zip(low, high)]
        size = len(self.columns)
        if objective is None:
            found = linprog(np.zeros(size), rows, np.zeros(len(X)), bounds=bounds, method="highs")
            return found.x if found.status == 0 else None
        eye = np.eye(size)
        a_ub = np.block([[rows, np.zeros_like(rows)], [eye, -eye], [-eye, -eye]])
        b_ub = np.concatenate([np.zeros(len(X)), objective, -objective])
        found = linprog(np.r_[np.zeros(size), np.ones(size)], a_ub, b_ub, bounds=bounds + [(0, None)] * size,
                        method="highs")
        return found.x[:size] if found.status == 0 else None

    def argmin_range(self, low, high):
        """((l, u) by the pairwise argmin certificate, (l, u) refined by the anchor LP), as X indices."""
        lifted = self.positive @ np.maximum(low, -1e200) + self.negative @ np.minimum(high, 1e200)
        kept = np.flatnonzero(lifted.reshape(len(X), len(X)).max(1) <= 0)
        first = next(i for i in kept if self.feasible(i, low, high) is not None)
        last = next(i for i in kept[::-1] if self.feasible(i, low, high) is not None)
        return (kept[0], kept[-1]), (first, last)


def sign_box(h, k):
    """The robust-interval box from contrasts ``h`` (seeds × contrasts, nan: unknown): k-th largest lower, k-th smallest
    upper."""
    n = len(h)
    if k > n:
        return np.full(h.shape[1], -np.inf), np.full(h.shape[1], np.inf)
    return np.sort(np.where(np.isnan(h), -np.inf, h), 0)[n - k], np.sort(np.where(np.isnan(h), np.inf, h), 0)[k - 1]


def drift_bounds(ranges):
    """(D₋, D₊) from per-width X-index ranges, widened outward by one scan step."""
    step = X[1] - X[0]
    weights = [float(a) for a in slope_weights(len(WIDTHS))]
    lows = [X[a] - step for a, _ in ranges]
    highs = [X[b] + step for _, b in ranges]
    return (sum(w * (lo if w >= 0 else hi) for w, lo, hi in zip(weights, lows, highs)),
            sum(w * (hi if w >= 0 else lo) for w, lo, hi in zip(weights, lows, highs)))


def box_gate(basis, h, k, tau):
    """The box gate's pass at critical count k: (pairwise-certificate pass, LP-refined pass, LP ranges)."""
    boxes = [sign_box(h[:, w], k) for w in range(len(WIDTHS))]
    ranges = [basis.argmin_range(*box) for box in boxes]
    passes = []
    for which in range(2):
        low, high = drift_bounds([r[which] for r in ranges])
        passes.append(-tau < low and high < tau)
    return passes[0], passes[1], [r[1] for r in ranges], boxes


def registered(values):
    """``values`` (… × law offsets) cut to W's registered grid."""
    return values[..., np.abs(np.asarray(LAW_OFFSETS)) <= GRID[-1] + 1e-12]


def noise_root(law):
    u, s, _ = np.linalg.svd(law.sigma)
    return u * np.sqrt(s)


def draw(law, root, n, rep, seed):
    """(latent losses, losses with diverged runs inf): n seeds × widths × W's registered grid; ``root`` is
    `noise_root`."""
    latent = np.ravel(law.mean) + np.random.default_rng([seed, rep]).standard_normal((n, root.shape[1])) @ root.T
    latent = registered(latent.reshape(n, *np.shape(law.mean)))
    diverged = np.random.default_rng([seed, rep, 1]).random(latent.shape) < registered(law.diverge)
    return latent, np.where(diverged, np.inf, latent)


def observed_contrasts(basis, losses):
    """`Basis.contrasts` with every contrast touching a diverged run unknown (nan)."""
    h = basis.contrasts(losses)
    return np.where(np.isfinite(h), h, np.nan)


def t_reach(losses, tau):
    """The t-only gate 2.1 on fully observed blocks: per width `verdicts.argmin_reach` (t's only, slope and gaps at
    LEVEL / (2W) each) toward each side, the OLS-weighted bounds within ±``tau`` (TOST); a diverged run or no interior
    minimum fails. The shipped interpolant, not the proofs' not-a-knot spline: their argmins agree on the cubic laws
    only."""
    if not np.isfinite(losses).all():
        return False
    z = np.log2(WIDTHS) - np.mean(np.log2(WIDTHS))
    a = z / (z @ z)
    share = verdicts.LEVEL / np.count_nonzero(a)
    try:
        low, high = (sum(a_k * verdicts.argmin_reach(GRID, losses[:, k], side * np.sign(a_k), share / 2, share / 2,
                                                     0) for k, a_k in enumerate(a) if a_k) for side in (-1, 1))
    except ValueError:
        return False
    return -tau < low and high < tau


# ------------------------------------------------------------------------------------- joint refinement (part 3, n=16)

class Flips:
    """The 2ⁿ⁻¹ whole-seed flips with ε₁ = +1 (the two-sided score is even, so they carry the full distribution)."""

    def __init__(self, n):
        self.n = n
        self.signs = flips(n)[: 2 ** (n - 1)].astype(np.int16)

    def counts(self, q):
        """max_j max(N⁺, N⁻)(εq) per flip, for a sign matrix ``q`` (seeds × columns); T is decreasing in it."""
        q = q.astype(np.int16)
        return ((np.abs(q).sum(0) + np.abs(self.signs @ q)) // 2).max(1)

    def exceedance(self, q):
        """2⁻ⁿ #{ε: max M(εq) ≥ k} for k = 0..n + 1."""
        return np.cumsum(np.bincount(self.counts(q), minlength=self.n + 2)[::-1])[::-1] / 2 ** (self.n - 1)

    def critical(self, q):
        """The joint critical count: the smallest k with 2⁻ⁿ #{ε: max M(εq) ≥ k} ≤ α."""
        return int(np.flatnonzero(self.exceedance(q) <= float(ALPHA))[0])

    def p_value(self, q):
        """p_J(q): 2⁻ⁿ #{ε: T(εq) ≤ T(q)}."""
        score = p_value_counts(self.n)[self.counts(q)]
        return float((score <= score[0]).mean())

    def coverage(self, h, k):
        """(greedy lower bound, union upper bound) on sup over per-column thresholds of 2⁻ⁿ #{ε: max M(εq) ≥ k}: the
        greedy forces column 0 to N⁺ = k and keeps the others at max(N⁺, N⁻) ≤ k (so p_J(q) is that coverage); the
        union takes every threshold of every column (a zero sign's event lies inside its neighbours')."""
        n, columns = h.shape
        order = np.argsort(h, 0)
        patterns = np.ones((n + 1, n, columns), dtype=np.int16)
        for r in range(1, n + 1):
            patterns[r, order[:r], np.arange(columns)] = -1    # r smallest negative
        sums = self.signs @ patterns.transpose(1, 0, 2).reshape(n, -1)
        events = (np.abs(sums) >= 2 * k - n).reshape(len(self.signs), n + 1, columns)    # flips × thresholds × columns
        union = events.any((1, 2)).mean()
        bits = np.packbits(events, axis=0)
        covered = bits[:, n - k, 0].copy()
        allowed = list(range(n - k, k + 1))
        for column in range(1, columns):
            gains = np.bitwise_count(bits[:, allowed, column] & ~covered[:, None]).sum(0)
            covered |= bits[:, allowed[int(np.argmax(gains))], column]
        return float(np.bitwise_count(covered).sum()) / 2 ** (n - 1), float(union)


def witness(basis, h, ranges, boxes, tau):
    """A null ϑ (|D(ϑ)| ≥ τ by the continuous spline argmin) at the LP extremes of every width, nearest the contrast
    medians in L1; None when the discretised extremes give |D| < τ."""
    weights = [float(a) for a in slope_weights(len(WIDTHS))]
    median = np.median(np.where(np.isnan(h), 0.0, h), 0)
    for side in (1, -1):
        theta = []
        for w, ((first, last), (low, high)) in enumerate(zip(ranges, boxes)):
            point = last if side * weights[w] >= 0 else first
            theta.append(basis.feasible(point, low, high, median[w]))
        curves = [np.insert(t_w, basis.reference, 0.0) for t_w in theta]
        drift = sum(w * not_a_knot_optimum(np.asarray(GRID), curve) for w, curve in zip(weights, curves))
        if abs(drift) >= tau:
            return np.concatenate(theta), drift
    return None


# ------------------------------------------------------------------------------------------------------------- report

def measure(reps, seed=11):
    tau = analyze.drift_tolerance("llama")
    p = len(WIDTHS) * (len(GRID) - 1)
    joint = Flips(16)
    bases = {"first": Basis(0), "centre": Basis(len(GRID) // 2)}
    print(f"\nτ = {tau}, p = {p}, drift 0, {reps} draws per cell; Monte Carlo se ≤ {0.5 / math.sqrt(reps):.3f}")
    print("pass rates: (a1) box gate, pairwise argmin certificate; (a2) box gate, anchor-LP argmin set; "
          "(b) t-reach; a2∧¬b: (a2) passes, (b) fails; cover: θ in the Bonferroni box (robust interval, latent)")
    for law_name in LAWS:
        law = coupled_optimum.calibration_law(law_name, 0.0)
        root = noise_root(law)
        truths = {name: basis.contrasts(registered(law.mean)[None])[0] for name, basis in bases.items()}
        for n in (16, 64):
            k = verdicts.sign_count(n, ALPHA / (2 * p))
            hits = {(name, key): 0 for name in bases for key in ("a1", "a2", "a2!b", "cover")}
            reach = 0
            ideal = {name: [] for name in bases}
            below = {name: [] for name in bases}    # 2⁻ⁿ #{ε: max M(εq) ≥ k − 1} at θ
            oracle = {name: 0 for name in bases}
            for rep in range(reps):
                latent, losses = draw(law, root, n, rep, seed)
                passed_b = t_reach(losses, tau)
                reach += passed_b
                for name, basis in bases.items():
                    h = observed_contrasts(basis, losses)
                    a1, a2, _, _ = box_gate(basis, h, k, tau)
                    full = basis.contrasts(latent)
                    truth = truths[name]
                    covered = all(np.all(lo <= tr) and np.all(tr <= hi)
                                  for (lo, hi), tr in ((sign_box(full[:, w], k), truth[w]) for w in range(len(WIDTHS))))
                    for key, value in (("a1", a1), ("a2", a2), ("a2!b", a2 and not passed_b), ("cover", covered)):
                        hits[name, key] += value
                    if n == 16 and law_name != "diverge":
                        exceed = joint.exceedance(np.sign(full - truth[None]).reshape(n, -1))
                        ideal[name].append(int(np.flatnonzero(exceed <= float(ALPHA))[0]))
                        below[name].append(exceed[k - 1])
                        oracle[name] += a2 if ideal[name][-1] == k else box_gate(basis, h, ideal[name][-1], tau)[1]
            print(f"{law_name:8s} n={n:2d} k={k}  (b) {reach / reps:.3f}  " + "  ".join(
                f"[{name}] a1 {hits[name, 'a1'] / reps:.3f} a2 {hits[name, 'a2'] / reps:.3f} "
                f"a2∧¬b {hits[name, 'a2!b'] / reps:.3f} cover {hits[name, 'cover'] / reps:.3f}" for name in bases))
            for name in bases:
                if ideal[name]:
                    values, counts = np.unique(ideal[name], return_counts=True)
                    print(f"    joint critical count at θ [{name}] (Bonferroni {k}): "
                          + ", ".join(f"{v}: {c / reps:.3f}" for v, c in zip(values, counts))
                          + f"; 2⁻ⁿ#(max M ≥ {k - 1}) median {np.median(below[name]):.4f}, min {min(below[name]):.4f}"
                          + f"; oracle box gate at that k (unsound, an upper bound on the gain): {oracle[name] / reps:.3f}")


def refinement(reps, seed=11):
    """At n = 16: whether the box route can certify k = 13, 14, and, on draws the Bonferroni box gate fails, how often a null
    witness has p_J > α (there the joint refinement cannot pass either)."""
    tau = analyze.drift_tolerance("llama")
    joint = Flips(16)
    basis = Basis(len(GRID) // 2)
    k = verdicts.sign_count(16, ALPHA / (2 * len(WIDTHS) * (len(GRID) - 1)))
    print(f"\nn = 16, centre reference, {reps} draws per law: share with greedy sup > α (box route cannot use k) "
          f"/ union bound ≤ α (box route certifies k); Bonferroni-failing draws with a null witness of p_J > α")
    for law_name in LAWS[:3]:
        law = coupled_optimum.calibration_law(law_name, 0.0)
        root = noise_root(law)
        blocked = {13: 0, 14: 0}
        certified = {13: 0, 14: 0}
        failing = witnessed = blocking = 0
        for rep in range(reps):
            _, losses = draw(law, root, 16, rep, seed)
            h = observed_contrasts(basis, losses)
            flat = h.reshape(16, -1)
            for kk in blocked:
                greedy, union = joint.coverage(flat, kk)
                blocked[kk] += greedy > float(ALPHA)
                certified[kk] += union <= float(ALPHA)
            _, passed, ranges, boxes = box_gate(basis, h, k, tau)
            if passed:
                continue
            failing += 1
            found = witness(basis, h, ranges, boxes, tau)
            if found is not None:
                witnessed += 1
                blocking += joint.p_value(np.sign(flat - found[0])) > float(ALPHA)
        print(f"{law_name:8s} " + "  ".join(f"k={kk}: greedy > α {blocked[kk] / reps:.2f}, union ≤ α "
                                             f"{certified[kk] / reps:.2f}" for kk in blocked)
              + f"  | Bonferroni fails {failing}/{reps}, null witness {witnessed}, with p_J > α {blocking}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--refinement-reps", type=int, default=100)
    args = parser.parse_args()
    for name, failures, detail in claims():
        print(f"{'REFUTED' if failures else 'VERIFIED':9s} {name}: {detail}" + (f"  FAILED: {failures}" if failures else ""))
    print("NOT CHECKED the derivation's other statements, including the total-variation step of the lower bound")
    measure(args.reps)
    refinement(args.refinement_reps)


if __name__ == "__main__":
    main()
