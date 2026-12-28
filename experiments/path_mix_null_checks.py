"""Checks of the path-mix null sets of release gate 1a.1's lack-of-fit test (the amplitude cone K_amp and the two-cone
statistic T±; paper derivations, not formalised). Each line is one claim: VERIFIED
/ REFUTED / NOT CHECKED and its method.

    python -m experiments.path_mix_null_checks

Exact claims are decided in exact rationals (`Fraction`) or outward interval arithmetic (`mpmath.iv`); the Monte Carlo
lines are statistical consistency checks of a level (floats, three standard errors), not certificates. Lines marked
"proof read" record the checker's reading of the derivation's argument; nothing is computed for them.
"""
from fractions import Fraction
import math
from math import comb
from pathlib import Path
import random
import sys

from mpmath import iv
import numpy as np
from scipy import linalg, optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.release.coord import lack_of_fit_threshold
from tensor_engine.checks import Passed, Record

iv.dps = 40
RNG = random.Random(37)
ETA = 0.05            # the Monte Carlo checks' level
MC_REPS = 20000


def say(verdict, claim, method):
    print(f"{verdict:<12} {claim}: {method}")


def verdict(ok):
    return "VERIFIED" if ok else "REFUTED"


def report(lines) -> dict[str, bool]:
    """Say each (claim, ok, method); claim -> ok."""
    for claim, ok, method in lines:
        say(verdict(ok), claim, method)
    return {claim: bool(ok) for claim, ok, _ in lines}


# --- exact linear algebra over Fraction ---------------------------------------------------------------------------

def rand_q(span=9):
    return Fraction(RNG.randint(-span, span), RNG.randint(1, 5))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def matmul(a, b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def transpose(a):
    return [list(col) for col in zip(*a)]


def solve(a, b):
    """a⁻¹ b for a square, b a vector or a matrix (Gauss-Jordan; raises on a singular a)."""
    vector = not isinstance(b[0], list)
    rhs = [[x] for x in b] if vector else [list(r) for r in b]
    m = [list(r) + s for r, s in zip(a, rhs)]
    n = len(a)
    for i in range(n):
        pivot = next((k for k in range(i, n) if m[k][i] != 0), None)
        if pivot is None:
            raise ZeroDivisionError("singular matrix")
        m[i], m[pivot] = m[pivot], m[i]
        m[i] = [x / m[i][i] for x in m[i]]
        for k in range(n):
            if k != i and m[k][i] != 0:
                m[k] = [x - m[k][i] * y for x, y in zip(m[k], m[i])]
    out = [r[n:] for r in m]
    return [r[0] for r in out] if vector else out


def rand_spd(d):
    a = [[rand_q() for _ in range(d)] for _ in range(d)]
    return [[x + (i == j) for j, x in enumerate(row)] for i, row in enumerate(matmul(a, transpose(a)))]


def quad(x, s):
    """xᵀ s⁻¹ x."""
    return dot(x, solve(s, x))


def kernel_rows(mu):
    """A p × (p + 1) rational matrix of rank p whose kernel is the line through ``mu`` (≠ 0)."""
    j = next(i for i, x in enumerate(mu) if x != 0)
    return [[mu[j] * (k == i) - mu[i] * (k == j) for k in range(len(mu))] for i in range(len(mu)) if i != j]


def sample_moments(rows):
    n = len(rows)
    mean = [sum(col) / n for col in zip(*rows)]
    centred = [[x - m for x, m in zip(r, mean)] for r in rows]
    return mean, [[x / (n - 1) for x in row] for row in matmul(transpose(centred), centred)]


# --- Two-cone level bound ---------------------------------------------------------------------------------------------

def check_line_identity(trials=60) -> Passed:
    """The line-projection identity and its proof: inf over the line of the S⁻¹ quadratic equals the projected one, for
    two kernels R."""
    for _ in range(trials):
        d = RNG.randint(2, 5)
        s = rand_spd(d)
        x = [rand_q() for _ in range(d)]
        mu = [rand_q() for _ in range(d)]
        if not any(mu):
            continue
        si_x, si_mu = solve(s, x), solve(s, mu)
        lam = dot(mu, si_x) / dot(mu, si_mu)               # stationary point of a quadratic of curvature μᵀS⁻¹μ > 0
        e = [a - lam * b for a, b in zip(x, mu)]
        assert dot(mu, si_mu) > 0 and dot(mu, solve(s, e)) == 0
        line = quad(e, s)
        r1 = kernel_rows(mu)
        mix = [[rand_q() for _ in range(d - 1)] for _ in range(d - 1)]
        r2 = matmul(mix, r1)
        for r in (r1, r2):
            rx = [dot(row, x) for row in r]
            rsr = matmul(matmul(r, s), transpose(r))
            try:
                projected = quad(rx, rsr)
            except ZeroDivisionError:                       # a singular random mix: not a kernel of rank p
                continue
            e_star = [dot(row, solve(rsr, rx)) for row in matmul(s, transpose(r))]
            feasible = [dot(row, e_star) for row in r] == rx
            orthogonal = dot(mu, solve(s, e_star)) == 0     # kernel directions are S⁻¹-orthogonal to e*
            if not (projected == line and feasible and orthogonal and quad(e_star, s) == line):
                return False
    return True


def check_hotelling_reduction(trials=20) -> Passed:
    """n (R Z̄)ᵀ (R S Rᵀ)⁻¹ (R Z̄) is the p-dimensional Hotelling T² of the samples R Z_s (S unbiased)."""
    for _ in range(trials):
        d = RNG.randint(2, 4)
        n = d + RNG.randint(2, 5)
        rows = [[rand_q() for _ in range(d)] for _ in range(n)]
        mu = [rand_q() or Fraction(1) for _ in range(d)]
        r = kernel_rows(mu)
        mean, cov = sample_moments(rows)
        pmean, pcov = sample_moments([[dot(row, z) for row in r] for z in rows])
        rz = [dot(row, mean) for row in r]
        if pcov != matmul(matmul(r, cov), transpose(r)) or rz != pmean:
            return False
    return True


def check_shortcut(trials=300) -> Passed:
    """The deterministic shortcut: every c with c₀ ≤ 0 has (x − c)ᵀS⁻¹(x − c) ≥ x₀² / S₀₀ when x₀ > 0 (exact, at
    random points; the claim is Mahalanobis Cauchy-Schwarz)."""
    for _ in range(trials):
        d = RNG.randint(2, 4)
        s = rand_spd(d)
        x = [abs(rand_q()) + 1] + [rand_q() for _ in range(d - 1)]
        c = [-abs(rand_q())] + [rand_q() for _ in range(d - 1)]
        if quad([a - b for a, b in zip(x, c)], s) < x[0] ** 2 / s[0][0]:
            return False
    return True


def cone_distances(z, cov, gens):
    """Squared S⁻¹ distances of each row of ``z`` to the cone over the columns of ``gens`` and to its negative."""
    chol = np.linalg.cholesky(cov)
    a = linalg.solve_triangular(chol, gens, lower=True)
    b = linalg.solve_triangular(chol, z, lower=True)
    return optimize.nnls(a, b)[1] ** 2, optimize.nnls(-a, b)[1] ** 2


def mc_rates(gens, mean, cov, n, p, rng, reps):
    """Rejection rates at ETA under Gaussian Z_s ~ N(mean, cov): T± at q(p), one cone at q(p + 1), one cone at q(p)."""
    q_p, q_d = lack_of_fit_threshold(ETA, p, n), lack_of_fit_threshold(ETA, p + 1, n)
    hits = np.zeros(3)
    for _ in range(reps):
        z = rng.multivariate_normal(mean, cov, size=n)
        plus, minus = cone_distances(z.mean(axis=0), np.cov(z, rowvar=False), gens)
        hits += [n * min(plus, minus) > q_p, n * plus > q_d, n * plus > q_p]
    return hits / reps


def check_level_mc(reps=MC_REPS) -> Record:
    """The one-cone and two-cone tests' levels at a boundary ray of a 16-ray cone and on a single-ray cone (where T± is
    the line's Hotelling, exactly T²(p, n − 1)); the one-cone distance at q(p) at the single ray's apex is the detector
    that must exceed ETA (half the time Z̄ projects behind the apex and the distance is the (p + 1)-dim one)."""
    rng = np.random.default_rng(37)
    n, p = 10, 2
    angles = np.linspace(0, np.pi / 2, 16)
    wide = np.stack([np.ones(16), np.cos(angles), np.sin(angles)])
    ray = wide[:, :1]
    cov = np.array([[1.0, 0.6, -0.3], [0.6, 2.0, 0.4], [-0.3, 0.4, 0.5]])
    se = 3 * math.sqrt(ETA * (1 - ETA) / reps)
    wide_rates = mc_rates(wide, wide[:, 0], cov, n, p, rng, reps)
    ray_rates = mc_rates(ray, ray[:, 0], cov, n, p, rng, reps)
    apex_rates = mc_rates(ray, np.zeros(3), cov, n, p, rng, reps)
    lines = [
        ("two-cone T± level, boundary ray of a 16-ray cone", wide_rates[0] <= ETA + se, wide_rates[0]),
        ("two-cone T± exactness, single-ray cone (T± = line Hotelling)", abs(ray_rates[0] - ETA) <= se, ray_rates[0]),
        ("one-cone distance level, boundary ray of a 16-ray cone", wide_rates[1] <= ETA + se, wide_rates[1]),
        ("one-cone distance level, single-ray cone", ray_rates[1] <= ETA + se, ray_rates[1]),
        ("two-cone T± level, apex of a single-ray cone", apex_rates[0] <= ETA + se, apex_rates[0]),
        ("detector: one cone at q(p) at a single ray's apex exceeds the level", apex_rates[2] > ETA + se,
         apex_rates[2]),
    ]
    return report([(claim, ok, f"Monte Carlo, n = {n}, p = {p}, {reps} reps, rate {rate:.4f} vs {ETA} ± {se:.4f} (3 se)")
                   for claim, ok, rate in lines])


# --- Amplitude cone ---------------------------------------------------------------------------------------------------

def check_convex_weights(trials=100) -> Passed:
    """Bᵀm / tᵀm = Σ_k w_k Bᵀf_k / tᵀf_k with w ≥ 0 summing to 1, for m = Σ_k G_k f_k(β), G ≥ 0."""
    for _ in range(trials):
        w_count, p = 5, RNG.randint(1, 3)
        u = sorted({Fraction(RNG.randint(1, 64), 64) for _ in range(w_count)})
        if len(u) < w_count:
            continue
        beta = Fraction(RNG.randint(0, 40), 8)
        atoms = [[(1 + beta * x) ** k for x in u] for k in range(4)]
        g = [abs(rand_q()) for _ in atoms]
        if not any(g):
            continue
        b = [[rand_q() for _ in range(p)] for _ in u]
        t = [abs(rand_q()) for _ in u]
        if not any(t):
            t[-1] = Fraction(1)
        m = [sum(gk * f[w] for gk, f in zip(g, atoms)) for w in range(w_count)]
        tm = dot(t, m)
        weights = [gk * dot(t, f) / tm for gk, f in zip(g, atoms)]
        lhs = [dot(col, m) / tm for col in zip(*b)]
        rhs = [sum(wk * dot(col, f) / dot(t, f) for wk, f in zip(weights, atoms)) for col in zip(*b)]
        if lhs != rhs or sum(weights) != 1 or min(weights) < 0:
            return False
    return True


# --- Coherent invariance and the plug-in counterexample --------------------------------------------------------------

def geometric(gamma_num, gamma_den=1):
    """u_w = 2^(-γ(w-1)), w = 1..5, as intervals."""
    return [iv.mpf(2) ** (-iv.mpf(gamma_num) / gamma_den * w) for w in range(5)]


U1 = [Fraction(1, 2 ** w) for w in range(5)]     # γ = 1, exact
B_SCALAR = [1, -15, 70, -120, 64]                 # the annihilator of 1, u, u², u³ at γ = 1


def scalar_contrast_sq(m):
    """F(m)² at p = 1 with B = b / |b|: (bᵀm)² / Σ b² m²; the sign is bᵀm's."""
    return Fraction(dot(B_SCALAR, m)) ** 2 / sum(b * b * x * x for b, x in zip(B_SCALAR, m))


def check_plug_in() -> Record:
    """A pilot a = c m*, and the plug-in counterexample's setup: W = 5, K = 3, α = 2, S = 2, γ = 1, β̄ = 1, all
    exact."""
    annihilates = all(dot(B_SCALAR, [x ** j for x in U1]) == 0 for j in range(4))
    oriented = dot(B_SCALAR, [x ** 4 for x in U1]) > 0
    b4 = dot(B_SCALAR, [x ** 4 for x in U1])
    betas = [Fraction(k, 7) for k in range(1, 10)]
    fitted = all(dot(B_SCALAR, [(1 + bt * x) ** k for x in U1]) == 0 for bt in betas for k in (0, 2))
    quartic = all(dot(B_SCALAR, [(1 + bt * x) ** 4 for x in U1]) == bt ** 4 * b4 for bt in betas)  # deg 4, 9 points

    def den(bt):
        return sum(b * b * (1 + bt * x) ** 8 for b, x in zip(B_SCALAR, U1))

    def den_prime(bt):
        return sum(b * b * 8 * x * (1 + bt * x) ** 7 for b, x in zip(B_SCALAR, U1))

    # d(r²)/dβ = b4² β⁷ (8 D − β D') / D², and 8 D − β D' = 8 Σ b² (1 + βu)⁷ > 0 (a degree-8 identity, 9 points)
    increasing = all(8 * den(bt) - bt * den_prime(bt) == 8 * sum(b * b * (1 + bt * x) ** 7
                                                                 for b, x in zip(B_SCALAR, U1)) for bt in betas)
    r_star_sq = b4 ** 2 / den(Fraction(1))
    dominated = True
    for _ in range(300):
        bt = Fraction(RNG.randint(1, 64), 64)
        g = [abs(rand_q()) for _ in range(3)]
        if not g[2]:
            continue
        m = [g[0] + g[1] * (1 + bt * x) ** 2 + g[2] * (1 + bt * x) ** 4 for x in U1]
        single = scalar_contrast_sq([(1 + bt * x) ** 4 for x in U1])
        dominated &= dot(B_SCALAR, m) >= 0 and scalar_contrast_sq(m) <= single <= r_star_sq
    m_star = [(1 + x) ** 4 for x in U1]
    pilots = (Fraction(1, 2), Fraction(3, 4), Fraction(99, 100))
    shifted = all(scalar_contrast_sq([c * x for x in m_star]) == r_star_sq      # F is scale invariant ...
                  and Fraction(dot(B_SCALAR, m_star)) ** 2 / sum(b * b * (c * x) ** 2 for b, x in zip(B_SCALAR, m_star))
                  == r_star_sq / c ** 2 for c in pilots)                         # ... the pilot-normalised mean is not
    return report([
        ("plug-in counterexample: annihilator b = (1, -15, 70, -120, 64)", annihilates and oriented,
         "exact: bᵀu^j = 0, j ≤ 3, bᵀu⁴ > 0 at u = 2^-(w-1)"),
        ("plug-in counterexample: the null's numerators: "
         "0 for the constant and quadratic factors, β⁴ bᵀu⁴ for the quartic",
         fitted and quartic, "exact polynomial identities (9 points, degree ≤ 4)"),
        ("plug-in counterexample: the quartic singleton's contrast is strictly increasing in β", increasing,
         "exact: 8D − βD' = 8 Σ b²(1+βu)⁷ (9 points, degree 8), so d(r²)/dβ > 0"),
        ("plug-in counterexample: every mixture's contrast lies in [0, r*]",
         dominated, "exact, 300 random mixtures G ≥ 0 at β ∈ (0, 1]"),
        ("plug-in counterexample: a pilot a = c m* moves the projected mean to r*/c > r* (c < 1)", shifted,
         "exact squared means at c = 1/2, 3/4, 99/100 (r*²/c² > r*²)")])


def check_coherent_invariance(trials=30) -> Passed:
    """Coherent invariance: an invertible map A applied to both the mean and the covariance leaves Hotelling
    unchanged."""
    for _ in range(trials):
        d = RNG.randint(2, 4)
        s, x = rand_spd(d), [rand_q() for _ in range(d)]
        a = [[rand_q() for _ in range(d)] for _ in range(d)]
        try:
            moved = quad([dot(row, x) for row in a], matmul(matmul(a, s), transpose(a)))
        except ZeroDivisionError:
            continue
        if moved != quad(x, s):
            return False
    return True


# --- Five widths, a mixture outside the singleton cone -------------------------------------------------

def poly_eval(coeffs, x):
    out = iv.mpf(0)
    for c in reversed(coeffs):
        out = out * x + c
    return out


def contains_zero(x):
    return x.a <= 0 <= x.b


def orthogonal_columns(u):
    """Values at the nodes of the monic discrete orthogonal polynomials P0..P4 (uniform weights), by Gram-Schmidt."""
    out = []
    for k in range(5):
        v = [x ** k for x in u]
        for q in out:
            c = sum(a * b for a, b in zip(v, q)) / sum(b * b for b in q)
            v = [a - c * b for a, b in zip(v, q)]
        out.append(v)
    return out


def sign_numerator(u, kappa):
    """β ↦ the sign numerator of ρ₂ ((H₁₁ + √det H) x₂ − H₁₂ x₁ divided by the positive d₃ d₄ β⁴) for the
    mean m(β)_w = Σ_j kappa_j (β u_w)^j at B = [P3 / |P3|, P4 / |P4|]. The coefficients that vanish by orthogonality
    (yᵢ below βⁱ, G₁₂'s constant) are checked to contain 0 and dropped."""
    p = orthogonal_columns(u)
    p3, p4 = p[3], p[4]
    d3, d4 = 1 / iv.sqrt(sum(x * x for x in p3)), 1 / iv.sqrt(sum(x * x for x in p4))
    square = [sum(kappa[i] * kappa[j - i] for i in range(len(kappa)) if 0 <= j - i < len(kappa))
              for j in range(2 * len(kappa) - 1)]

    def moments(weights, coeffs):
        return [c * sum(w * x ** j for w, x in zip(weights, u)) for j, c in enumerate(coeffs)]

    y3, y4 = moments(p3, kappa), moments(p4, kappa)
    g33 = moments([a * a for a in p3], square)
    g44 = moments([a * a for a in p4], square)
    g34 = moments([a * b for a, b in zip(p3, p4)], square)
    assert all(map(contains_zero, y3[:3] + y4[:4] + g34[:1]))
    y3, y4, g34 = y3[3:], y4[4:], g34[1:]

    def numerator(beta):
        h33, h44, h34_over_beta = poly_eval(g33, beta), poly_eval(g44, beta), poly_eval(g34, beta)
        det = h33 * h44 - (h34_over_beta * beta) ** 2
        return (d3 * h33 + d4 * iv.sqrt(det)) * poly_eval(y4, beta) - d3 * h34_over_beta * poly_eval(y3, beta)
    return numerator


def cover(fn, lo, hi, holds, depth=24):
    """(whether ``holds`` is certified for fn over every subinterval of [lo, hi] by bisection, intervals used)."""
    todo, used = [(lo, hi, 0)], 0
    while todo:
        a, b, level = todo.pop()
        used += 1
        if holds(fn(iv.mpf([a, b]))):
            continue
        if level == depth:
            return False, used
        mid = (a + b) / 2
        todo += [(a, mid, level + 1), (mid, b, level + 1)]
    return True, used


def check_cone_counterexample() -> Record:
    """The mixture counterexample at W = 5, K = 2, α = 2, S = 2, β̄ = 1/4, ε = 1/100, B = [p3, p4]: the singleton's ρ₂ ≤
    0 and the mixture's ρ₂ > 0 on all of [0, 1/4] (the β⁴ factor divided out), at geometric nodes for three γ."""
    eps = Fraction(1, 100)
    singleton = [iv.mpf(comb(4, j)) for j in range(5)]
    mixture = [iv.mpf(1)] + [iv.mpf(eps.numerator) / eps.denominator * comb(4, j) for j in range(1, 5)]
    lines = []
    for num, den in ((1, 4), (1, 2), (1, 1)):
        u = geometric(num, den)
        neg, used_neg = cover(sign_numerator(u, singleton), 0, 0.25, lambda x: x.b < 0)
        pos, used_pos = cover(sign_numerator(u, mixture), 0, 0.25, lambda x: x.a > 0)
        lines.append((f"singleton cone: singleton ρ₂ < 0 and mixture ρ₂ > 0 on β ∈ (0, 1/4], γ = {num}/{den}",
                      neg and pos,
                      f"interval cover of [0, 1/4] ({used_neg} + {used_pos} intervals, {iv.dps} digits)"))
    return report(lines)


def check_sqrt_formula(trials=50) -> Passed:
    """H^(-1/2) = √(tr H + 2√det H) (H + √det H I)⁻¹ for 2 × 2 H ≻ 0: (H + sI)² = (tr H + 2s) H iff Cayley-Hamilton
    H² − tr H · H + det H · I = 0 (exact)."""
    for _ in range(trials):
        h = rand_spd(2)
        tr, det = h[0][0] + h[1][1], h[0][0] * h[1][1] - h[0][1] * h[1][0]
        sq = matmul(h, h)
        if any(sq[i][j] - tr * h[i][j] + det * (i == j) != 0 for i in range(2) for j in range(2)):
            return False
    return True


# --- Scalar convex-hull failure -----------------------------------------------------------------------

def scalar_contrast_iv(m):
    return sum(b * x for b, x in zip(B_SCALAR, m)) / iv.sqrt(sum(b * b * x * x for b, x in zip(B_SCALAR, m)))


def check_scalar_hull() -> Record:
    """W = 5, K = 3, γ = 1, α = 1/2, S = 6, β̄ = 40: the derivation's three bounds at β = 40, and every singleton
    contrast over β ∈ [0, 40] above the mixture's (interval cover), so the mixture lies outside the singleton hull."""
    u = [iv.mpf(1) / 2 ** w for w in range(5)]
    q = [1 + 40 * x for x in u]
    f = [iv.sqrt(x) for x in q]
    g = [x ** iv.mpf(2.5) for x in q]
    ff, fg, fm = scalar_contrast_iv(f), scalar_contrast_iv(g), scalar_contrast_iv([39 * a + b for a, b in zip(f, g)])
    exact_q = [1 + 40 * x for x in U1] == [41, 21, 11, 6, Fraction(7, 2)]
    bounds = ff.a > (iv.mpf(-11) / 1000).b and fg.a > (iv.mpf(-131) / 10000).b and fm.b < (iv.mpf(-133) / 10000).a
    bounded = ("scalar hull: F(f) > -0.011, F(g) > -0.0131, F(39f + g) < -0.0133 at β = 40", exact_q and bounds,
               f"intervals at {iv.dps} digits: F(f) = {float(ff.mid):.6f}, F(g) = {float(fg.mid):.6f}, "
               f"F(39f+g) = {float(fm.mid):.6f}")
    integer_zero = all(dot(B_SCALAR, [x ** j for x in U1]) == 0 for j in range(4))
    held = integer_zero
    used = 0
    for s in (iv.mpf(0.5), iv.mpf(1.5), iv.mpf(2.5)):
        ok, n = cover(lambda beta: scalar_contrast_iv([(1 + beta * x) ** s for x in u]), 0, 40,
                      lambda x: x.a > fm.b)
        held &= ok
        used += n
    return report([bounded, ("scalar hull: every singleton contrast on β ∈ [0, 40] exceeds F(39f + g)", held,
                             f"exact zeros for s ∈ {{0, 1, 2, 3}}, interval cover for s ∈ {{1/2, 3/2, 5/2}} "
                             f"({used} intervals)")])


# --- Path Gram bounds ----------------------------------------------------------------------------------------

def check_gram(trials=200) -> Passed:
    """The Gram inequality at M = 1 (G₁² ≤ 4 G₀ G₂) and the cross share (0 ≤ O / m ≤ 1 − 1/N) for nonnegative path
    vectors (correlations ≥ 0)."""
    for _ in range(trials):
        n_paths, dim = RNG.randint(1, 4), RNG.randint(1, 4)
        v = [[abs(rand_q()) for _ in range(dim)] for _ in range(n_paths)]
        if any(not any(x) for x in v):
            continue
        z = abs(rand_q()) + 1
        gram = [[dot(a, b) for b in v] for a in v]
        diagonal = sum(gram[i][i] * z ** (2 * i) for i in range(n_paths))
        off = sum(gram[i][j] * z ** (i + j) for i in range(n_paths) for j in range(n_paths) if i != j)
        if not 0 <= off / (diagonal + off) <= 1 - Fraction(1, n_paths):
            return False
        if n_paths == 2 and (2 * gram[0][1]) ** 2 > 4 * gram[0][0] * gram[1][1]:
            return False
    return True


PROOF_READ = (
    ("two-cone level bound: K ∪ −K ⊇ Rμ, T± ≤ n·inf over the line, R_μ fixed (μ unknown, not random)", "VERIFIED"),
    ("two-cone level bound, hidden assumptions: i.i.d. Gaussian Z_s, Σ_Z ≻ 0, n ≥ p + 2 (Σ̂_Z invertible), μ ∈ K; "
     "μ ≠ 0 not needed (any fixed ray of K through μ gives the line)", "VERIFIED"),
    ("one-cone level bound: d(Z̄, K) ≤ d(Z̄, μ), the (p + 1)-dim Hotelling", "VERIFIED"),
    ("amplitude cone: K_amp is the closed convex hull of the null (rays of single atoms at each β are null means), "
     "closed since H_amp is compact at amplitude 1", "VERIFIED"),
    ("amplitude cone: the hull over β only costs power: the true (one common β) null ⊆ K_amp, so the level holds",
     "VERIFIED"),
    ("amplitude cone: its support function and outer radius √W R α S (u₁ − u_W) β̄ / (2 J_β) (u ≥ 0)", "VERIFIED"),
    ("singleton cone, general nodes in (0, 1]: J ≥ 0, |J| ≤ 1, J₃₄ = c/a, b/a ≤ 4, H₁₂ ≥ 8βc/a, the bound by "
     "telescoping", "VERIFIED"),
    ("scalar monotonicity via the divided-difference integral (s < d = 4, non-integer)", "VERIFIED"),
    ("pilot repair: level ≤ η + (1 − η) δ; a pilot-widened residual box at γ = α/2 tested at α/2 is an instance (no "
     "level defect beyond the stated family, Gaussian seeds and the `mix_null` β grid)", "VERIFIED"),
    ("integral constant 1/2 = B(1/2, 3/2)/π and its Taylor remainder", "VERIFIED"),
    ("grid and weight-rounding error bounds", "VERIFIED"),
    ("cross-share bound: needs exact diagonal fitting; maximised over θ ≤ 1 − 1/N; its SDP support function",
     "VERIFIED"),
    ("PATH_MIX's family is the path Gram family (RMS² = Σ <V_i, V_j> z^(i+j), <V_i, V_j> ≥ 0); the shipped cone "
     "(`coord.mix_atoms`) relaxes it to any G ≥ 0", "VERIFIED"),
)

def main():
    say(verdict(check_line_identity()),
        "line-projection identity: inf_λ (x − λμ)ᵀS⁻¹(x − λμ) = (R_μx)ᵀ(R_μSR_μᵀ)⁻¹(R_μx)",
        "exact rationals, 60 random S ≻ 0, x, μ (d = 2..5), two kernels R_μ, e* feasible and S⁻¹-orthogonal")
    say(verdict(check_hotelling_reduction()),
        "Hotelling reduction: R_μ Σ̂_Z R_μᵀ is the R_μZ_s sample covariance, so the bound is "
        "their p-dim Hotelling T²", "exact rationals, 20 random samples")
    say(verdict(check_shortcut()), "shortcut: Z̄₀ > 0 bounds the negative-cone distance by nZ̄₀²/Σ̂₀₀",
        "exact rationals, 300 random points with c₀ ≤ 0")
    check_level_mc()
    say(verdict(check_convex_weights()), "amplitude cone: Bᵀm / tᵀm is a convex combination of Bᵀf_k / tᵀf_k",
        "exact rationals, 100 random mixtures, t ≥ 0")
    say(verdict(check_coherent_invariance()),
        "coherent invariance: Hotelling is invariant under a coherent invertible map",
        "exact rationals, 30 random cases")
    check_plug_in()
    say(verdict(check_sqrt_formula()), "singleton cone: H^(-1/2) = √(tr H + 2√det H)(H + √det H·I)⁻¹ (2 × 2)",
        "exact Cayley-Hamilton, 50 random H")
    check_cone_counterexample()
    check_scalar_hull()
    say(verdict(check_gram()), "path Gram bounds: G₁² ≤ 4G₀G₂ (M = 1) and 0 ≤ O/m ≤ 1 − 1/N",
        "exact rationals, 200 random nonnegative path sets")
    for claim, read in PROOF_READ:
        say(read, claim, "proof read")
    say("NOT CHECKED", "the derivation's other statements and numerical tables", "not used by gate 1a.1")


if __name__ == "__main__":
    main()
