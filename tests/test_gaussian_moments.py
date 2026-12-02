"""Exact Gaussian trace moments and enclosed power bounds, checked by hand tables, brute force and Monte Carlo."""
import math
from fractions import Fraction
from itertools import product
from math import comb

import mpmath
import numpy as np
import pytest

from tensor_engine import gaussian_moments as gm

KMAX = 6


def double_factorial(n):
    return 1 if n <= 1 else n * double_factorial(n - 2)


def wishart(m, n, kmax=3):
    return gm.trace_moments(kmax, np.ones(m), np.ones(n))


def test_table_rows_sum_to_pairing_count():
    for k in range(1, 6):
        for row in gm.pairing_counts(k).values():
            assert sum(row.values()) == double_factorial(2 * k - 1)


def test_hand_tables():
    assert gm.pairing_counts(1) == {(1,): {((1,), (1,)): 1}}
    assert gm.pairing_counts(2) == {
        (2,): {((2,), (1, 1)): 1, ((1, 1), (2,)): 1, ((2,), (2,)): 1},
        (1, 1): {((1, 1), (1, 1)): 1, ((2,), (2,)): 2},
    }


@pytest.mark.parametrize("m,n", [(1, 1), (2, 3), (5, 4), (7, 7), (3, 11)])
def test_white_wishart_closed_forms(m, n):
    assert wishart(m, n) == [m * n, m * n * (m + n + 1), m * n * (m * m + n * n + 3 * m * n + 3 * m + 3 * n + 4)]


def test_compact_spectrum_equals_expanded():
    values, mult = np.array([0.5, 2.0, 0.0]), np.array([30, 4, 7])
    expanded = np.repeat(values, mult)
    assert gm.trace_moments(4, (values, mult), expanded[::-1]) == gm.trace_moments(4, expanded, expanded)


def test_flat_large_spectrum_is_cheap():
    big = (np.array([1.0]), np.array([100_000]))
    assert gm.trace_moments(KMAX, big, big)[0] == 1e10


class Poly:
    """Exact polynomial in Gaussian entries, an independent route to expectations (Isserlis on monomials)."""

    def __init__(self, terms):
        self.terms = {mono: c for mono, c in terms.items() if c != 0}

    def __add__(self, other):
        out = dict(self.terms)
        for mono, c in other.terms.items():
            out[mono] = out.get(mono, 0) + c
        return Poly(out)

    def __mul__(self, other):
        out = {}
        for (ma, ca), (mb, cb) in product(self.terms.items(), other.terms.items()):
            mono = tuple(x + y for x, y in zip(ma, mb))
            out[mono] = out.get(mono, 0) + ca * cb
        return Poly(out)

    def mean(self):
        total = Fraction(0)
        for mono, c in self.terms.items():
            if all(e % 2 == 0 for e in mono):
                total += c * np.prod([double_factorial(e - 1) for e in mono], dtype=object)
        return total


def sym_matrix(rows):
    return [[Fraction(x) for x in row] for row in rows]


def mat_mul(x, y):
    return [[sum((x[i][t] * y[t][j] for t in range(len(y))), Poly({})) for j in range(len(y[0]))]
            for i in range(len(x))]


def constant(matrix, nvars):
    return [[Poly({(0,) * nvars: Fraction(v)}) if v != 0 else Poly({}) for v in row] for row in matrix]


def variables(rows, cols, offset, nvars):
    def entry(i, j):
        mono = [0] * nvars
        mono[offset + i * cols + j] = 1
        return Poly({tuple(mono): Fraction(1)})
    return [[entry(i, j) for j in range(cols)] for i in range(rows)]


def transpose(x):
    return [list(col) for col in zip(*x)]


def trace_power_mean(inner, k):
    power = inner
    for _ in range(k - 1):
        power = mat_mul(power, inner)
    return sum((power[i][i] for i in range(len(power))), Poly({})).mean()


def test_one_factor_matches_isserlis_brute_force():
    # rotated (non-diagonal) A and B: only eigenvalues may matter
    p, q = 2, 3
    a = sym_matrix([[2, 1, 0], [1, 2, 1], [0, 1, 3]])
    b = sym_matrix([[3, 1], [1, 2]])
    nvars = p * q
    z = variables(p, q, 0, nvars)
    inner = mat_mul(mat_mul(mat_mul(z, constant(a, nvars)), transpose(z)), constant(b, nvars))
    exact = [trace_power_mean(inner, k) for k in (1, 2, 3)]
    eigs = (np.linalg.eigvalsh(np.array(b, dtype=float)), np.linalg.eigvalsh(np.array(a, dtype=float)))
    got = np.array(gm.trace_moments(3, *eigs), dtype=float)
    np.testing.assert_allclose(got, [float(v) for v in exact], rtol=1e-12)


def test_two_factor_matches_isserlis_brute_force():
    m, n, big_k = 2, 2, 2
    nvars = (m + n) * big_k
    r = sym_matrix([[2, 1], [1, 3]])
    b = sym_matrix([[1, 1], [1, 4]])
    mm = sym_matrix([[1, 1], [0, 2]])
    z1 = variables(m, big_k, 0, nvars)
    z2 = variables(n, big_k, m * big_k, nvars)
    def const(x):
        return constant(x, nvars)
    gram_cols = mat_mul(mat_mul(mat_mul(mat_mul(const(mm), transpose(z2)), const(b)), z2), const(transpose(mm)))
    inner = mat_mul(mat_mul(mat_mul(z1, gram_cols), transpose(z1)), const(r))
    exact = [float(trace_power_mean(inner, k)) for k in (1, 2)]
    def eig(x):
        return np.linalg.eigvalsh(np.array(x, dtype=float))
    c = np.array(mm, dtype=float)
    got = np.array(gm.trace_moments(2, eig(r), eig(b), np.linalg.eigvalsh(c.T @ c)), dtype=float)
    np.testing.assert_allclose(got, exact, rtol=1e-12)


def monte_carlo(rows, cols, uses, samples, seed, statistic):
    """Mean and standard error of statistic(eigenvalues of G G^T) over independent Gaussian draws."""
    rng = np.random.default_rng(seed)
    m, n = len(rows), len(cols)
    left, right = np.sqrt(rows)[:, None], np.sqrt(cols)[None, :]
    values = []
    for _ in range(samples // 20_000):
        if uses is None:
            g = left * rng.standard_normal((20_000, m, n)) * right
        else:
            z1 = rng.standard_normal((20_000, m, len(uses)))
            z2 = rng.standard_normal((20_000, n, len(uses)))
            g = left * np.einsum("sik,k,sjk->sij", z1, np.sqrt(uses), z2) * right
        values.append(statistic(np.linalg.svd(g, compute_uv=False) ** 2))
    values = np.concatenate(values)
    return values.mean(axis=0), values.std(axis=0) / np.sqrt(len(values))


SPECTRA = [
    (np.array([1.5, 0.4, 0.0, 2.2, 0.9, 0.3]), np.array([0.2, 1.1, 0.0, 0.7, 1.9, 0.5, 0.0, 1.3, 0.8]),
     np.array([0.6, 1.4, 0.0, 2.0])),
    (np.array([1.0, 0.1, 0.7, 2.5, 1.2, 0.0, 0.4, 0.9]), np.array([0.5, 1.6, 0.3, 0.0, 1.0]),
     np.array([0.2, 1.0, 1.8, 0.9, 0.0, 0.5, 1.3, 0.7, 2.1, 0.4, 0.6, 1.1])),
]


def generic_rank(*spectra):
    return min(int((s > 0).sum()) for s in spectra)


@pytest.mark.parametrize("rows,cols,uses", SPECTRA)
def test_two_factor_moments_match_monte_carlo(rows, cols, uses):
    exact = np.array(gm.trace_moments(KMAX, rows, cols, uses), dtype=float)
    mean, se = monte_carlo(rows, cols, uses, 300_000, 11,
                           lambda lam: np.stack([(lam ** k).sum(-1) for k in range(1, KMAX + 1)], axis=-1))
    assert np.all(np.abs(np.array(exact) - mean) <= 5 * se), (exact, mean, se)
    assert np.all(se[:2] / mean[:2] < 0.005)  # the test resolves k <= 2 to 0.5%; higher k carry heavy-tail noise


@pytest.mark.parametrize("rows,cols", [(SPECTRA[0][0], SPECTRA[0][1]), (SPECTRA[1][0], SPECTRA[1][1])])
def test_one_factor_moments_match_monte_carlo(rows, cols):
    exact = np.array(gm.trace_moments(KMAX, rows, cols), dtype=float)
    mean, se = monte_carlo(rows, cols, None, 300_000, 5,
                           lambda lam: np.stack([(lam ** k).sum(-1) for k in range(1, KMAX + 1)], axis=-1))
    assert np.all(np.abs(np.array(exact) - mean) <= 5 * se), (exact, mean, se)


def test_planted_table_fault_is_detected(monkeypatch):
    genuine = gm.pairing_counts
    assert wishart(3, 4, 2) == [12, 12 * 8]
    faulty = {mu: dict(row) for mu, row in genuine(2).items()}
    faulty[(2,)][((2,), (2,))] += 1
    monkeypatch.setattr(gm, "pairing_counts", lambda k: faulty if k == 2 else genuine(k))
    assert wishart(3, 4, 2) != [12, 12 * 8]


def narayana_moments(ratio, count):
    """Moments m_1..m_count of the unit-mean Marchenko-Pastur law (Narayana polynomials in the ratio)."""
    return [sum(comb(k, r) * comb(k - 1, r) / (r + 1) * ratio ** r for r in range(k)) for k in range(1, count + 1)]


def marchenko_pastur_power(ratio, a):
    lo, hi = (1 - ratio ** 0.5) ** 2, (1 + ratio ** 0.5) ** 2
    density = lambda x: mpmath.sqrt((hi - x) * (x - lo)) / (2 * mpmath.pi * ratio * x)
    return float(mpmath.quad(lambda x: x ** a * density(x), [lo, hi]))


THREE_ATOMS = ([0.5, 1.0, 4.0], [2, 1, 3])


def three_atom_moments():
    atoms, weights = THREE_ATOMS
    return [sum(w * x ** k for x, w in zip(atoms, weights)) for k in range(1, 7)]


def mp_atom_sum(a):
    """sum w x^a over the atoms, in 60-digit mpmath."""
    return mpmath.fsum(w * mpmath.mpf(x) ** mpmath.mpf(a) for x, w in zip(*THREE_ATOMS))


def test_gauss_rule_encloses_three_atoms_and_collapses():
    for a in (0.25, 0.5, 1.5, 2.7):
        with mpmath.workdps(60):
            exact = mp_atom_sum(a)
            lower, upper = gm.power_bounds(a, 6, three_atom_moments())
            assert mpmath.mpf(lower) <= exact <= mpmath.mpf(upper)
        assert upper - lower <= 1e-15 * upper


def test_integer_exponent_encloses_a_rational_moment_that_is_no_float():
    thirds = [Fraction(1, 3), Fraction(1, 9), Fraction(4, 27), Fraction(1, 3)]
    for a in (1, 2, 3):
        lower, upper = gm.power_bounds(a, Fraction(2, 3), thirds)
        exact = ([Fraction(2, 3)] + thirds)[a]
        assert Fraction(lower) < exact < Fraction(upper)
        assert upper == math.nextafter(lower, math.inf)


def test_floats_and_their_fractions_give_identical_bounds():
    moments = three_atom_moments()
    exact = [Fraction(m) for m in moments]
    assert gm.power_bounds(0.5, 6, moments) == gm.power_bounds(Fraction(1, 2), Fraction(6), exact)


def test_planted_weight_fault_fails_the_moment_certificate(monkeypatch):
    moments = three_atom_moments()
    assert gm.power_bounds(0.5, 6, moments)
    genuine = gm._weight
    monkeypatch.setattr(gm, "_weight", lambda *args: 1.001 * genuine(*args))
    with pytest.raises(ValueError, match="not enclosed"):
        gm.power_bounds(0.5, 6, moments)


def test_single_atom_and_trivial_cases():
    assert gm.power_bounds(0.5, 0, [0.0, 0.0]) == (0.0, 0.0)
    lower, upper = gm.power_bounds(0.5, 3, [12.0, 48.0, 192.0])
    assert lower <= 6.0 <= upper and upper - lower < 1e-12
    assert gm.power_bounds(2, 3, [3.0, 7.0, 20.0]) == (7.0, 7.0)


@pytest.mark.parametrize("ratio,max_width", [(1.0, 2 * 0.066), (0.25, 2 * 0.0029), (0.05, 2 * 0.00003)])
def test_marchenko_pastur_bracket(ratio, max_width):
    exact = marchenko_pastur_power(ratio, 0.5)
    lower, upper = gm.power_bounds(0.5, 1, narayana_moments(ratio, 6))
    assert lower < exact < upper
    assert (upper - lower) / exact <= max_width


def test_more_moments_tighten_the_bracket():
    width = lambda count: np.subtract(*gm.power_bounds(0.5, 1, narayana_moments(0.25, count))[::-1])
    assert width(4) > width(6) > width(8)


@pytest.mark.parametrize("a", [0.25, 0.5, 1.5, 2.5])
def test_exponent_sides_follow_derivative_signs(a):
    exact = marchenko_pastur_power(0.25, a)
    lower, upper = gm.power_bounds(a, 1, narayana_moments(0.25, 6))
    assert lower < exact < upper


@pytest.mark.parametrize("rows,cols,uses", SPECTRA)
def test_bracket_contains_monte_carlo_nuclear_norm(rows, cols, uses):
    rank = generic_rank(rows, cols, uses)
    lower, upper = gm.power_bounds(0.5, rank, gm.trace_moments(KMAX, rows, cols, uses))
    mean, se = monte_carlo(rows, cols, uses, 300_000, 3, lambda lam: np.sqrt(lam).sum(-1))
    assert lower - 4 * se <= mean <= upper + 4 * se
    assert lower < upper and (upper - lower) / mean < 0.5


def test_inconsistent_moments_are_refused():
    with pytest.raises(ValueError):
        gm.power_bounds(0.5, 1, [1.0, 0.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        gm.power_bounds(0.5, 1, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        gm.power_bounds(0.5, 0, [1.0, 1.0])
    with pytest.raises(ValueError):
        gm.power_bounds(0.5, 1, [1.0])
