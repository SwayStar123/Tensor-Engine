"""Deterministic equivalents of a first step's functionals on the gradient's Gaussian law (todo O17(b)).

The summed gradient of K uses is G = k Delta X^T with Delta (m x K) and X (n x K) independent centred Gaussians of
separable covariance r_i Gamma_uv and c_j S_uv (`step_constants.GradientLaw`). With A = Gamma^1/2 S^1/2 = P Sigma^1/2 Q^T,
Z1 P and Z2 Q are again i.i.d., so G has the law of

    G = gamma R^1/2 Z1 Sigma^1/2 Z2^T C^1/2,    Sigma = diag(eig(Gamma S)),    X = C^1/2 Z2 Q^T S^1/2,

(`Separable`: the profiles r, sigma, c as classes of equal values) and every functional of G alone is one of these three
profiles. A lookup has G = gamma R^1/2 Z C^1/2 (``uses`` None). What is computed here, each with its error:

* `SingularLaw`: the limiting law of G's squared singular values at the finite profiles (the double-scattering
  deterministic equivalent: G G^T = R^1/2 Z1 B Z1^T R^1/2 is a weighted sample covariance given B = Sigma^1/2 Z2^T C Z2
  Sigma^1/2, itself one; Silverstein's equation twice, `_solve`), as a quadrature whose mass is G's rank and whose first
  moment is E ||G||_F^2. Spectral steps (Muon, polar, Shampoo) are sums over it; their errors per observable are
  `SPECTRAL_EQUIVALENT`'s. The Stein divergence of a spectral map (`divergence`) is read on it too.
* `gaussian_root`, `tilted`: E sqrt(Sum w g^2) and the tilted Gaussian moments E[g_k^2 ... / Q^p], 1-D integrals.
* Row and column normalisations: ||G_i|| = gamma sqrt(r_i) sqrt(Sum sigma g^2) sqrt(Sum c h^2) with the two factors
  independent (given Delta_i, the n entries of G_i are independent N(0, c_j Delta_i S Delta_i^T)): exact.
* `normalised`: factored (Adafactor) and alternating (Sinkhorn) normalisations D1 G D2, whose row and column factors
  are read at the law of large numbers over the other side (each row's energy given its latent vector a is a sum of n
  independent terms): mean field (`NORMALISED_MEAN_FIELD`); Sinkhorn's threshold through a certified bound on the
  rows it zeroes (`zeroed_rows`).
* `frame_*`: steps that act on a spectral step's rows or entries (post-step second moments), through the rows of G's
  singular frames; exact for flat row and column profiles (the frames are Haar and independent of the singular values),
  read the same way otherwise (`HAAR_FRAMES`).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre

from .assumptions import Stated
from .errors import DerivationError

SPECTRAL_EQUIVALENT = Stated(
    "spectral deterministic equivalent",
    "a spectral first step (Muon, polar, Shampoo, SOAP's two-sided step, the rank cap) is read on the deterministic "
    "equivalent of the gradient's singular-value law at its finite shape (`equivalents.SingularLaw`: the "
    "double-scattering fixed point over the row, use and column profiles of its Gaussian law) instead of the expected "
    "law of a draw. Not a theorem (P121: Wick proves O(1/K) only for fixed-degree polynomials); per observable, "
    "measured: gain and size of Muon and the polar factor within 1 / min(rows, cols, K) + (2 / rows + 2 / cols) / K_eff "
    "(K_eff = (tr Sigma)^2 / tr Sigma^2: a component all uses share, K_eff -> 1, carries the chi-square fluctuation "
    "of its weight; +5% at 32 x 32 with one shared component; up to 1.2x the rate where the inputs sit at the "
    "positive-semidefinite edge, 192 x 192); a negative power's size is under-stated, one-sided, by O(1 / (e - r)) (-9% to -15% "
    "where admitted: 32^3 at s^-0.2, 8 x 9 x 100 at s^-0.4); at s^-1 and s^-2 the size is the exact finite-size "
    "moment for flat rows and columns (P124 (68), (70); `inverse_moment`) and otherwise the free value times the flat "
    "law's factor (P124 (69), (73); `inverse_moment_factor`, 1% short on a two-level row profile); refused beyond "
    "`inverse_power_limit`; the Stein ratio is bracketed (`step_constants.STEIN_BRACKET`). The quadrature's own "
    "error is certified against the exact mass and first moment; a shared component is read as its equivalent's bump, "
    "whose mass above the normalised singular value 1 (its normalisation by the expected norm instead of the "
    "realised one) is read at 1, refused beyond the rate.")
NORMALISED_MEAN_FIELD = Stated(
    "normalised mean field",
    "a factored (Adafactor) or alternating (Sinkhorn) normalisation of a several-use gradient reads each row's "
    "(column's) normalising energy at its law of large numbers over the columns (rows) given that row's latent use "
    "vector (`equivalents.normalised`): a bias claim, not a pointwise one (a row's norm fluctuates by sqrt(2 / cols)); "
    "measured on flat laws within 1 / rows + 1 / cols, the gain over-stated by 3-4% (one-sided); off for probe "
    "spectra and skewed lookups (the factored size, read as sqrt(rows cols), 7-58% off; its action ratio up to +271% "
    "with a spike; a skewed lookup's size -58% to +27%); Gaussian signals and inputs.")
HAAR_FRAMES = Stated(
    "haar singular frames",
    "a step acting on a spectral step's rows or entries (a post-step second moment) reads the rows of the gradient's "
    "left and right singular frames as uniformly rotated, independent of its singular values, scaled by the row "
    "(column) profile: exact for flat profiles (the Gaussian law is then bi-orthogonally invariant); for a probe's "
    "spectra it under-states the step, measured one-sided (gain -5% to -17%, -47% with a spike; sign agreement -5% to "
    "-35%); the singular values on their deterministic equivalent (`SPECTRAL_EQUIVALENT`), whose quadrature weights "
    "enter the sign agreement's Gaussian integral as fractional multiplicities (exact as the rank grows; "
    "`frame_signs`).")

TIES = 1e-12        # profile values are resolved to this fraction of the largest (their decomposition's rounding)


@dataclass(frozen=True)
class Profile:
    """A finite law of nonnegative values as classes: ``values`` with ``counts`` (multiplicities)."""
    values: np.ndarray
    counts: np.ndarray

    @classmethod
    def of(cls, array) -> "Profile":
        """Values at most `TIES` of the largest (a structural zero's rounding, e.g. a softmax residual's covariance) are 0."""
        a = np.clip(np.asarray(array, dtype=float), 0.0, None)
        a[a <= TIES * (a.max() if a.size else 0.0)] = 0.0
        values, counts = np.unique(a, return_counts=True)
        return cls(values, counts.astype(float))

    @property
    def total(self) -> float:
        return float(self.counts @ self.values)

    @property
    def size(self) -> float:
        return float(self.counts.sum())

    @property
    def positive(self) -> float:
        return float(self.counts[self.values > 0].sum())

    def normalised(self) -> "Profile":
        return Profile(self.values / self.total, self.counts)

    def key(self) -> tuple:
        return tuple(self.values.tolist()), tuple(self.counts.tolist())


@dataclass(frozen=True)
class Separable:
    """The law of G up to its scale gamma (module docstring): row profile r (m), use profile sigma = eig(Gamma S) (K;
    None: independent entries, a lookup) and column profile c (n). ``inputs``: per use class, the summed diagonal of
    Q^T S Q (the inputs' covariance in the uses' singular basis); None with ``uses``."""
    rows: Profile
    cols: Profile
    uses: Profile | None
    inputs: np.ndarray | None = None

    @property
    def energy(self) -> float:
        """E ||G||_F^2 / gamma^2."""
        return self.rows.total * self.cols.total * (1.0 if self.uses is None else self.uses.total)

    @property
    def size(self) -> float:
        """min(rows, cols, K): the equivalent's dimension."""
        return min([self.rows.size, self.cols.size] + ([] if self.uses is None else [self.uses.size]))

    @property
    def rate(self) -> float:
        """`SPECTRAL_EQUIVALENT`'s stated relative error: 1 / min(rows, cols, K) + (2 / rows + 2 / cols) / K_eff, K_eff =
        (tr Sigma)^2 / tr Sigma^2 (1 for a lookup)."""
        keff = 1.0 if self.uses is None else self.uses.total ** 2 / float(self.uses.counts @ self.uses.values ** 2)
        return 1.0 / self.size + (2.0 / self.rows.size + 2.0 / self.cols.size) / keff

    @property
    def rank(self) -> float:
        """G's rank (almost surely): its fewest positive classes."""
        sizes = [self.rows.positive, self.cols.positive] + ([] if self.uses is None else [self.uses.positive])
        return min(sizes)

    def transposed(self) -> "Separable":
        return Separable(self.cols, self.rows, self.uses, None)


@dataclass(frozen=True)
class UseBasis:
    """Two use covariances Gamma, S of block form I_B (x) E + 1 1^T (x) F (`use_kernels.Block`) in the singular basis of
    Gamma^1/2 S^1/2: on the constant sequence vector both are E + B F, on its B - 1 complements E, so each ``part`` is a
    T x T problem (multiplicity, S's root on it, Q^T, sigma). ``profile``: sigma = eig(Gamma S) as classes; ``inputs``:
    the class sums of diag(Q^T S Q)."""
    parts: tuple
    batch: int

    @classmethod
    def of(cls, gamma: tuple[np.ndarray, np.ndarray], s: tuple[np.ndarray, np.ndarray], batch: int) -> "UseBasis":
        parts = []
        for (eg, es), multiplicity in (((gamma[0], s[0]), batch - 1),
                                       ((gamma[0] + batch * gamma[1], s[0] + batch * s[1]), 1)):
            for name, block in (("signals'", eg), ("inputs'", es)):
                w = np.linalg.eigvalsh((block + block.T) / 2)
                if w.min() < -1e-9 * max(w.max(), 0.0):
                    raise DerivationError(f"the uses' {name} covariance is not positive semidefinite (eigenvalue "
                                          f"{w.min():.3g} of {w.max():.3g}): not a Gaussian law")
            if multiplicity:
                root = _psd_root(es)
                _, sv, qt = np.linalg.svd(_psd_root(eg) @ root)
                parts.append((multiplicity, root, qt, sv ** 2))
        return cls(tuple(parts), batch)

    @functools.cached_property
    def _classes(self):
        v = np.concatenate([p[3] for p in self.parts])
        c = np.concatenate([np.full(p[3].size, float(p[0])) for p in self.parts])
        t = np.concatenate([np.einsum("ij,jk,ik->i", p[2], p[1] @ p[1], p[2]) * p[0] for p in self.parts])
        # eigenvalues equal (or zero) up to the decomposition's rounding, 1e-12 of the largest, are one class
        top = v.max() if v.size and v.max() > 0 else 1.0
        _, index = np.unique(np.round(v / (TIES * top)), return_inverse=True)
        values = np.bincount(index, v * c) / np.bincount(index, c)
        values[values <= TIES * top] = 0.0
        return Profile(values, np.bincount(index, c)), np.bincount(index, t), index

    @property
    def profile(self) -> Profile:
        return self._classes[0]

    @property
    def inputs(self) -> np.ndarray:
        return self._classes[1]

    def weighted(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """S^1/2 Q diag(g) Q^T S^1/2 for per-class weights g, as the block form's (E, F)."""
        index, start, blocks = self._classes[2], 0, []
        for multiplicity, root, qt, sigma in self.parts:
            w = g[index[start:start + sigma.size]]
            start += sigma.size
            blocks.append(root @ qt.T @ (w[:, None] * qt) @ root)
        if len(blocks) == 1:
            return blocks[0], np.zeros_like(blocks[0])
        return blocks[0], (blocks[1] - blocks[0]) / self.batch


def _psd_root(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


# ----- the singular-value law ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SingularLaw:
    """A quadrature for Sum_j f(lambda_j) over G's nonzero squared singular values, normalised to E ||G||_F^2 = 1:
    Sum_q weights_q f(nodes_q); the weights sum to G's rank and their first moment is 1 (both exact: the quadrature's
    deviation from them, ``error``, is rescaled away). ``measure``: the quadrature's weights in lambda (weights = density
    x measure); ``law``: the normalised profiles it solved (`Separable`)."""
    nodes: np.ndarray
    weights: np.ndarray
    measure: np.ndarray
    error: float
    law: Separable | None = None

    @property
    def values(self) -> np.ndarray:
        """The normalised singular values t = s / ||G||_F, at most 1 as for every matrix (the equivalent's mass above 1, a
        shared component's bump normalised by the expected norm instead of the realised one, is read at 1; refused by
        `singular_law` where its share of the first moment exceeds the stated rate, `Separable.rate`)."""
        return np.minimum(np.sqrt(self.nodes), 1.0)

    def above(self, threshold: float) -> float:
        """The expected number of normalised squared singular values at or above ``threshold``."""
        return float(self.weights[self.nodes >= threshold].sum())


# relative tolerance of the quadrature against its exact mass and first moment; a larger deviation is refused
QUADRATURE_TOLERANCE = 1e-3
_AXIS = 1e-13               # the relative imaginary part the solve ends at (the real axis, numerically)
# the largest last Newton step the solve accepts, relative (a first-order forward-error estimate, not a certificate:
# residuals reach rounding and the Jacobian's condition, up to ~1e6 at a square hard edge, leaves steps near 1e-9); the
# quadrature's mass and first moment are what is checked, at `QUADRATURE_TOLERANCE`
SOLVE_ACCURACY = 1e-7


def singular_law(law: Separable) -> SingularLaw:
    return _singular_law(law.rows.key(), law.cols.key(), None if law.uses is None else law.uses.key())


@functools.lru_cache(maxsize=256)
def _singular_law(rows, cols, uses) -> SingularLaw:
    r, c = (Profile(np.array(v), np.array(n)).normalised() for v, n in (rows, cols))
    sigma = None if uses is None else Profile(np.array(uses[0]), np.array(uses[1])).normalised()
    law = Separable(r, c, sigma)
    rank = law.rank
    if rank == 0:
        return SingularLaw(np.zeros(0), np.zeros(0), np.zeros(0), 0.0, law)
    if rank == 1:                       # one singular value, whose normalised square is 1
        return SingularLaw(np.ones(1), np.ones(1), np.ones(1), 0.0, law)
    coarse = np.geomspace(1e-14, 16.0, 4401)            # eigenvalues over E ||G||_F^2; a support reaching 16 is refused
    inside = _density(law, coarse) * coarse > 1e-10 * rank
    if not inside.any() or inside[-1]:
        raise DerivationError("singular-value equivalent: no support found below 16 E ||G||_F^2")
    edges = np.flatnonzero(np.diff(inside.astype(int)))
    starts = ([0] if inside[0] else []) + [e + 1 for e in edges if inside[e + 1]]
    ends = [e for e in edges if inside[e]] + ([coarse.size - 1] if inside[-1] else [])
    theta, gl = roots_legendre(400)
    theta, gl = (theta + 1) * math.pi / 2, gl * math.pi / 2
    nodes, measure = [], []
    for s, e in zip(starts, ends):
        lo = 0.0 if s == 0 else _edge(law, coarse[s - 1], coarse[s])
        hi = _edge(law, coarse[e + 1], coarse[e]) if e + 1 < coarse.size else coarse[e]
        nodes.append(lo + (hi - lo) * (1 - np.cos(theta)) / 2)
        measure.append((hi - lo) * np.sin(theta) / 2 * gl)
    x, dx = np.concatenate(nodes), np.concatenate(measure)
    w = _density(law, x) * dx
    mass, moment = float(w.sum()), float(w @ x)
    error = max(abs(mass / rank - 1), abs(moment / mass * rank - 1) if mass > 0 else 1.0)
    if not error <= QUADRATURE_TOLERANCE:
        raise DerivationError(f"singular-value equivalent: quadrature mass {mass:.6g} against rank {rank:g}, first "
                              f"moment {moment:.6g} against 1")
    scale = rank / mass
    out = SingularLaw(x / (moment * scale), w * scale, dx * scale, error, law)
    excess = float(out.weights @ np.clip(out.nodes - 1.0, 0.0, None))
    if excess > law.rate:
        raise DerivationError(f"singular-value equivalent: {excess:.3g} of E ||G||_F^2 lies above the normalised singular "
                              f"value 1, beyond the stated rate {law.rate:.3g}")
    return out


# The negative-power thresholds, each one named quantity (P121 (22), confirmed by P123 (5.1), and the hard-edge densities):
# Sum s^-a is read only for a below moment_exponent(d, e, f) / INVERSE_MOMENT_ORDER and below
# HARD_EDGE_EXPONENT[number of other dimensions equal to the smallest]
INVERSE_MOMENT_ORDER = 2        # the moment of Sum s^-a required finite: its variance, so that the mean the equivalent
                                # reads is a typical value (a choice, not a finiteness condition)
HARD_EDGE_EXPONENT = {0: math.inf, 1: 1.0, 2: 2.0 / 3.0}       # the equivalent's density ~ x^-1/2, x^-2/3 at 0


def moment_exponent(d: float, others) -> float:
    """P121 (22)'s finiteness exponent of E Sum s^-a: min(e - d + 1, f - d + 1), d the smallest active dimension."""
    return min(e - d + 1 for e in others)


def _wishart_pair(law: Separable):
    """(d, g_e, g_f, t_1, t_2) of P124 (67): G's positive spectrum as W_e^1/2 D0^1/2 W_f D0^1/2 W_e^1/2 with D0 the use
    profile, for flat active rows and columns (their values folded into D0), where the uses are the bottleneck (d = use
    rank <= min(rows, cols)) or flat (d the smallest dimension); t_k = Sum_classes D0^-k / d. None otherwise."""
    if law.uses is None:
        return None
    r, c, s = (p.values[p.values > 0] for p in (law.rows, law.cols, law.uses))
    if r.size != 1 or c.size != 1:
        return None
    m, n = law.rows.positive, law.cols.positive
    keep = law.uses.values > 0
    sigma, counts = s * r[0] * c[0], law.uses.counts[keep]
    uses = float(counts.sum())
    if uses <= min(m, n):
        d, e, f = uses, m, n
        t1, t2 = float(counts @ sigma ** -1.0) / d, float(counts @ sigma ** -2.0) / d
    elif sigma.size == 1:
        d, e, f = sorted([m, n, uses])
        t1, t2 = float(sigma[0]) ** -1, float(sigma[0]) ** -2
    else:
        return None
    return d, e - d, f - d, t1, t2


def inverse_moment(law: Separable, k: int) -> float | None:
    """E Sum s^-2k over G's positive singular values (its unit scale), exactly at finite size for k = 1, 2 where
    `_wishart_pair` holds: d t_1 / ((g_e - 1)(g_f - 1)) and d b(g_e) b(g_f) ([(g_e - 1)(g_f - 1) + 2] t_2 + (g_e + g_f -
    3) d t_1^2), b(g) = 1 / (g (g - 1)(g - 3)) (P124 (68), (70)); None elsewhere."""
    pair = _wishart_pair(law) if k in (1, 2) else None
    if pair is None:
        return None
    d, ge, gf, t1, t2 = pair
    if k == 1:
        return d * t1 / ((ge - 1) * (gf - 1))
    b = lambda g: 1 / (g * (g - 1) * (g - 3))
    return d * b(ge) * b(gf) * (((ge - 1) * (gf - 1) + 2) * t2 + (ge + gf - 3) * d * t1 ** 2)


def inverse_moment_factor(law: Separable, k: int) -> float:
    """The exact-over-free ratio of E Sum s^-2k for flat profiles, read as an approximation elsewhere: 1 / ((1 - 1/g_e)
    (1 - 1/g_f)) at k = 1 and P124 (73) at k = 2 (theta = d), g the other dimensions' gaps to the smallest; 1 otherwise
    (two dimensions, a lookup, or k > 2: the free value, its O(1 / g) bias stated)."""
    dims = sorted([law.rows.positive, law.cols.positive] + ([] if law.uses is None else [law.uses.positive]))
    if len(dims) < 3 or k not in (1, 2):
        return 1.0
    d, ge, gf = dims[0], dims[1] - dims[0], dims[2] - dims[0]
    if k == 1:
        return 1 / ((1 - 1 / ge) * (1 - 1 / gf))
    return ((1 - (ge + gf + 3 * d - 3) / (ge * gf + d * (ge + gf)))
            / ((1 - 1 / ge) * (1 - 3 / ge) * (1 - 1 / gf) * (1 - 3 / gf)))


def inverse_power_limit(law: Separable) -> float:
    """The exponent a below which Sum s^-a over G's nonzero singular values is read on the equivalent (the named
    thresholds above; d the smallest active dimension of rows, cols and uses, e and f the others, profiles strictly
    positive)."""
    dims = sorted([law.rows.positive, law.cols.positive] + ([] if law.uses is None else [law.uses.positive]))
    d, others = dims[0], dims[1:]
    return min(moment_exponent(d, others) / INVERSE_MOMENT_ORDER, HARD_EDGE_EXPONENT[sum(e == d for e in others)])


def _edge(law: Separable, outside: float, inside: float) -> float:
    """The support's edge between a grid point outside it and one inside, by bisection in log x."""
    a, b = math.log(outside), math.log(inside)
    for _ in range(60):
        mid = (a + b) / 2
        if _density(law, np.array([math.exp(mid)]))[0] * math.exp(mid) > 1e-12 * law.rank:
            b = mid
        else:
            a = mid
    return math.exp((a + b) / 2)


def _density(law: Separable, x: np.ndarray) -> np.ndarray:
    """The equivalent's density of G G^T's nonzero eigenvalues at x > 0 (normalised profiles): Im tr(kappa R - z)^-1 /
    pi, less the zero atom."""
    r = law.rows
    kappa = _solve(law, x)[0]
    z = x * (1 + 1j * _AXIS)
    step = max(1, _CHUNK // r.values.size)
    trace = np.concatenate([(r.counts / (kappa[i:i + step, None] * r.values - z[i:i + step, None])).sum(axis=1)
                            for i in range(0, x.size, step)]) + (r.size - law.rank) / z
    return np.clip(trace.imag / math.pi, 0.0, None)


# the most (point, profile class) pairs one solve holds: chunks of the points keep its arrays to ~64 MB
_CHUNK = 1 << 21


def _solve(law: Separable, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_solve_chunk` over chunks of the points."""
    classes = law.rows.values.size + law.cols.values.size + (0 if law.uses is None else law.uses.values.size)
    step = max(1, _CHUNK // classes)
    parts = [_solve_chunk(law, x[i:i + step]) for i in range(0, x.size, step)]
    return tuple(np.concatenate(p) for p in zip(*parts))


def _solve_chunk(law: Separable, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(kappa, delta, delta2) at z = x (1 + i eta), continued by Newton's method from eta = max(1, `_FAR` / x), where z is
    far outside the support and -1/z starts the Stieltjes branch, to `_AXIS` over `_STEPS` geometric levels; a
    point whose step does not converge or leaves the branch (Im delta < 0 or Im delta2 < 0) is continued again from the
    last level it held, over halved steps in log eta (`_continue`).

    G G^T = Sum_k b_k y_k y_k^T, y_k ~ N(0, R), b the eigenvalues of B (the column-and-use side): its resolvent is
    (kappa R - z)^-1 with delta = tr R (kappa R - z)^-1 and kappa = tr B (I + delta B)^-1 (Silverstein). A lookup has B =
    C: kappa = Sum c / (1 + c delta). Otherwise B = Sigma^1/2 Z2^T C Z2 Sigma^1/2 and kappa = (K - m2 / delta) / delta with
    m2 = tr (B - w)^-1 at w = -1 / delta, B's own equivalent: m2 = Sum_k 1 / (kappa2 sigma_k - w), kappa2 = Sum_j c_j /
    (1 + c_j delta2), delta2 = Sum_k sigma_k / (kappa2 sigma_k - w). Unknowns (delta, delta2)."""
    first = np.maximum(1.0, _FAR / x)
    delta = -1.0 / (x * (1 + 1j * first))
    delta2 = delta.copy()
    eta = first
    for step in range(_STEPS + 1):
        level = first * (_AXIS / first) ** (step / _STEPS)
        delta, delta2 = _continue(law, x, eta, level, delta, delta2, 0, step == _STEPS)
        eta = level
    return _kappa(law.cols, law.uses, delta, delta2)[0], delta, delta2


_FAR = 64.0                 # |z| beyond the support (refused past 16 E ||G||_F^2) where the path starts
_STEPS = 32                 # the path's geometric levels in eta
_SUBDIVISIONS = 30          # the most halvings of a continuation step in log eta


def _continue(law: Separable, x, start, level, delta, delta2, depth: int, last: bool):
    """Newton at eta = ``level`` from the solution at ``start`` (per point); the points it fails at are continued over
    sqrt(start level) first. At the last level the forward error (the last Newton step) is accepted at
    `SOLVE_ACCURACY`."""
    d, d2, ok = _newton(law, x * (1 + 1j * level), delta.copy(), delta2.copy(), 1e-13 if last else 1e-6,
                        SOLVE_ACCURACY if last else 1e-6)
    if ok.all():
        return d, d2
    if depth == _SUBDIVISIONS:
        raise DerivationError("singular-value equivalent: the fixed point did not converge on the Stieltjes branch")
    bad = ~ok
    middle = np.sqrt(start[bad] * level[bad])
    m1, m2 = _continue(law, x[bad], start[bad], middle, delta[bad], delta2[bad], depth + 1, False)
    d[bad], d2[bad] = _continue(law, x[bad], middle, level[bad], m1, m2, depth + 1, last)
    return d, d2


def _newton(law: Separable, z, delta, delta2, tolerance: float, accuracy: float):
    """Newton's method on (delta, delta2) at z; ``ok``: the last step within ``accuracy`` of both unknowns and both on
    the Stieltjes branch."""
    r, c, s = law.rows, law.cols, law.uses
    for _ in range(40):
        f, j = _residual(r, c, s, z, delta, delta2)
        if s is None:
            step1, step2 = f[0] / j[0][0], np.zeros_like(delta)
        else:
            det = j[0][0] * j[1][1] - j[0][1] * j[1][0]
            step1 = (f[0] * j[1][1] - f[1] * j[0][1]) / det
            step2 = (j[0][0] * f[1] - j[1][0] * f[0]) / det
        delta, delta2 = delta - step1, delta2 - step2
        if np.all(np.abs(step1) <= tolerance * np.abs(delta)) and np.all(np.abs(step2) <= tolerance * np.abs(delta2)):
            break
    with np.errstate(invalid="ignore"):
        ok = (np.abs(step1) <= accuracy * np.abs(delta)) & (delta.imag >= -1e-12 * np.abs(delta))
        if s is not None:
            ok &= (np.abs(step2) <= accuracy * np.abs(delta2)) & (delta2.imag >= -1e-12 * np.abs(delta2))
    return delta, delta2, ok


def _kappa(c: Profile, s: Profile | None, delta, delta2):
    """kappa and its derivatives in (delta, delta2), and the inner residual with its derivatives (`_solve`)."""
    if s is None:
        den = 1 + c.values[None, :] * delta[:, None]
        kappa = (c.counts * c.values / den).sum(axis=1)
        dk = -(c.counts * c.values ** 2 / den ** 2).sum(axis=1)
        return kappa, dk, 0.0, None
    cden = 1 + c.values[None, :] * delta2[:, None]
    k2 = (c.counts * c.values / cden).sum(axis=1)
    dk2 = -(c.counts * c.values ** 2 / cden ** 2).sum(axis=1)
    w = -1.0 / delta
    d = k2[:, None] * s.values[None, :] - w[:, None]
    d2 = d * d
    m2 = (s.counts / d).sum(axis=1)
    sig_d2 = (s.counts * s.values / d2).sum(axis=1)
    one_d2 = (s.counts / d2).sum(axis=1)
    f2 = delta2 - (s.counts * s.values / d).sum(axis=1)
    df2 = (-sig_d2 / delta ** 2, 1 + (s.counts * s.values ** 2 / d2).sum(axis=1) * dk2)
    dm2 = (one_d2 / delta ** 2, -sig_d2 * dk2)
    kappa = (s.size - m2 / delta) / delta
    dk = (-s.size / delta ** 2 - dm2[0] / delta ** 2 + 2 * m2 / delta ** 3, -dm2[1] / delta ** 2)
    return kappa, dk, f2, df2


def _residual(r: Profile, c: Profile, s: Profile | None, z, delta, delta2):
    kappa, dk, f2, df2 = _kappa(c, s, delta, delta2)
    e = kappa[:, None] * r.values[None, :] - z[:, None]
    f1 = delta - (r.counts * r.values / e).sum(axis=1)
    slope = (r.counts * r.values ** 2 / e ** 2).sum(axis=1)
    if s is None:
        return (f1,), ((1 + slope * dk,),)
    return (f1, f2), ((1 + slope * dk[0], slope * dk[1]), df2)


# ----- Gaussian integrals ----------------------------------------------------------------------------------------------

# the relative error the Gaussian integrals are certified to (quad_vec's error estimate against the norm of its value)
INTEGRAL_TOLERANCE = 1e-9


def _integral(f, power: float) -> np.ndarray:
    """(1 / Gamma(p)) int_0^inf t^(p - 1) f(t) dt for a vector-valued f decaying at infinity, over t = e^y; the
    quadrature's error estimate beyond `INTEGRAL_TOLERANCE` is refused."""
    def g(y):
        t = math.exp(y)
        return t ** power * f(t)
    value, error = quad_vec(g, -60.0, 60.0, epsrel=1e-11, epsabs=0.0)
    value = np.asarray(value)
    if not error <= INTEGRAL_TOLERANCE * np.linalg.norm(value):
        raise DerivationError(f"Gaussian integral: quadrature error {error:.3g} against {np.linalg.norm(value):.3g}")
    return value / math.gamma(power)


def _log_laplace(w: Profile, t: float) -> float:
    return -0.5 * float(w.counts @ np.log1p(2 * t * w.values))


def laplace(w: Profile, t: float) -> float:
    """E exp(-t Sum_k w_k g_k^2) = prod (1 + 2 t w_k)^(-counts / 2)."""
    return math.exp(_log_laplace(w, t))


def gaussian_root(w: Profile) -> float:
    """E sqrt(Sum_k w_k g_k^2), g i.i.d. N(0, 1) over the classes' counts: (1 / (2 sqrt(pi))) int (1 - L(t)) t^(-3/2) dt."""
    total = w.total
    if total == 0:
        return 0.0
    unit = Profile(w.values / total, w.counts)
    return math.sqrt(total) * float(_integral(lambda t: np.array([-math.expm1(_log_laplace(unit, t)) / t]), 0.5)[0]) / 2


def tilted(w: Profile, power: float, pairs: bool = False):
    """For Q = Sum_k w_k g_k^2 (g i.i.d. N(0, 1) over the classes' counts): E Q^-p and E[g_k^2 Q^-p] per class; with
    ``pairs`` also E[g_k^2 g_l^2 Q^-p] for distinct coordinates k, l as a class matrix and E[g_k^4 Q^-p] per class. By
    Q^-p = int t^(p - 1) e^(-tQ) dt / Gamma(p), under which g_k has variance tau_k = 1 / (1 + 2 t w_k). E Q^-p is
    infinite where p reaches half Q's positive count (returned as such, the finite terms integrated without it)."""
    n = w.values.size
    finite = power < float(w.counts[w.values > 0].sum()) / 2

    def f(t):
        tau = 1.0 / (1 + 2 * t * w.values)
        lap = laplace(w, t)
        out = ([[lap]] if finite else []) + [lap * tau]
        if pairs:
            out += [lap * np.outer(tau, tau).ravel(), 3 * lap * tau ** 2]
        return np.concatenate(out)
    out = _integral(f, power)
    if finite:
        inverse, out = float(out[0]), out[1:]
    else:
        inverse = math.inf
    if not pairs:
        return inverse, out[:n]
    return inverse, out[:n], out[n:n + n * n].reshape(n, n), out[n + n * n:]


def root_sum(p: Profile) -> float:
    """Sum_i sqrt(p_i)."""
    return float(p.counts @ np.sqrt(p.values))


# ----- row, column, factored and alternating normalisations ------------------------------------------------------------

def _use_root(law: Separable) -> float:
    return 1.0 if law.uses is None else gaussian_root(law.uses)


def row_normalised(law: Separable) -> tuple[float, float]:
    """(gain / gamma, size) of G's rows each to unit RMS, G_ij sqrt(n) / ||G_i||: exact (module docstring),
    gain = sqrt(n) Sum_i sqrt(r_i) E sqrt(Sum sigma g^2) E sqrt(Sum c h^2); each nonzero row has norm sqrt(n)."""
    n = law.cols.size
    return (math.sqrt(n) * root_sum(law.rows) * _use_root(law) * gaussian_root(law.cols),
            math.sqrt(n * law.rows.positive))


def factored(law: Separable) -> tuple[float, float]:
    """(gain / gamma, size) of G_ij sqrt(Sum R) / sqrt(R_i C_j), R and C G o G's row and column sums (Adafactor's
    first step), in the mean field (`NORMALISED_MEAN_FIELD`): R_i = gamma^2 r_i Sum c alpha_i, C_j = gamma^2 c_j Sum r
    beta_j with alpha = Sum sigma a^2, beta = Sum sigma b^2 of the row's and column's latent use vectors, so gain =
    sqrt(Sum sigma) Sum sqrt(r) Sum sqrt(c) Sum_k sigma_k E[a_k^2 / sqrt(alpha)]^2 and size^2 = Sum sigma m n Sum_k sigma_k
    E[a_k^2 / alpha]^2. A lookup is that law with the columns' latents the unit vectors (`_lookup_uses`)."""
    s, m = law.uses, law.rows.positive
    if s is None:
        s = _lookup_uses(law)
        half, one = tilted(s, 0.5)[1], tilted(s, 1.0)[1]
        return (math.sqrt(s.total) * root_sum(law.rows) * float(s.counts @ (np.sqrt(s.values) * half)),
                math.sqrt(s.total * m * float(s.counts @ (s.values * one))))
    n = law.cols.positive
    half, one = tilted(s, 0.5)[1], tilted(s, 1.0)[1]
    return (math.sqrt(s.total) * root_sum(law.rows) * root_sum(law.cols) * float(s.counts @ (s.values * half ** 2)),
            math.sqrt(s.total * m * n * float(s.counts @ (s.values * one ** 2))))


def _lookup_uses(law: Separable) -> Profile:
    """A lookup's G = gamma R^1/2 Z C^1/2 as the uses' law with sigma = c over the active columns and each column's latent
    its unit vector (Z2 = I): a row's energy is exact, a column's the law of large numbers over the rows."""
    keep = law.cols.values > 0
    return Profile(law.cols.values[keep], law.cols.counts[keep])


def balanced(law: Separable, iterations: int) -> tuple[float, float]:
    """(gain / gamma, size) of ``iterations`` (odd) alternating unit-l2 normalisations of G, rows first and last, times
    sqrt(n) (Sinkhorn, `update_norms.Balanced.balance`), in the mean field (`NORMALISED_MEAN_FIELD`): a row step makes
    row i's factor 1 / sqrt(Sum_k sigma_k nu_k a_k^2) with nu_k = E[b_k^2 v(b)^2] over the current column factor v, a column
    step v(b) = 1 / sqrt(Sum_k sigma_k mu_k b_k^2) with mu_k = E[a_k^2 u(a)^2]; the profiles cancel from the second step on.
    gain = sqrt(n / n+) Sum sqrt(r) Sum sqrt(c) Sum_k sigma_k E[a_k^2 / sqrt(Q_row)] E[b_k^2 / sqrt(Q_col)]; every nonzero row
    has norm sqrt(n). A lookup's column latents are unit vectors (`_lookup_uses`): v_k^2 = 1 / (sigma_k mu_k) and its
    column profile is sigma's. One normalisation is `row_normalised`."""
    if iterations % 2 == 0:
        raise DerivationError(f"Sinkhorn of {iterations} normalisations: rows first and last needs an odd count")
    if iterations == 1:
        return row_normalised(law)
    m, n = law.rows.positive, law.cols.positive
    size = math.sqrt(law.cols.size * m)
    lookup = law.uses is None
    s = _lookup_uses(law) if lookup else law.uses
    nu = np.ones_like(s.values)
    for _ in range(iterations // 2):
        mu = tilted(Profile(s.values * nu, s.counts), 1.0)[1]
        nu = 1.0 / (s.values * mu) if lookup else tilted(Profile(s.values * mu, s.counts), 1.0)[1]
    rows = tilted(Profile(s.values * nu, s.counts), 0.5)[1]
    cols = np.sqrt(nu) if lookup else tilted(Profile(s.values * mu, s.counts), 0.5)[1]
    # a lookup's row energy is its exact sum, the dense one's n+ times its law-of-large-numbers mean
    scale = root_sum(law.rows) * (math.sqrt(law.cols.size) if lookup else math.sqrt(law.cols.size / n) * root_sum(law.cols))
    return scale * float(s.counts @ (s.values * rows * cols)), size


def sign_surrogate(m: int, n: int, k: int, f, nodes: int = 256) -> tuple[float, float]:
    """(gain over sqrt(m n K), size) of Newton-Schulz of Sign(G) for G = U V^T flat (U m x K, V n x K standard), read on
    the surrogate W = (alpha G / sqrt K + beta E) / sqrt n, alpha = sqrt(2 / pi), beta^2 = 1 - alpha^2 (P124 (45)-(48)):
    W W^T is a sample covariance over n columns with population T = beta^2 + alpha^2 U U^T / K, whose spectrum H_T is
    the Marchenko-Pastur law of ratio m / K pushed through t = beta^2 + alpha^2 x (its zero atom at beta^2; the
    continuous part on ``nodes`` Chebyshev nodes), so W's spectrum is `singular_law` of the lookup law with row profile
    H_T; the size is Sum p(t)^2 over it and the gain alpha sqrt(n K) times its spectrum weighted by w(t) = (t - beta^2) /
    (alpha^2 t) (`_density`'s trace with the weights)."""
    alpha2 = 2 / math.pi
    beta2 = 1 - alpha2
    y = m / k
    a, b = (1 - math.sqrt(y)) ** 2, (1 + math.sqrt(y)) ** 2
    theta = (np.arange(nodes) + 0.5) * math.pi / nodes
    x = (a + b) / 2 - (b - a) / 2 * np.cos(theta)
    mass = np.sqrt((b - x) * (x - a)) / (2 * math.pi * y * x) * (b - a) / 2 * np.sin(theta) * math.pi / nodes
    counts = m * mass * min(1.0, 1 / y) / mass.sum()            # the continuous part holds min(m, K) eigenvalues
    values = beta2 + alpha2 * x
    if m > k:
        values, counts = np.r_[beta2, values], np.r_[m - k, counts]
    rows = Profile(values, counts)
    law = Separable(rows, Profile(np.ones(1), np.full(1, float(n))), None)
    spectrum = singular_law(law)
    t = spectrum.values
    p = f(t)
    size = math.sqrt(float(spectrum.weights @ p ** 2))
    normal = law.rows.normalised()
    kappa = _solve(Separable(normal, law.cols.normalised(), None), spectrum.nodes)[0]
    z = spectrum.nodes * (1 + 1j * _AXIS)
    w = (values - beta2) / (alpha2 * values)
    density = (normal.counts * w / (kappa[:, None] * normal.values - z[:, None])).sum(axis=1).imag / math.pi
    # sqrt(lambda) = sqrt(E ||W||_F^2) t with E ||W||_F^2 = tr T = m
    gain = math.sqrt(alpha2 * n * k) * math.sqrt(m) * float(spectrum.measure @ (density * t * p))
    return gain / math.sqrt(m * n * k), size


_POWER_CAP = 4.0       # the largest inverse moment `zeroed_rows` reads (t^q over t = e^60 stays finite)


def zeroed_rows(law: Separable, tau: float) -> tuple[float, float]:
    """(p, mean): an upper bound p on the expected fraction of active rows with ||G_i|| <= tau x the mean row norm
    (Sinkhorn's threshold, the mean over all rows read at its expectation gamma ``mean``), ||G_i||^2 = gamma^2 r_i A B with
    A = Sum sigma g^2 and B = Sum c h^2 independent (module docstring; a lookup has A = 1): P(A B <= x) is at most
    x^q E A^-q E B^-q (Markov, any q below half of each factor's positive count) and, for either factor's largest class
    (w, c), the small-ball bound P(w chi2_c <= y) <= (y / w)^(c/2) / (2^(c/2) Gamma(c/2 + 1)) against the other factor's
    E[.^-c/2]."""
    factors = [Profile(p.values[p.values > 0], p.counts[p.values > 0])
               for p in ([law.cols] if law.uses is None else [law.uses, law.cols])]
    mean = root_sum(law.rows) / law.rows.size * math.prod(gaussian_root(f) for f in factors)

    def inverse(f: Profile, q: float) -> float:
        return tilted(f, q)[0] if q > 0 else 1.0
    limit = min(f.size for f in factors) / 2
    powers = [q for q in np.linspace(0.05, min(limit, _POWER_CAP), 16) if q < limit]
    moments = [(q, math.prod(inverse(f, q) for f in factors)) for q in powers]
    balls = []
    for i, f in enumerate(factors):
        top = int(np.argmax(f.values))
        w, c = float(f.values[top]), float(f.counts[top])
        others = [g for j, g in enumerate(factors) if j != i]
        if c / 2 <= _POWER_CAP and all(c / 2 < g.size / 2 for g in others):
            balls.append((w, c, math.prod(inverse(g, c / 2) for g in others)))
    keep = law.rows.values > 0
    total = 0.0
    for r, count in zip(law.rows.values[keep], law.rows.counts[keep]):
        x = (tau * mean) ** 2 / r
        bounds = [x ** q * m for q, m in moments]
        bounds += [(x / w) ** (c / 2) / (2 ** (c / 2) * math.gamma(c / 2 + 1)) * m for w, c, m in balls]
        total += count * min([1.0] + bounds)
    return total / law.rows.positive, mean


def normalised_action(law: Separable, row: tuple[int, int], col: tuple[int, int]) -> float:
    """E_u ||U x_u||^2 / (||U||_F^2 E x^2) for U = D1 G D2 in the mean field (`NORMALISED_MEAN_FIELD`), ratio of
    expectations. ``row`` = (e, p): gamma d1_i sqrt(r_i) ~ r_i^(e/2) alpha_i^(-p/2); ``col`` = (e, p): d2_j c_j ~
    c_j^(e/2) beta_j^(-p/2) (alpha, beta: `factored`). With x_j = sqrt(c_j) b_j^T M (M M^T = T = Q^T S Q, of which only
    the diagonal's class sums survive the sign symmetry), Sum_u ||U x_u||^2 = Sum_i u_i^2 Sum_jl v_j v_l H_ij H_il b_j^T T b_l,
    H = a^T Sigma^1/2 b: the pairs j != l through E[v b b^T], the diagonal through fourth moments."""
    s, t = law.uses, law.inputs
    (er, pr), (ec, pc) = row, col
    keep_r, keep_c = law.rows.values > 0, law.cols.values > 0
    rw = float(law.rows.counts[keep_r] @ law.rows.values[keep_r] ** er)
    c, cn = law.cols.values[keep_c], law.cols.counts[keep_c]
    c1, c2 = float(cn @ c ** (ec / 2)), float(cn @ c ** ec)
    a = tilted(s, pr)[1] if pr else np.ones_like(s.values)
    if pc:
        _, half = tilted(s, pc / 2)
        _, one, pair, fourth = tilted(s, pc, pairs=True)
    else:
        half = one = np.ones_like(s.values)
        pair, fourth = np.ones((s.values.size,) * 2), np.full(s.values.size, 3.0)
    # sum_K T_K E[v^2 b_p^2 b_k^2] for p in class P: distinct coordinates through pair, the coordinate itself through fourth
    per_p = pair @ t + (fourth - np.diag(pair)) * t / s.counts
    action = rw * ((c1 ** 2 - c2) * float(s.counts @ (s.values * half ** 2 * t / s.counts * a))
                   + c2 * float(s.counts @ (s.values * a * per_p)))
    size = rw * float(cn @ c ** (ec - 1)) * float(s.counts @ (s.values * a * one))
    return action / (s.size * size * law.cols.total / law.cols.size)


# ----- the Stein divergence of a spectral step --------------------------------------------------------------------------

def use_densities(spectrum: SingularLaw) -> np.ndarray:
    """Per node and use class k, the density in lambda of E[Y^T E_lambda Y]_kk (E_lambda: G^T G's spectral measure, Y =
    C^1/2 Z2 in the uses' singular basis, normalised profiles): Y^T (G^T G - z)^-1 Y has the equivalent diag 1 / (kappa2'
    sigma_k + 1 / delta') from the transposed solve (`_solve` on (C, Sigma, R): G^T G = Sum_k h_k y_k y_k^T with y ~ N(0,
    C), leave-one-out y_k^T Q y_k = delta' / (1 + h_k delta'), then (H' - w')^-1's own equivalent). Its total mass per
    class is E[Y^T Y]_kk = 1; what the nodes miss sits on G's null space."""
    law = spectrum.law
    _, delta, delta2 = _solve(Separable(law.cols, law.rows, law.uses), spectrum.nodes)
    r = law.rows
    kappa2 = (r.counts * r.values / (1 + r.values[None, :] * delta2[:, None])).sum(axis=1)
    return (1.0 / (kappa2[:, None] * law.uses.values[None, :] + 1.0 / delta[:, None])).imag / math.pi


def _divergence(spectrum: SingularLaw, f, df, divided, normalised: bool) -> tuple[np.ndarray, float]:
    """A spectral map's partial divergence D (`divergence`): c(t) per node on G's row space and c0 on S's part of the null
    space."""
    t = spectrum.values
    law = spectrum.law
    fs, dfs = f(t), df(t)
    dd = divided(t[:, None], t[None, :])
    # Sum over the other singular values read as the integral over the law, the one value's own term not subtracted:
    # O(1 / rank) where dd is bounded, and where it is not (dd(t, t) = 1 / 2t for the polar factor at a hard edge) the
    # Stein ratio is refused (`step_constants.stein_refusal`); rank one has no other value
    others = dd @ spectrum.weights if law.rank > 1 else 0.0
    c = dfs + others + (law.rows.positive - law.rank) * fs / t
    if normalised:
        c -= t ** 2 * dfs
    return c, float(spectrum.weights @ (fs / t))


def _null_reach(law: Separable, sigma_positive) -> np.ndarray | float:
    """The fraction of a vector's energy on G's right null space that lies in S = span(Y_k : sigma_k > 0) (`divergence`):
    1 for a use class of sigma_k > 0, (dim S - rank) / (n+ - rank) for one independent of G and S."""
    cols, rank = law.cols.positive, law.rank
    if rank >= cols:
        return np.zeros_like(sigma_positive, dtype=float)
    return np.where(sigma_positive, 1.0, (min(cols, law.uses.positive) - rank) / (cols - rank))


def divergence(spectrum: SingularLaw, f, df, divided, normalised: bool) -> np.ndarray:
    """Per use class, the deterministic equivalent of the mean of S~ = Y^T D Y (Y = C^1/2 Z2 in the uses' singular basis,
    normalised profiles; diagonal there) for a spectral map's partial divergence D (`step_constants.stein_shared`),
    projected on the directions the gradient can move in: Stein's lemma differentiates along dG = dDelta X^T, whose rows
    lie in the m+ active rows and whose right factor lies in S = span(Y_k : sigma_k > 0) (dimension min(n+, uses+)), and
    the step has no component on G's right null space, so D enters as P_S D P_S. On G's row space D = c(G^T G), c(t) =
    f'(t) + Sum_{l != k} dd(t, t_l) + (m+ - rank) f(t) / t (- t^2 f'(t) for a normalised map) over the singular law; on
    S's part of the null space (non-empty only when rank = m+, so no new singular value is created and f'(0) never enters)
    c0 = Sum f(t) / t: the Stein-reachable value, P_S D P_S (the ambient one adds (m - r) f'(0), P124 (7)); it holds where
    range(X M^1/2) lies in range(X Gamma X^T), M <= c Gamma (refused otherwise, `step_constants.stein_shared`). Weighed by `use_densities`; a use class of sigma_k = 0 is independent of G and S, so its null energy
    meets S's part of the null space in the fraction (dim S - rank) / (n+ - rank) (`_null_reach`: exact in expectation
    for a flat column profile, read so otherwise)."""
    law = spectrum.law
    if spectrum.values.size == 0:
        return np.zeros_like(law.uses.values)
    c, c0 = _divergence(spectrum, f, df, divided, normalised)
    if law.rank == 1:
        mass = _rank_one_uses(law)
        return mass * c[0] + _remainder(1.0, mass) * _null_reach(law, law.uses.values > 0) * c0
    phi = use_densities(spectrum)
    atom = _remainder(1.0, spectrum.measure @ phi)
    return spectrum.measure @ (phi * c[:, None]) + atom * _null_reach(law, law.uses.values > 0) * c0


def _rank_one_uses(law: Separable) -> np.ndarray:
    """Per use class, E (Y_k . v)^2 for G's one right singular vector v (rank one: no density to integrate). One active
    column: 1. Otherwise v ~ Sum_l a_l sqrt(sigma_l) Y_l (one active row's latents a, or one positive use class), so a
    class of sigma_k > 0 holds sigma_k E[a_k^2 / Sum sigma a^2] (`tilted`) and an independent one (sigma_k = 0) the
    column profile's tr C^2 (normalised), both as the columns' count grows (O(1 / cols))."""
    if law.cols.positive == 1:
        return np.ones_like(law.uses.values)
    s = law.uses
    keep = s.values > 0
    mass = np.full(s.values.size, float(law.cols.counts @ law.cols.values ** 2))
    positive = Profile(s.values[keep], s.counts[keep])
    mass[keep] = positive.values * tilted(positive, 1.0)[1]
    return mass


def _rank_one_columns(law: Separable, q: int) -> float:
    """tr(C^q v v^T) for G's one right singular vector v ~ C^1/2 z: tr C^(q + 1) / tr C (normalised profile), as the
    columns' count grows (exact for one active column)."""
    return float(law.cols.counts @ law.cols.values ** (q + 1))


# the relative error allowed a mass integrated over the singular law's nodes for another density (`use_densities`, the
# columns' traces): ten times `QUADRATURE_TOLERANCE`, as those nodes are placed for G's own density (measured 1e-3 off)
DENSITY_TOLERANCE = 10 * QUADRATURE_TOLERANCE


def _remainder(total, part):
    """total - part, a mass the equivalent leaves to G's null space: a negative value within `DENSITY_TOLERANCE` of the
    total is the quadrature's error (0), beyond it refused."""
    rest = np.asarray(total - part, dtype=float)
    if np.any(rest < -DENSITY_TOLERANCE * np.abs(total)):
        raise DerivationError("Stein divergence: the equivalent's mass on G's row space exceeds its total")
    return np.clip(rest, 0.0, None)


def divergence_traces(spectrum: SingularLaw, f, df, divided, normalised: bool) -> tuple[float, float]:
    """(tr(D C), tr(D^2 C^2)) for the projected divergence of `divergence` (C the normalised column profile), on the
    equivalent: tr(C^q E_lambda) over G^T G's spectral measure from the transposed solve, Sum c_j^q / (kappa' c_j - z)
    (as `_density`; rank one: `_rank_one_columns`), and the null space's share of tr C^q by `_null_reach` (a vector of
    the column profile's law); for a positive semidefinite D the second is at most the first squared. Its
    tr(D^2 C^2) bounds tr(D C D C) from above (`step_constants.stein_shared`)."""
    law = spectrum.law
    c, c0 = _divergence(spectrum, f, df, divided, normalised)
    cols = law.cols
    if law.rank > 1:
        kappa = _solve(Separable(cols, law.rows, law.uses), spectrum.nodes)[0]
        z = spectrum.nodes * (1 + 1j * _AXIS)
    out = []
    for q, weight, null_weight in ((1, c, c0), (2, c ** 2, c0 ** 2)):
        if law.rank == 1:
            on_rows = _rank_one_columns(law, q)
            rows = on_rows * float(weight[0])
        else:
            density = (cols.counts * cols.values ** q / (kappa[:, None] * cols.values - z[:, None])).sum(axis=1).imag
            on_rows = float(spectrum.measure @ density) / math.pi
            rows = float(spectrum.measure @ (density * weight)) / math.pi
        null = float(_remainder(float(cols.counts @ cols.values ** q), on_rows)) * float(_null_reach(law, False))
        out.append(rows + null * null_weight)
    if c.min() >= 0 and c0 >= 0:
        # D positive semidefinite: X = C^1/2 D C^1/2 is too, so tr(D C D C) = tr X^2 <= (tr X)^2 (the equivalent's integral
        # of c^2 diverges at a hard edge where dd does, e.g. the polar map's 1 / (s + t))
        out[1] = min(out[1], out[0] ** 2)
    return out[0], out[1]


# ----- steps on a spectral step's rows and entries ---------------------------------------------------------------------

def _frame_moment(weights: np.ndarray, num: np.ndarray, den: np.ndarray) -> float:
    """E_g[Sum_q num_q g_q^2 / sqrt(Sum_q den_q g_q^2)] over the singular-law classes (counts ``weights``)."""
    keep = (weights > 0) & (den > 0)
    p = Profile(den[keep], weights[keep])
    return float(weights[keep] * num[keep] @ tilted(p, 0.5)[1])


def frame_rows(spectrum: SingularLaw, f, rows: Profile, cols: float) -> float:
    """Sum_i <G_i, Q_i> sqrt(n) / ||Q_i|| per unit ||G||_F for a spectral step Q = U f(t) V^T (t = s / ||G||_F), the rows of
    U uniformly rotated in R^m and scaled by sqrt(r_i / mean r) (`HAAR_FRAMES`): a row's ratio is degree 1 in it and a
    Gaussian's norm is independent of its direction, so its mean over the sphere is E_g[Sum t f(t) g^2 / sqrt(Sum f(t)^2 g^2)] / E||g||_m."""
    t = spectrum.values
    p = f(t)
    ratio = _frame_moment(spectrum.weights, t * p, p * p) / gaussian_root(Profile(np.ones(1), np.full(1, rows.size)))
    return math.sqrt(cols) * root_sum(rows) / math.sqrt(rows.total / rows.size) * ratio


def frame_signs(spectrum: SingularLaw, f) -> float:
    """<G, sign Q> / ||G||_1 for a spectral step Q = U f(t) V^T on Haar frames (`HAAR_FRAMES`): with the frames' rows g / ||g||
    and h / ||h||, G_ij and Q_ij are Sum_k g_k h_k t_k and Sum_k g_k h_k f_k over their norms, linear in h given g, so
    E[G_ij sign Q_ij | g] = sqrt(2/pi) Sum g^2 t f / sqrt(Sum g^2 f^2) and E[|G_ij| | g] = sqrt(2/pi) sqrt(Sum g^2 t^2).
    The sums over g run over the singular law's quadrature, its weights taken as Gaussian multiplicities (fractional:
    exact as the rank grows, an approximation at small rank)."""
    t = spectrum.values
    p = f(t)
    return _frame_moment(spectrum.weights, t * p, p * p) / gaussian_root(Profile(spectrum.values ** 2, spectrum.weights))


def frame_action(spectrum: SingularLaw, f, inputs: np.ndarray) -> float:
    """E_u ||D Q x_u||^2 / (||D Q||_F^2 E x^2) for a spectral step Q = U f(t) V^T with rows at unit RMS (D), U's rows Haar
    and independent of (S, V, X) (`HAAR_FRAMES`): (n / K) Sum_k e_k f_k^2 E ||X^T v_k||^2 with e_k = E[g_k^2 / Sum g^2 f^2]
    (degree 0 over the sphere) and the inputs' energy along G's right singular directions Sum_K T_K `use_densities`
    (``inputs``: T's class sums, `Separable.inputs`), normalised so that E x^2 = 1 / n."""
    t = spectrum.values
    p = f(t)
    keep = p > 0
    e = np.zeros_like(p)
    e[keep] = tilted(Profile(p[keep] ** 2, spectrum.weights[keep]), 1.0)[1]
    energy = use_densities(spectrum) @ inputs
    return spectrum.law.cols.size / inputs.sum() * float(spectrum.measure @ (p ** 2 * e * energy))
