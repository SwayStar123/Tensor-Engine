"""The deterministic equivalent of a Gaussian gradient ensemble's singular values: free probability, no draw.

The ensemble: G = R^1/2 Z_1 M Z_2^T B^1/2 (a weight's K uses: Z_1 rows x K and Z_2 cols x K i.i.d. standard Gaussian, R
and B the rows' and columns' covariances, C = M^T M the uses' population) or G = R^1/2 Z B^1/2 (independent columns).
On its base space (the uses, or the columns) the nonzero eigenvalues of G G^T are those of P = C T_1 T_2 (or B T_1),
T_i = Z_i^T X_i Z_i / d_i the base-space image of the Gaussian factor of covariance X_i (d_i x d_i). As the sizes grow in
proportion the T_i are free of C and of each other, so P's law is the free multiplicative convolution
mu = mu_C [x] mu_T1 [x] mu_T2 (Voiculescu: S-transforms multiply), S_T(w) = S_X(r w) / (1 + r w) at aspect r = N / d.
With psi_X(b) = Sum_i pi_i b x_i / (1 - b x_i) the equation of mu's Stieltjes transform g at u is the system

    w = psi_C(a),    psi_Xi(b_i) = r_i w,    a prod_i b_i = prod_i (r_i w) / u,    g(u) = -(1 + w) / u

(flat X: Marchenko-Pastur, b = r w / (1 + r w); one flat factor: Silverstein's equation at m~ = -a). It is solved by
Newton continuation from |u| = inf to the real axis on a grid refined until its quadrature settles, then checked
against mu's mass and first two moments in closed form (`CHECKED`: a refusal, never a looser answer; a floating-point
check of three moments, not a proof of the solve).

The resolvent of P along a population eigenvector of eigenvalue c is G_c(u) = 1 / (u (a c - 1)) (the isotropic
equivalent: nested Silverstein), so each population eigenvalue carries its own density of singular values
(`SpectralLaw.weights`). A spectral step's mean response (`step_constants.mean_response`) reads E[A Q h(T Q)] along
it, A = Z^T Z against T = Z^T R Z for the rows' factor and Q the rest: leaving one row out (Sherman-Morrison),
A Q (T Q - u)^-1 = theta(u) (1 + u (T Q - u)^-1) with theta = mean_i (1 - b r_i)^-1 / mean_i r_i (1 - b r_i)^-1 at the
rows' b, so its kernel is Im[theta a c / (a c - 1)] / pi per unit log u (`SpectralLaw.response`; theta = 1 / r for
flat rows, where it is the carried density again).

The limit as rows, cols and uses grow in proportion, and as rows, cols grow at fixed uses (mu -> mu_C). At finite
sizes the error is O(1 / size) relative (random matrix theory; not bounded here), and tau is normalised at
E ||G||_F^2, not each realisation's ||G||_F^2 (whose relative variance is of order 1 / rank at small sizes): the power
statistics are enclosed from the ensemble's exact moments instead (`gaussian_moments.power_bounds`).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from .errors import FirstStepRefused

SPAN = 1e-30                # the grid's lower end over its upper: a hard edge's mass below it is at most SPAN^(1/3)
REAL_AXIS = 1e-13           # Im u / Re u at the end of the continuation: the density's relative Cauchy smoothing
PREDICTOR, CORRECTOR = 2, 40       # Newton iterations per continuation step, and at the real axis
ROUNDING = 1e-11            # a Newton step this small against its unknown is the sums' rounding
PASSES = 40                 # refinement passes (each halves the unsettled cells)
SETTLED = 1e-9              # a cell is settled when its midpoint moves each checked moment by less than this
CHECKED = 1e-5              # the solved law's mass, mean and second moment against their closed forms (1e4 cells)
INSIDE = 1e-4               # singular values per unit log tau above which a grid point lies in the law's support
SINGLE = 1e-3               # a support component holds one singular value when its mass is within this of 1
NORM_NODES = 24             # Gauss-Legendre nodes per factor of a single value's norm fluctuation
NORM_RANGE = 7.0            # their range in the norm's widths; the rule is within 2e-6 at half-integer shapes (flat
#                             forms), 3e-4 at a matched shape below 1 (the root's cusp at 0)


@dataclass(frozen=True)
class Spectrum:
    """A covariance's positive eigenvalues: distinct ``values`` with multiplicities ``counts``."""
    values: tuple[float, ...]
    counts: tuple[float, ...]

    @classmethod
    def of(cls, eigenvalues, counts=None) -> "Spectrum":
        """Of eigenvalues (each ``counts`` times; None: once): every positive one is a mode, however small (an
        eigensolver's rounded zeros are its caller's to drop, `resolved`)."""
        x = np.asarray(eigenvalues, dtype=float).ravel()
        c = np.ones(len(x)) if counts is None else np.asarray(counts, dtype=float).ravel()
        if len(x) != len(c) or not (np.all(np.isfinite(x)) and np.all(c >= 0)):
            raise ValueError("a spectrum needs finite eigenvalues with nonnegative counts")
        keep = (x > 0) & (c > 0)
        values, inverse = np.unique(x[keep], return_inverse=True)
        return cls(tuple(values.tolist()), tuple(np.bincount(inverse, weights=c[keep], minlength=len(values)).tolist()))

    @property
    def size(self) -> float:
        return float(sum(self.counts))

    def moment(self, k: int) -> float:
        """Its normalised k-th moment, tr(X^k) / size."""
        return float(np.dot(self.counts, np.power(self.values, k))) / self.size


def resolved(eigenvalues) -> np.ndarray:
    """A symmetric eigensolver's eigenvalues with those it cannot tell from zero set to zero: at most size * eps of
    the largest, its backward error (`numpy.linalg.matrix_rank`'s rule), so the matrix is rank deficient to the
    precision it is given at."""
    w = np.asarray(eigenvalues, dtype=float)
    return np.where(w > len(w) * np.finfo(float).eps * w.max(initial=0.0), w, 0.0)


def _mean(values: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Sum_i pi_i values[:, i]: a plain sum (a BLAS product's threads cost more than these small sums)."""
    return (values * pi).sum(axis=1)


@dataclass(frozen=True)
class SpectralLaw:
    """The solved law in the gradient's own units up to its scale: ``tau`` are squared singular values over ||G||_F^2
    (their expected sum is 1), ``weights[j, k]`` the expected number of singular values at tau_j carried by the
    population eigenvalue ``population[k]`` (quadrature weights included), ``rank`` their total."""
    tau: np.ndarray
    weights: np.ndarray
    # per population eigenvalue (one of its multiplicity), the mean response's weight at tau_j (see the module docstring)
    response: np.ndarray
    population: Spectrum
    rank: float
    # the mass below tau goes as tau^edge as tau -> 0 (1/2: the rank fills two of the ensemble's sizes; 1/3: all three);
    # None: the nonzero singular values are bounded away from 0
    edge: float | None
    single: np.ndarray          # the grid points that are one singular value alone in its support component
    # the Gamma shapes of the independent Gaussian quadratic forms whose product a single value's square moves as
    norms: tuple[float, ...]
    # whether a single value's motion is an approximation (`values`): anything but a rank-one gradient of flat forms
    # (one whose norms a caller reads on its sides' own coordinates carries that reading's statement instead)
    matched: bool

    def values(self, f, power: float = 0.0) -> np.ndarray:
        """E[(||G||_F^2 / E ||G||_F^2)^power f(tau_j)] per grid point, tau each realisation's where the law holds
        single values (``single``); elsewhere the sizes' limit, normalised at E ||G||_F^2. A rank-one gradient's
        one value is ||G||_F itself (tau = 1), and ||G||_F^2 over its mean is exactly xi = prod_i q_i / E q_i, the
        q_i independent Gaussian quadratic forms (`spectral_law`); each is read Gamma at its mean and variance:
        its own law (a chi^2) where it is flat, a moment match otherwise, and E xi^power is the Gammas' moments in
        closed form (`_gamma_moment`). A value isolated from a bulk is read to
        leading order: its square moves as xi over the factors' forms along its direction and ||G||_F^2 with it, by
        D = 1 + tau (xi - 1), so every tau moves to tau / D; the bulk's coupling to it is dropped and several
        single values add at first order (``matched``: a single value is read this way; False for the exact rank-one
        reading and for a law without single values), integrated on `NORM_NODES` nodes per form (`_norm_rule`: a
        numerical rule, not enclosed)."""
        base = f(self.tau)
        out = np.array(base, dtype=float)
        if not self.single.any():
            return out
        if self.rank == 1:
            return out * math.prod(_gamma_moment(shape, power) for shape in self.norms)
        rules = [_norm_rule(shape) for shape in self.norms]
        xi = functools.reduce(np.multiply.outer, [x for x, _ in rules]).ravel()
        weight = functools.reduce(np.multiply.outer, [w for _, w in rules]).ravel()
        for i in np.flatnonzero(self.single):
            moved = 1.0 + self.tau[i] * (xi - 1.0)
            tau = self.tau[None, :] / moved[:, None]
            tau[:, i] *= xi
            # no singular value exceeds ||G||_F; the others' motion is first order only and can, at small xi
            out += weight @ (moved[:, None] ** power * f(np.minimum(tau, 1.0))) - base
        return out

    def sum(self, f, power: float = 0.0) -> float:
        """The expected Sum_j (||G||_F^2 / E ||G||_F^2)^power f(tau_j) over the nonzero singular values."""
        return float(self.weights.sum(axis=1) @ self.values(f, power))

    def carried(self, f, power: float = 0.0) -> np.ndarray:
        """Per population eigenvalue (one of its multiplicity), f over the singular values it carries (`values`),
        weighted as the rows' mean response: the diagonal entry of E[A Q h(T Q)] at f(lambda) = lambda h(lambda),
        E f(P) itself for flat rows (up to their scale)."""
        return self.values(f, power) @ self.response


def _gamma_shape(shape: float) -> float:
    """``shape``, refused below 1/2: a form of effective size under one coordinate is not read as a Gamma."""
    if shape < 0.5:
        raise FirstStepRefused(f"a single value's norm over a factor of effective size {2 * shape:.3g} < 1: its law "
                               "is one coordinate's or less, not a Gamma")
    return shape


def _gamma_moment(shape: float, power: float) -> float:
    """E x^power of x ~ Gamma(shape) / shape (mean 1): Gamma(shape + power) / (Gamma(shape) shape^power); 1 at an
    infinite shape (x fixed)."""
    shape = _gamma_shape(shape)
    if math.isinf(shape):
        return 1.0
    return math.exp(math.lgamma(shape + power) - math.lgamma(shape) - power * math.log(shape))


def moment_bounds(shape: float, power: float) -> tuple[float, float]:
    """An enclosure of E x^power over every law on x >= 0 of mean 1 and variance exactly 1 / shape, ``power`` in
    [0, 2]: 1 and (1 + 1 / shape)^(power - 1), log E x^p being convex in p (Lyapunov) and fixed at p = 1 and 2, so
    at p = 2 the one value 1 + 1 / shape. Not an enclosure for a variance only bounded by 1 / shape, whose p = 2
    moment is anywhere in [1, 1 + 1 / shape]: callers pass an exact variance (`step_constants.norm_shape`). A
    Gamma's moment lies inside; two moments enclose nothing outside [0, 2], but for a fixed x (an infinite shape:
    1)."""
    if math.isinf(shape):
        return 1.0, 1.0
    if not 0 <= power <= 2:
        raise ValueError(f"a mean and a variance enclose E x^p for p in [0, 2] only, not p = {power:g}")
    ends = (1.0 if power < 2 else 1 + 1 / shape, (1 + 1 / shape) ** (power - 1))
    return min(ends), max(ends)


def _norm_rule(shape: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of Gamma(shape) / shape, by Gauss-Legendre in its root t (density t^(2 shape - 1)
    exp(-shape t^2), smooth in t as the singular values are) over `NORM_RANGE` of its widths 1 / (2 sqrt(shape)),
    renormalised to unit mass: a numerical rule without an enclosure."""
    shape = _gamma_shape(shape)
    width = 0.5 / math.sqrt(shape)
    lo, hi = max(1.0 - NORM_RANGE * width, 0.0), 1.0 + NORM_RANGE * width
    u, w = np.polynomial.legendre.leggauss(NORM_NODES)
    t = lo + (hi - lo) * (u + 1.0) / 2.0
    w = w * np.exp((2.0 * shape - 1.0) * np.log(t) - shape * (t * t - 1.0))
    return t * t, w / w.sum()


def _moments(base: Spectrum, factors: tuple[Spectrum, ...]) -> tuple[float, float]:
    """mu's first two moments: free products compose as m1 = a1 t1, m2 = a2 t1^2 + a1^2 (t2 - t1^2), and a Gaussian
    factor's base-space image has t1 = m1(X), t2 = m1(X)^2 + r m2(X)."""
    m1, m2 = base.moment(1), base.moment(2)
    for x in factors:
        t1 = x.moment(1)
        t2 = t1 ** 2 + base.size / x.size * x.moment(2)
        m1, m2 = m1 * t1, m2 * t1 ** 2 + m1 ** 2 * (t2 - t1 ** 2)
    return m1, m2


class _Equations:
    """The system of the module docstring for one ensemble, solved along u = x (1 + i eps)."""

    def __init__(self, base: Spectrum, factors: tuple[Spectrum, ...]):
        self.c, self.pi = np.asarray(base.values), np.asarray(base.counts) / base.size
        self.factors = [(np.asarray(x.values), np.asarray(x.counts) / x.size, base.size / x.size) for x in factors]
        self.means = [x.moment(1) for x in factors]
        self.smallest = min(range(len(factors)), key=lambda i: factors[i].size)
        # every nonzero eigenvalue lies below the product of the factors' norms (Bai-Yin edges) and the population's
        self.top = 2.0 * max(base.values) * math.prod(
            max(x.values) * (1.0 + math.sqrt(base.size / x.size)) ** 2 for x in factors)

    def solve(self, x: np.ndarray, smoothing: float = REAL_AXIS) -> tuple[np.ndarray, np.ndarray]:
        """a(x (1 + i eps)) at eps = ``smoothing``, and the unknowns (`_newton`) at `REAL_AXIS`, by Newton continuation
        in eps from the perturbative branch (a = prod m1(X_i) / u as |u| -> inf)."""
        far = 1e3 * self.top / x
        count = math.ceil(float(np.log(far / REAL_AXIS).max(initial=1.0)))       # Im u falls by at most e per step
        steps = np.exp(np.linspace(np.log(far), math.log(REAL_AXIS), count))
        smooth_at = int(np.argmin(np.abs(np.log(steps[:, 0]) - math.log(smoothing)))) if len(x) else 0
        y = np.tile(np.asarray(self.means, dtype=complex), (len(x), 1))
        y[:, self.smallest] = math.prod(self.means) / (x * (1.0 + 1j * steps[0]))
        smoothed = None
        for index, eps in enumerate(steps):
            y, _ = self._newton(1.0 / (x * (1.0 + 1j * eps)), y, PREDICTOR if index < count - 1 else CORRECTOR)
            if index == smooth_at:
                smoothed = y[:, self.smallest]
        return smoothed, y

    def between(self, x: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """The unknowns at `REAL_AXIS` from a neighbouring ``guess``; a point Newton leaves unconverged or on the
        conjugate branch (a negative density) is continued from |u| = inf instead."""
        y, moved = self._newton(1.0 / (x * (1.0 + 1j * REAL_AXIS)), guess, CORRECTOR)
        lost = ~(moved < ROUNDING) | (self.kernel(x, y) < 0).any(axis=1)
        if lost.any():
            y[lost] = self.solve(x[lost])[1]
        return y

    def _newton(self, z, y, iterations):
        """Solve Sum_j pi_j x_j / (gamma_i - r_i w x_j) = 1 per factor i (gamma_i = r_i w / b_i, w = psi_C(a)) for a
        and the gamma_i of every factor but the smallest, whose own is a / (z prod of the others): a root free of
        a = b = w = 0, and conditioned where that factor fills the rank (its gamma -> 0 as u -> 0, a staying finite).
        ``y`` holds a in the smallest factor's place. Stops at ``iterations`` or once a step is rounding."""
        own, others = self.smallest, [i for i in range(len(self.factors)) if i != self.smallest]
        for _ in range(iterations):
            a = y[:, own]
            gamma = y.copy()
            gamma[:, own] = a / (z * y[:, others].prod(axis=1))
            den = 1.0 - a[:, None] * self.c[None, :]
            w, dw = a * _mean(self.c / den, self.pi), _mean(self.c / den ** 2, self.pi)
            f = np.empty_like(y)
            jac = np.zeros((*y.shape, y.shape[1]), dtype=complex)
            for i, (x, pi, r) in enumerate(self.factors):
                den = gamma[:, i, None] - r * w[:, None] * x[None, :]
                f[:, i] = _mean(x / den, pi) - 1.0
                direct = -_mean(x / den ** 2, pi)
                jac[:, i, own] = r * _mean(x ** 2 / den ** 2, pi) * dw
                if i == own:
                    jac[:, i, own] += direct * gamma[:, own] / a
                    for j in others:
                        jac[:, i, j] = -direct * gamma[:, own] / gamma[:, j]
                else:
                    jac[:, i, i] = direct
            step = np.linalg.solve(jac, f[:, :, None])[:, :, 0]
            y = y - step
            moved = np.max(np.abs(step) / np.abs(y), axis=1)
            if np.max(moved, initial=0.0) < ROUNDING:
                break
        return y, moved

    def kernel(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Im G_c(x + i0) / pi per population eigenvalue c, G_c(u) = 1 / (u (a c - 1))."""
        u = x * (1.0 + 1j * REAL_AXIS)
        return (1.0 / (u[:, None] * (y[:, self.smallest, None] * self.c[None, :] - 1.0))).imag / math.pi

    def response(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Im[theta a c / (a c - 1)] / pi per population eigenvalue c, theta the rows' (the first factor's): signed."""
        a = y[:, self.smallest]
        gamma = y.copy()
        gamma[:, self.smallest] = a * x * (1.0 + 1j * REAL_AXIS) / np.delete(y, self.smallest, axis=1).prod(axis=1)
        w = a * _mean(self.c / (1.0 - a[:, None] * self.c[None, :]), self.pi)
        r, pi, ratio = self.factors[0]
        den = 1.0 - (ratio * w / gamma[:, 0])[:, None] * r[None, :]
        theta = _mean(1.0 / den, pi) / _mean(r / den, pi)
        ac = a[:, None] * self.c[None, :]
        return (theta[:, None] * ac / (ac - 1.0)).imag / math.pi

    def density(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Per population eigenvalue, the density of the singular values it carries."""
        return np.clip(self.kernel(x, y), 0.0, None)


def _log_weights(x: np.ndarray) -> np.ndarray:
    """Trapezoid weights of an integral in log x on a sorted grid."""
    step = np.diff(np.log(x))
    out = np.zeros(len(x))
    out[:-1] += step / 2
    out[1:] += step / 2
    return out


@functools.lru_cache(maxsize=256)
def spectral_law(base: Spectrum, factors: tuple[Spectrum, ...]) -> SpectralLaw:
    """The deterministic equivalent of the ensemble with population ``base`` on its base space and Gaussian
    ``factors``: the rows' covariance first, then the columns' for a weight's uses."""
    if not base.values or not all(x.values for x in factors):
        raise ValueError("a spectral law needs a nonzero population and nonzero factor covariances")
    equations = _Equations(base, factors)
    rank = min(base.size, *(x.size for x in factors))
    m1, m2 = _moments(base, factors)
    narrowest = sum(2.0 / math.sqrt(x.size) for x in factors)       # the relative width of one eigenvalue's bulk
    cells = int(min(max(4 * math.log(1 / SPAN) / narrowest, 1024), 1 << 17))
    x = np.geomspace(SPAN * equations.top, equations.top, cells + 1)
    spacing = math.log(1 / SPAN) / cells
    smoothed, y = equations.solve(x, 2 * spacing)
    rho = equations.density(x, y)
    spread = np.clip((1.0 / (x[:, None] * (smoothed[:, None] * equations.c[None, :] - 1.0))).imag, 0.0, None)
    near = spread.sum(axis=1) * x * spacing > SETTLED * rank / base.size
    open_cells = near[:-1] | near[1:]
    for _ in range(PASSES):
        if not open_cells.any():
            break
        left = np.flatnonzero(open_cells)
        mid = np.sqrt(x[left] * x[left + 1])
        mid_y = equations.between(mid, (y[left] + y[left + 1]) / 2)
        mid_rho = equations.density(mid, mid_y)
        # the cell's share of the mass, mean and second moment by the trapezoid rule against the same with its midpoint
        moved = np.zeros(len(left))
        for power in (1, 2, 3):
            ends = (rho[left].sum(axis=1) * x[left] ** power + rho[left + 1].sum(axis=1) * x[left + 1] ** power) / 2
            total = float(np.sum((rho.sum(axis=1) * x ** power) * _log_weights(x)))
            moved = np.maximum(moved, np.abs(ends - mid_rho.sum(axis=1) * mid ** power) / 2
                               * np.log(x[left + 1] / x[left]) / total)
        unsettled = moved > SETTLED
        order = np.argsort(np.concatenate([x, mid]), kind="stable")
        flags = np.zeros(len(x), dtype=bool)
        flags[left[unsettled]] = True
        new_flags = np.concatenate([flags, unsettled])[order]        # each half of an unsettled cell stays open
        x, y, rho = (np.concatenate(pair)[order] for pair in ((x, mid), (y, mid_y), (rho, mid_rho)))
        open_cells = new_flags[:-1]
    else:
        raise FirstStepRefused(f"the spectral law of a {base.size:g}-use ensemble did not settle in {PASSES} "
                               "refinement passes")
    weights = rho * (x * _log_weights(x))[:, None] * np.asarray(base.counts)[None, :]
    inside = (rho @ np.asarray(base.counts)) * x > INSIDE
    weights[np.flatnonzero(inside)[-1] + 1:] = 0.0       # above the support's top there is only the smoothing's tail
    if len(factors[0].values) == 1:
        response = weights / np.asarray(base.counts)
    else:
        response = equations.response(x, y) * _log_weights(x)[:, None]
        response[weights.sum(axis=1) == 0] = 0.0
        # E[A Q] = C prod_i m1(X_i) over the other factors: the kernel's first moment, in closed form
        mean = np.asarray(base.values) * math.prod(other.moment(1) for other in factors[1:])
        worst = float(np.max(np.abs(x @ response / mean - 1.0)))
        if not worst <= CHECKED:
            raise FirstStepRefused(f"the mean response of a {base.size:g}-use ensemble misses its closed-form first "
                                   f"moment by {worst:.2g} (limit {CHECKED:g})")
    found = [float(np.sum(weights.sum(axis=1) * x ** k)) / base.size for k in range(3)]
    expected = [rank / base.size, m1, m2]
    worst = max(abs(f / e - 1.0) for f, e in zip(found, expected))
    if not worst <= CHECKED:
        raise FirstStepRefused(f"the spectral law of a {base.size:g}-use ensemble misses its closed-form mass, mean "
                               f"or second moment by {worst:.2g} (limit {CHECKED:g})")
    filled = sum(size == rank for size in (base.size, *(x.size for x in factors)))
    if rank == 1:
        # one singular value, ||G||_F itself: with v the Gaussian vector of the part of size 1 (the base: its one
        # direction), ||G||_F^2 is the product of the other parts' quadratic forms, independent given v
        parts = (base, *factors)
        spent = next(i for i, part in enumerate(parts) if part.size == 1)
        forms = parts[:spent] + parts[spent + 1:]
        tau, single = np.ones(1), np.ones(1, dtype=bool)
        weights, response = weights.sum(axis=0)[None, :], response.sum(axis=0)[None, :]
    else:
        forms = factors
        tau, weights, response, single = _single_values(x / (base.size * m1), weights, response, inside)
    norms = tuple(form.size * form.moment(1) ** 2 / (2 * form.moment(2)) for form in forms)
    matched = bool(single.any()) and not (rank == 1 and all(len(form.values) == 1 for form in forms))
    return SpectralLaw(tau, weights, response, base, rank, 1.0 / filled if filled > 1 else None, single, norms,
                       matched)


def _single_values(tau: np.ndarray, weights: np.ndarray, response: np.ndarray, inside: np.ndarray):
    """The law with each support component of unit mass read as one singular value at the component's mean (as the
    sizes grow, the outlier of a finite-rank population above its transition: Baik-Ben Arous-Peche). The unit mass
    is the law's evidence of one value, not a proof, and the component's width is not that value's law at the
    sizes (`SpectralLaw.values` reads its motion to leading order: ``matched``). A component of several values
    keeps its shape: they fill it. Also returns which grid points are such single values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
    keep = weights.sum(axis=1) > 0
    points, rows, responses = [], [], []
    for start, stop in zip(edges[::2], edges[1::2]):
        part = weights[start:stop]
        mass = float(part.sum())
        if abs(mass - 1.0) < SINGLE:
            keep[start:stop] = False
            points.append(min(float(part.sum(axis=1) @ tau[start:stop]) / mass, 1.0))      # tau <= 1: its quadrature's rounding
            rows.append(part.sum(axis=0))
            responses.append(response[start:stop].sum(axis=0))
    width = weights.shape[1]
    tau = np.concatenate([tau[keep], points])
    order = np.argsort(tau)
    single = np.concatenate([np.zeros(int(keep.sum()), dtype=bool), np.ones(len(points), dtype=bool)])
    return (tau[order], np.concatenate([weights[keep], np.reshape(rows, (len(rows), width))])[order],
            np.concatenate([response[keep], np.reshape(responses, (len(responses), width))])[order], single[order])
