"""Muon's orthogonalisation as executed and its correlation map on Gaussian gradients.

The execution-side knowledge of `calculus.Orthogonal`, in one place, per `Orthogonaliser`: the shipped Newton-Schulz
quintic (`orthogonalise`) or the exact polar factor (`polar`); what each does to singular values
(`OrthogonaliserRules.singular_value_map`; the quintic's `newton_schulz_polynomial` is also the Tensor Programs limit's,
`tp.updates`), whether it is monotone (`OrthogonaliserRules.monotonicity`), and its correlation map (`correlation_map`, read
by `step_correlation`).

Monotonicity, <O(A) - O(B), A - B>_F >= 0, makes the mean response of O under any noise positive semidefinite.
The polar factor is monotone (`POLAR_MONOTONICITY`, a nuclear-norm subgradient). The quintic is not: its singular-value map p has p'(1/160) < 0 (`QUINTIC_DECREASING_AT`, exact
rational arithmetic in the tests), and `QUINTIC_WITNESS` is a pair with a negative inner product through `orthogonalise`.
A monotone scale-invariant map is the gradient of a convex 1-homogeneous spectral function; a Frobenius-normalised
Newton-Schulz polynomial need not be one even with an increasing singular-value map (one normalised cubic step has
<M, J M> = -21/800 at a 2x2 point: pro answer p9 Lemma 11, unverified; checked in the tests), so none is offered.

Correlation map: E<O(A), O(B)> / E|O(A)|^2 for jointly Gaussian A, B of entry correlation rho splits by Wiener chaos
into f(rho) = sum_k a_k rho^k, a_k >= 0, sum a_k = 1. Both orthogonalisers are odd, O(-A) = -O(A) (`orthogonalise`
normalises by |G|_F + eps and applies an odd polynomial; `polar` is U V^T over a rank cut set by the singular values,
which -A shares, with U negated), so only odd k occur. With the map's OWN finite-size linear fraction
c1 = (E<O(A), A>)^2 / (D E|O(A)|^2), c1 rho <= f(rho) <= c1 rho + (1 - c1) rho^3 on [0, 1] (tested in the simulation).
The engine has no finite-size c1: `orthogonal_linear_fraction` is its Marchenko-Pastur limit. Newton-Schulz acts on the
singular values s of A / |A|_F as a fixed scalar polynomial p, so c1 = m (E p(s) s)^2 / E p(s)^2 over the
Marchenko-Pastur law of a Gaussian (m x n) matrix (m <= n), by quadrature; it carries the aspect ratio (c1 -> 1 for thin
matrices) and the quintic's dependence on size. `correlation_map` is the third-chaos closure at that limit c1: an
approximation, not a bound (at 2 x 2 the exact polar map's own c1 is 0.657, measured, below the limit's 0.7209, so the
closure exceeds the map at small rho; on one row or column c1 is exact at eps = 0 and the closure is the bracket's
upper end);
`step_correlation.shape_map` measures the correction at each matrix's shape. Marchenko-Pastur is the large-matrix
singular-value law.

torch is imported only when executing tensor operations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np

from .assumptions import Choice, Monotonicity, Stated
from .claims.updates import NEWTON_SCHULZ_BAND
from .damped import consumed
from .errors import FirstStepRefused
from .grades import Expression, Formed, Polynomial
from .working_precision import working_dtype

NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)      # Muon's quintic: s -> a s + b s^3 + c s^5 per singular value
NEWTON_SCHULZ_STEPS = 5
NEWTON_SCHULZ_EPS = 1e-7
NEWTON_SCHULZ_LINEAR_GAIN = NEWTON_SCHULZ[0] ** NEWTON_SCHULZ_STEPS     # p_K'(0) = a^K: the map's slope at zero


@dataclass(frozen=True)
class SpectrumStatus:
    """Fixed-depth Newton--Schulz behavior over the counted singular directions."""
    polar_like: bool
    mapped_fraction: float
    effective_rank_fraction: float

def orthogonalise(g, steps: int = NEWTON_SCHULZ_STEPS, eps: float = NEWTON_SCHULZ_EPS, quantity=None):
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (Muon's quintic) of a 2-d torch
    tensor. ``eps`` damps the normalisation by ||G||_F (the engine's `Orthogonal.eps` rule), consumed on ``quantity``
    (`damped.consumed`)."""
    a, b, c = NEWTON_SCHULZ
    working = _working(g, Orthogonaliser.NEWTON_SCHULZ)
    norm = working.norm()
    x = (working / (norm + consumed(eps, quantity, norm))).to(g.dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if transposed else x


def newton_schulz_polynomial(s, steps: int = NEWTON_SCHULZ_STEPS):
    """What `orthogonalise` does to each singular value of G / |G|_F."""
    a, b, c = NEWTON_SCHULZ
    for _ in range(steps):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def polar(g):
    """The polar factor U V^T of a 2-d torch tensor over its singular values above tau = max(m, n) u s_max
    (`torch.linalg.matrix_rank`'s tolerance: the rounding of exact zeros); 0 at G = 0, in its declared working dtype;
    a non-finite input gives NaN, as the quintic's."""
    import torch
    if not g.numel():
        return g.clone()
    x = _working(g, Orthogonaliser.EXACT_POLAR)
    finite = x.isfinite().all()
    u, s, vh = torch.linalg.svd(torch.where(finite, x, torch.zeros_like(x)), full_matrices=False)
    keep = s > _rank_tolerance(x, s)
    return torch.where(finite, (u * keep) @ vh, torch.full_like(x, math.nan)).to(g.dtype)


def _working(g, orthogonaliser: Orthogonaliser):
    """``g`` in the dtype ``orthogonaliser`` declares it runs in (`OrthogonaliserRules.formed`)."""
    return g.to(working_dtype(orthogonaliser.rules.formed, g.dtype))


def _rank_tolerance(x, s):
    """`polar`'s cut tau = max(m, n) u s_max, ``s`` the singular values of ``x`` (in its working precision u)."""
    import torch
    return s.max() * max(x.shape) * torch.finfo(x.dtype).eps


def _rank_cut_violation(a, b) -> float:
    """2 min(m, n) |tau_A - tau_B|, each tau `polar`'s own (`POLAR_MONOTONICITY`)."""
    import torch
    working = [_working(x, Orthogonaliser.EXACT_POLAR) for x in (a, b)]
    taus = [_rank_tolerance(x, torch.linalg.svd(x, full_matrices=False).S).item() for x in working]
    return 2 * min(a.shape) * abs(taus[0] - taus[1])


QUINTIC_DECREASING_AT = Fraction(1, 160)            # p'(1/160) < 0 for the executed quintic p (exact arithmetic)
QUINTIC_WITNESS = (Fraction(1, 200), Fraction(1, 125))     # A = diag(1, x), B = diag(1, y)


def _witness_values():
    """What the quintic maps the witness's second singular values x / sqrt(1 + x^2) to."""
    return tuple(float(newton_schulz_polynomial(x / math.sqrt(1 + x * x))) for x in map(float, QUINTIC_WITNESS))


QUINTIC_MONOTONICITY = Monotonicity(False, Stated(
    "newton-schulz quintic not monotone",
    f"The executed quintic ({NEWTON_SCHULZ_STEPS} steps) is not monotone: its singular-value map p has "
    f"p'({QUINTIC_DECREASING_AT}) < 0, and A = diag(1, {QUINTIC_WITNESS[0]}), B = diag(1, {QUINTIC_WITNESS[1]}) give "
    "<NS(A) - NS(B), A - B>_F < 0 (their small singular values map to {:.3f} and {:.3f}); its mean response under "
    "noise can be indefinite (findings 2026-10-31).".format(*_witness_values())))
POLAR_MONOTONICITY = Monotonicity(True, Stated(
    "exact polar factor monotone",
    "P(A) = U V^T over A's nonzero singular values is a subgradient of the nuclear norm (||P(A)||_op <= 1, "
    "<P(A), A> = ||A||_*), so adding its subgradient inequalities at A and B gives <P(A) - P(B), A - B>_F >= 0 (a "
    "positive definite mean response under nondegenerate Gaussian noise: pro answer p9 Theorem 10, unverified). The "
    "executed rank cut (`polar`), a subgradient of sum_i max(s_i - tau, 0) at its input's own tau, violates it by at "
    "most 2 min(m, n) |tau_A - tau_B|, besides the SVD's rounding."),
    violation=_rank_cut_violation)


def orthogonal_saturated_branch() -> Stated:
    """The quintic's saturated-branch assumption, its numbers read from claim `newton_schulz_band`."""
    delta, lo, hi, growth = (NEWTON_SCHULZ_BAND.value(k) for k in ("delta", "lo", "hi", "growth"))
    return Stated(
        "orthogonal saturated Newton-Schulz branch",
        f"Fixed-K Muon (K = {NEWTON_SCHULZ_STEPS} executed Newton-Schulz steps) reads ||O||_F^2 ~ r over its r counted "
        f"singular directions, assuming a Theta(1) fraction of them has the damped value t = s / (||M||_F + eps) >= "
        f"delta = {delta}, which maps into [lo, hi] = [{lo}, {hi}] (a smaller t only to >= min(({growth})^K t, lo), "
        f"below the band: the linear crossover is a^-K = {1 / NEWTON_SCHULZ_LINEAR_GAIN:.3g}). It fails past a "
        "width-independent rank window: #{t_k >= delta} delta^2 <= sum t_k^2 <= 1, so at most "
        f"delta^-2 = {math.floor(delta ** -2)} directions are in the branch; with floor v0 (`damped normalisation "
        "floor`), r <= v0^2 delta^-2 keeps at least one, and all of them for a balanced spectrum (s_max^2 <= "
        "kappa s_min^2: r <= v0^2 / (kappa delta^2), endpoint included; flat: kappa = 1) (claim `rank_window`). A "
        "trace-spread bound gives a fraction at delta / sqrt(r), which does not establish a fraction at the fixed "
        "delta, and conditioning alone can leave a single direction at delta / sqrt(r) (`rank_fraction_spread`). A "
        "square Gaussian gradient has about 2 delta sqrt(n) / pi of its directions below delta (1% at n = 64). At "
        "fixed K beside a growing r this is a finite-range premise (polar is asymptotically exact only with K >~ "
        "log r / (2 log a)); past r ~ a^(2K) the derived rule is "
        "`Orthogonal(branch='linear')` (`ORTHOGONAL_LINEAR_BRANCH`).",
        consequence=("newton_schulz_spectral", "newton_schulz_band", "muon_rank_cap"), special_cases=("rank_window",),
        gradient_rank=True)


ROW_BLOCK_SATURATION = Stated(
    "row-block Newton-Schulz saturation",
    "Every row slice's normalised singular values stay in the Newton-Schulz band: the fused gradient has full row "
    f"rank with s / (||G||_F + eps) at least delta = {NEWTON_SCHULZ_BAND.value('delta')} (`newton_schulz_band`). "
    "This is a finite-size reading like the polar branch for a growing rank, valid over a bounded range of slice gradient "
    "gaps: a slice whose gradient is a factor C N^-a below the largest's leaves the band near N^a ~ a^K / (lo C) "
    f"(a^K / lo = {NEWTON_SCHULZ_LINEAR_GAIN / float(NEWTON_SCHULZ_BAND.value('lo')):.3g}; a gap L^-1 at C ~ 1: "
    "L ~ 700). "
    "Past it the slice moves less than the rule, by its gradient ratio (the linear branch's reading): its update is "
    "no longer maximal.")


ORTHOGONAL_LINEAR_BRANCH = Stated(
    "orthogonal linear Newton-Schulz branch",
    f"Every counted Frobenius-normalised singular value lies below a^-K, a^K = {NEWTON_SCHULZ_LINEAR_GAIN:.4g} (a "
    f"flat rank-r spectrum, r >> a^(2K) = {NEWTON_SCHULZ_LINEAR_GAIN ** 2:.3g}), where fixed-K Newton-Schulz is "
    "linear: the update is a^K G / ||G||_F, singular values a^K r^-1/2, entries independent of r. "
    "It needs a derived diffuse input law: a frame caps the gradient's rank, and a shared mean gives a direction "
    "with a Theta(1) share of ||G||_F^2, which the quintic lifts.", gradient_rank=True)
EXACT_POLAR_SPECTRUM = Stated(
    "exact polar unit spectrum",
    "The exact polar factor (`newton_schulz.polar`) has unit singular values on every direction of its input above "
    "the float rank tolerance: ||P(G)||_F^2 = rank G and <G, P(G)> = ||G||_*, exactly, with no flat-spectrum or "
    "saturation premise and no linear branch; the counted rank r = min(R, fan_in, fan_out) is its input G's rank (the "
    "momentum's for Muon, Sign(M)'s under a sign first). The damping eps is inert (P(c G) = P(G) for c > 0): "
    "undamped, no eps is derived.")


def _quintic_record(seed: Expression) -> Polynomial:
    """`orthogonalise`'s iteration on ``seed``, recorded literally (`grades`): x -> a x + b (x x^T) x + c (x x^T)^2 x,
    of odd degrees 1, 3, 5, ``NEWTON_SCHULZ_STEPS`` times. Not homogeneous on a raw seed of nonzero grade; on a
    normalised one, grade 0, which does not make its response nonzero or positive."""
    return Polynomial(seed, tuple(2 * i + 1 for i, c in enumerate(NEWTON_SCHULZ) if c), NEWTON_SCHULZ_STEPS)


def _polar_record(seed: Expression) -> Expression:
    """P(x) = P(x / ||x||): the normalised seed's grade, 0 whatever the input, undamped."""
    return seed


def _quintic_first_step(law):
    from .step_constants import muon_spectrum_response
    return muon_spectrum_response(law, NEWTON_SCHULZ_STEPS)


def _polar_first_step(law):
    from .step_constants import spectral_response
    return spectral_response(law, 0.0)        # every nonzero singular value to 1


def _quintic_span_core(k, a, b, eps):
    from .tp.updates import newton_schulz_core
    return newton_schulz_core(k, a, b, eps)


def _polar_span_core(k, a, b, eps):
    from .tp.updates import polar_core
    return polar_core(k, a, b, eps)


@dataclass(frozen=True)
class OrthogonaliserRules:
    """What one orthogonaliser declares; `Orthogonaliser` reads it."""
    execute: Callable               # (g, eps, quantity) -> the executed step on a 2-d torch tensor
    singular_value_map: Callable    # what it does to each singular value of G / ||G||_F (numpy)
    monotonicity: Monotonicity
    first_step: Callable            # law -> its first step (`calculus.Transform.first_step`)
    record: Callable                # normalised seed -> its step's grade record (`grades`, `calculus.Transform.output`)
    span_core: Callable             # (K, A, B, eps) -> K' with O(D K X^T) = D K' X^T, A = D^T D, B = X^T X (`tp.updates`)
    # the claims about the Lean `Ops.orthogonalise` (capture certificate, first-step coefficient certificates) are
    # about its op
    proved_op: bool
    linear_branch: bool             # below a^-K its map is linear (`ORTHOGONAL_LINEAR_BRANCH`)
    eps_inert: bool                 # invariant to a positive scale of its input: the damping eps sets nothing
    # where it normalises G by ||G||_F + eps (`_working`); Newton-Schulz then iterates in G's dtype, polar decomposes
    # in this one
    formed: Formed
    spectrum: Callable              # branch ("polar" or "linear") -> what its output spectrum rests on
    flat_spectrum: bool             # its ||O||_F^2 ~ r needs r comparable singular values (`calculus.FLAT_SPECTRUM`)
    unit_operator_bound: bool = False  # ||O(G)||_op <= 1 for every G, without rank or spectrum premises


class Orthogonaliser(Choice):
    """Muon's orthogonaliser: "newton_schulz", the shipped quintic (`orthogonalise`), or "exact_polar" (`polar`);
    its declarations are its `OrthogonaliserRules` (`rules`)."""
    NEWTON_SCHULZ = "newton_schulz"
    EXACT_POLAR = "exact_polar"

    @property
    def rules(self) -> OrthogonaliserRules:
        return RULES[self]

    def __call__(self, g, eps: float = NEWTON_SCHULZ_EPS, quantity=None):
        """The executed orthogonalisation of a 2-d torch tensor; ``eps`` damps the quintic's normalisation by ||G||_F,
        consumed on ``quantity`` (`damped.consumed`; the polar factor is invariant to it)."""
        return self.rules.execute(g, eps, quantity)


RULES = {
    Orthogonaliser.NEWTON_SCHULZ: OrthogonaliserRules(
        lambda g, eps, quantity: orthogonalise(g, eps=eps, quantity=quantity), newton_schulz_polynomial,
        QUINTIC_MONOTONICITY,
        _quintic_first_step, _quintic_record, _quintic_span_core, proved_op=True, linear_branch=True, eps_inert=False,
        formed=Formed.FLOAT32,
        spectrum=lambda branch: orthogonal_saturated_branch() if branch == "polar" else ORTHOGONAL_LINEAR_BRANCH,
        flat_spectrum=True),
    Orthogonaliser.EXACT_POLAR: OrthogonaliserRules(
        lambda g, eps, quantity: polar(g), lambda s: (np.asarray(s) > 0).astype(float), POLAR_MONOTONICITY,
        _polar_first_step, _polar_record, _polar_span_core, proved_op=False, linear_branch=False, eps_inert=True,
        formed=Formed.FLOAT32,
        spectrum=lambda branch: EXACT_POLAR_SPECTRUM, flat_spectrum=False, unit_operator_bound=True),
}


def spectrum_status(normalised_singular_values, weights=None) -> SpectrumStatus:
    """Summarize the executed map over Frobenius-normalized singular values against the proved band [lo, hi] of claim
    `newton_schulz_band`.

    ``weights`` permits numerical quadrature; without it each supplied direction has equal weight. The validity
    predicate is per-direction, rather than an operator-norm check. Effective rank is reported as a fraction of the
    counted directions.
    """
    values = np.asarray(normalised_singular_values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Newton-Schulz spectrum must be a nonempty finite vector of nonnegative singular values")
    if weights is None and not math.isclose(float(values @ values), 1.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("Newton-Schulz singular values must be Frobenius-normalized")
    measure = np.ones(values.size) if weights is None else np.asarray(weights, dtype=float)
    if measure.shape != values.shape or not np.isfinite(measure).all() or (measure < 0).any() or measure.sum() <= 0:
        raise ValueError("Newton-Schulz spectrum weights must be finite, nonnegative, and match the singular values")
    measure = measure / measure.sum()
    lo, hi = (float(NEWTON_SCHULZ_BAND.value(name)) for name in ("lo", "hi"))
    mapped = np.asarray(newton_schulz_polynomial(values))
    in_band = (mapped >= lo) & (mapped <= hi)
    energy = float(np.sum(measure * mapped * mapped))
    if energy == 0:
        raise ValueError("Newton-Schulz spectrum maps to zero energy")
    effective = energy * energy / float(np.sum(measure * mapped ** 4))
    return SpectrumStatus(bool(np.all(in_band[measure > 0])), float(np.sum(measure[in_band])), effective)


def orthogonal_linear_fraction(rows: int, cols: int, orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ,
                               points: int = 4001) -> float:
    """The Marchenko-Pastur limit of the linear (first-chaos) fraction c1 of orthogonalisation's correlation map for a
    Gaussian (rows x cols) matrix, by quadrature. Finite-size c1 differs (exact polar, measured: 0.644 vs 0.721 at 1 x 1,
    0.657 at 2 x 2, 0.696 at 8 x 8). The law is normalised at E |A|_F^2: refused where it holds singular values above
    |A|_F for a map that reads them over each matrix's own norm (the quintic where (1 + sqrt(m / n))^2 > m: 2 rows,
    or 3 at m / n > 0.536). One row or column is exact instead (at eps = 0): its one singular value is |A|_F, O(A) =
    p(1) A / |A|_F, so c1 = (E |A|_F)^2 / n."""
    m, n = min(rows, cols), max(rows, cols)
    if m == 1:
        return 2.0 * math.exp(2.0 * (math.lgamma((n + 1) / 2) - math.lgamma(n / 2))) / n
    q = m / n
    lo, hi = (1 - math.sqrt(q)) ** 2, (1 + math.sqrt(q)) ** 2
    if hi > m and not orthogonaliser.rules.eps_inert:
        raise FirstStepRefused(f"the linear fraction of {orthogonaliser.value} on a {rows} x {cols} matrix: its "
                               "Marchenko-Pastur law, normalised at E |A|_F^2, holds singular values above |A|_F, "
                               "and the map reads them over each matrix's own norm")
    t = np.linspace(0.0, math.pi, points)
    lam = lo + (hi - lo) * (1 - np.cos(t)) / 2          # removes the edge singularities of the density
    density = np.sqrt(np.clip((hi - lam) * (lam - lo), 0.0, None)) / (2 * math.pi * q * np.maximum(lam, 1e-300))
    weight = density * (hi - lo) * np.sin(t) / 2
    weight /= np.trapezoid(weight, t)
    s = np.sqrt(lam / m)                                 # singular values of A / |A|_F (|A|_F^2 ~ m n)
    p = orthogonaliser.rules.singular_value_map(s)
    return float(m * np.trapezoid(weight * p * s, t) ** 2 / np.trapezoid(weight * p * p, t))


def correlation_map(rows: int, cols: int, orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ
                    ) -> Callable[[np.ndarray], np.ndarray]:
    """f(rho) = c1 rho + (1 - c1) rho^3 at the limit c1: the third-chaos closure, an approximation to the executed map,
    not a bound (see module docstring)."""
    c1 = orthogonal_linear_fraction(rows, cols, orthogonaliser)
    return lambda rho: c1 * np.asarray(rho, dtype=float) + (1 - c1) * np.asarray(rho, dtype=float) ** 3
