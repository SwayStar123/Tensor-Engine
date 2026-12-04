"""P_eff, the effective position count a sign-like first step reads (P300 (8)), as a user-declared engine input.

A sign (or eps -> 0 first-step Adam) update U = sign(G), G = sum over T uses of d_u x_u^T, on a matrix of fan-in n moves
its in-batch output by A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff), crossover fan h = pi P_eff / 2 - 1, with
1/P_eff = <z^2/w>/<s>: per row d, w = d'Sd, z = (Sd)_q for the uniform in-batch tested use q, so
1/P_eff = E[d'S^2 d / d'S d] / E tr S (S the uses' input covariance). It is an expectation of a ratio, not a ratio of
traces (which is its upper bound when the cotangents are isotropic, P300 #8).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .assumptions import Stated

STEP = 0.25             # trapezoid step in y = log(scale t); |I_h - I_2h| over-estimates its error
LEFT = -36.0            # first node: the dropped head is at most e^LEFT a(0) / scale
CHUNK = 192             # nodes evaluated per pass, until the tail bound falls below TAIL of the integral
TAIL = 1e-14
RIGHT = 690.0           # no node past it (t stays finite)

SIGN_LAW = Stated(
    "Gaussian sign response",
    "P_eff is the count of P300 (8) for a sign or eps -> 0 first-step Adam update: conditionally Gaussian input "
    "coordinates, independent across coordinates, cotangents independent of the inputs, the tested use uniform over "
    "the batch's uses; A^2 = n<s>(1 + (2/pi)(n - 1)/P_eff)")


@dataclass(frozen=True)
class EffectivePositions:
    """1/P_eff (``inverse``, 0: no overlap) under the law ``stated`` (its source first); ``error``: its evaluation error
    estimate against that law's exact value (quadrature tails and step, a bracket's half-width or an approximation's
    estimate; None: not estimated); ``bracket``: certified bounds on the exact value (up to floating-point rounding)
    where computed; ``certified``: ``inverse`` is the law's own value, evaluated numerically (a quadrature of its exact
    integral, read as exact), not an estimate standing in for it (a bracket's midpoint, a sample), which decides
    nothing (`span`); ``bounded``: the law establishes P_eff <= the read's uses per step T
    (`finite_width` checks it); ``moving``: the share of output rows whose gradient is not identically zero (d'Sd > 0;
    the others' step is zero, so the action is the moving rows' law times it, its meeting theirs); ``declared``: the
    user declares it (`declared`), the only P_eff `finite_width` places a meeting from."""
    inverse: float
    stated: tuple[Stated, ...]
    error: float | None = 0.0
    bracket: tuple[float, float] | None = None
    certified: bool = True
    bounded: bool = False
    moving: float = 1.0
    declared: bool = False

    def __post_init__(self):
        # 1/P_eff <= 1: d'S^2 d / d'S d <= lambda_max(S) <= tr S; the slack absorbs rounding of that ratio
        if not (math.isfinite(self.inverse) and 0 <= self.inverse <= 1 + 1e-12):
            raise ValueError(f"1/P_eff = {self.inverse} is not in [0, 1]")
        if not self.stated or not all(isinstance(s, Stated) for s in self.stated):
            raise ValueError("EffectivePositions needs the `Stated` law it was computed under")
        if self.error is not None and not (math.isfinite(self.error) and self.error >= 0):
            raise ValueError(f"error {self.error} is not a finite nonnegative number")
        if self.bracket is not None and not 0 <= self.bracket[0] <= self.bracket[1] <= 1:
            raise ValueError(f"bracket {self.bracket} is not an interval in [0, 1]")
        if self.certified and self.error is None:
            raise ValueError("a certified 1/P_eff has an evaluation error estimate")
        if not 0 < self.moving <= 1:
            raise ValueError(f"moving row share {self.moving} is not in (0, 1]")

    @property
    def span(self) -> tuple[float, float] | None:
        """The interval 1/P_eff is certified in: the value where certified, else the bracket (None: none, an estimate
        deciding nothing)."""
        return (self.inverse, self.inverse) if self.certified else self.bracket

    @property
    def value(self) -> float:
        return math.inf if self.inverse == 0 else 1 / self.inverse


def declared(p_eff: float, law: str, *, bounded: bool = False) -> EffectivePositions:
    """A P_eff the user declares (e.g. a real-text count from a separate derivation), stated as declared: it applies to
    every read it is given for, every output row moving. P_eff >= 1 (1/P_eff <= 1 for every law, see
    `EffectivePositions`); math.inf declares no overlap. ``bounded``: ``law`` establishes P_eff <= the read's uses per
    step (checked against each read's)."""
    if isinstance(p_eff, bool) or not isinstance(p_eff, (int, float)) or math.isnan(p_eff) or p_eff < 1:
        raise ValueError(f"P_eff = {p_eff!r}: a declared count is a number >= 1 (or math.inf)")
    if not isinstance(law, str) or not law.strip():
        raise ValueError("declared P_eff needs the law it was derived under")
    return EffectivePositions(0.0 if p_eff == math.inf else 1 / p_eff,
                              (Stated("declared positions law", f"P_eff = {p_eff} as declared: {law}; every output "
                                      "row moving; P_eff <= the read's uses per step "
                                      + ("established by the law, checked" if bounded else "not checked")), SIGN_LAW),
                              bounded=bounded, declared=True)


def from_kernels(gram, cotangents, *, coordinates: int | None = None) -> EffectivePositions:
    """Advisory: places no meeting until its value is declared (`declared(p.value, law)`).
    1/P_eff = mean_i d_i'S^2 d_i / (tr S d_i'S d_i) over the moving rows of declared init kernels: input Gram
    ``gram`` (T x T, x x^T / n) and cotangent rows ``cotangents`` (T x m; a row with d'Sd = 0 has a zero gradient and
    does not move: `EffectivePositions.moving`, as P300 normalises by all m rows). ``coordinates``: ``gram`` is the
    sample Gram of n Gaussian coordinates; given d and the population trace the plug-in's mean is exactly
    (1 - 1/n)/P_eff + 1/n, which is inverted. That is one draw's estimate: its error is not estimated, the ratio's bias
    from dividing by the sample trace is not removed, and a plug-in at or below the 1/n floor is refused (noise there
    does not determine P_eff), so the (uncertified) estimates it returns are selected above the floor: their mean over
    draws is biased up (towards smaller P_eff) where the floor is within the noise."""
    s = np.asarray(gram, dtype=float)
    d = np.asarray(cotangents, dtype=float)
    d = d[:, None] if d.ndim == 1 else d
    if s.ndim != 2 or s.shape[0] != s.shape[1] or d.ndim != 2 or d.shape[0] != s.shape[0]:
        raise ValueError(f"gram {s.shape} must be T x T and cotangents {d.shape} T x m")
    if not (np.isfinite(s).all() and np.isfinite(d).all() and np.allclose(s, s.T) and np.trace(s) > 0):
        raise ValueError("gram must be a finite symmetric Gram with positive trace, cotangents finite")
    sd = s @ d
    w = (d * sd).sum(0)
    keep = w > 0
    if not keep.any():
        raise ValueError("no cotangent row has d'Sd > 0: no row moves")
    plug = float(((sd[:, keep] ** 2).sum(0) / w[keep]).mean() / np.trace(s))
    moving = float(keep.mean())
    text = (f"1/P_eff read from declared init kernels: T = {s.shape[0]} uses, {int(keep.sum())} of {keep.size} "
            "cotangent rows moving, mean_i d_i'S^2 d_i / (tr S d_i'S d_i) over them")
    if coordinates is None:
        return EffectivePositions(plug, (Stated("init kernels", text), SIGN_LAW), moving=moving)
    if not isinstance(coordinates, int) or coordinates < 2:
        raise ValueError(f"coordinates = {coordinates!r}: the sample Gram's coordinate count is an int >= 2")
    n = coordinates
    corrected = (plug - 1 / n) / (1 - 1 / n)
    if corrected <= 0:
        raise ValueError(f"plug-in 1/P_eff {plug:.6g} at or below its 1/n floor {1 / n:.6g}: one draw's noise there "
                         "does not determine P_eff")
    text += (f"; S the sample Gram of n = {n} Gaussian coordinates, its 1/n self term removed: "
             "E[d'S^2d / d'Sd] = (1 - 1/n) d'Sigma^2 d / d'Sigma d + tr Sigma / n; one draw, its error not estimated, "
             "the ratio's bias from the sample trace in the denominator not removed")
    return EffectivePositions(corrected, (Stated("init kernels", text), SIGN_LAW), None, certified=False, moving=moving)


def _laplace(evaluate, head: float, scale: float) -> tuple[float, float]:
    """I = int_0^inf a(t) dt for a completely monotone a, trapezoid in y = log(scale t), and an error estimate: the
    dropped head (e^LEFT ``head`` / scale, ``head`` = a(0)), the tail bound ``evaluate`` returns at the last node and
    |I_h - I_2h| (an estimate). ``evaluate(t)`` -> (a(t), bound on int_t^inf a), vectorized along the last axis; leading
    axes are integrands integrated alike."""
    values, start = [], LEFT
    while True:
        t = np.exp(start + STEP * np.arange(CHUNK)) / scale
        a, tail = evaluate(t)
        values.append(a * t)
        start += STEP * CHUNK
        f = np.concatenate(values, axis=-1)
        total = STEP * f.sum(-1)
        if np.all(tail[..., -1] <= TAIL * total) or start + STEP * (CHUNK - 1) > RIGHT:
            break
    return total, abs(total - 2 * STEP * f[..., ::2].sum(-1)) + math.exp(LEFT) * head / scale + tail[..., -1]


def gaussian(gram, cotangent_covariance=None) -> EffectivePositions:
    """Advisory: places no meeting until its value is declared (`declared(p.value, law)`). P300 (9):
    1/P_eff = (1/tr S) int_0^inf tr[J (I + 2tL)^-1] det(I + 2tL)^-1/2 dt, L = Gamma^1/2 S Gamma^1/2,
    J = Gamma^1/2 S^2 Gamma^1/2, for fixed Gaussian input covariance S across uses and cotangent covariance Gamma
    (None: identity)."""
    s = np.asarray(gram, dtype=float)
    t_uses = s.shape[0]
    gamma = np.eye(t_uses) if cotangent_covariance is None else np.asarray(cotangent_covariance, dtype=float)
    root = _psd_root(gamma, "cotangent covariance")
    s_eig = np.linalg.eigvalsh(_symmetric(s, "gram"))
    if s_eig[0] < -1e-12 * max(s_eig[-1], 0.0) or s_eig[-1] <= 0:
        raise ValueError("gram is not a nonzero positive semidefinite matrix")
    lam, u = np.linalg.eigh(root @ s @ root)
    lam = np.clip(lam, 0.0, None)
    if lam[-1] <= 0:
        raise ValueError("Gamma^1/2 S Gamma^1/2 = 0: the summed gradient has no variance")
    j = np.einsum("ik,ij,jk->k", u, root @ s @ s @ root, u)

    def evaluate(t):
        q = 1 + 2 * t[:, None] * lam
        base = np.exp(-0.5 * np.log(q).sum(1))
        return (j / q).sum(1) * base, s_eig[-1] * base     # tail: d'S^2d <= lambda_max(S) d'Sd
    integral, error = _laplace(evaluate, float(j.sum()), float(lam.sum()))
    trace = float(np.trace(s))
    cotangents = "isotropic" if cotangent_covariance is None else "declared"
    law = Stated("Gaussian uses", f"inputs N(0, S) across T = {t_uses} uses with {cotangents} Gaussian cotangents; "
                 f"1/P_eff by P300 (9)'s Laplace quadrature, estimated error {error / trace:.2g} (tail bounds plus a "
                 "trapezoid estimate, read as exact); every output row moving (d'Sd > 0 almost surely, L != 0)")
    return EffectivePositions(float(integral / trace), (law, SIGN_LAW), float(error / trace))


def _symmetric(m: np.ndarray, name: str) -> np.ndarray:
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not np.isfinite(m).all() or not np.allclose(m, m.T):
        raise ValueError(f"{name} must be a finite symmetric square matrix")
    return (m + m.T) / 2


def _psd_root(m: np.ndarray, name: str) -> np.ndarray:
    lam, u = np.linalg.eigh(_symmetric(m, name))
    if lam[0] < -1e-12 * max(lam[-1], 0.0):
        raise ValueError(f"{name} is not positive semidefinite")
    return (u * np.sqrt(np.clip(lam, 0.0, None))) @ u.T
