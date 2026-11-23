"""P_eff, the effective position count a sign-like first step reads (P300 (8)), as a declared engine input.

A sign (or eps -> 0 first-step Adam) update U = sign(G), G = sum over T uses of d_u x_u^T, on a matrix of fan-in n moves
its in-batch output by A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff), crossover fan h = pi P_eff / 2 - 1, with
1/P_eff = <z^2/w>/<s>: per row d, w = d'Sd, z = (Sd)_q for the uniform in-batch tested use q, so
1/P_eff = E[d'S^2 d / d'S d] / E tr S (S the uses' input covariance). It is an expectation of a ratio, not a ratio of
traces (which is its upper bound when the cotangents are isotropic, P300 #8).
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erfcx, gammaln, xlog1py, xlogy

from .assumptions import INDEPENDENT_TOKENS, Stated
from .graph import ONE_HOT, Graph
from .param_geometry import member_share
from .primitives import differs_at_init, of
from .provenance import init_provenance, zero_params
from .primitives.base import PARAM
from .primitives.dependence import Gather

STEP = 0.25             # trapezoid step in y = log(scale t); |I_h - I_2h| over-estimates its error
LEFT = -36.0            # first node: the dropped head is at most e^LEFT a(0) / scale
CHUNK = 192             # nodes evaluated per pass, until the tail bound falls below TAIL of the integral
TAIL = 1e-14
RIGHT = 690.0           # no node past it (t stays finite)
EXACT_BUDGET = 2e9      # multiply-adds of the exact sum (one pass of CHUNK nodes) above which only the bracket is used
WINDOW = 40.0           # binomial window (in sd, plus as many counts) of the lower bound; dropped terms only lower it

SIGN_LAW = Stated(
    "Gaussian sign response",
    "P_eff is the count of P300 (8) for a sign or eps -> 0 first-step Adam update: conditionally Gaussian input "
    "coordinates, independent across coordinates, cotangents independent of the inputs, the tested use uniform over "
    "the batch's uses; A^2 = n<s>(1 + (2/pi)(n - 1)/P_eff)")
_SCOPE = ("applied only where its scope holds by structure: the read's input a position-wise, coordinate-carrying "
          "odd map of its use's row of a fresh i.i.d. Gaussian table, at this id count and T (`IdScope`); stated: "
          "cotangents independent equal-variance Gaussians across uses. The collision expectation is exact under the "
          "id law")
COLLISION_READ = Stated(
    "token-collision read",
    f"{_SCOPE}; its Gaussian-coordinate premise is exact where the read's input copies the table's entries (a raw "
    "Gaussian table) and a width-limit approximation, off by O(1/fan-in), behind a norm; each covered read states its "
    "own case")
COPIED_READ = Stated(
    "token-collision read (exact coordinates)",
    f"{_SCOPE}; every op from the lookup to this read copies entries (`dependence.Gather`), so its input coordinates "
    "are the table's, and its Gaussian-coordinate premise is exact")
LIMIT_READ = Stated(
    "token-collision read (width-limit approximation, O(1/fan-in))",
    f"{_SCOPE}; an op that does not copy entries (e.g. a norm) sits between the lookup and this read, so its input "
    "is Gaussian only in the width limit (`Primitive.law`) and its Gaussian-coordinate premise is an approximation, "
    "off by O(1/fan-in)")


@dataclass(frozen=True)
class IdScope:
    """What a token-collision P_eff was computed for: a read whose input at each use is a coordinate-carrying odd map of
    that use's row of a fresh Gaussian table, Gaussian in the width limit (`Primitive.law`), over ``ids`` distinct ids
    (fixed along every axis) at ``uses`` uses per step, every one reaching its parameter (not a routed member)."""
    ids: int
    uses: int


@dataclass(frozen=True)
class EffectivePositions:
    """1/P_eff (``inverse``; 0: no overlap) under the law ``stated`` (its source first). ``error``: the evaluation
    error's estimate against the law's value, not a bound (None: not estimated, `estimated`); ``bracket``: certified
    bounds (up to rounding); ``approximate``: ``inverse`` is the bracket's midpoint; ``scope``: what the law asks of a
    read (None: nothing); ``bounded``: the law establishes P_eff <= the read's uses per step; ``moving``: the
    share of output rows with d'Sd > 0 (the others' step is zero); ``law``: its name (its source's)."""
    inverse: float
    stated: tuple[Stated, ...]
    error: float | None = 0.0
    bracket: tuple[float, float] | None = None
    approximate: bool = False
    scope: IdScope | None = None
    bounded: bool = False
    moving: float = 1.0
    law: str = ""

    def __post_init__(self):
        # 1/P_eff <= 1: d'S^2 d / d'S d <= lambda_max(S) <= tr S; the slack absorbs rounding of that ratio
        if not (math.isfinite(self.inverse) and 0 <= self.inverse <= 1 + 1e-12):
            raise ValueError(f"1/P_eff = {self.inverse} is not in [0, 1]")
        if not self.stated or not all(isinstance(s, Stated) for s in self.stated):
            raise ValueError("EffectivePositions needs the `Stated` law it was computed under")
        if not self.law:
            object.__setattr__(self, "law", self.stated[0].name)
        if self.error is not None and not (math.isfinite(self.error) and self.error >= 0):
            raise ValueError(f"error {self.error} is not a finite nonnegative number")
        if self.bracket is not None and not 0 <= self.bracket[0] <= self.bracket[1] <= 1:
            raise ValueError(f"bracket {self.bracket} is not an interval in [0, 1]")
        if self.approximate and self.bracket is None:
            raise ValueError("an approximate 1/P_eff is a bracket's midpoint: it needs the bracket")
        if not 0 < self.moving <= 1:
            raise ValueError(f"moving row share {self.moving} is not in (0, 1]")

    @property
    def span(self) -> tuple[float, float]:
        """1/P_eff's interval: ``inverse`` +- ``error``, an estimate unless `certified`, clipped into the bracket (the
        bracket holds whatever the estimate's error, so the clip loses no value the law allows); the bracket (else all
        of [0, 1]) where ``inverse`` is its midpoint or ``error`` is not estimated."""
        low, high = self.bracket or (0.0, 1.0)
        if self.approximate or self.error is None:
            return low, high
        return tuple(min(max(x, low), high) for x in (self.inverse - self.error, self.inverse + self.error))

    @property
    def bounds(self) -> tuple[bool, bool]:
        """Which ends of `span` are bounds: both of an exact value's, else those at the bracket's (else [0, 1]'s) ends;
        an estimate's end is not, however small its error (below one ulp included)."""
        if not self.error:
            return True, True
        return tuple(x == y for x, y in zip(self.span, self.bracket or (0.0, 1.0)))

    @property
    def certified(self) -> bool:
        """Whether `span` is a bound (an exact value, the bracket, all of [0, 1]), not an estimate's interval."""
        return all(self.bounds)

    def estimated(self, inverse: float, how: Stated) -> EffectivePositions:
        """This count re-estimated as ``inverse`` by ``how``, its error unknown: read at its bracket (without one, all
        of [0, 1]: it decides no side). Refused outside the bracket."""
        low, high = self.bracket or (0.0, 1.0)
        if not low <= inverse <= high:
            raise ValueError(f"estimated 1/P_eff = {inverse:g} is outside the certified bracket [{low:g}, {high:g}]")
        return replace(self, inverse=inverse, error=None, approximate=False, stated=(*self.stated, how))

    @property
    def value(self) -> float:
        return math.inf if self.inverse == 0 else 1 / self.inverse

    def misses(self, graph, op, init: dict) -> str | None:
        """Why the law does not hold for the read ``op`` (`scope`) at init ``init`` (`derive`'s, `provenance.zero_set`),
        or None."""
        if self.scope is None:
            return None
        lookup, why = _lookup(op, zero_params(graph, init))
        if why is None and member_share(op) is not None:
            why = ("it is a routed member, whose cotangent is zero at the uses not selecting it: equal-variance "
                   "cotangents over all T uses do not hold for its routed share")
        law = None if why else init_provenance(graph, init).law.get(op.inputs[0].name)
        if why is None and law != "gaussian":
            why = f"its input is not Gaussian at init (`Primitive.law` gives {law!r})"
        elif why is None:
            dims = lookup.inputs[0].dims
            ids = None if any(d.base_size is None for d in dims) else math.prod(d.base_size for d in dims)
            uses = next((c.base for c in of(op).base_counts(op, graph) if c.input == "positions"), None)
            if grows := [d.name for d in dims if d.size.axes]:
                why = f"its ids' count ({', '.join(grows)}) grows along an axis, so P_eff is not fixed along it"
            elif ids is None or uses is None:
                why = f"its {'ids' if ids is None else 'uses per step'} at the base build are unknown"
            elif ids != self.scope.ids:
                why = f"its lookup reads {ids} ids, not the {self.scope.ids} the collision P_eff was computed for"
            elif uses != self.scope.uses:
                why = (f"it is traced at {uses} uses per step, not the T = {self.scope.uses} the collision P_eff was "
                       "computed for: trace at, or compute it for, the run's shape")
        return why

    def at(self, graph, op, init: dict) -> EffectivePositions:
        """The law as it reads ``op``, a read it covers (`misses` None): its premises (``stated``) with a collision
        read's Gaussian-coordinate premise for that read's case (`_copied`); other laws' are the same at every read."""
        if self.scope is None:
            return self
        lookup, why = _lookup(op, zero_params(graph, init))
        if why is not None:
            raise ValueError(f"{op.output.name}: the collision P_eff does not cover it: {why}")
        premise = COPIED_READ if _copied(op, lookup) else LIMIT_READ
        return replace(self, stated=tuple(premise if s == COLLISION_READ else s for s in self.stated))


def _copied(op, lookup) -> bool:
    """Whether every op from ``lookup`` to the read ``op`` (`_lookup`'s chain) copies its input's entries
    (`dependence.Gather`): the read's input coordinates are then the table's, exactly Gaussian."""
    t = op.inputs[0]
    while t.producer is not lookup:
        if not isinstance(of(t.producer), Gather):
            return False
        t = t.producer.inputs[0]
    return True


def _lookup(op, zero: frozenset) -> tuple:
    """(the lookup in a fresh i.i.d. table whose row the read ``op``'s input is a position-wise, coordinate-carrying odd
    map of, None), or (None, why not): distinct ids' inputs are then centred, independent, and independent across the
    fan."""
    if len(op.inputs) != 1:
        return None, f"it reads {len(op.inputs)} inputs"
    if mixing := [o.output.name for o in Graph.upstream_ops(op.inputs) if of(o).position_map(o).rows != 1]:
        return None, (f"{mixing[0]} reads another position, a table or fresh randomness (`PositionMap.rows`): P_eff "
                      "is not derived past a token-mixing op")
    t = op.inputs[0]
    while (producer := t.producer) is not None:
        primitive = of(producer)
        name = producer.output.name
        if producer.param is not None and op.param is not None and producer.param.name == op.param.name:
            return None, f"its input is built from its own parameter (at {name})"
        if primitive.stream_role is not None:
            return None, f"{name} is a residual stream's, which carries every block's writes"
        source = producer.inputs[0] if len(producer.inputs) == 1 else None
        if source is not None and source.producer is None and source.encoding == ONE_HOT:
            table = producer.param
            if table is None or PARAM not in primitive.odd_slots(producer):
                return None, f"{name} reads ids {source.name} but is not odd in a table"
            if (table.pretrained is not None or table.name in zero or table.init_law not in (None, "normal")
                    or not differs_at_init(producer)):
                return None, (f"its table {table.name} is not a fresh i.i.d. draw (zero or constant at init, "
                              "pretrained or of a traced non-normal init)")
            return producer, None
        if source is None or 0 not in primitive.odd_slots(producer):
            return None, (f"{name} is not an odd map of one input (`Primitive.odd_slots`), so distinct ids' inputs "
                          "need not stay centred and independent")
        if not any(x is source for x in primitive.carried(producer)):
            return None, (f"{name} starts a new coordinate space (`Primitive.carried`): its coordinates are "
                          "correlated across the fan given its weight")
        t = source
    return None, f"its input is not a function of a one-hot lookup (it reads graph input {t.name}, {t.encoding})"


def declared(p_eff: float, law: str, *, bounded: bool = False) -> EffectivePositions:
    """A P_eff the user declares (e.g. a real-text count from a separate derivation), every output row moving;
    math.inf declares no overlap. ``bounded``: ``law`` establishes P_eff <= each read's uses per step (a routed
    member's too: each use selects it at most once)."""
    if isinstance(p_eff, bool) or not isinstance(p_eff, numbers.Real) or math.isnan(p_eff) or p_eff < 1:
        raise ValueError(f"P_eff = {p_eff!r}: a declared count is a number >= 1 (or math.inf)")
    if not isinstance(law, str) or not law.strip():
        raise ValueError("declared P_eff needs the law it was derived under")
    p_eff = float(p_eff)
    return EffectivePositions(0.0 if p_eff == math.inf else 1 / p_eff,
                              (Stated("declared positions law", f"P_eff = {p_eff} as declared: {law}; every output "
                                      "row moving; P_eff <= the read's uses per step "
                                      + ("established by the law, checked" if bounded else "not checked")), SIGN_LAW),
                              bounded=bounded)


def from_kernels(gram, cotangents) -> EffectivePositions:
    """1/P_eff = mean_i d_i'S^2 d_i / (tr S d_i'S d_i) over the moving rows (d'Sd > 0) of declared init kernels: input
    Gram ``gram`` (T x T, x x^T / n), cotangent rows ``cotangents`` (T x m)."""
    s, lam, _ = _psd(gram, "gram")
    t_uses = s.shape[0]
    d = np.asarray(cotangents, dtype=float)
    d = d[:, None] if d.ndim == 1 else d
    if d.ndim != 2 or d.shape[0] != t_uses or not d.size or not np.isfinite(d).all():
        raise ValueError(f"cotangents {d.shape} must be finite and T x m, T = {t_uses} the gram's")
    sd = s @ d
    w = (d * sd).sum(0)
    # still: d'Sd within its rounding (S's entries, two length-T sums), <= (2T^2 + T) eps lambda_max |d|^2 as
    # |d|'|S||d| <= T lambda_max |d|^2
    keep = w > 3 * t_uses ** 2 * np.finfo(float).eps * lam[-1] * (d * d).sum(0)
    if not keep.any():
        raise ValueError("no cotangent row has d'Sd > 0: no row moves")
    text = (f"1/P_eff read from declared init kernels: T = {t_uses} uses, {int(keep.sum())} of {keep.size} "
            "cotangent rows moving (d'Sd above its rounding), mean_i d_i'S^2 d_i / (tr S d_i'S d_i) over them")
    return EffectivePositions(float(((sd[:, keep] ** 2).sum(0) / w[keep]).mean() / np.trace(s)),
                              (Stated("init kernels", text), SIGN_LAW), moving=float(keep.mean()))


def _laplace(evaluate, head: float, scale: float) -> tuple[float, float]:
    """I = int_0^inf a(t) dt for a completely monotone a, trapezoid in y = log(scale t), and an error estimate: the
    dropped head (e^LEFT ``head`` / scale, ``head`` = a(0)), the tail bound ``evaluate`` returns at the last node and
    |I_h - I_2h| (an estimate). ``evaluate(t)`` -> (a(t), bound on int_t^inf a), vectorized."""
    values, start = [], LEFT
    while True:
        t = np.exp(start + STEP * np.arange(CHUNK)) / scale
        a, tail = evaluate(t)
        values.append(a * t)
        start += STEP * CHUNK
        f = np.concatenate(values)
        total = STEP * f.sum()
        if tail[-1] <= TAIL * total or start + STEP * (CHUNK - 1) > RIGHT:
            break
    return total, abs(total - 2 * STEP * f[::2].sum()) + math.exp(LEFT) * head / scale + tail[-1]


def gaussian(gram, cotangent_covariance=None) -> EffectivePositions:
    """P300 (9): 1/P_eff = (1/tr S) int_0^inf tr[J (I + 2tL)^-1] det(I + 2tL)^-1/2 dt, L = Gamma^1/2 S Gamma^1/2,
    J = Gamma^1/2 S^2 Gamma^1/2, for fixed Gaussian input covariance S across uses and cotangent covariance Gamma
    (None: identity). Both are scaled to unit largest entry (1/P_eff is scale-invariant) and their eigenvalues within
    rounding read as zero. Gamma proportional to I bounds P_eff by T (the bracket [1/T, 1], which clips the estimate's
    span): d'S^2d/d'Sd >= d'Sd/d'd, whose mean is tr S/T."""
    s, s_eig, _ = _psd(gram, "gram")
    t_uses = s.shape[0]
    if cotangent_covariance is None:
        isotropic, root = True, np.eye(t_uses)
    else:
        gamma, g_eig, g_vec = _psd(cotangent_covariance, "cotangent covariance", t_uses)
        isotropic = np.array_equal(gamma, np.eye(t_uses))
        root = np.eye(t_uses) if isotropic else (g_vec * np.sqrt(g_eig)) @ g_vec.T
    lam, u = np.linalg.eigh(root @ s @ root)
    lam = np.where(lam > _rounding(lam), lam, 0.0)
    if lam[-1] <= 0:
        raise ValueError("Gamma^1/2 S Gamma^1/2 = 0: the summed gradient has no variance")
    # J vanishes on L's null space (L u = 0 gives S Gamma^1/2 u = 0): its rounding there would never decay
    j = np.where(lam > 0, np.einsum("ik,ij,jk->k", u, root @ s @ s @ root, u), 0.0)

    def evaluate(t):
        q = 1 + 2 * t[:, None] * lam
        base = np.exp(-0.5 * np.log(q).sum(1))
        return (j / q).sum(1) * base, s_eig[-1] * base     # tail: d'S^2d <= lambda_max(S) d'Sd
    integral, error = _laplace(evaluate, float(j.sum()), float(lam.sum()))
    trace = float(np.trace(s))
    cotangents = "isotropic" if cotangent_covariance is None else "declared"
    law = Stated("Gaussian uses", f"inputs N(0, S) across T = {t_uses} uses with {cotangents} Gaussian cotangents; "
                 f"1/P_eff by P300 (9)'s Laplace quadrature, eigenvalues within rounding read as zero, estimated error "
                 f"{error / trace:.2g} (tail bounds plus a trapezoid estimate); every output row moving (d'Sd > 0 "
                 "almost surely, L != 0)" + ("; P_eff <= T (Gamma proportional to I)" if isotropic else ""))
    return EffectivePositions(float(integral / trace), (law, SIGN_LAW), float(error / trace),
                              (1 / t_uses, 1.0) if isotropic else None, bounded=isotropic)


def _rounding(eig: np.ndarray) -> float:
    """Eigenvalues at or below it are rounding: eigh's backward error is a small multiple of T eps lambda_max."""
    return 4 * len(eig) * np.finfo(float).eps * max(eig[-1], 0.0)


def _psd(m, name: str, size: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``m`` scaled to unit largest entry and symmetrised, its eigenvalues (within rounding: zero) and vectors."""
    m = np.asarray(m, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not m.size or not np.isfinite(m).all():
        raise ValueError(f"{name} {m.shape} must be a finite nonempty square matrix")
    if size is not None and m.shape[0] != size:
        raise ValueError(f"{name} is {m.shape[0]} x {m.shape[0]}, not T x T, T = {size} the gram's")
    top = np.abs(m).max()
    if top == 0:
        raise ValueError(f"{name} is zero")
    m = m / top
    if not np.allclose(m, m.T):
        raise ValueError(f"{name} is not symmetric")
    m = (m + m.T) / 2
    lam, u = np.linalg.eigh(m)
    floor = _rounding(lam)
    if lam[0] < -floor:
        raise ValueError(f"{name} is not positive semidefinite (eigenvalue {lam[0]:.3g} of largest {lam[-1]:.3g})")
    return m, np.where(lam > floor, lam, 0.0), u


def _count(x, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, numbers.Integral) or x < 1:
        raise ValueError(f"{name} = {x!r} must be a positive int")
    return int(x)


def collisions(batch: int, seq_len: int, tokens: Sequence[float] | None = None, *,
               vocab: int | None = None) -> EffectivePositions:
    """P_eff of a read whose input at each use is a function of that use's token id alone, for i.i.d. ids of unigram law
    ``tokens`` (None: uniform over ``vocab``) at T = batch x seq_len uses with independent equal-variance Gaussian
    cotangents; scoped to reads where that holds by structure (`IdScope`), it establishes P_eff <= T.

    Given occupancy counts c_v, 1/P_eff = (1/T)(1 + E sum_v c_v (c_v - 1) Z_v^2 / Q), Q = sum c_v Z_v^2. Exact: the
    Laplace integral of the multinomial expectation, T! [x^T] prod_v sum_k phi_t(k) (p_v x)^k / k!, by nonnegative
    power-series products. Bracket: upper the trace ratio 1/T + (1 - 1/T) sum p^2 (P300 #8), lower Jensen over the other
    ids' energy, E[Z_v^2/Q] >= E[Z^2 / (c_v Z^2 + T - c_v)]. Above EXACT_BUDGET, the bracket's midpoint
    (``approximate``)."""
    batch, seq_len = _count(batch, "batch"), _count(seq_len, "seq_len")
    total = batch * seq_len
    if (tokens is None) == (vocab is None):
        raise ValueError("give exactly one of tokens (a unigram law) and vocab (uniform ids)")
    if tokens is None:
        vocab = _count(vocab, "vocab")
        probs, counts = np.array([1 / vocab]), np.array([vocab])
        law = f"token ids uniform over {vocab}"
    else:
        p = np.asarray(tokens, dtype=float)
        if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any() or abs(math.fsum(p) - 1) > 1e-9:
            raise ValueError("tokens must be a probability vector (finite, nonnegative, summing to 1)")
        probs, counts = np.unique(p[p > 0] / math.fsum(p), return_counts=True)
        law = f"token ids of a given unigram law over {p.size} ids"
    collision = float(counts @ probs ** 2)
    law += f" (collision probability {collision:.6g}), T = {batch} x {seq_len} = {total} uses"
    upper = (1 + (total - 1) * collision) / total
    lower = (1 + _jensen(total, probs, counts)) / total
    cost = 3 * CHUNK * (total + 1) ** 2 * sum(2 * int(m).bit_length() for m in counts)
    if total == 1:
        inverse, error, method = 1.0, 0.0, "one use: 1/P_eff = 1 exactly"
    elif cost <= EXACT_BUDGET:
        integral, error = _laplace(lambda t: _collision_terms(t, total, probs, counts),
                                   total * (total - 1) * collision, total)
        inverse, error = (1 + integral) / total, error / total
        method = (f"exact: Laplace integral of the multinomial expectation, estimated error {error:.2g} on 1/P_eff "
                  "(tail bounds plus a trapezoid estimate)")
    else:
        inverse, error = (lower + upper) / 2, (upper - lower) / 2
        method = (f"approximation: the bracket's midpoint, |error| <= {error:.2g} on 1/P_eff "
                  f"(exact evaluation exceeds its budget at T = {total})")
    stated = (COLLISION_READ, Stated("token law", law), INDEPENDENT_TOKENS, SIGN_LAW,
              Stated("collision P_eff method", f"{method}; certified bracket [{lower:.8g}, {upper:.8g}] on 1/P_eff: "
                     "upper the isotropic trace ratio, lower Jensen over the other ids' energy"))
    return EffectivePositions(float(inverse), stated, float(error), (lower, upper), total > 1 and cost > EXACT_BUDGET,
                              IdScope(vocab or p.size, total), bounded=True)


def _psi(beta: np.ndarray) -> np.ndarray:
    """E[Z^2 / (Z^2 + beta)]: closed form by erfcx, or for beta >= 200 its alternating series cut after a negative
    term (a lower bound: (1 + 2u)^-3/2 is completely monotone), whose remainder is below rounding there."""
    small = beta < 200
    out = np.empty_like(beta)
    b = beta[small]
    out[small] = 1 - np.sqrt(np.pi * b / 2) * erfcx(np.sqrt(b / 2))
    b = beta[~small]
    term, acc = 1 / b, np.zeros_like(b)
    for j in range(16):
        acc += term
        term = -term * (2 * j + 3) / b
    out[~small] = acc
    return out


def _jensen(total: int, probs: np.ndarray, counts: np.ndarray) -> float:
    """Lower bound on E sum_v c_v (c_v - 1) Z_v^2 / Q: sum_v sum_k Binom(k; T, p_v) k (k - 1) E[Z^2/(k Z^2 + T - k)],
    over a window of k (dropped terms are positive)."""
    mean = total * probs
    width = WINDOW * np.sqrt(mean) + WINDOW
    low = np.maximum(2, np.floor(mean - width)).astype(np.int64)
    sizes = np.maximum(np.minimum(total, np.ceil(mean + width)).astype(np.int64) - low + 1, 0)
    group = np.repeat(np.arange(len(probs)), sizes)
    k = (low[group] + np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)).astype(float)
    p = probs[group]
    log_pmf = gammaln(total + 1) - gammaln(k + 1) - gammaln(total - k + 1) + xlogy(k, p) + xlog1py(total - k, -p)
    return float((counts[group] * np.exp(log_pmf) * (k - 1) * _psi((total - k) / k)).sum())


def _collision_terms(t: np.ndarray, total: int, probs: np.ndarray, counts: np.ndarray):
    """(a(t), (T - 1) B(t)) per node: a = E sum_v c_v (c_v - 1) (1 + 2t c_v)^-1 prod_w (1 + 2t c_w)^-1/2 and
    B = E prod_w (1 + 2t c_w)^-1/2 over the multinomial counts, each the x^T coefficient of a product of per-id series
    (Poisson(T p) weights, divided by Pois(T; T)), carried as dual numbers (B, a) so the marked id needs no
    prefix/suffix products. (T - 1) B(t) bounds int_t^inf a: sum c(c-1)Z^2 <= (T - 1) Q."""
    k = np.arange(total + 1, dtype=float)
    g = (1 + 2 * t[:, None] * k) ** -0.5
    f = k * (k - 1) / (1 + 2 * t[:, None] * k)
    prod = None
    for p, m in zip(probs, counts):
        b = g * np.exp(xlogy(k, total * p) - total * p - gammaln(k + 1))
        factor = _dual_power((b, f * b), int(m))
        prod = factor if prod is None else _dual_mul(prod, factor)
    norm = math.exp(total * math.log(total) - total - gammaln(total + 1))
    return prod[1][:, total] / norm, (total - 1) * prod[0][:, total] / norm


def _convolve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise power-series product truncated to x's length: sums of nonnegative terms, so relative accuracy holds."""
    n = x.shape[1]
    windows = sliding_window_view(np.concatenate([np.zeros((len(y), n - 1)), y], axis=1), n, axis=1)[:, ::-1]
    return np.einsum("ri,ril->rl", x, windows)


def _dual_mul(x, y):
    return _convolve(x[0], y[0]), _convolve(x[1], y[0]) + _convolve(x[0], y[1])


def _dual_power(x, m: int):
    result = None
    while m:
        if m & 1:
            result = x if result is None else _dual_mul(result, x)
        m >>= 1
        if m:
            x = _dual_mul(x, x)
    return result
