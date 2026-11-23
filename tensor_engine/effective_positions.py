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
from scipy.special import bdtr, bdtrc, erfcx, gammaln, roots_genlaguerre, xlog1py, xlogy

from .assumptions import INDEPENDENT_TOKENS, DataLaw, Stated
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
EXACT_BUDGET = 1e10     # multiply-adds of the exact sum (one pass of CHUNK nodes per draw of the shared mean) above
#                         which only the bracket is used
WINDOW = 12.0           # binomial window (in sd, plus as many counts) of the lower bound; dropped terms only lower it
ORDER = 6               # Gauss-Laguerre nodes of the lower bound (any order is a lower bound)
SPAN = 6.0              # binomial window of the upper bound's counts; the probability outside it is added
START = -16.0           # first node of the upper bound's quadrature
LIGHT = 1e-3            # the share of the uses, and of E sum c^2, up to which the upper bound reads an id by two
#                         moments
FAR = 9.0               # largest shared-mean draw |g| of the trapezoid rule over it

SIGN_LAW = Stated(
    "Gaussian sign response",
    "P_eff is the count of P300 (8) for a sign or eps -> 0 first-step Adam update: conditionally Gaussian input "
    "coordinates, independent across coordinates, cotangents independent of the inputs, the tested use uniform over "
    "the batch's uses; A^2 = n<s>(1 + (2/pi)(n - 1)/P_eff)")
_SCOPE = ("applied only where its scope holds by structure: the read's input a position-wise, coordinate-carrying "
          "odd map of its use's row of a fresh i.i.d. Gaussian table, at this id count and T (`IdScope`); stated: "
          "cotangents equal-variance Gaussians across uses, independent but for a mean every use shares where one is "
          "stated. The collision expectation is exact under the id law")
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
MODULATED_READ = Stated(
    "token-collision read (modulated cotangent)",
    "an op between this read's output and the loss is not affine in it at a fixed parameter, or reads other positions "
    "(`Primitive.affine`, `PositionMap.rows`: an activation, a gate or product, a norm, attention), so its cotangent "
    "carries a factor that varies with the use and its rows are not the equal-variance Gaussians (with their shared "
    "mean) the law reads: an approximation, its error not derived")
TARGET_MEAN = Stated(
    "target-law cotangent mean",
    "rho = sum_k (q_k - 1/K)^2 / (1 - 1/K) for targets of law q over K classes: each row's cotangent a fresh Gaussian "
    "combination (a Gaussian readout's column) of the cross-entropy logit gradient, prediction - onehot(target), the "
    "init prediction uniform, targets i.i.d. from q independent of the ids (`DataLaw`). An approximation where "
    "targets repeat: a row's noise variance is read at its mean (its relative spread is about sqrt(2 sum q^2)) and "
    "an id's summed cotangent as Gaussian (a repeated target repeats its readout entry); its error is not derived")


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
    bounds (up to rounding; a shared-mean collision law's upper one holds its quadrature's estimated error);
    ``approximate``: ``inverse`` is the bracket's midpoint; ``scope``: what the law asks of a read (None: nothing);
    ``bounded``: the law establishes P_eff <= the read's uses per step; ``moving``: the share of output rows with
    d'Sd > 0 (the others' step is zero); ``law``: its name (its source's)."""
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
        read's Gaussian-coordinate premise for that read's case (`_copied`) and, where its cotangent is modulated
        (`_modulated`), that approximation; other laws' are the same at every read."""
        if self.scope is None:
            return self
        lookup, why = _lookup(op, zero_params(graph, init))
        if why is not None:
            raise ValueError(f"{op.output.name}: the collision P_eff does not cover it: {why}")
        premise = (COPIED_READ if _copied(op, lookup) else LIMIT_READ,) + (MODULATED_READ,) * _modulated(graph, op)
        return replace(self, stated=tuple(x for s in self.stated for x in (premise if s == COLLISION_READ else (s,))))


def _modulated(graph, op) -> bool:
    """Whether an op between the read ``op``'s output and the loss is not affine in its inputs at a fixed parameter
    (`Primitive.affine`) or not position-wise: the read's cotangent at a use is then not a fixed linear image of that
    use's loss gradient."""
    readers: dict[int, list] = {}
    for reader in graph.ops:
        for t in reader.inputs:
            readers.setdefault(id(t), []).append(reader)
    pending, seen = [op.output], set()
    while pending:
        for reader in readers.get(id(pending.pop()), ()):
            if not of(reader).affine or of(reader).position_map(reader).rows != 1:
                return True
            if id(reader) not in seen:
                seen.add(id(reader))
                pending.append(reader.output)
    return False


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


def _laplace(evaluate, head: float, scale: float, left: float = LEFT, chunk: int = CHUNK) -> tuple[float, float]:
    """I = int_0^inf a(t) dt for a completely monotone a, trapezoid in y = log(scale t) from ``left`` on, ``chunk``
    nodes a pass, and an error estimate: the dropped head (at most e^left ``head`` / scale, ``head`` >= a), the tail
    bound ``evaluate`` returns at the last node and |I_h - I_2h| (an estimate). ``evaluate(t)`` -> (a(t), bound on
    int_t^inf a), vectorized."""
    values, start = [], left
    while True:
        t = np.exp(start + STEP * np.arange(chunk)) / scale
        a, tail = evaluate(t)
        values.append(a * t)
        start += STEP * chunk
        f = np.concatenate(values)
        total = STEP * f.sum()
        if tail[-1] <= TAIL * total or start + STEP * (chunk - 1) > RIGHT:
            break
    return total, abs(total - 2 * STEP * f[::2].sum()) + math.exp(left) * head / scale + tail[-1]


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


def collisions(batch: int, seq_len: int, tokens: Sequence[float] | None = None, *, vocab: int | None = None,
               targets: Sequence[float] | None = None, shared: float | None = None) -> EffectivePositions:
    """P_eff of a read whose input at each use is a function of that use's token id alone, for i.i.d. ids of unigram law
    ``tokens`` (None: uniform over ``vocab``) at T = batch x seq_len uses. A row's cotangents are equal-variance
    Gaussians, independent across uses but for a mean every use shares, of variance share rho: ``shared`` (declared),
    or derived from the ``targets``' law (`TARGET_MEAN`); neither: 0, independent cotangents. Scoped to reads where
    the input premise holds by structure (`IdScope`); it establishes P_eff <= T.

    Distinct ids' inputs are orthogonal, so S's eigenvalues are the occupancy counts c_v and 1/P_eff =
    (1/T) E sum_v c_v D_v^2 / Q, Q = sum_v D_v^2, D_v the cotangent summed over id v's uses: given the counts and the
    mean's draw g ~ N(0, 1), D_v ~ N(sqrt(rho) g c_v, (1 - rho) c_v), independent across ids. So 1/P_eff =
    (1/T)(1 + E N/Q), N = sum_v (c_v - 1) D_v^2: the collision count at rho = 0, the size-biased
    E[sum c^3 / sum c^2] / T at rho = 1, 1 at T = 1. The mean's energy grows like c^2 against the noise's c, so as T
    grows at rho > 0 P_eff leaves the collision count for the size-biased one, sum p^2 / sum p^3 (below 1 / sum p^2
    unless the ids are uniform): it rises with the batch while collisions are few, then falls, neither proportional to
    the batch nor fixed in it.

    Exact: 1/Q = int_0^inf e^-tQ dt and E e^(-t D_v^2) = phi(c_v) = (1 + 2atc)^-1/2 exp(-b t c^2 / (1 + 2atc)), a =
    1 - rho, b = rho g^2, so E N/Q = E_g int_0^inf T! [x^T] sum_v f_v prod_(w != v) phi_w dt, by nonnegative
    power-series products over the counts (`_collision_terms`) and a trapezoid rule over g (`_mean_draws`). Bracket:
    lower Jensen over the other ids' energy given g (`_jensen`); upper the trace ratio 1/T + (1 - 1/T) sum p^2 at rho =
    0 (P300 #8), else negative association of the counts (`_associated`; with a shared mean the ratio of expectations
    is not proved a bound). Above EXACT_BUDGET, the bracket's midpoint (``approximate``)."""
    batch, seq_len = _count(batch, "batch"), _count(seq_len, "seq_len")
    total = batch * seq_len
    if (tokens is None) == (vocab is None):
        raise ValueError("give exactly one of tokens (a unigram law) and vocab (uniform ids)")
    if tokens is None:
        vocab = _count(vocab, "vocab")
        probs, counts = np.array([1 / vocab]), np.array([vocab])
        law = f"token ids uniform over {vocab}"
    else:
        p = _law(tokens, "tokens")
        probs, counts = np.unique(p[p > 0] / math.fsum(p), return_counts=True)
        law = f"token ids of a given unigram law over {p.size} ids"
    rho, mean = _shared(targets, shared)
    collision = float(counts @ probs ** 2)
    law += f" (collision probability {collision:.6g}), T = {batch} x {seq_len} = {total} uses"
    pairs = total * (total - 1) * collision
    triples = total * (total - 1) * (total - 2) * float(counts @ probs ** 3)
    lower = (1 + _jensen(total, probs, counts, rho)) / total
    draws, weights = _mean_draws(rho, math.sqrt(1 + rho * (total + pairs) / ((1 - rho) * total)) if rho < 1 else 1.0)
    upper = (1 + ((total - 1) * collision if rho == 0 else
                  min(_associated(total, probs, counts, rho, draws, weights), total - 1))) / total
    cost = 3 * CHUNK * len(draws) * (total + 1) ** 2 * sum(2 * int(m).bit_length() for m in counts)
    if total == 1:
        inverse, error, method = 1.0, 0.0, "one use: 1/P_eff = 1 exactly"
    elif cost <= EXACT_BUDGET:
        integral, error = _averaged(weights, [
            _laplace(lambda t, b=b: _collision_terms(t, total, probs, counts, 1 - rho, b),
                     (1 - rho) * pairs + b * (triples + 2 * pairs), (1 - rho) * total + b * (total + pairs))
            for b in draws])
        inverse, error = (1 + integral) / total, error / total
        method = (f"exact: Laplace integral of the multinomial expectation, estimated error {error:.2g} on 1/P_eff "
                  "(tail bounds plus trapezoid estimates)")
    else:
        inverse, error = (lower + upper) / 2, (upper - lower) / 2
        method = (f"approximation: the bracket's midpoint, |error| <= {error:.2g} on 1/P_eff "
                  f"(exact evaluation exceeds its budget at T = {total})")
    above = ("the isotropic trace ratio" if rho == 0 else
             "negative association of the counts, with its quadrature's estimated error")
    stated = (COLLISION_READ, Stated("token law", law), *mean, INDEPENDENT_TOKENS, SIGN_LAW,
              Stated("collision P_eff method", f"{method}; certified bracket [{lower:.8g}, {upper:.8g}] on 1/P_eff: "
                     f"upper {above}, lower Jensen over the other ids' energy"))
    return EffectivePositions(float(inverse), stated, float(error), (lower, upper), total > 1 and cost > EXACT_BUDGET,
                              IdScope(vocab or p.size, total), bounded=True)


def from_data(data: DataLaw, batch: int, seq_len: int, *, vocab: int | None = None) -> EffectivePositions:
    """`collisions` at a declared `DataLaw`: its tokens' law (None: uniform over ``vocab``) and its targets' (None:
    uniform, no shared mean), stating the data law beside the read."""
    p = collisions(batch, seq_len, data.tokens, vocab=vocab, targets=data.targets)
    return replace(p, stated=(p.stated[0], data.statements()[0], *p.stated[1:]))


def _law(law, name: str) -> np.ndarray:
    p = np.asarray(law, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any() or abs(math.fsum(p) - 1) > 1e-9:
        raise ValueError(f"{name} must be a probability vector (finite, nonnegative, summing to 1)")
    return p


def _shared(targets, shared) -> tuple[float, tuple[Stated, ...]]:
    """(rho, what states it): the variance share of the cotangents' shared mean, declared (``shared``) or of the
    ``targets``' law q over K classes. There a row's cotangent at a use is a_y = sum_k w_k (1/K - [k = y]), y its
    target, w i.i.d. N(0, 1): variance 1 - 1/K at every use, and the mean over y ~ q, sum_k w_k (1/K - q_k), has
    variance sum q^2 - 1/K (0 for uniform targets)."""
    if targets is not None and shared is not None:
        raise ValueError("give at most one of targets (their law) and shared (a declared mean share)")
    if shared is not None:
        if isinstance(shared, bool) or not isinstance(shared, numbers.Real) or not 0 <= shared <= 1:
            raise ValueError(f"shared = {shared!r}: the shared mean's variance share is a number in [0, 1]")
        rho, source = float(shared), ("as declared",)
    elif targets is not None:
        q = _law(targets, "targets")
        if q.size < 2:
            raise ValueError("targets over one class carry no cross-entropy gradient")
        rho = min(float(((q - 1 / q.size) ** 2).sum()) / (1 - 1 / q.size), 1.0)     # exactly 0 for uniform targets
        source = (f"of the targets' law over {q.size} classes (collision probability {float(q @ q):.6g})",
                  TARGET_MEAN)
    else:
        return 0.0, ()
    text = f"a row's cotangents share a mean of variance share rho = {rho:.6g} across its uses, {source[0]}"
    return rho, (Stated("shared cotangent mean", text), *source[1:])


def _mean_draws(rho: float, spread: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes b = rho g^2 and weights of E_g h(rho g^2), g ~ N(0, 1): one where h does not read g (rho = 0; rho = 1,
    where g scales every D_v), else the trapezoid rule in y at step STEP / 2, g = sinh(y) / spread (even in y: half a
    weight at 0), ``spread`` the scale 1/g below which the mean's energy is under the noise's."""
    if rho in (0, 1):
        return np.array([rho]), np.ones(1)
    g = np.sinh(STEP / 2 * np.arange(math.ceil(2 * math.asinh(FAR * spread) / STEP) + 1)) / spread
    weights = STEP / 2 * np.sqrt(g * g + spread ** -2) * math.sqrt(2 / math.pi) * np.exp(-g * g / 2)
    weights[0] /= 2
    return rho * g * g, weights


def _averaged(weights: np.ndarray, found: list) -> tuple[float, float]:
    """The mean over `_mean_draws` of (value, error estimate) pairs and its error estimate: theirs plus the rule's,
    |I_h - I_2h|."""
    values, errors = np.array(found).T
    total = float(weights @ values)
    rule = abs(total - 2 * float(weights[::2] @ values[::2])) if len(weights) > 1 else 0.0
    return total, float(weights @ errors) + rule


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


def _chi(beta: np.ndarray) -> np.ndarray:
    """E[Z^2 / (Z^2 + beta)^2] = -psi'(beta) for beta > 0, as `_psi`: closed form, or from 200 on its cut series."""
    small = beta < 200
    out = np.empty_like(beta)
    x = np.sqrt(beta[small] / 2)
    out[small] = (math.sqrt(math.pi) * (1 + 2 * x * x) * erfcx(x) - 2 * x) / (4 * x)
    b = beta[~small]
    term, acc = b ** -2.0, np.zeros_like(b)
    for j in range(16):
        acc += term
        term = -term * (j + 2) * (2 * j + 3) / ((j + 1) * b)
    out[~small] = acc
    return out


def _windows(total: int, probs: np.ndarray, width: float, low: int):
    """Per id of law ``probs`` the counts within ``width`` sd (plus as many counts) of its Binomial(total, p) mean,
    from ``low`` up: (each count's id, the counts, their probabilities, each id's first index, lowest and highest
    count)."""
    mean = total * probs
    reach = width * np.sqrt(mean * (1 - probs)) + width
    first = np.maximum(low, np.floor(mean - reach)).astype(np.int64)
    last = np.minimum(total, np.ceil(mean + reach)).astype(np.int64)
    sizes = np.maximum(last - first + 1, 0)
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(probs)), sizes)
    k = (first[group] + np.arange(sizes.sum()) - starts[group]).astype(float)
    p = probs[group]
    log_pmf = gammaln(total + 1) - gammaln(k + 1) - gammaln(total - k + 1) + xlogy(k, p) + xlog1py(total - k, -p)
    return group, k, np.exp(log_pmf), starts, first, last


def _jensen(total: int, probs: np.ndarray, counts: np.ndarray, rho: float) -> float:
    """Lower bound on E N/Q. Given c_v = k, D_v and g, Jensen over the other ids' counts and noise replaces their
    energy Y by its mean a (T - k) + b S, S = E[sum_(w != v) c_w^2 | c_v = k] (1/(x + y) is convex in y). The rest is
    a ratio of quadratic forms of (Z_v, g): E D^2 / (D^2 + a (T - k) + rho g^2 S) = int_0^inf e^(-s a (T - k))
    (c0 + c1 s) ((1 + 2 s l1)(1 + 2 s l2))^-3/2 ds, c0 = a k + rho k^2, c1 = 2 l1 l2, l1 + l2 = c0 + rho S,
    l1 l2 = a rho k S. With (1 + 2 s l2)^-3/2 = E e^(-s l2 X), X ~ chi^2_3, it is E_X of closed forms in `_psi` and
    `_chi`, completely monotone in X: its Gauss-Laguerre rule (one node where l2 = 0) is a lower bound, as is the sum
    over a window of k (dropped terms are positive)."""
    group, k, pmf, *_ = _windows(total, probs, WINDOW, 2)
    p = probs[group]
    rest = total - k
    others = np.divide(float(counts @ probs ** 2) - p * p, (1 - p) ** 2, out=np.zeros_like(p), where=p < 1)
    energy = rest + rest * (rest - 1) * others
    c0 = (1 - rho) * k + rho * k * k
    trace, det = c0 + rho * energy, (1 - rho) * rho * k * energy
    l1 = (trace + np.sqrt(np.maximum(trace * trace - 4 * det, 0))) / 2
    l2 = det / l1
    nodes, weights = (np.zeros(1), np.ones(1)) if rho in (0, 1) else roots_genlaguerre(ORDER, 0.5)
    ratio = np.zeros_like(k)
    mixed = l2 > 0
    for x, w in zip(2 * nodes, weights / weights.sum()):
        beta = ((1 - rho) * rest + l2 * x) / l1
        ratio += w * c0 * _psi(beta) / l1
        ratio[mixed] += w * 2 * l2[mixed] * _chi(beta[mixed]) / l1[mixed]
    return float((counts[group] * pmf * (k - 1) * ratio).sum())


def _moments(n: float, p: np.ndarray) -> tuple[np.ndarray, ...]:
    """E c, E c^2, E c^3, E c^4 of c ~ Binomial(n, p)."""
    one, two, three, four = n * p, n * (n - 1) * p ** 2, n * (n - 1) * (n - 2) * p ** 3, \
        n * (n - 1) * (n - 2) * (n - 3) * p ** 4
    return one, one + two, one + 3 * two + three, one + 7 * two + 6 * three + four


def _associated(total: int, probs: np.ndarray, counts: np.ndarray, rho: float, draws: np.ndarray,
                weights: np.ndarray) -> float:
    """Upper bound on E N/Q, with its quadrature's estimated error: E N/Q = E_g int_0^inf sum_v E[(c_v - 1) D_v^2
    e^(-t D_v^2) prod_(w != v) phi(c_w)] dt.

    Given c_v = k the other counts are multinomial, hence negatively associated, and phi decreases in c: the
    expectation of the product is at most the product of the expectations (Joag-Dev and Proschan), each over
    Binomial(T - k, p_w / (1 - p_v)), which for every k up to v's window top K_v dominates Binomial(n, q_w), n =
    T - max K, (1 - q_w)^n = (1 - p_w)^M, M = min_v (T - K_v) / (1 - p_v) (Klenke and Mattner: Bin(n1, p1) <= Bin(n2,
    p2) in the usual order iff n1 <= n2 and (1 - p1)^n1 >= (1 - p2)^n2). Ids holding over LIGHT of the uses or of
    E sum c^2 are summed over a window of counts (the probability outside it added); a lighter one's energy Y = D^2
    enters by its two moments, E e^-tY <= 1 - (m^2/q)(1 - e^(-t q/m)) (among Y >= 0 of mean m and second moment q the
    law on {0, q/m} is extremal), and is marked by E[(c - 1) D^2], its own damping dropped. A marked count outside its
    window is bounded by (c_v - 1) D_v^2 / Q <= c_v - 1, the integral past the last node by (T - 1) E e^-tQ."""
    mean = total * probs
    tops = np.minimum(total, np.ceil(mean + (SPAN * np.sqrt(mean * (1 - probs)) + SPAN)))     # `_windows`' last counts
    n = total - int(tops.max())
    if n < 1 or probs[-1] == 1:
        return float(total - 1)
    q = -np.expm1(((total - tops) / (1 - probs)).min() / n * np.log1p(-probs))
    below = _moments(n, q)
    light = (q <= LIGHT) & (below[1] <= LIGHT * float(counts @ below[1]))
    c_light, c_heavy = counts[light], counts[~light]
    one, two, three, four = (m[light] for m in below)
    own = _moments(total, probs)
    marked_one, marked_two, marked_three = (m[light] for m in own[:3])
    outside = float(counts @ (mean * bdtrc(np.maximum(tops - 1, 0), total - 1, probs)))
    group, k, pmf, starts, first, _ = _windows(total, probs[~light], SPAN, 2)
    outside += float(c_heavy @ ((first - 2) * bdtr(first - 1, total, probs[~light])))
    _, k0, pmf0, starts0, *_ = _windows(n, q[~light], SPAN, 0)
    missed = np.maximum(1 - np.add.reduceat(pmf0, starts0), 0) + np.finfo(float).tiny if c_heavy.size else None
    a = 1 - rho

    def given(b: float) -> tuple[float, float]:
        m = a * one + b * two
        m2 = 3 * a * a * two + 6 * a * b * three + b * b * four
        share, rate = m * m / m2, m2 / m
        weight = c_light * (a * (marked_two - marked_one) + b * (marked_three - marked_two))

        def evaluate(t):
            t = t[:, None]
            lost = share * -np.expm1(-t * rate)
            log_all, value = -(lost @ c_light), 0.0
            if c_heavy.size:
                with np.errstate(over="ignore"):
                    damp, damp0 = 1 + 2 * a * t * k, 1 + 2 * a * t * k0
                    phi = damp ** -0.5 * np.exp(-b * t * k * k / damp)
                    kept = np.log(np.add.reduceat(pmf0 * damp0 ** -0.5 * np.exp(-b * t * k0 * k0 / damp0), starts0, 1)
                                  + missed)
                    marked = np.add.reduceat(pmf * (k - 1) * (a * k / damp + b * (k / damp) ** 2) * phi, starts, 1)
                log_all = log_all + kept @ c_heavy
                value = (marked * np.exp(log_all[:, None] - kept)) @ c_heavy
            return value + np.exp(log_all[:, None] + lost) @ weight, (total - 1) * np.exp(log_all)
        head = a * float(counts @ (own[1] - own[0])) + b * float(counts @ (own[2] - own[1]))
        return _laplace(evaluate, head, a * total + b * float(counts @ own[1]), START, CHUNK // 4)
    value, error = _averaged(weights, [given(b) for b in draws])
    return value + error + outside


def _collision_terms(t: np.ndarray, total: int, probs: np.ndarray, counts: np.ndarray, a: float, b: float):
    """(E N e^-tQ, (T - 1) E e^-tQ) per node at noise share ``a`` and mean energy ``b`` = rho g^2: with phi(k) =
    (1 + 2atk)^-1/2 exp(-b t k^2 / (1 + 2atk)) and f(k) = (k - 1)(a k / (1 + 2atk) + b k^2 / (1 + 2atk)^2), E sum_v
    f(c_v) prod_w phi(c_w) and E prod_w phi(c_w) over the multinomial counts, each the x^T coefficient of a product
    of per-id series (Poisson(T p) weights, divided by Pois(T; T)), carried as dual numbers so the marked id needs no
    prefix/suffix products. (T - 1) E e^-tQ bounds the integral of the first past t: N <= (T - 1) Q."""
    k = np.arange(total + 1, dtype=float)
    damp = 1 + 2 * a * t[:, None] * k
    g = damp ** -0.5 * np.exp(-b * t[:, None] * k * k / damp)
    f = (k - 1) * (a * k / damp + b * (k / damp) ** 2)
    prod = None
    for p, m in zip(probs, counts):
        weighted = g * np.exp(xlogy(k, total * p) - total * p - gammaln(k + 1))
        factor = _dual_power((weighted, f * weighted), int(m))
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
