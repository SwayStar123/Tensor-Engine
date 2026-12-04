"""P_eff, the effective position count a sign-like first step reads (P300 (8)), as a declared engine input.

A sign (or eps -> 0 first-step Adam) update U = sign(G), G = sum over T uses of d_u x_u^T, on a matrix of fan-in n moves
its in-batch output by A^2 = n <s> (1 + (2/pi)(n - 1)/P_eff), crossover fan h = pi P_eff / 2 - 1, with
1/P_eff = <z^2/w>/<s>: per row d, w = d'Sd, z = (Sd)_q for the uniform in-batch tested use q, so
1/P_eff = E[d'S^2 d / d'S d] / E tr S (S the uses' input covariance). It is an expectation of a ratio, not a ratio of
traces (which is its upper bound when the cotangents are isotropic, P300 #8).
"""
from __future__ import annotations

import dataclasses
import functools
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse
from scipy.special import bdtrc, erfcx, gammaln, xlog1py, xlogy

from .assumptions import BALANCED_EXPOSURE, DISTINCT_TOKENS, INDEPENDENT_TOKENS, DataLaw, Stated
from .errors import DerivationError
from .graph import ONE_HOT, Graph
from .index_maps import position_map
from .primitives import differs_at_init, of
from . import lineage
from .provenance import SHARED, ZERO, init_provenance, position_mean, zero_params
from .exponents import ONE
from .param_geometry import Share
from .primitives.base import PARAM, sign_symmetric_draw, unknown_value

STEP = 0.25             # trapezoid step in y = log(scale t); |I_h - I_2h| over-estimates its error
LEFT = -36.0            # first node: the dropped head is at most e^LEFT a(0) / scale
CHUNK = 192             # nodes evaluated per pass, until the tail bound falls below TAIL of the integral
TAIL = 1e-14
RIGHT = 690.0           # no node past it (t stays finite)
EXACT_BUDGET = 2e9      # multiply-adds of the exact sum (one pass of CHUNK nodes) above which only the bracket is used
WINDOW = 40.0           # binomial window (in sd, plus as many counts) of the lower bound; dropped terms only lower it
MEAN_LEFT, MEAN_RIGHT = -12.0, 2.75     # log-m trapezoid of a shared mean M = sqrt(beta) m; (0, e^MEAN_LEFT) is one
                                        # node's value, the normal density past e^MEAN_RIGHT is below e^-120
TABLE_NODES = 32        # Chebyshev degree (doubled) of the Poissonized sum over a table's ids; its halving estimates
SPREAD = 1 / 8          # relative step of the de-Poissonization's central difference in T
POISSON_WINDOW = 10.0   # Poisson window (in sd, plus as many counts): dropped mass below 1e-20
PAIRS = 128             # (t, m) nodes per pass of the Poissonized evaluation
THREADS = 4             # passes run at once
TINY = 1e-280           # a node whose largest id's factor is below it contributes nothing (the product is below it)
DRAWS = 256             # seeded id-count draws of the successor closure's expectation over the counts
SIGMAS = 4              # its error estimate: this many standard errors of the draws' mean

SIGN_LAW = Stated(
    "Gaussian sign response",
    "P_eff is the count of P300 (8) for a sign or eps -> 0 first-step Adam update: conditionally Gaussian input "
    "coordinates, independent across coordinates, cotangents independent of the inputs, the tested use uniform over "
    "the batch's uses; A^2 = n<s>(1 + (2/pi)(n - 1)/P_eff)")


@dataclass(frozen=True)
class IdScope:
    """What an id law (a collision count or bracket, a distinct-id T) was computed for: a read whose input at each use
    is a coordinate-carrying odd map of that use's row of a fresh Gaussian table (`_lookup`), Gaussian at init
    (`Primitive.law`; at a finite width only through fixed linear scalar maps, `_curved`, else a limit), over ``ids``
    ids, a count fixed along every axis, at ``uses`` uses per step, one id each."""
    ids: int
    uses: int


@dataclass(frozen=True)
class EffectivePositions:
    """1/P_eff (``inverse``, 0: no overlap) under the law ``stated`` (its source first). ``error``: its evaluation
    error (None: not estimated); ``bracket``: certified bounds (a limit's: the limit's); ``certified``: ``inverse`` is
    the law's own value, not an estimate (`span`); ``scope``: what the law asks of a read (`IdScope`; None: nothing);
    ``bounded``: P_eff <= the read's uses per step T; ``moving``: the share of output rows with a nonzero gradient
    (d'Sd > 0); ``conditional``: the law under undeclared premises, reported only (this one decides); ``limit``: the
    value (or bracket) holds only as the read's limit along the ray, certifying no finite-width meeting
    (`finite_width._laws`); ``sphere``: the read's rows are on the sqrt(n)-sphere (`_sphere`), its bracket (0, J]
    the proved end alone, in the sign limit (damping 0) only."""
    inverse: float
    stated: tuple[Stated, ...]
    error: float | None = 0.0
    bracket: tuple[float, float] | None = None
    certified: bool = True
    scope: IdScope | None = None
    bounded: bool = False
    moving: float = 1.0
    conditional: EffectivePositions | None = None
    limit: bool = False
    sphere: bool = False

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
        if self.conditional is not None and self.conditional.conditional is not None:
            raise ValueError("a conditional law is the one under its premises: it has no conditional of its own")
        if self.limit and (self.certified or self.bounded):
            raise ValueError("a limit law certifies no value or bound at a finite width")
        if self.sphere and (self.certified or self.bracket is None or self.bracket[0] != 0 or self.limit):
            raise ValueError("a spherical-row law is a bracket (0, J], its proved end alone, not a value or a limit")

    @property
    def span(self) -> tuple[float, float] | None:
        """The interval 1/P_eff is certified in: the value where certified, else the bracket (None: none, an estimate or
        a width limit deciding nothing)."""
        return None if self.limit else (self.inverse, self.inverse) if self.certified else self.bracket

    @property
    def value(self) -> float:
        return math.inf if self.inverse == 0 else 1 / self.inverse

    def misses(self, graph, op, init: dict) -> str | None:
        """Why the law does not hold for the read ``op`` (`scope`) at init ``init`` (`derive`'s, `provenance.zero_set`),
        or None."""
        zero = zero_params(graph, init)
        lookup, why = _lookup(op, zero)
        on_sphere = self.sphere and lookup is not None and _sphere(op, lookup)
        past = None if on_sphere else _past(_curved(graph, op, init), self.limit)
        if self.scope is None:
            return past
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
                why = f"its lookup reads {ids} ids, not the {self.scope.ids} its id law was computed for"
            elif uses != self.scope.uses:
                why = (f"it is traced at {uses} uses per step, not the T = {self.scope.uses} its id law was "
                       "computed for: trace at, or compute it for, the run's shape")
            elif uses != (read := next((c.base for c in of(lookup).base_counts(lookup, graph)
                                        if c.input == "positions"), None)):
                why = (f"its {uses} uses per step read the {read} ids per step of {lookup.output.name} (a feature axis "
                       "of the lookup broadcast in the read): not one id per use, which its id law reads")
            else:
                why = past
        return why


def _lookup(op, zero: frozenset) -> tuple:
    """(the one-hot lookup the read ``op``'s input is a coordinate-carrying odd map of, None), or (None, why not): every
    op upstream position-wise and deterministic (`PositionMap.rows` 1); from the input back each odd in its one input
    (`Primitive.odd_slots`), carrying its coordinates (`Primitive.carried`), not a stream, not using the read's
    parameter; to a lookup odd in a fresh random table (`differs_at_init`, not in the zero set ``zero``, not
    pretrained, no traced non-normal init). Distinct ids' inputs are then centred and independent across ids; Gaussian
    with independent coordinates only where `_curved` finds no map in between."""
    if len(op.inputs) != 1:
        return None, f"it reads {len(op.inputs)} inputs"
    if mixing := [o.output.name for o in Graph.upstream_ops(op.inputs) if position_map(o).rows != 1]:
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
            if not _fresh(producer, zero):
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


def _fresh(op, zero: frozenset) -> bool:
    """Whether ``op`` reads its parameter's stored entries as a fresh i.i.d. normal draw at init ``zero``: random
    (`differs_at_init`), not in the zero set, not pretrained, no traced non-normal init, no norm ball (the executed
    lookup clips its rows, `Graph.limit_columns`), a parameter view (`frontend.ParameterMap`) only a value-preserving
    permutation of its storage axes (each entry read once)."""
    p, view = op.param, op.attrs.get("parameter_map")
    return (p is not None and p.name not in zero and p.pretrained is None and p.init_law in (None, "normal")
            and p.ball is None and differs_at_init(op) and (view is None or not view.value_changing and sorted(
                view.axes, key=lambda a: -1 if a is None else a) == list(range(len(view.storage_shape)))))


def _own_coordinates(op, source) -> bool:
    """Whether each fan coordinate of the read ``op`` is its own output coordinate of ``source``'s parameter: the
    fan's dims, counted with multiplicity, among its out dims, and no other axis of its output named like one (a
    broadcast copy the read could contract)."""
    fan, out, axes = Counter(op.param.in_dims), Counter(source.param.out_dims), Counter(source.output.dims)
    return all(n <= out[dim] and axes[dim] == out[dim] for dim, n in fan.items())


def _curved(graph, op, init: dict) -> tuple[str, bool] | None:
    """(the op past which the read ``op``'s input is not shown Gaussian with coordinates independent across its fan,
    whether `Primitive.law` makes it Gaussian in the width limit), or None: back through fixed linear scalar maps
    (smooth, odd and positively homogeneous: x -> c x) to a graph input (the sign law's stated premise) or a map
    linear in a fresh normal parameter (`_fresh`) not read upstream, starting new coordinates (`Primitive.carried`),
    each fan coordinate its own (`_own_coordinates`)."""
    if len(op.inputs) != 1 or op.param is None:
        return op.output.name, False
    zero, t = zero_params(graph, init), op.inputs[0]
    while (producer := t.producer) is not None and len(producer.inputs) == 1:
        rule, p, source = of(producer), producer.param, producer.inputs[0]
        if p is None and rule.scalar_function(producer) == () and 0 in rule.odd_slots(producer) \
                and 0 in rule.rescaling(producer).homogeneous:     # odd, positively homogeneous: x -> c x
            t = source
            continue
        if (PARAM in rule.linear_inputs(producer) and _fresh(producer, zero) and _own_coordinates(op, producer)
                and not any(x is source for x in rule.carried(producer))
                and not any(o.param is not None and o.param.name == p.name
                            for o in Graph.upstream_ops(producer.inputs))):
            return None
        break
    if producer is None:
        return None
    return producer.output.name, init_provenance(graph, init).law.get(op.inputs[0].name) == "gaussian"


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
                              bounded=bounded)


UNCORRELATED_INPUTS = Stated(
    "uncorrelated inputs",
    "a read's uses' inputs are uncorrelated across its uses with equal variance (the input Gram S is the identity over "
    "them: no shared mean, no repeated rows); repeated token ids, a shared mean or mixing across positions (attention, "
    "a shared input-dependent router) break it and raise 1/P_eff")
INDEPENDENT_COTANGENTS = Stated(
    "input-independent cotangents",
    "a read's output cotangents are independent of its inputs at the first step, as the Gaussian sign response reads "
    "them (`SIGN_LAW`); a cotangent that depends on the input through the forward breaks it")


def routed(positions: int, exposure: float) -> EffectivePositions:
    """P_eff of a read over ``positions`` uses per step, each selecting its member with probability ``exposure``
    = k / N (`ParamGeometry.routed`; 1: a dense read, every use): seen from a tested use its uses number
    M = 1 + Binomial(positions - 1, exposure), each selected independently (`BALANCED_EXPOSURE`, stated where
    exposure < 1), and with S = I over them (`UNCORRELATED_INPUTS`, `INDEPENDENT_COTANGENTS`) z^2 / w averages to 1 / M,
    so 1/P_eff = E[1 / M] = (1 - (1 - q)^positions) / (positions q) exactly, 1 / positions for a dense read."""
    if not 0 < exposure <= 1 or positions < 1:
        raise ValueError(f"routed P_eff: needs 0 < exposure <= 1 and positions >= 1, got {positions}, {exposure}")
    q = float(exposure)
    selection = (BALANCED_EXPOSURE,) if q < 1 else ()
    return EffectivePositions(-math.expm1(positions * math.log1p(-q)) / (positions * q) if q < 1 else 1 / positions,
                              (*selection, UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS, SIGN_LAW), bounded=True)


SPHERE_ROWS = Stated(
    "spherical rows",
    "P413, refereed: T distinct ids' rows RMS-normalised at eps 0 over exactly the read's fan (uniform on the "
    "sqrt(n)-sphere, independent), cotangents white and independent of them, sign limit: A^2 = n[1 + (2/pi)(n - 1)J] "
    "with J <= 1/T (proved), so every fan-in below the meeting at 1/T, pi T / 2 - 1, is before it; the after side is "
    "open (a lower bound on J is a conjecture, findings 2026-12-04)")
ISOTROPIC_COTANGENTS = Stated(
    "isotropic cotangents",
    "a read's output cotangents are rotation-invariant across its uses and independent of its inputs, so for every "
    "input Gram S over M uses E[|Sd|^2 / d'Sd] >= E[d'Sd / |d|^2] = tr S / M (Cauchy-Schwarz): 1/P_eff >= E[1/M], "
    "with the uses' mean input energy independent of M; a backward that mixes positions (attention) can break it")
WHITE_COTANGENTS = Stated(
    "white cotangents",
    "a read's output cotangents at the first step are independent equal-variance Gaussians across its uses plus a mean "
    "shared through the targets' law (a cross-entropy readout at init), independent of its inputs: the closure "
    "`collisions` evaluates, rotation-invariant where the target law is uniform (`ISOTROPIC_COTANGENTS` for a fixed "
    "count of uses; a routed count also needs their mean energy independent of it); a readout coefficient every use "
    "shares (a zero-initialised projection before a Gaussian binary readout) breaks it")
GRAM_CONCENTRATION = Stated(
    "Gram concentration", "declared by the user for this read (`DataLaw.concentrated`), not established by structure: "
    "for its fixed count M of uses per step, G / tr G (G their inputs' Gram) tends to I / M in probability along the "
    "ray under dQ = tr G / E tr G dP; then 1/P_eff = E_Q[d'G^2d / (d'Gd tr G)], each moving row's quotient between "
    "the extreme eigenvalues of G / tr G, tends to 1/M: the asymptotic count, no bound at a finite width; structure "
    "can only refuse it (`refused`)")


def refused(graph, op, init: dict) -> str | None:
    """Why structure refuses the read ``op``'s declarable Gram concentration (`GRAM_CONCENTRATION`) at init ``init``
    (`derive`'s zero set), or None. Necessary: no nonzero mean its uses share (`provenance.position_mean`).
    Conservative (a failure may still concentrate): that mean decided zero, a position-wise map (`PositionMap.rows` 1:
    no table, attention or fresh randomness) of sign-symmetric data alone (no position index) through ops carrying
    every input's coordinates (`Primitive.carried`), no source entry read at several uses along an axis the parameter
    is broadcast on (`lineage.repeated_along`), no gain the graph introduces (`_rescales`), no entry copied across
    coordinates (`_copies`). Passing certifies nothing: the premise is the user's."""
    out = init_provenance(graph, init)
    x = op.inputs[0]
    found, inputs = position_mean((x,), out)
    if found != ZERO:
        what = "share a mean" if found == SHARED else "are not shown orthogonal (ids, positions or fixed tables)"
        return f"its uses' inputs ({', '.join(inputs) or 'no data input'}) {what} (`provenance.position_mean` {found})"
    read, indexed = out.lineage[x.name], {*op.param.out_dims, *op.param.in_dims, *op.param.group_dims}
    if repeated := next(((dim, shared) for k, dim in enumerate(x.dims) if dim not in indexed
                         and (shared := lineage.repeated_along(read, k, dim.extent))), None):
        return (f"its uses along {repeated[0].name} read one entry of {repeated[1][0]} at several of them "
                "(`lineage.repeated_along`): duplicated uses, blocks of the Gram not the identity")
    upstream = list(Graph.upstream_ops((x,)))
    if tabled := [o.output.name for o in upstream if position_map(o).rows != 1]:
        return (f"{tabled[0]} reads another position, a table or fresh randomness (`PositionMap.rows`): the uses' "
                "variances are not shown equal (a per-position gain keeps them orthogonal)")
    sources = {t.name for o in upstream for t in o.inputs if t.producer is None} | (
        {x.name} if x.producer is None else set())
    if other := sorted(k for k in sources if not out.data_parity.get(k)):
        return (f"its uses' inputs read {', '.join(other)}, not sign-symmetric data: their variances are not shown "
                "equal (a per-position gain keeps them orthogonal)")
    if started := [o.output.name for o in upstream
                   if any(not any(t is c for c in of(o).carried(o)) for t in o.inputs)]:
        return (f"{started[0]} does not carry every input's coordinates (`Primitive.carried`): given the data a new "
                "space or a per-position weight shares across coordinates, not S = cI")
    zero = zero_params(graph, init)
    if rescaled := next(filter(None, (_rescales(o, zero) for o in upstream)), None):
        return (f"{rescaled}: a gain the graph introduces need not be uniform across the read's coordinates, "
                "S = diag(g^2) given the data, not cI")
    if copied := [o.output.name for o in upstream if _copies(o)]:
        return (f"{copied[0]} spreads an input not growing along an axis across coordinates growing along it "
                "(`Primitive.axis_links`): a per-position gain they share, S = diag(g^2) given the data, not cI")
    return None


def _rescales(op, zero: frozenset) -> str | None:
    """How ``op`` may scale its output's coordinates unevenly, or None: it reads a parameter other than a uniform gain
    (`_uniform_gain`), it is parameter-free and entrywise but not one fixed scalar function at every place (a table, a
    buffer or randomness: `Primitive.scalar_function`), or it assembles an output axis from several inputs side by side
    (no input linked to it, `Primitive.axis_links`), each part through its own ops. Conservative: equal parts also
    fire."""
    rule = of(op)
    if op.param is not None:
        if not _uniform_gain(op, zero):
            return f"{op.output.name} reads the parameter {op.param.name}, not shown a nonzero uniform gain at init"
    elif rule.elementwise and rule.scalar_function(op) is None:
        return f"{op.output.name} is entrywise but no fixed scalar function (a table, buffer or randomness)"
    if len(op.inputs) > 1:
        links = rule.axis_links(op)
        if joined := next((dim for k, dim in enumerate(op.output.dims) if not any(
                slot[0] == "in" for group in links if ("out", k) in group for slot in group)), None):
            return f"{op.output.name} assembles {joined.name} from {len(op.inputs)} inputs side by side"
    return None


def _uniform_gain(op, zero: frozenset) -> bool:
    """Whether ``op`` multiplies its one input entrywise by its parameter (`Primitive.parameter_multiplied_inputs`), one
    nonzero value g across its entries at init ``zero`` (`provenance.zero_params`) from its declared init, not read
    through a map, its output not zero for a nonzero input (`Primitive.forward_zero`, `zero_where_finite`: a fixed
    factor 0, floored or not): a constant start (a traced "const" law, else the primitive's `constant_param` ones; G to
    g^2 G, Q unchanged), or a single entry drawn at random (`sign_symmetric_draw`, 0 < E g^2 < inf) read nowhere else
    (not tied), so independent of the Gram it scales (its law under Q unchanged)."""
    p, rule = op.param, of(op)
    if (len(op.inputs) != 1 or rule.parameter_multiplied_inputs(op) != (0,) or p.is_matrix or p.name in zero
            or "parameter_map" in op.attrs or rule.zero_where_finite(op) or rule.forward_zero(op, [False], False)):
        return False
    if unknown_value(op) is None:       # a known nonzero start: a "const" law or the primitive's constant
        return True
    return all(d.extent == 1 for d in p.shape) and sign_symmetric_draw(op) and not p.tied


def _copies(op) -> bool:
    """Whether ``op`` spreads an input across an output dim it is not linked to (`Primitive.axis_links`) that grows
    along an axis along which the input's total does not grow and the output's total exceeds it: on its ray the input's
    independent entries stay few (or shrink) while each is copied across more coordinates, its share of each
    position's energy not averaging out (a regroup, split or merge keeps the totals; an input growing along the axis
    averages, however often copied). Per axis, as each law is read along one axis at a time. Conservative: a
    fixed-size part concatenated along a growing axis also fires."""
    def total(tensor, axis):
        return sum(p for d in tensor.dims for a, p in d.size.powers if a == axis)

    links = of(op).axis_links(op)
    for k, dim in enumerate(op.output.dims):
        linked = {slot[1] for group in links if ("out", k) in group for slot in group if slot[0] == "in"}
        for axis in (a for a, p in dim.size.powers if p > 0):
            if any(i not in linked and total(t, axis) <= 0 and total(t, axis) < total(op.output, axis)
                   for i, t in enumerate(op.inputs)):
                return True
    return False


def correlated(positions: int, exposure: float, why: str, against: str | None = None,
               declaration: Stated | None = None) -> EffectivePositions:
    """P_eff of a read over ``positions`` uses per step at ``exposure`` (`routed`'s) whose uses structure does not
    establish uncorrelated (``why``: why not): 1/P_eff <= 1 always (P_eff >= 1); >= E[1/M] (P_eff <= the
    routed count) under `ISOTROPIC_COTANGENTS`, which ``against`` says structure does not establish. Certified:
    [1, the routed count] where ``declaration`` (the user's) declares that premise, else only [1, inf], the routed
    count's interval `conditional`; no value inside derived."""
    count = routed(positions, exposure)
    found = f"uncorrelated uses not established ({why})"
    unestablished = "" if against is None else f"; isotropy not established: {against}"
    selection = (BALANCED_EXPOSURE,) if exposure < 1 else ()
    upper = EffectivePositions(
        (count.inverse + 1) / 2, (Stated("correlated uses", f"{found}: P_eff in [1, {count.value:.6g}], the routed "
                                         f"count its upper end, no value inside derived{unestablished}"),
                                  *selection, ISOTROPIC_COTANGENTS, SIGN_LAW, *filter(None, (declaration,))),
        (1 - count.inverse) / 2, (count.inverse, 1.0), certified=False, bounded=True)
    if declaration is not None:
        return upper
    return EffectivePositions(0.5, (Stated("correlated uses", f"{found}: P_eff >= 1 only (d'S^2d <= tr S d'Sd); its "
                                           f"upper end, the routed count {count.value:.6g}, rests on isotropic "
                                           f"cotangents, undeclared{unestablished} (`finite_width.counted`'s "
                                           "cotangents): conditional"),
                                  *selection, SIGN_LAW), 0.5, (0.0, 1.0), certified=False, conditional=upper)


def _downstream(graph, op) -> str | None:
    """An op downstream of the read ``op`` that reads another position, a table or randomness (`PositionMap.rows`):
    its backward need not keep the cotangents independent and isotropic across uses; None: none."""
    return next((f"{o.output.name} downstream reads another position, a table or randomness"
                 for t in graph.downstream_tensors([op.output])
                 if (o := t.producer) is not None and o is not op and position_map(o).rows != 1), None)


def _noted(law: EffectivePositions, downstream: str | None) -> EffectivePositions:
    """``law`` with its cotangent premise recorded as not established by structure (``downstream``, `_downstream`)."""
    return law if downstream is None else dataclasses.replace(law, stated=(*law.stated, Stated(
        "cotangent premise not established", f"the law's cotangent premise is stated, not established: {downstream}")))


def of_read(graph, op, init: dict, positions: int, share: Share | None, data: DataLaw | None,
            cotangents: Stated | None = None) -> EffectivePositions:
    """The read ``op``'s P_eff over ``positions`` uses per step at its member's ``share`` (None: dense; a share below
    one at the base or moving along the ray: a routed member, read at the base's exposure) from structure and the
    user's ``data`` (`DataLaw`) and ``cotangents`` (`WHITE_COTANGENTS`, `ISOTROPIC_COTANGENTS`; None: undeclared): a
    covered lookup read's T where its ids are distinct per step (`DataLaw.distinct`), else its collision count
    (`collisions`) or bracket, a dense read's asymptotic T where its Gram concentration is declared and not `refused`,
    else `correlated`. Refused: isotropy against a skewed target law. ``init``: `derive`'s
    zero set."""
    if share is not None and share.constant is None:
        raise ValueError(f"{op.output.name}: an unrecorded share has no base exposure to read P_eff at")
    if cotangents not in (None, WHITE_COTANGENTS, ISOTROPIC_COTANGENTS):
        raise ValueError(f"declared cotangents {cotangents!r}: WHITE_COTANGENTS, ISOTROPIC_COTANGENTS or None")
    targets = None if data is None or data.targets_filled else data.targets
    skewed = targets is not None and _shared(targets) > 0
    if skewed and cotangents is ISOTROPIC_COTANGENTS:
        raise DerivationError(f"{op.output.name}: isotropic cotangents declared against the declared skewed target "
                              "law, whose shared cotangent mean contradicts them")
    downstream = _downstream(graph, op)
    zero = zero_params(graph, init)
    curved = _curved(graph, op, init)
    declaration = None if cotangents is None else Stated(
        "declared cotangent law", f"declared by the user, not established by structure: {cotangents.name}")
    # white cotangents at a uniform target law are isotropic; the routed cap also needs the uses' mean energy
    # independent of their count M, which white cotangents leave open unless M is fixed (exposure 1 along the ray)
    exposure = 1.0 if share is None else float(share.constant)
    member = share is not None and (share.constant < 1 or share.scale != ONE)
    white = cotangents is WHITE_COTANGENTS and targets is not None and not skewed
    isotropic = declaration if cotangents is ISOTROPIC_COTANGENTS or white and not member else None
    against = "; ".join(filter(None, (downstream, "no target law is declared" if targets is None else None,
                                      "the declared target law is skewed (a shared cotangent mean)" if skewed
                                      else None, "white cotangents leave the uses' mean energy across their count "
                                      "open" if white and member else None))) or None
    declared = data is not None and op.output.name in data.concentrated
    if member and declared:
        raise DerivationError(f"{op.output.name}: a Gram concentration declared on a routed member, whose P_eff it "
                              "does not decide (`DataLaw.concentrated` is for dense reads)")
    if member:
        return _limited(correlated(positions, exposure, f"a routed member (exposure {exposure:.6g} at the base): "
                                   "its selection follows its router's read of the input", against, isotropic), curved)
    lookup, rejected = _lookup(op, zero)
    if lookup is None:
        found = refused(graph, op, init)
        if declared and found is None:
            law = routed(positions, 1.0)
            return dataclasses.replace(law, stated=tuple(GRAM_CONCENTRATION if s is UNCORRELATED_INPUTS else s
                                                         for s in law.stated), certified=False, bounded=False,
                                       limit=True)
        why = (f"its declared Gram concentration refused by structure: {found}" if declared else
               f"Gram concentration not declared (`DataLaw.concentrated`){f'; refused: {found}' if found else ''}")
        return _limited(correlated(positions, 1.0, f"{why}; no collision law: {rejected}", against, isotropic), curved)
    if declared:
        raise DerivationError(f"{op.output.name}: a Gram concentration declared on a lookup read, whose P_eff its "
                              "ids' collisions decide (`DataLaw.concentrated` is for dense reads)")
    dims = lookup.inputs[0].dims
    if any(d.base_size is None for d in dims):
        return _limited(correlated(positions, 1.0, f"the ids of {lookup.output.name} at the base build are unknown",
                                   against, isotropic), curved)
    ids = math.prod(d.base_size for d in dims)
    if data is not None and data.distinct and lookup.inputs[0].name == data.tokens_of:
        law = (_spherical(positions, ids, declaration) if white and curved is not None and _sphere(op, lookup)
               else _limited(_distinct(positions, ids), curved))
        if (why := law.misses(graph, op, init)) is not None:
            return _limited(correlated(positions, 1.0, why, against, isotropic), curved)
        return _noted(law, downstream)
    tokens = None if data is None or lookup.inputs[0].name != data.tokens_of else data.tokens
    if tokens is not None and len(tokens) != ids:
        raise DerivationError(f"{op.output.name}: DataLaw.tokens has {len(tokens)} entries for the {ids} ids of "
                              f"{lookup.output.name}")
    law = _limited(_collision_law(positions, ids, tokens, targets), curved)
    if (why := law.misses(graph, op, init)) is not None:
        return _limited(correlated(positions, 1.0, why, against, isotropic), curved)
    law = _noted(law, downstream)
    if cotangents is WHITE_COTANGENTS and tokens is not None and targets is not None:
        return dataclasses.replace(law, stated=(*law.stated, declaration))
    holds = _noted(_limited(_ceiling(positions, ids, tokens) if tokens is not None else _law_free(positions, ids),
                            curved), downstream)
    missing = ", ".join(filter(None, ("`WHITE_COTANGENTS`" if cotangents is not WHITE_COTANGENTS else None,
                                      "a token law" if tokens is None else None,
                                      "a target law" if targets is None else None)))
    return dataclasses.replace(holds, stated=(*holds.stated, Stated(
        "undeclared premises", f"the collision count {law.value:.6g} rests on {missing}, neither established by "
        "structure nor declared (`finite_width.counted`): conditional, reported only; the bracket "
        f"{'bounds the limit' if curved else 'decides'}")),
        conditional=law)


def _sphere(op, lookup) -> bool:
    """Whether the read ``op`` reads, at each use, its id's row of ``lookup``'s fresh normal table (`_lookup`)
    RMS-normalised at eps 0 over exactly the read's fan with a known gain c (`Primitive.row_multiple`): c sqrt(n) u,
    u uniform on the unit sphere, independent across distinct ids."""
    norm = op.inputs[0].producer if len(op.inputs) == 1 else None
    return (norm is not None and op.param is not None and len(norm.inputs) == 1 and norm.inputs[0].producer is lookup
            and bool(of(norm).row_multiple(norm, tuple(op.param.in_dims)))
            and of(norm).floored(norm) is False)      # a norm (not None: no divisor) with no eps or clamp


def _spherical(positions: int, ids: int, declaration: Stated) -> EffectivePositions:
    """T = ``positions`` distinct ids' rows on the sphere (`_sphere`) under declared white cotangents
    (``declaration``): 1/P_eff = J in (0, 1/T], the proved end alone (`SPHERE_ROWS`)."""
    j = 1 / positions
    return EffectivePositions(j / 2, (SPHERE_ROWS, DISTINCT_TOKENS, declaration), j / 2, (0.0, j), certified=False,
                              scope=IdScope(ids, positions), sphere=True)


def _past(curved: tuple[str, bool] | None, limit: bool) -> str | None:
    """Why the finite-width sign law misses a read past ``curved`` (`_curved`): its input not Gaussian even in the width
    limit, or (a ``limit`` law aside) Gaussian only there; None: not past one."""
    if curved is None:
        return None
    where, gaussian = curved
    if not gaussian:
        return (f"its input past {where} is not Gaussian at init, even in the width limit (`Primitive.law`): the sign "
                "law (P300 (8)) is not derived there")
    return None if limit else (f"its input is Gaussian only in the width limit past {where} (`_curved`): undetermined "
                               "until a finite-width sign-response bound there")


def _limited(law: EffectivePositions, curved: tuple[str, bool] | None) -> EffectivePositions:
    """``law`` where the read's input is past ``curved`` (`_curved`): the width limit's count, no value or bound
    certified at a finite width; an uncertified law's bracket kept as the limit's."""
    return law if curved is None else dataclasses.replace(law, stated=(*law.stated, Stated(
        "width-limit input", _past(curved, False))), certified=False, bounded=False,
        bracket=None if law.certified else law.bracket, limit=True)


def _shared(targets) -> float:
    """A target law's shared cotangent mean's variance beta = sum (q - 1/V)^2, 0 where uniform up to rounding."""
    q = np.asarray(targets, dtype=float)
    beta = float(((q - 1 / q.size) ** 2).sum())
    return beta if beta > q.size * (8 * np.finfo(float).eps * q.max()) ** 2 else 0.0


def _law_free(positions: int, ids: int) -> EffectivePositions:
    """A lookup read's 1/P_eff bracket without a token or cotangent law: [1/T, 1] (`ceiling`'s, c_max <= T)."""
    return EffectivePositions((1 / positions + 1) / 2, (Stated(
        "token-collision read", "applied only where its scope holds by structure (`effective_positions._lookup`, "
        "`IdScope`); no token law declared: 1/P_eff in [1/T, 1] (the ratio sum c a^2 / sum a^2 lies in [1, T] per "
        "draw for every cotangent independent of the inputs)"), SIGN_LAW), (1 - 1 / positions) / 2,
        (1 / positions, 1.0), certified=False, scope=IdScope(ids, positions), bounded=True)


def _distinct(positions: int, ids: int) -> EffectivePositions:
    """A lookup read's P_eff where its uses' ids are distinct within a step (`DataLaw.distinct`): T exactly."""
    return EffectivePositions(1 / positions, (Stated(
        "distinct-id read", "applied only where its scope holds by structure (`effective_positions._lookup`, "
        "`IdScope`); its T uses per step read distinct ids (`DataLaw.distinct`), whose inputs are centred and "
        "independent given them: S = I, d'S^2d / d'Sd = 1 per draw for every cotangent independent of the inputs, "
        "1/P_eff = 1/T at every width where its input is Gaussian (`_limited` otherwise)"), DISTINCT_TOKENS, SIGN_LAW),
        scope=IdScope(ids, positions), bounded=True)


@functools.cache
def _collision_law(positions: int, ids: int, tokens, targets) -> EffectivePositions:
    return collisions(1, positions, tokens, vocab=None if tokens is not None else ids, targets=targets)


@functools.cache
def _ceiling(positions: int, ids: int, tokens) -> EffectivePositions:
    return ceiling(1, positions, tokens, vocab=None if tokens is not None else ids)


def from_kernels(gram, cotangents, *, coordinates: int | None = None) -> EffectivePositions:
    """1/P_eff = mean_i d_i'S^2 d_i / (tr S d_i'S d_i) over the moving rows of declared init kernels: input Gram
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
    """P300 (9): 1/P_eff = (1/tr S) int_0^inf tr[J (I + 2tL)^-1] det(I + 2tL)^-1/2 dt, L = Gamma^1/2 S Gamma^1/2,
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


def _law(p, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or (p < 0).any() or abs(math.fsum(p) - 1) > 1e-9:
        raise ValueError(f"{name} must be a probability vector (finite, nonnegative, summing to 1)")
    return p / math.fsum(p)


def _ids(batch: int, seq_len: int, tokens, vocab) -> tuple:
    """(T, the ids' law, its distinct probabilities and their multiplicities, its description) of a lookup's uses."""
    if not all(isinstance(x, int) and x >= 1 for x in (batch, seq_len)):
        raise ValueError(f"batch {batch!r} and seq_len {seq_len!r} must be positive ints")
    if (tokens is None) == (vocab is None):
        raise ValueError("give exactly one of tokens (a unigram law) and vocab (uniform ids)")
    if tokens is None:
        if not isinstance(vocab, int) or vocab < 1:
            raise ValueError(f"vocab = {vocab!r} must be a positive int")
        return (batch * seq_len, np.full(vocab, 1 / vocab), np.array([1 / vocab]), np.array([vocab]),
                f"token ids uniform over {vocab}")
    p = _law(tokens, "tokens")
    probs, counts = np.unique(p[p > 0], return_counts=True)
    return batch * seq_len, p, probs, counts, f"token ids of a given unigram law over {p.size} ids"


def collisions(batch: int, seq_len: int, tokens: Sequence[float] | None = None, *, vocab: int | None = None,
               targets: Sequence[float] | None = None, successors=None) -> EffectivePositions:
    """P_eff of a read whose input is a function of its own use's token id alone (i.i.d. standard Gaussian coordinates
    across ids, e.g. a first block reading a normalised embedding), over T = batch x seq_len uses with i.i.d. ids of
    unigram law ``tokens`` (None: uniform over ``vocab``) and Gaussian cotangents: white plus a mean shared through the
    law q of a cross-entropy readout's ``targets`` at init (`DataLaw.targets`; None: uniform, no shared mean). It
    applies only to reads for which that holds by graph structure, at this id count and T (`IdScope`,
    `EffectivePositions.misses`), and establishes P_eff <= T (``bounded``: 1/P_eff = (1 + a nonnegative mean) / T).

    Given occupancy counts c_v, S is the id-indicator Gram and D_v = c_v M + sigma sqrt(c_v) Z_v the summed cotangent
    of id v (M ~ N(0, beta), beta = pi2(q) - 1/V, sigma^2 = 1 - pi2(q): a uniform softmax and a Gaussian readout row
    over V classes), so 1/P_eff = (1/T) E[sum c_v D_v^2 / Q] = (1/T)(1 + E sum_v (c_v - 1) D_v^2 / Q), Q = sum D_v^2.
    That closure is `WHITE_COTANGENTS`, which no structure establishes (`of_read` decides on it only where the user
    declares it). Exact under it: the Laplace integral of the multinomial expectation, evaluated numerically as a
    coefficient extraction T! [x^T] prod_v sum_k phi_t(k) (p_v x)^k / k!, by nonnegative power-series products
    (relative accuracy kept), with M by a log-m trapezoid. Without a shared mean, a bracket (always): upper the trace
    ratio 1/T + (1 - 1/T) sum p^2 (P300 #8, an upper bound on 1/P_eff under white cotangents); lower Jensen over the
    other ids' energy,
    E[Z_v^2/Q] >= E[Z^2 / (c_v Z^2 + T - c_v)].
    Above EXACT_BUDGET the value is an uncertified estimate (`EffectivePositions.certified`): the bracket's midpoint,
    read as the bracket, or with a shared mean `_poissonized`'s, which decides nothing. A point-mass target law
    (sigma^2 = 0) shares the whole cotangent: D_v = c_v M, the ratio sum c^3 / sum c^2 given the counts.
    ``successors``: targets depending on the id, by `_successor_closure` (needs ``targets``)."""
    total, p, probs, counts, law = _ids(batch, seq_len, tokens, vocab)
    if successors is not None:
        return _successor_closure(batch, seq_len, p, targets, successors, law)
    beta, white = 0.0, 1.0
    cotangents = "cotangents independent equal-variance Gaussians across uses"
    if targets is not None:
        q = _law(targets, "targets")
        beta, white = _shared(q), max(1 - float(q @ q), 0.0)
        if beta == white == 0:
            raise ValueError("a one-class head gives every use a zero cotangent: no row moves")
        if beta > 0:
            cotangents = (f"cotangents white plus a mean shared through the targets' law over {q.size} classes: "
                          f"D_v = c_v M + sigma sqrt(c_v) Z_v, M ~ N(0, {beta:.6g}), sigma^2 = {white:.6g} (a "
                          "cross-entropy readout at init: uniform softmax, Gaussian readout row); the residuals white "
                          "(targets independent of the ids; uses sharing a target beyond the mean are not modelled, "
                          "their effect not estimated)")
        else:
            white = 1.0     # without a mean the ratio does not read the cotangents' scale
    collision = float(counts @ probs ** 2)
    law += f" (collision probability {collision:.6g}), T = {batch} x {seq_len} = {total} uses"
    read = Stated("token-collision read",
                  "applied only where its scope holds by structure (`effective_positions._lookup`, `IdScope`, "
                  f"Gaussian input by `Primitive.law`); stated: {cotangents}")
    bracketed = beta == 0
    if bracketed:
        upper = (1 + (total - 1) * collision) / total
        lower = (1 + _jensen(total, probs, counts)) / total
    cost = 3 * CHUNK * (total + 1) ** 2 * sum(2 * int(m).bit_length() for m in counts)
    cost *= 1 if bracketed else _mean_rule()[0].size
    if total == 1:
        inverse, error, method = 1.0, 0.0, "one use: 1/P_eff = 1 exactly"
    elif cost <= EXACT_BUDGET:
        integral, error = _exact(total, probs, counts, beta, white)
        inverse, error = (1 + integral) / total, error / total
        method = (f"exact: Laplace integral of the multinomial expectation, estimated error {error:.2g} on 1/P_eff "
                  "(tail bounds plus trapezoid estimates)")
    elif bracketed:
        inverse, error = (lower + upper) / 2, (upper - lower) / 2
        method = (f"approximation: the bracket's midpoint, |error| <= {error:.2g} on 1/P_eff "
                  f"(exact evaluation exceeds its budget at T = {total})")
    else:
        integral, error = _poissonized(total, probs, counts, beta, white)
        inverse, error = (1 + integral) / total, error / total
        method = (f"approximation: Poisson(T p_v) counts de-Poissonized to first order, estimated error {error:.2g} "
                  f"on 1/P_eff (exact evaluation exceeds its budget at T = {total}; "
                  "`effective_positions._poissonized`); an uncertified estimate, advisory: it decides no side")
    if bracketed:
        method += (f"; certified bracket [{lower:.8g}, {upper:.8g}] on 1/P_eff: upper the isotropic trace ratio, "
                   "lower Jensen over the other ids' energy")
    stated = (read, Stated("token law", law), INDEPENDENT_TOKENS, SIGN_LAW, Stated("collision P_eff method", method))
    return EffectivePositions(float(inverse), stated, float(error), (lower, upper) if bracketed else None,
                              total == 1 or cost <= EXACT_BUDGET, IdScope(p.size, total), bounded=True)


def ceiling(batch: int, seq_len: int, tokens: Sequence[float] | None = None, *, vocab: int | None = None
            ) -> EffectivePositions:
    """The cotangent-free bracket of a lookup read's 1/P_eff at init (same scope as `collisions`): with S the ids'
    indicator Gram, 1/P_eff = E[sum_u c_u a_u^2 / (T sum_u a_u^2)], a_u id u's summed cotangent, and the ratio lies in
    [1, c_max] per draw, so 1/P_eff lies in [1/T, E c_max / T] for every cotangent law independent of the inputs
    (`SIGN_LAW`). E c_max is bounded
    above by sum_k min(1, sum_v P(c_v >= k)) over the multinomial counts (a union bound, exact binomial tails); the
    value is the bracket, deciding no side inside it."""
    total, p, probs, counts, law = _ids(batch, seq_len, tokens, vocab)

    def tail(k):
        """sum_v P(c_v >= k), decreasing in k."""
        return float(counts @ bdtrc(k - 1, total, probs))
    low, high = 1, total + 1                                             # tail(low) >= 1 > tail(high) (or high = T + 1)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if tail(mid) >= 1 else (low, mid)
    most, k = float(low), high
    while k <= total:              # past the last chunk the decreasing tail sums to at most (T - k + 1) tail(k - 1)
        chunk = np.arange(k, min(k + CHUNK, total + 1))
        terms = counts @ bdtrc(chunk[None, :] - 1, total, probs[:, None])
        most += math.fsum(terms)
        k = int(chunk[-1]) + 1
        if k <= total and (rest := (total - k + 1) * float(terms[-1])) <= TAIL * most:
            most += rest
            break
    read = Stated("token-collision read",
                  "applied only where its scope holds by structure (`effective_positions._lookup`, `IdScope`, "
                  "Gaussian input by `Primitive.law`), at init; any cotangent law independent of the inputs (the ratio "
                  "is bounded per draw)")
    method = Stated("collision P_eff ceiling",
                    "certified bracket (up to the binomial tails' rounding) [1/T, E c_max / T] = "
                    f"[{1 / total:.8g}, {most / total:.8g}] on 1/P_eff "
                    "(sum_u c_u a_u^2 <= c_max sum_u a_u^2 and >= sum_u a_u^2 for every cotangent; E c_max by the "
                    "union bound on the binomial tails); the value is its midpoint, deciding no side")
    bracket = (1 / total, min(most / total, 1.0))
    return EffectivePositions(sum(bracket) / 2, (read, Stated("token law", f"{law}, T = {batch} x {seq_len} = "
                                                               f"{total} uses"), INDEPENDENT_TOKENS, SIGN_LAW, method),
                              (bracket[1] - bracket[0]) / 2, bracket, certified=False, scope=IdScope(p.size, total),
                              bounded=True)


def _successor_closure(batch: int, seq_len: int, p: np.ndarray, targets, successors, law: str) -> EffectivePositions:
    """`collisions` with targets depending on the id: (input u, next y) pairs i.i.d. from p(u) q(y|u), q(.|u) the
    rows of ``successors`` (sparse, ids x classes) on its nonzero rows (the head), every other id (the tail) the
    targets' marginal minus the head's share, renormalised. Given the batch's pair counts N the ids' summed cotangents
    are exactly D = N H g (g a Gaussian readout row, H the centring), D ~ N(0, N H N'). The closure replaces that
    mixture over N given the id counts c by one Gaussian of its covariance Sigma(c) = C(K - 1/V)C + C(1 - beta),
    K_uv = sum_y q(y|u) q(y|v), beta = diag K: with K - 1/V of rank one (targets independent of the ids) it is
    `collisions`' law. E over c by DRAWS seeded multinomial draws, each exactly: the tail's ids with equal counts
    share one coordinate (the rest are white modes), then the Laplace integral in Sigma's eigenbasis."""
    if targets is None:
        raise ValueError("successors need the targets' marginal law, which sets the tail's successors")
    q = _law(targets, "targets")
    table = sparse.csr_matrix(successors, dtype=float)
    if table.shape != (p.size, q.size) or not np.isfinite(table.data).all() or (table.data < 0).any():
        raise ValueError(f"successors must be a nonnegative {p.size} x {q.size} (ids x classes) table")
    table.eliminate_zeros()
    head = np.flatnonzero(table.getnnz(1))
    if DRAWS * head.size ** 3 > EXACT_BUDGET:
        raise ValueError(f"a successor table on {head.size} ids costs {DRAWS} dense eigendecompositions of that size, "
                         f"past the evaluation budget (head at most {round((EXACT_BUDGET / DRAWS) ** (1 / 3))} ids)")
    rows = table[head]
    if not head.size or np.abs(np.asarray(rows.sum(1)).ravel() - 1).max() > 1e-9:
        raise ValueError("every nonzero successor row must be a probability vector (and one must be given)")
    tail = 1 - math.fsum(p[head])
    residual = q - rows.T @ p[head]
    if residual.min() < -1e-9 or (tail <= 1e-12 and np.abs(residual).max() > 1e-9):
        raise ValueError("the successor rows put more mass on a class than the targets' marginal law")
    r = np.clip(residual, 0, None) / tail if tail > 1e-12 else np.zeros(q.size)
    kernel = np.zeros((head.size + 1, head.size + 1))   # K - 1/V on the head's ids and the tail's shared law
    kernel[:-1, :-1] = (rows @ rows.T).toarray()
    kernel[:-1, -1] = kernel[-1, :-1] = rows @ r
    kernel[-1, -1] = r @ r
    collision = np.diag(kernel).copy()
    kernel -= 1 / q.size
    total = batch * seq_len
    is_tail = np.ones(p.size, bool)
    is_tail[head] = False
    rng = np.random.default_rng(0)
    values, errors = [], []
    for c in rng.multinomial(total, p, size=DRAWS):
        k, n = np.unique(c[is_tail & (c > 0)], return_counts=True)
        scale = np.concatenate([c[head], k * np.sqrt(n)]).astype(float)
        index = np.concatenate([np.arange(head.size), np.full(k.size, head.size)])
        weight = np.concatenate([c[head], k]).astype(float)
        sigma = scale[:, None] * kernel[np.ix_(index, index)] * scale + np.diag(weight * (1 - collision[index]))
        lam, u = np.linalg.eigh(sigma)
        lam = np.concatenate([np.clip(lam, 0, None), k * (1 - collision[-1])])
        a = np.concatenate([(u * u).T @ weight, k]) * lam
        mult = np.concatenate([np.ones(weight.size), n - 1])

        def evaluate(t):
            q_t = 1 + 2 * t[:, None] * lam
            base = np.exp(-0.5 * (mult * np.log(q_t)).sum(1))
            return base * (mult * a / q_t).sum(1), c.max() * base      # tail: sum c D^2 <= c_max Q
        value, error = _laplace(evaluate, float(mult @ a), float(mult @ lam))
        values.append(value)
        errors.append(error)
    values = np.array(values)
    error = (SIGMAS * values.std(ddof=1) / math.sqrt(DRAWS) + max(errors)) / total
    read = Stated("token-collision read",
                  "applied only where its scope holds by structure (`effective_positions._lookup`, `IdScope`, "
                  "Gaussian input by `Primitive.law`); stated: cotangents of a cross-entropy readout at init (uniform "
                  f"softmax, Gaussian readout row) over {q.size} classes, targets drawn per use from a successor law "
                  f"of its id: a declared table on {head.size} ids, the other ids' (mass {tail:.6g}) the targets' "
                  "marginal minus the table's share, pooled into one law (its per-id collision r.r is at most the "
                  "true ids' mean, so the tail's white variance is overstated; not quantified)")
    method = Stated("collision P_eff method",
                    "closure (approximation): given the id counts c, the ids' summed cotangents taken Gaussian with "
                    "covariance C(K - 1/V)C + C(1 - beta) (exact covariance; the law given c is a Gaussian mixture "
                    "over which successors the uses drew, D ~ N(0, N H N') given the pair counts N, and its departure "
                    f"from one Gaussian is not estimated); E over c by {DRAWS} seeded count draws, "
                    f"each by the Laplace integral; estimated error {error:.2g} on 1/P_eff ({SIGMAS} standard errors "
                    "of the draws plus the largest quadrature estimate) against the closure; an uncertified "
                    "estimate, advisory: it decides no side")
    return EffectivePositions(float(values.mean() / total),
                              (read, Stated("token law", f"{law}, T = {batch} x {seq_len} = {total} uses"),
                               INDEPENDENT_TOKENS, SIGN_LAW, method),
                              float(error), certified=False, scope=IdScope(p.size, total), bounded=True)


def _exact(total: int, probs: np.ndarray, counts: np.ndarray, beta: float, white: float) -> tuple[float, float]:
    """(E sum (c - 1) D^2 / Q, its estimated error) by `_collision_terms`'s Laplace integral, M by `_mean_rule` (its
    halving added to the error)."""
    pi2, pi3 = counts @ probs ** 2, counts @ probs ** 3
    head = white * total * (total - 1) * pi2 + beta * (total * (total - 1) * ((total - 2) * pi3 + 2 * pi2))
    scale = white * total + beta * total * (1 + (total - 1) * pi2)
    if beta == 0:
        return _laplace(lambda t: _collision_terms(t, total, probs, counts), head, scale)
    (fine, coarse), (error, _) = _laplace(lambda t: _over_mean(
        lambda tt, m: _collision_terms(tt, total, probs, counts, beta * m * m, white), t), head, scale)
    return fine, error + abs(fine - coarse)


def _mean_rule() -> tuple[np.ndarray, np.ndarray]:
    """(m nodes, weights: fine row, then every other node at twice the step) of E f(m^2), m standard normal, by a
    trapezoid in log m; (0, m_0) enters as f(m_0^2) times its probability."""
    m = np.exp(np.arange(MEAN_LEFT, MEAN_RIGHT + STEP / 2, STEP))
    density = 2 * np.exp(-m * m / 2) / math.sqrt(2 * math.pi)
    fine = STEP * m * density
    weights = np.stack([fine, np.where(np.arange(m.size) % 2 == 0, 2 * fine, 0.0)])
    weights[:, 0] += math.erf(m[0] / math.sqrt(2))
    return m, weights


def _over_mean(terms, t: np.ndarray):
    """``terms(t, m)``, vectorized along the last axis over (t, m) pairs, averaged over M (`_mean_rule`'s rows on a new
    axis before t)."""
    m, weights = _mean_rule()
    out = terms(np.repeat(t, m.size), np.tile(m, t.size))
    return tuple(np.moveaxis(x.reshape(*x.shape[:-1], t.size, m.size) @ weights.T, -1, -2) for x in out)


def _poissonized(total: int, probs: np.ndarray, counts: np.ndarray, beta: float,
                 white: float) -> tuple[float, float]:
    """(E sum (c - 1) D^2 / Q, its estimated error) for counts too many to extract exactly. With independent Poisson
    counts of mean s T p_v the Laplace integrand at each (t, m) is a product over ids: log E[e^{-tD^2}] and the ratios
    E[(c - 1) D^2 e^{-tD^2}] / E[e^{-tD^2}], E[c e^{-tD^2}] / E[e^{-tD^2}] (the tail bound, c_max - 1 <= sum c) are
    Poisson-window sums summed over the ids, exactly per distinct probability when they are few, else by Chebyshev
    interpolation in log(T p) (`_table_rule`). Their expectation H(sT) over N ~ Poisson(sT) uses is de-Poissonized to
    first order, h(T) = H(T) - T H''(T) / 2 with H'' by a central difference at s = 1 +- SPREAD. The estimated error
    adds the quadrature's, the table rule's and the mean rule's halving and the correction's size (the remainder
    is O(1/T) smaller)."""
    x, rule = _table_rule(total * probs, counts)
    scales = np.array([1 - SPREAD, 1.0, 1 + SPREAD])
    nodes = (scales[:, None] * np.exp(x)).ravel()
    group, k = _window(nodes, POISSON_WINDOW * np.sqrt(nodes) + POISSON_WINDOW, 0, np.inf)
    pmf = sparse.csr_matrix((np.exp(xlogy(k, nodes[group]) - nodes[group] - gammaln(k + 1)), (group, k)))
    k = np.arange(pmf.shape[1], dtype=float)[:, None]

    def batch(t, m):
        shared = beta * m ** 2
        r = 1 / (1 + 2 * white * t * k)              # 1/q, q = 1 + 2t white c
        w = k * r
        g = np.exp(w * k * (-t * shared))
        g *= np.sqrt(r)
        u = shared * w
        u += white
        u *= w * (k - 1) * g                          # (c - 1) (white c + beta m^2 c^2 / q) / q e^{-tD^2}
        h, u, v = ((pmf @ y).reshape(scales.size, x.size, -1) for y in (g, u, g * k))
        h = np.maximum(h, TINY)
        weight = np.where(h[:, None, -1] > TINY, np.exp(rule @ np.log(h)), 0.0)
        return weight * (rule @ (u / h)), weight * (rule @ (v / h))

    def terms(t, m):
        with ThreadPoolExecutor(THREADS) as pool:
            parts = list(pool.map(batch, *(np.array_split(y, -(-t.size // PAIRS)) for y in (t, m))))
        return tuple(np.concatenate(y, axis=-1) for y in zip(*parts))

    lam = scales[-1] * total * probs
    head = counts @ (white * lam ** 2 + beta * (lam ** 3 + 2 * lam ** 2))
    scale = white * total + beta * total * (1 + total * (counts @ probs ** 2))
    integral, error = _laplace(lambda t: _over_mean(terms, t), head, scale)
    main = integral[1, 0, 0]
    correction = -(integral[2, 0, 0] - 2 * main + integral[0, 0, 0]) / (2 * SPREAD ** 2 * total)
    return (main + correction, error[1, 0, 0] + abs(main - integral[1, 1, 0]) + abs(main - integral[1, 0, 1])
            + abs(correction))


def _table_rule(lam: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ascending log nodes x, weights: fine row, coarse row) with sum_v counts_v F(lam_v) ~ weights @ F(e^x): the
    distinct lam themselves (exact, rows equal) when few, else Chebyshev points of degree 2 TABLE_NODES on
    [log min lam, log max lam] with their barycentric interpolation, the coarse row on every other point."""
    if lam.size <= 2 * TABLE_NODES + 1:
        return np.log(lam), np.stack([counts, counts]).astype(float)
    low, high = math.log(lam[0]), math.log(lam[-1])
    index = np.arange(2 * TABLE_NODES + 1)
    x = (low + high) / 2 - (high - low) / 2 * np.cos(np.pi * index / (2 * TABLE_NODES))
    x[[0, -1]] = low, high
    rows = np.zeros((2, x.size))
    for row, chosen in zip(rows, (index, index[::2])):
        barycentric = (-1.0) ** np.arange(chosen.size)
        barycentric[[0, -1]] /= 2
        gap = np.log(lam)[:, None] - x[chosen]
        hit = gap == 0
        terms = np.where(hit.any(1, keepdims=True), hit, barycentric / np.where(hit, 1, gap))
        row[chosen] = counts @ (terms / terms.sum(1, keepdims=True))
    return x, rows


def _window(mean: np.ndarray, width: np.ndarray, low: int, high: float) -> tuple[np.ndarray, np.ndarray]:
    """(group, k): for each mean, the integers k in [max(low, mean - width), min(high, mean + width)]."""
    start = np.maximum(low, np.floor(mean - width)).astype(np.int64)
    sizes = np.maximum(np.minimum(high, np.ceil(mean + width)).astype(np.int64) - start + 1, 0)
    group = np.repeat(np.arange(len(mean)), sizes)
    return group, start[group] + np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)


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
    group, k = _window(mean, WINDOW * np.sqrt(mean) + WINDOW, 2, total)
    k = k.astype(float)
    p = probs[group]
    log_pmf = gammaln(total + 1) - gammaln(k + 1) - gammaln(total - k + 1) + xlogy(k, p) + xlog1py(total - k, -p)
    return float((counts[group] * np.exp(log_pmf) * (k - 1) * _psi((total - k) / k)).sum())


def _collision_terms(t: np.ndarray, total: int, probs: np.ndarray, counts: np.ndarray, mean=0.0,
                     white: float = 1.0):
    """(a(t), (T - 1) B(t)) per node, ``mean`` = beta m^2 at it (`collisions`' D_v ~ N(sqrt(mean) c_v, s_v),
    s_v = white c_v): a = E sum_v (c_v - 1) E[D_v^2 e^{-tD_v^2}] prod_{w != v} E[e^{-tD_w^2}] and
    B = E prod_w E[e^{-tD_w^2}], E[e^{-tD^2}] = q^-1/2 exp(-t mean c^2 / q), q = 1 + 2t s, E[D^2 e^{-tD^2}] = that
    (s + mean c^2 / q) / q, over the multinomial counts, each the x^T coefficient of a product of per-id series
    (Poisson(T p) weights, divided by Pois(T; T)), carried as dual numbers (B, a) so the marked id needs no
    prefix/suffix products. (T - 1) B(t) bounds int_t^inf a: sum (c - 1) D^2 <= (T - 1) Q."""
    k = np.arange(total + 1, dtype=float)
    q = 1 + 2 * t[:, None] * (white * k)
    shared = np.asarray(mean)[..., None] * k ** 2
    g = q ** -0.5 * np.exp(-t[:, None] * shared / q)
    f = (k - 1) * (white * k + shared / q) / q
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
