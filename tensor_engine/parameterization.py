"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction
from functools import partialmethod

from . import certified, far_side, finite_width
from .assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY,
                          EXCHANGE_EXECUTION_ARITHMETIC, FAR_SIDE_CONTINUATION, MAXIMALITY_UNCHECKED,
                          ONSET_EPS_SCHEDULE, PER_TOKEN_POSITIONS, UNIT_BASE_RATIOS, UNIT_LOSS_GRADIENT,
                          UNREACHED_PARAMETER, Decided, Decision, NotDerived, Stated, own_floor_rows)
from .capture import Capture
from .claims import SIGN_UPDATE_COHERENCE
from .claims.core import claims_computed
from .crossover import FLOORED_DIVISOR, Crossover
from .errors import DerivationError
from .graph import Tensor
from .calculus import DecayRadius, Optimizer, stock_class, update_descriptors, update_identity
from .contract import Contract, mismatch
from .decay_reading import DECAY_BOX, DECAY_HORIZON, DecayReading, DecayRun, Reading, readings, run_record, step_shares
from .exponents import ONE, Envelope, Mono, is_envelope
from .linear_filter import Filter
from .sde import (OPTIMUM_TRANSFER, B, D, CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined,
                  parameter_exposures, parameter_schedules)
from .parts import row_steps_mismatch
from .primitives import of
from .primitives.base import floored_sources, forward_eps
from .primitives.route import SelectionTail, Steps, eps_selections
from .solve import (QUALIFYING_KINDS, Derivation, ParamResult, eps_mismatch, eps_sized_for,
                    steps_grow_with_gradient, structure_mismatch)
from .roles import ParamRole, parameter_roles
from .symbolic_betas import Gaps, as_gaps
from .verification import Verification, statuses


# ----- gauges ----------------------------------------------------------------------------------

class Gauge:
    """Where scale sits between a stored weight and its forward multiplier (`MultiplierFree`, `UnitInit`)."""
    name = "gauge"
    unit = False        # executed as unit scaling: unit stored entries, base gains and op constants in the forward

    def multiplier(self, r: ParamResult) -> Mono:
        raise NotImplementedError


class MultiplierFree(Gauge):
    """All width dependence in init std and learning rate; multipliers are 1 (muP Table 3 style,
    `docs/papers/tp5.md:67-76`)."""
    name = "mup"

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE


class UnitInit(Gauge):
    """Every stored weight has unit-scale init; the multiplier carries sigma (u-muP style) and, executed, each use's
    base gain and unit scaling's op constants (`UNIT_BASE_RATIOS`)."""
    name = "unit"
    unit = True

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE if r.sigma is None else r.sigma


def _schedule_factor(base, factor):
    """Compose a coefficient with its schedule without hiding an undetermined premise."""
    if base is None or isinstance(base, Undetermined):
        return base
    if isinstance(factor, Undetermined):
        return factor
    return base + factor


# ----- rendering -------------------------------------------------------------------------------

STEP_FIELDS = ("lr", "eps", "weight_decay")


_READ = object()        # `_read`'s alone


class Confirmed(frozenset):
    """The floored divisors whose own rows `validate.own_floor_rows` held at the build ``at`` (each axis's ratio to the
    base build), or `validate.upstream_floor_rows`: they confirm premises and admit past their branch's end at that
    build alone (`crossings`). It has no public constructor: only the executed check gives one
    (`CheckReading.held_at`), and names alone confirm nothing."""

    def __new__(cls, names, at: Mapping[str, float], read=None):
        if read is not _READ:
            raise ValueError("a Confirmed is an executed check's reading (`validate.own_floor_rows(model).held_at` at "
                             "the build), not built from names")
        found = super().__new__(cls, names)
        found.at = _moved(at)
        return found

    def __eq__(self, other) -> bool:
        return isinstance(other, Confirmed) and frozenset(self) == frozenset(other) and self.at == other.at

    def __ne__(self, other) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash((frozenset(self), tuple(sorted(self.at.items()))))

    def __reduce__(self):
        return _read, (frozenset(self), self.at)

    def _joined(self, op: str, reflected: bool, *others) -> "Confirmed":
        """frozenset's ``op`` (``reflected``: with ``self`` last), bound to the same build: only readings of one
        build combine."""
        if not all(isinstance(other, Confirmed) and other.at == self.at for other in others):
            raise TypeError(f"Confirmed at {self.at} joined with {others!r}: only readings of one build combine")
        sets = [frozenset(other) for other in others]
        operands = (*sets, frozenset(self)) if reflected else (frozenset(self), *sets)
        return _read(getattr(frozenset, op)(*operands), self.at)

    def confirms(self, ratios: Mapping[str, float]) -> bool:
        """Whether it was read at the build ``ratios`` (each axis's ratio to the base build)."""
        return self.at == _moved(ratios)


_JOINS = {**{name: (name, False) for name in ("__or__", "__and__", "__sub__", "__xor__", "union", "intersection",
                                             "difference", "symmetric_difference", "copy")},
         **{f"__r{name}__": (f"__{name}__", True) for name in ("or", "and", "sub", "xor")}}
for _name, (_op, _reflected) in _JOINS.items():      # every frozenset result of a Confirmed keeps its build
    setattr(Confirmed, _name, partialmethod(Confirmed._joined, _op, _reflected))


def _moved(ratios: Mapping[str, float]) -> dict[str, float]:
    return {axis: float(ratio) for axis, ratio in ratios.items() if ratio != 1}


def _read(names, at: Mapping[str, float]) -> Confirmed:
    """The `Confirmed` of a check that executed ``names``' rows at the build ``at``: `validate._row_margins`'s."""
    return Confirmed(names, at, _READ)


@dataclass(frozen=True)
class PastCrossover:
    """A floored divisor's crossover (`far_side.Chain`) or a selection's region (`route.eps_selections`): ``side`` it
    ("past", "below" an onset, "selection": outside ``tail``), where ``branch`` holds, ``fields`` are undetermined
    (``why``) and ``beyond`` holds the far side's coefficients; other fields keep theirs. ``orders``: the moment's
    order per axis (a joint move read along ``axis``); ``premise``: the upstream floored norms its location assumes
    above eps (`assumptions.floor_rows_above_eps`). ``larger_only``: its moment's lower side holds at builds no smaller
    along any axis (`crossover.Crossover.larger_only`): a build smaller along any axis is off it."""
    fields: tuple[str, ...]
    tensor: str
    axis: str
    side: str
    at: float | None        # the crossover's ratio to the base build (None: not derived)
    branch: str             # "eps-dominated" or "eps-free"; a selection's "unselected members"
    orders: tuple[tuple[str, Fraction], ...]
    premise: tuple[str, ...] = ()
    tail: SelectionTail | None = None
    beyond: tuple[tuple[str, Mono | Envelope | None], ...] = ()
    why: str | None = None
    larger_only: bool = False

    def __post_init__(self):
        if self.tail is None and not dict(self.orders).get(self.axis):
            raise ValueError(f"{self.tensor}: its crossover's axis {self.axis!r} is no axis its moment moves on "
                             f"({dict(self.orders)})")

    def _own(self, ratios: Mapping[str, float], confirmed: frozenset[str]) -> bool:
        return (self.tail is None and self.side == "past" and self.branch == "eps-dominated"
                and isinstance(confirmed, Confirmed) and self.tensor in confirmed and confirmed.confirms(ratios))

    def _off(self, ratios, confirmed, reference, steps) -> bool:
        if self.tail is not None:
            return self.tail.refusal(reference or {}, ratios, steps) is not None
        own = dict(self.orders)[self.axis]
        if missing := sorted(axis for axis, _ in self.orders if axis not in ratios):
            raise ValueError(f"{self.tensor}: the ratios {dict(ratios)} omit axes {missing} its crossover moves on: "
                             "name every axis of the build")
        if self.larger_only and any(ratio < 1 for ratio in ratios.values()):
            return True         # its moment's lower side is read at builds no smaller along any axis
        moved = [(Fraction(ratios[axis]), order / own) for axis, order in self.orders]
        if certified.product_is_one(moved):
            return False        # the base build: the branch's own
        read_here = isinstance(confirmed, Confirmed) and confirmed.confirms(ratios)
        at = self.at if not self.premise or (read_here and set(self.premise) <= confirmed) else None
        if at is None:
            return self.side != "past" or certified.sign_of_log(moved) > 0
        if math.isinf(at) or at <= 0:  # boundary: float — a crossover at no positive ratio
            return (self.side == "past") == (at <= 0)
        beyond = certified.sign_of_log([*moved, (Fraction(at), Fraction(-1))])
        return beyond >= 0 if self.side == "past" else beyond < 0

    @property
    def gated(self) -> frozenset[str]:
        """The fields a build on its far side may not apply as the base side's: undetermined, or taking ``beyond``."""
        return frozenset(self.fields) | {name for name, _ in self.beyond}

    def __str__(self) -> str:
        if self.tail is not None:
            return f"{', '.join(self.fields)} undetermined {self.tail}"
        at = "an underived ratio" if self.at is None else f"~{self.at:.3g}x"
        under = f", located under rows of {', '.join(self.premise)} above eps" if self.premise else ""
        under += ", read at builds no smaller along any axis" if self.larger_only else ""
        where = f"{self.side} crossover at {self.axis} {at}{under}: {self.branch} branch of {self.tensor}"
        found = [f"{', '.join(f'{name} = {value}' for name, value in self.beyond)} {where}"] if self.beyond else []
        if self.fields:
            found.append(f"{', '.join(self.fields)} undetermined {where}" + (f" ({self.why})" if self.why else ""))
        return "; ".join(found)


def _downstream(d: Derivation, starts) -> set:
    found = set(starts)
    for op in d.graph.ops:
        if found.intersection(op.inputs):
            found.add(op.output)
    return found


def _past(d: Derivation, rows: Mapping[tuple[str, str], tuple[str, ...]]) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers recorded on ``rows``, each with the fields of the rows it sits on."""
    found: dict[Crossover, tuple[str, ...]] = {}
    for key, fields in rows.items():
        for c in d.crossovers.get(key, ()):
            if c.claim == FLOORED_DIVISOR:
                found[c] = tuple(dict.fromkeys(found.get(c, ()) + fields))
    ops = {op.output.name: op for op in d.graph.ops}

    def orders(name: str) -> tuple[tuple[str, Fraction], ...]:
        op = ops[name]
        moment = forward_eps(op, d.graph, lambda t: d.forward[t.name])[0]
        return tuple((axis, moment.get(axis)) for axis in sorted(moment.axes))

    def premise(c: Crossover) -> tuple[str, ...]:
        if not c.premised:
            return ()
        sources = tuple(o.output.name for o in floored_sources(ops[c.tensor]))
        assert sources, f"{c.tensor}: a premised location names no floored source"
        return sources
    # a crossover the branch holds below (`Crossover.holds`) ends it: past it is off; one it holds above is an onset
    return tuple(PastCrossover(fields, c.tensor, c.axis, "past" if c.holds == "below" else "below", c.crossover,
                               "eps-free" if c.leading == 0 else "eps-dominated",     # the far side's: off the base's
                               orders(c.tensor), premise(c), larger_only=c.larger_only)
                 for c, fields in found.items())


def past_crossovers(d: Derivation, name: str, uses: Sequence[Tensor],
                    selections: Sequence[SelectionTail] = ()) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers on whose far side parameter ``name``'s coefficients are undetermined: the
    forward rows its ``uses`` (their outputs) feed (the multiplier and init the solve reads off them, `rests_on`'s
    closure) and their change rows' and its own gradient row's (the step's coefficients); and its eps operand's
    ``selections`` (`route.eps_selections`), each once."""
    rows = {("forward", t.name): ("multiplier", "init_std") for t in _downstream(d, uses)}
    return (_past(d, rows | {("delta", t.name): STEP_FIELDS for t in uses} | {("param", name): STEP_FIELDS})
            + tuple(PastCrossover(("eps",), tail.tensor, ", ".join(tail.axes), "selection", None, "unselected members",
                                  tail.selected[1], tail=tail)
                    for tail in dict.fromkeys(selections)))


def factor_branches(d: Derivation) -> dict[str, tuple[PastCrossover, ...]]:
    """Per derived factor (`Derivation.factors`), the floored divisors' crossovers on the forward rows it feeds, read
    against their far side (`_continued`): what applying it is checked against (`require_factor_branch`); data, as
    `Rule.past_crossover` is."""
    return _continued(d, _factor_entries(d), _factor_values(d),
                      lambda far: (_factor_values(far), _factor_entries(far)))


def _factor_entries(d: Derivation) -> dict[str, tuple[PastCrossover, ...]]:
    return {name: _past(d, {("forward", t.name): ("factor",) for t in _downstream(d, [d.graph.tensors[name]])})
            for name in d.factors}


def _factor_values(d: Derivation) -> dict[str, dict[str, Mono | Envelope]]:
    return {name: {"factor": value} for name, value in d.factors.items()}


COMPARED = ("multiplier", "init_std") + STEP_FIELDS    # the coefficients a far side's are compared on


def _rule_values(rules: Mapping[str, Rule]) -> dict[str, dict[str, object]]:
    return {name: {field: getattr(rule, field) for field in COMPARED} for name, rule in rules.items()}


Values = Callable[[Derivation], tuple[Mapping[str, Mapping], Mapping[str, tuple[PastCrossover, ...]]]]


def _continued(d: Derivation, entries: Mapping[str, tuple[PastCrossover, ...]], base: Mapping[str, Mapping],
               values: Values) -> dict[str, tuple[PastCrossover, ...]]:
    """``entries`` (by key) read against `far_side.chain`: a field a regime changes takes its coefficient (``beyond``);
    where the chain stops, every field on a crossover still ahead is undetermined from there; past a regime with a
    crossover on another axis the base's entries for that key do not hold, every field, and with a selection they do
    not hold, the fields it names; a larger-only entry keeps its fields undetermined at builds smaller along any axis
    (`_smaller`), which no chain reads. ``base`` and ``values(far)``: by key, each field's coefficient (and a far
    regime's entries)."""
    out = {key: [p if p.tail is not None else _smaller(p) for p in found if p.tail is not None or p.larger_only]
           for key, found in entries.items()}
    recorded: dict[str, dict[tuple, list[PastCrossover]]] = {key: {} for key in entries}
    for key, found in entries.items():
        for p in found:
            if p.tail is None:
                recorded[key].setdefault((p.tensor, p.axis, p.side), []).append(p)
    rendered: dict[frozenset, tuple | str] = {}      # by the branches declared: one render across the axes
    for axis, side in sorted({(p.axis, p.side) for found in entries.values() for p in found if p.tail is None}):
        chain = far_side.chain(d, axis, side)
        why, at, under, ahead, before, last, declared = chain.why, chain.at, chain.premise, chain.ahead, base, None, {}
        for regime in chain.regimes:
            declared |= dict(regime.flipped)
            branches = frozenset(declared.items())
            if branches not in rendered:
                try:
                    rendered[branches] = values(regime.derivation)
                except DerivationError as error:
                    rendered[branches] = f"the far side renders no coefficients: {error}"
            if isinstance(rendering := rendered[branches], str):
                why, at, under, ahead = rendering, regime.at, regime.premise, regime.ahead
                break
            after, own = rendering
            for key in out:
                out[key] += _changed(regime, axis, side, before.get(key), after.get(key))
                fresh = [p for p in own.get(key, ()) if p.tail is None and p.axis != axis
                         and not _covered(p, declared, recorded[key])]
                tails = [p for p in own.get(key, ()) if p.tail is not None and p not in entries[key]]
                out[key] += _unrecorded(regime, axis, side, after.get(key) or before.get(key) or {}, fresh, tails)
            before, last = after, (regime, own)
        stopped = entries if last is None else last[1]
        for key in out:
            out[key] += [_stopped(p, last, why, at, under) for p in stopped.get(key, ()) if p.tail is None
                         and (p.axis, p.side) == (axis, side) and why is not None and p.tensor in ahead]
    return {key: tuple(found) for key, found in out.items()}


def _smaller(p: PastCrossover) -> PastCrossover:
    """A larger-only entry gating the builds smaller along some axis alone: its location moved to where no larger
    build lies past it (`PastCrossover._off` refuses the smaller ones first)."""
    return replace(p, at=math.inf if p.side == "past" else 0.0, beyond=(),
                   why="its moment is read at builds no smaller along any axis only")


def _covered(p: PastCrossover, declared: Mapping[str, str], recorded: Mapping[tuple, list[PastCrossover]]) -> bool:
    """Whether the base's entries for the key (``recorded``, by crossing) hold ``p``, a far regime's entry: the same
    crossing (orders and location equal), or, for a divisor the regime declared, its own crossing back: a recorded one
    reversed, the same moment (orders equal) meeting eps at the same ratio. The far location comes from the far
    derivation's own crossover reading, so it is usually that ratio rounded toward the other side (equal or adjacent
    floats, `certified.bound`), not always: a miss over-gates."""
    if any(q.orders == p.orders and q.at == p.at for q in recorded.get((p.tensor, p.axis, p.side), ())):
        return True
    back = recorded.get((p.tensor, p.axis, {"past": "below", "below": "past"}[p.side]), ())
    return p.tensor in declared and any(q.orders == p.orders and _rounded_alike(q.at, p.at) for q in back)


def _rounded_alike(a: float | None, b: float | None) -> bool:
    """Whether two locations are one ratio's roundings toward opposite sides (None: both not derived)."""
    if a is None or b is None:
        return a is b
    return b in (a, math.nextafter(a, b))     # boundary: float — two directed roundings compared


def _unrecorded(regime: far_side.Regime, axis: str, side: str, fields: Mapping, fresh: list[PastCrossover],
                tails: list[PastCrossover]) -> list[PastCrossover]:
    """Past ``regime``, every field undetermined where its own entries ``fresh`` cross on other axes than ``axis``
    where the base's entries for the key do not (their chains start from the base's regime, not this one), and the
    fields a selection names where its ``tails`` are not the base's."""
    tensor, branch = regime.flipped[0]          # the gate's location is the regime's start, where all flip together
    flips = ", ".join(name for name, _ in regime.flipped)

    def gate(names, why):
        return PastCrossover(tuple(names), tensor, axis, side, regime.at, branch, regime.orders[tensor],
                             regime.premise, why=f"past the flip of {flips}, {why}")

    if not fields:      # the key has no coefficient on either side: nothing to gate
        return []
    found = [gate(t.fields, f"the far side reads a selection the base does not: {t}") for t in tails]
    if fresh:
        crossings = ", ".join(f"{p.tensor} along {p.axis} ({p.side})" for p in fresh)
        found.append(gate(fields, f"the far side crosses where the base records no crossover: {crossings}"))
    return found


def _stopped(p: PastCrossover, last, why: str, at: float | None, under: tuple[str, ...]) -> PastCrossover:
    """``p`` (the base's entry, or ``last``'s regime's own) undetermined with ``why`` where its chain stops: a far
    regime's own location is off the base build's, so it gates from ``at`` (`far_side.Chain.at`) under that location's
    premise ``under``."""
    if last is None:
        return replace(p, why=why)
    return replace(p, at=at, premise=under, beyond=(), why=why)


def _changed(regime: far_side.Regime, axis: str, side: str, before: Mapping | None,
             after: Mapping | None) -> list[PastCrossover]:
    """One key's crossovers at ``regime``'s start: its coefficients ``before`` it against ``after`` (None: no such
    key on that side, every field the other side has undetermined), compared as symbolic exponent expressions. A rule
    still emits its base coefficient; ``beyond`` serves diagnostics and refusals only."""
    out = []
    for tensor, branch in regime.flipped:
        if before is None or after is None:
            fields, beyond = tuple(before or after or ()), ()
            why = f"the {'far side' if after is None else 'regime before it'} derives no such coefficient"
        else:
            moved = [name for name in before if before[name] != after[name]]
            fields = tuple(name for name in moved if isinstance(before[name], Undetermined)
                           or isinstance(after[name], Undetermined))
            beyond = tuple((name, after[name]) for name in moved if name not in fields)
            why = "; ".join(f"far side: {after[name].reason}" for name in fields
                            if isinstance(after[name], Undetermined)) or None
        if fields or beyond:
            out.append(PastCrossover(fields, tensor, axis, side, regime.at, branch, regime.orders[tensor],
                                     regime.premise, beyond=beyond, why=why))
    return out


def require_factor_branch(branches: Mapping[str, tuple[PastCrossover, ...]], names, ratios: Mapping[str, float],
                          confirmed: frozenset[str] = frozenset()) -> tuple[Stated, ...]:
    """Refuse applying derived factors ``names`` at ``ratios`` where a build there may lie off the branch of a floored
    divisor on a forward row they feed (``branches``: their derivation's `factor_branches`; ``confirmed``: as
    `require_branch`); else what the admitted ones rest on (`crossings`)."""
    if unknown := [name for name in names if name not in branches]:
        raise ValueError(f"derived factors {unknown} have no branches: pass their derivation's `factor_branches`")
    split = {name: crossings([p for p in branches[name] if p.gated], ratios, confirmed) for name in names}
    if off := [f"{name}: {p}" for name, (crossed, _) in split.items() for p in crossed]:
        raise DerivationError(f"derived factors at ratios {dict(ratios)}: {'; '.join(off)}")
    return tuple(dict.fromkeys(s for _, told in split.values() for s in told))


def require_branch(rule: Rule, ratios: Mapping[str, float], fields: tuple[str, ...],
                   confirmed: frozenset[str] = frozenset(), reference: Mapping[str, float] | None = None,
                   steps: Steps = None) -> tuple[Stated, ...]:
    """Refuse applying ``rule``'s ``fields`` at ``ratios`` where a build there may lie off the branch they rest on (past
    a crossover where they are undetermined or take the far side's coefficients, `PastCrossover.gated`); else what the builds admitted past a branch's end rest on (`crossings`), to be carried with the coefficients
    applied there. ``confirmed``: the floored divisors whose rows a build at ``ratios`` was shown above eps
    (`CheckReading.held_at` of `validate.upstream_floor_rows` or `validate.own_floor_rows` there, either: the same
    statistic), checked against that build; names alone are refused (`crossings`). ``reference``: the build the base
    values hold at, ``steps``: the run's steps there."""
    crossed, told = crossings([p for p in rule.past_crossover if p.gated & set(fields)], ratios, confirmed,
                              reference, steps)
    if crossed:
        off = [str(p) if p.tail is None else f"{p}: {p.tail.refusal(reference or {}, ratios, steps)}" for p in crossed]
        hint = "".join(f"; {p.tensor} is admitted where `validate.own_floor_rows` executed at this build (the "
                       "engine's model of the graph there, `ShippedModel` with ratios) holds it (pass "
                       "its `CheckReading.held_at` as confirmed)"
                       for p in crossed if p.side == "past" and p.branch == "eps-dominated")
        raise DerivationError(f"{rule.param} at ratios {dict(ratios)}: {'; '.join(off)}{hint}")
    return told


def crossings(crossovers, ratios: Mapping[str, float], confirmed: frozenset[str] = frozenset(),
              reference: Mapping[str, float] | None = None,
              steps: Steps = None) -> tuple[list[PastCrossover], tuple[Stated, ...]]:
    """The ``crossovers`` a build at ``ratios`` (to the base build, where the branch is selected; every axis the
    moment moves on named, else refused) may lie off the branch of, and what it rests on past those its own rows admit
    it past (`assumptions.own_floor_rows`: ``confirmed`` a `Confirmed` naming the divisor at that build). Off: the
    ratio along ``axis`` moving the moment as far as ``ratios`` do lies beyond the crossover, decided exactly on the
    floats (`certified`), or any axis below 1 where `larger_only`; a premised location only where ``confirmed`` holds
    its premise at that build. A selection's: a transfer to it from ``reference``, the build the base values hold at
    (None: the base build), of a run ``steps`` long there, that its tail refuses (`SelectionTail.refusal`).
    ``confirmed`` is an executed check's reading or empty: anything else is refused, no check having run."""
    if not isinstance(confirmed, Confirmed) and confirmed != frozenset():
        raise ValueError(f"confirmed {confirmed!r}: not an executed check's reading at the build "
                         "(`CheckReading.held_at` of `validate.own_floor_rows` or `validate.upstream_floor_rows`)")
    off = [(p, p._own(ratios, confirmed)) for p in crossovers if p._off(ratios, confirmed, reference, steps)]
    return [p for p, own in off if not own], tuple(dict.fromkeys(own_floor_rows(p.tensor) for p, own in off if own))


class Status(Enum):
    """Whether a rule's parameter is stepped: frozen by the user, not stepped by the derivation
    (`Derivation.unstepped`: loss-invariant), or reached by no loss (`UNREACHED_PARAMETER`: no init either)."""
    STEPPED = "stepped"
    FROZEN = "frozen"
    UNSTEPPED = "unstepped"
    UNREACHED = "unreached"


@dataclass
class Rule:
    """One parameter's rendered coefficients (`parameterize`): exponents of its multiplier, init std, lr, eps, weight
    decay and 1 - beta clocks over the scaling axes, and what they rest on (``assumes``, ``verification``)."""
    param: str
    shape: str
    multiplier: Mono | Envelope
    init_std: Mono | Envelope | None               # None: zero init (an unreached parameter's: no init)
    lr: Mono | Envelope | Undetermined | None      # None: a frozen parameter, never optimised
    eps: Mono | Envelope | Undetermined | None
    weight_decay: Mono | Envelope | Undetermined | None = ONE
    one_minus_beta1: Mono | Envelope | None = ONE
    one_minus_beta2: Mono | Envelope | None = ONE
    exposure: Exposure = field(default_factory=Exposure, kw_only=True)
    assumes: tuple[Stated, ...] = field(default=(), kw_only=True)
    decided: tuple[Decided, ...] = field(default=(), kw_only=True)    # obligations decided at this use, under a guard
    corrector_status: CorrectorStatus | None = field(default=None, kw_only=True)
    offset_certificate_status: CertificateStatus | None = field(default=None, kw_only=True)
    biased_drift: str | None = field(default=None, kw_only=True)
    augmented_state: str | None = field(default=None, kw_only=True)
    memory_class: str | None = field(default=None, kw_only=True)
    response_source: str | None = field(default=None, kw_only=True)
    gradient_coupled_l2: bool = field(default=False, kw_only=True)
    capture: Capture | None = field(default=None, kw_only=True)    # its input-capture certificate (`capture`)
    # the premises (of ``assumes``) qualifying its `PRODUCT_COEFFICIENTS` (`coefficient_premises`); empty: none
    qualified_by: tuple[Stated, ...] = field(default=(), kw_only=True)
    role: ParamRole | None = field(kw_only=True)    # None: not derived (the multi-axis check graph)
    # the `torch.optim` class that executes its step from its group's scalars (`Transform.stock` of a plain step: no
    # manifold or coupled L2); None: `EngineOptimizer` only
    stock: str | None = field(kw_only=True)
    status: Status = field(kw_only=True)
    unit: bool = field(default=False, kw_only=True)     # rendered by a unit gauge (`Gauge.unit`)
    update: tuple | None = field(default=None, kw_only=True, compare=False)  # rendered optimizer (`calculus.update_descriptor`)
    # (transform name, on a manifold), rendered or loaded (`calculus.update_identity`): `stock` is checked by it
    update_identity: tuple[str, bool] | None = field(default=None, kw_only=True, compare=False)
    # the floored divisors' crossovers past which its fields are undetermined (`past_crossovers`)
    past_crossover: tuple[PastCrossover, ...] = field(default=(), kw_only=True, compare=False)
    # the optimizer contract its coefficients were derived under (`Derivation.contract`), which `param_groups` executes
    # against; None: no contract (rendered from a derivation without one, built by hand, or loaded without one)
    contract: Contract | None = field(default=None, kw_only=True, compare=False)
    # by coefficient with a value, how it is verified (`verification.statuses`); None: not rendered by `parameterize`
    verification: Mapping[str, Verification] | None = field(default=None, kw_only=True, compare=False)
    # the derivation's refusals naming it (`NotDerived`): its coefficients are not derived, so `rule_for` refuses it
    refused: tuple[str, ...] = field(default=(), kw_only=True)
    # one copy's step over what it stores (`decay_reading.step_shares`); None: not stepped
    step_share: Mono | Envelope | Undetermined | None = field(default=None, kw_only=True)
    # where the step share is below 1 and a run is declared: the reading its weight decay takes (None: undetermined
    # in c, or no run) and both readings with where each holds (`decay_reading.readings`)
    decay_reading: DecayReading | None = field(default=None, kw_only=True)
    decay_readings: tuple[Reading, ...] = field(default=(), kw_only=True)
    # the claim of the step-one crossover its lr envelope's two branches meet at (`_lr_crossovers`; empty: none)
    lr_crossovers: tuple[str, ...] = field(default=(), kw_only=True)


# the coefficients `parameterize` computes from sigma / mu / alpha (the 1 - beta clocks are not)
PRODUCT_COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay")
COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def unit_rules(rules: Mapping[str, Rule]) -> bool:
    """Whether ``rules`` are rendered by a unit gauge (`Gauge.unit`), so execution is unit scaling; mixed is refused."""
    units = {r.unit for r in rules.values()}
    if len(units) > 1:
        raise ValueError("the rules mix a unit gauge's and another gauge's: render them with one gauge")
    return units == {True}


def unit_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """`UNIT_BASE_RATIOS`, if ``rules`` are executed as unit scaling (`unit_rules`)."""
    return (UNIT_BASE_RATIOS,) if unit_rules(rules) else ()


def unreached_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """`UNREACHED_PARAMETER`, if any of ``rules`` is for such a parameter."""
    return (UNREACHED_PARAMETER,) if any(r.status is Status.UNREACHED for r in rules.values()) else ()


def coefficient_premises(d: Derivation) -> dict[str, tuple[Stated, ...]]:
    """By coefficient owner, every parameter (stepped, frozen or not stepped) and every derived factor (a free module's
    or a marker's multiplier), the premises under which its sigma / mu / alpha are not checked maximal (a per-axis
    product kept, a built share bounded: `solve.QUALIFYING_KINDS`); empty: none. The one source of `Rule.qualified_by`,
    `rules_data`'s premises and `codegen.generate`'s. A factor named as a parameter (its op's output) shares its
    premises."""
    return {name: tuple(s for s in d.param_stated.get(name, ()) if s.name in QUALIFYING_KINDS)
            for name in (*d.source.params, *d.factors)}


def qualified_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """Every premise qualifying any of ``rules``' coefficients (`Rule.qualified_by`), once each."""
    return tuple(dict.fromkeys(s for r in rules.values() for s in r.qualified_by))


def rule_for(rules: Mapping[str, Rule], name: str, trainable: bool) -> Rule:
    """The rule of parameter ``name`` to apply; a parameter the derivation gave none, or whose coefficients it refused
    (`Rule.refused`), is refused."""
    if name not in rules:
        raise DerivationError(f"missing rule for {'trainable' if trainable else 'frozen'} parameter {name!r}: "
                              "the derivation gave it none (`Derivation.issues`)")
    if rules[name].refused:
        raise DerivationError(f"{name}: its coefficients are not derived: {rules[name].refused[0]}")
    return rules[name]


def refusal(d: Derivation, optimizer: Optimizer,
            training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> Exception | None:
    """The error `parameterize` refuses ``d`` with under ``optimizer`` and ``training`` (None: it renders it)."""
    if d.assumptions.grown_starts and steps_grow_with_gradient(d.graph, optimizer):
        streams = ", ".join(d.assumptions.grown_starts)
        return ValueError(f"the derivation reads streams {streams} at their start's change, which a step growing with "
                          "the gradient does not support: derive it with derive_for(graph, optimizer), which reads "
                          "them at their init")
    if (why := row_steps_mismatch(d, optimizer) or eps_mismatch(d, optimizer)
            or structure_mismatch(d, optimizer)) is not None:
        return ValueError(f"{why}: derive it again with derive_for(graph, {optimizer.name})")
    for name, recorded in (d.contract or {}).items():   # its capture data and premises are the recorded optimizer's
        r = d.params[name]
        if (why := mismatch(recorded, optimizer, r.param, r.geometry)) is not None:
            return ValueError(f"{name}: the derivation was {why}")
    if not d.settled:
        return DerivationError("coefficients not derived: the derivation's fixed points did not settle ("
                               + "; ".join(d.unsettled) + ")")
    if training and d.graph.positions.axes & (B + D).axes:
        return ValueError(f"graph positions {d.graph.positions} grow with the training batch/tokens; they must be per "
                          "token")
    for name, r in d.params.items():
        if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry):
            if training is None:
                return ValueError(f"{name}: gradient-coupled L2 requires batch/duration training assumptions")
            if r.sigma is None:
                return ValueError(f"{name}: gradient-coupled L2 requires a derived parameter scale")
    return None


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE, run: DecayRun | None = None) -> dict[str, Rule]:
    """Render a derivation as optimizer hyperparameter rules.

    Args:
        d: Derived parameter scales and their stated assumptions.
        optimizer: Optimizer descriptor whose update calculus determines lr and damping.
        gauge: Placement of scale between stored weights and forward multipliers.
        training: Optional SDE-matching batch/duration factors for lr, eps, weight decay,
            and 1 - beta.
        decay_radius: Scale maintained by coupled weight decay.
        run: The declared base run, whose horizon c chooses the decay reading of groups whose step share is below 1.

    Returns:
        A rule for each parameter name. The result assumes the graph, optimizer,
        gauge, and every item in ``d.stated`` describe the executed model.

    Weight decay (PyTorch-coupled) holds each weight's equilibrium norm at a scale (claim
    `weight_decay_equilibrium`, `Optimizer.weight_decay`): ``decay_radius`` "update" (default) puts it at the
    step scale, so ratio = 1 and lr wd is one horizon for every group; "init" holds the random-walk radius. A
    zero-init weight under "init" falls back to "update".
    Under "update", a group whose step share is below 1 keeps the horizon reading and states its box without ``run``;
    with it, `decay_reading.readings` chooses. Weight-relative steps and gradient-coupled L2 keep their own decay.
    A frozen or unstepped parameter (`Derivation.unstepped`, with why) gets no optimizer hyperparameters (all None); a
    dropped one has no multiplier and a zero init, or no init at all if no loss reaches it (`UNREACHED_PARAMETER`);
    `Rule.status` says which.
    A derivation whose sliced parameters' row-block steps or whose eps sizes are not ``optimizer``'s
    (`parts.row_steps_mismatch`, `solve.eps_mismatch`), or whose fixed points did not settle (`Derivation.unsettled`:
    its scales rest on no fixed point), is refused; one derived without an optimizer has its eps sized for this one
    (`solve.eps_sized_for`, as ``derive(optimizer=...)`` sizes them). Each rule carries how its coefficients are
    verified (`Rule.verification`) and the refusals naming it (`Rule.refused`).
    """
    if not isinstance(d, Derivation) or not isinstance(optimizer, Optimizer):
        raise TypeError("parameterize takes derive_for(graph, optimizer)'s Derivation and the same engine optimizer "
                        "descriptor (e.g. tensor_engine.ADAM)")
    with claims_computed() as read:
        rules = _rendered(d, optimizer, gauge, training, decay_radius, run)
    for name, found in statuses(d, rules, read).items():
        rules[name].verification = found
    for name, rule in rules.items():        # a hint on executing the rule, not a claim it computes from
        rule.lr_crossovers = _lr_crossovers(d, name, rule.lr)
        rule.contract = (d.contract or {}).get(name)
    for issue in d.issues:
        for name in issue.params if isinstance(issue, NotDerived) else ():
            if name not in rules:
                raise DerivationError(f"a refusal names {name!r}, which has no rule: {issue}")
            rules[name].refused += (str(issue),)
    return rules


def _rendered(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius, run) -> dict[str, Rule]:
    """`_rendered_rules`, each rule's crossovers read against their far side (`_continued`)."""
    rules = _rendered_rules(d, optimizer, gauge, training, decay_radius, run)
    def values(far):
        found = _rendered_rules(far, optimizer, gauge, training, decay_radius, run)
        return _rule_values(found), {name: rule.past_crossover for name, rule in found.items()}

    entries = {name: rule.past_crossover for name, rule in rules.items()}
    past = _continued(d, entries, _rule_values(rules), values)
    for name, rule in rules.items():
        rule.past_crossover = past[name]
        if _continues(d, entries[name], past[name]):
            rule.assumes = tuple(dict.fromkeys(rule.assumes + (FAR_SIDE_CONTINUATION,)))
    return rules


def _continues(d: Derivation, entries: tuple[PastCrossover, ...], past: tuple[PastCrossover, ...]) -> bool:
    """Whether a key's coefficients past a crossover rest on its far side: a field it changes (``beyond``), or a field
    the base's ``entries`` gate that a derived regime keeps and ``past`` (the continued entries) no longer gates."""
    if any(p.beyond for p in past):
        return True
    for p in entries:
        if p.tail is None and far_side.chain(d, p.axis, p.side).regimes:
            gated = {name for q in past if (q.axis, q.side) == (p.axis, p.side) for name in q.fields}
            if set(p.fields) - gated:
                return True
    return False


def _rendered_rules(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius,
                    run) -> dict[str, Rule]:
    if (error := refusal(d, optimizer, training)) is not None:
        raise error
    radius = DecayRadius(decay_radius).value
    if run is not None and radius != DecayRadius.UPDATE.value:
        raise ValueError(f"a declared run chooses between the horizon and fixed-point readings of the update radius; "
                         f"decay_radius {radius!r} is a reading of its own")
    if run is not None and training is not None:
        raise ValueError("a declared decay run reads the base recurrence (1 - lr wd)^steps; batch / duration "
                         "schedules hold lr wd steps, not that retention, so the transferred readings are not derived")
    d = eps_sized_for(d, optimizer)
    rules = {}
    invariant = None        # the exactly scale-invariant parameters, found once where a decay needs them
    per_token = (PER_TOKEN_POSITIONS,) if d.graph.positions != ONE else ()
    unit_base = (UNIT_BASE_RATIOS,) if gauge.unit else ()     # where a stepped rule's base lr and eps act
    exposures = parameter_exposures(d.graph, d.trained_uses)
    roles = parameter_roles(d.graph)
    coupled = {name: r for name, r in d.params.items()
               if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry)}
    schedules = {} if training is None else parameter_schedules(
        d, optimizer, training, {name: r.sigma - gauge.multiplier(r) for name, r in coupled.items()})
    descriptors = update_descriptors(optimizer, d.params)
    selections, outputs = eps_selections(d, optimizer), {}
    for op in d.graph.ops:
        if op.param is not None:
            outputs.setdefault(op.param.name, []).append(op.output)
    premises = coefficient_premises(d)
    shares = step_shares(d)
    unruled = [name for name in d.unstepped if name not in d.params]
    source_roles = parameter_roles(d.source) if unruled else {}
    for name in unruled:
        status = Status.UNSTEPPED if name in d.dropped else Status.UNREACHED
        rules[name] = Rule(name, _shape(d.source.params[name]), ONE, None, None, None, None, None, None,
                           assumes=tuple(dict.fromkeys(d.unstepped[name] + premises[name])),
                           qualified_by=premises[name],
                           role=source_roles[name], stock=None, status=status, unit=gauge.unit)
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        init = None if r.sigma is None else r.sigma - alpha
        if r.mu is None:                    # frozen, or not stepped (`Derivation.unstepped`): its init only
            status = Status.UNSTEPPED if name in d.unstepped else Status.FROZEN
            past = tuple(replace(p, fields=fields) for p in past_crossovers(d, name, outputs[name])
                         if (fields := tuple(f for f in p.fields if f not in STEP_FIELDS)))
            rules[name] = Rule(name, _shape(r.param), alpha, init, None, None, None, None, None,
                               assumes=tuple(dict.fromkeys(d.unstepped.get(name, ()) + premises[name])),
                               qualified_by=premises[name], role=roles[name], stock=None,
                               status=status, unit=gauge.unit, past_crossover=past)
            continue
        extra = schedules.get(name)
        coupled_l2 = name in coupled
        lr, eps = optimizer.lr(r, alpha), optimizer.eps(r, alpha)
        wd = optimizer.weight_decay(r, lr, radius)
        transform = optimizer.transform_for(r.param, r.geometry)
        reading, alternatives, decay_box, chosen = None, (), (), ()
        share = shares.get(name)
        lazy = share is not None and share != ONE and isinstance(wd, Mono | Envelope)
        if lazy and radius == DecayRadius.UPDATE.value and not coupled_l2 and not transform.weight_relative:
            if run is None:
                decay_box = (DECAY_BOX, DECAY_HORIZON)
            else:
                if invariant is None:
                    from .rescaling import scale_invariant      # rescaling imports this module
                    invariant = scale_invariant(d.graph, optimizer)
                wd, reading, alternatives, decay_box = readings(name, wd, share, run, name in invariant)
                chosen = (run_record(run),) if reading is not None else ()
        beta1, beta2 = ONE, ONE
        if extra:
            lr = _schedule_factor(lr, extra.lr)
            beta1, beta2 = extra.one_minus_beta1, extra.one_minus_beta2
            wd = _schedule_factor(wd, extra.weight_decay)
            alternatives = tuple(replace(a, weight_decay=_schedule_factor(a.weight_decay, extra.weight_decay))
                                 for a in alternatives)
            eps = _schedule_factor(eps, extra.eps)
            if coupled_l2:
                wd = (extra.weight_decay_gradient_coupled if isinstance(extra.weight_decay_gradient_coupled, Undetermined)
                      else alpha + r.grad + extra.weight_decay_gradient_coupled)
        decayed = wd is not None and not isinstance(wd, Undetermined) and not coupled_l2
        capture = d.capture.get(name)
        manifold = optimizer.manifold_for(r.param, r.geometry)
        # certificates hold for the derivation's contract, which `refusal` requires; they rest on execution arithmetic
        exchanges = tuple(EXCHANGE_EXECUTION_ARITHMETIC for c in d.exchange_certificates if name in c.params)
        stated = (d.param_stated.get(name, ()) + exchanges
                  + tuple(s for tail in selections.get(name, ()) for s in tail.under))
        # a determined SDE lr factor is a trajectory match; transferring a tuned optimum with it is stated on top
        transfer = () if extra is None or isinstance(extra.lr, Undetermined) else (OPTIMUM_TRANSFER,)
        # an eps at an onset reading below the trained gradient, scaled by the training noise's batch law
        onset_eps = (() if extra is None or eps is None or r.eps_gradient is None or r.grad.le(r.eps_gradient)
                     else (ONSET_EPS_SCHEDULE,))
        scheduled = () if extra is None else extra.assumes + per_token + transfer + onset_eps
        decay = ()
        decided = chosen + (() if extra is None else extra.decided)
        if decayed:
            # `decay_tangent_momentum`'s step: a constant eta (not weight-relative) times a one-pole linear filter,
            # with no projection after it (a manifold or ball changes the recurrence)
            betas = Gaps.betas()
            tangent = (manifold is None and transform.linear and not transform.weight_relative and beta1 == ONE
                       and one_pole(transform.momentum_filter(betas), betas))
            if tangent and invariant is None:
                from .rescaling import scale_invariant      # rescaling imports this module
                invariant = scale_invariant(d.graph, optimizer)
            # the fixed-point reading's coherent learned part has K_a = (1 + a) / (1 - a): `DECAY_FIXED_POINT` replaces both
            coherent = reading is DecayReading.FIXED_POINT
            if tangent and name in invariant and not coherent:     # decided at this use: `decay_tangent_momentum`
                decided += (Decided(DECAY_EQUILIBRIUM_TANGENT.name, Decision.DERIVED,
                                    "decay_tangent_momentum: a one-pole linear step on an exactly scale-invariant "
                                    "weight"),)
            equilibrium = () if coherent or (tangent and name in invariant) else (DECAY_EQUILIBRIUM,)
            decay = (DECAY_STEP_STATIONARITY,) + equilibrium
        rules[name] = Rule(name, _shape(r.param), alpha, init, lr, eps, wd, beta1, beta2,
                           assumes=tuple(dict.fromkeys(scheduled + stated + decay + decay_box + unit_base)),
                           decided=decided,
                           corrector_status=None if extra is None else extra.corrector_status,
                           offset_certificate_status=None if extra is None else extra.offset_certificate_status,
                           biased_drift=None if extra is None else extra.biased_drift,
                           augmented_state=None if extra is None else extra.augmented_state,
                           memory_class=None if extra is None else
                           optimizer.rule_data_for(r.param, r.geometry).memory_class.value,
                           response_source=None if extra is None else extra.response_source,
                           gradient_coupled_l2=coupled_l2, capture=capture, exposure=exposures[name],
                           qualified_by=premises[name],
                           role=roles[name], stock=stock_class(optimizer, r.param, r.geometry),
                           status=Status.STEPPED,
                           unit=gauge.unit, update=descriptors[name],
                           update_identity=update_identity(descriptors[name]), step_share=share,
                           past_crossover=past_crossovers(d, name, outputs[name], selections.get(name, ())),
                           decay_reading=reading,
                           decay_readings=alternatives)
    return {name: rules[name] for name in d.source.params if name in rules}


def _lr_crossovers(d: Derivation, name: str, lr) -> tuple[str, ...]:
    """The claim of the step-one crossover ``lr``'s branches meet at where it is structurally the min of that
    crossover's two branches (`finite_width.sign_branches`: a declared P_eff decides its branch), else none."""
    matched = is_envelope(lr) and finite_width.sign_branches(d, name, lr) is not None
    return (SIGN_UPDATE_COHERENCE.name,) if matched else ()


def one_pole(filt: Filter, betas) -> bool:
    """Whether the filter is m_t = beta m_{t-1} + c g_t (heavy ball, an EMA, or no memory): h_k = h_0 beta^k, with
    the pole beta one of ``betas`` (declared in [0, 1))."""
    return len(filt.taps) == 1 and all(len(filt.tails) == 1 and as_gaps(c) == as_gaps(filt.taps[0])
                                       and any(as_gaps(r) == b for b in betas) for c, r in filt.tails)


def _shape(param) -> str:
    return " x ".join(dim.name for dim in param.shape)


def format_table(rules: dict[str, Rule]) -> str:
    """Display symbolic coefficients from :func:`parameterize` as a plain-text table; a ``*`` marks a rule whose
    `PRODUCT_COEFFICIENTS` are qualified (`Rule.qualified_by`), a ``+`` one resting on `UNIT_LOSS_GRADIENT`, a ``^``
    one with fields valid only on one side of a floored divisor's crossover (`Rule.past_crossover`), a ``!`` one the
    derivation refuses (`Rule.refused`: its coefficients are not derived), each with its footer. A traced shape names
    each dim by its base size: ``n4`` scales along an axis, ``f8`` is fixed."""
    if not isinstance(rules, Mapping):
        raise TypeError("format_table takes the rules parameterize(derivation, optimizer) returns")
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta1", "1-beta2")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    def name(r) -> str:
        return (r.param + "*" * bool(r.qualified_by) + "+" * (UNIT_LOSS_GRADIENT in r.assumes)
                + "^" * bool(r.past_crossover) + "!" * bool(r.refused))

    rows = [header] + [(name(r), r.shape, str(r.multiplier),
                        "0" if r.init_std is None else str(r.init_std), cell(r.lr), cell(r.eps),
                        cell(r.weight_decay), cell(r.one_minus_beta1), cell(r.one_minus_beta2))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if any(r.qualified_by for r in rules.values()):
        lines.append(f"* {MAXIMALITY_UNCHECKED} (Rule.qualified_by)")
    lines += [f"^ {r.param}: {p}" for r in rules.values() for p in r.past_crossover]
    if any(UNIT_LOSS_GRADIENT in r.assumes for r in rules.values()):
        lines.append(f"+ {UNIT_LOSS_GRADIENT.name}: {UNIT_LOSS_GRADIENT.statement} (Rule.assumes)")
    lines += [f"! {r.param}: not derived, not to be applied: {reason}" for r in rules.values() for reason in r.refused]
    lines += [f"{r.param}: its lr's branch depends on the build's sizes ({', '.join(r.lr_crossovers)} crossover); "
              "declare P_eff (finite_width.declare); finite_width.moving decides the branch for given builds"
              if r.lr_crossovers else f"{r.param}: its lr's branch depends on the build's sizes, which no declared "
              "input decides" for r in rules.values() if is_envelope(r.lr)]
    return "\n".join(lines)
