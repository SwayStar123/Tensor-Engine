"""Each emitted coefficient's executed conformance per scaling axis (`module_conformance`, `verification.Outcome`).

The checks of the quantities a coefficient sets read it (`READS`); one credits it only on the sides it identifies
(`identified`: the coefficient's exponent off by `ALTERNATIVE` moves the check's derived exponent beyond what its gate
fails at `POWER`). Each cell names the regime its verdict covers (`Cell.regime`): every check observes the init or the
first step, so a step coefficient (lr, eps, decay) passes at its onset only, its trained regime (a gradient that grows,
a later step) unchecked, and a gradient compared with the training reading is still a first-step observation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace

from .assumptions import UPPER_ONLY_EPS, GradientScale
from .calculus import step_degree
from .exponents import Mono
from .parameterization import COEFFICIENTS
from .sde import Undetermined
from .verification import Outcome
from .validate import (DEPARTURE, POWER, SLOPE_ROUNDING, SMALL_SIZES, Finding, ModuleConformance, _structural_zeros,
                       UNSOLVED, Unresolved, engine_slope, own_change, param_uses)
from .readings import reading

# coefficient -> the quantities that read it: on a use's output (`ON_USES`) or on the parameter (the rest)
# (the first displacement, "update", is made effective by the multiplier: the lr and multiplier cells share it)
READS = {"init_std": ("forward", "init"), "multiplier": ("forward", "init", "own", "param", "update"),
         "lr": ("delta", "own", "step", "signal", "update"), "eps": ("eps", "damped", "signal", "built"),
         "weight_decay": ("decay", "signal"), "one_minus_beta1": (), "one_minus_beta2": ()}
ON_USES = frozenset({"forward", "delta"})
# the parameter scales a coefficient moves (`rules.ParamScales`; a step's grown part moves with it)
MOVES = {"init_std": ("sigma",), "lr": ("mu", "grown"), "multiplier": ("sigma", "mu", "grown")}
# checks of a coefficient's execution or of the law it follows, never of its value: consistency at best
CONSISTENCY = {
    "init": "its executed init scale is the derived one (its effect on its uses is not isolated)",
    "eps": "the emitted eps follows the optimizer's eps law at the measured gradient",
    "built": "the optimizer built executes the rendered eps at every ratio (`validate.rendered_eps`)",
    "decay": "the first step's decay is within the whole step's change (the equilibrium radius the rule sizes it at "
             "is not measured)",
    "step": "its own step is within the whole step's change"}
SIDES = ("larger", "smaller")
# the coefficient error a credited side is shown to detect: half a power of the axis in its exponent, read at that shift
ALTERNATIVE = 0.5
UNREAD = {"one_minus_beta1": "no check reads the moment clocks (a measured run's first steps are bias-corrected)",
          "one_minus_beta2": "no check reads the moment clocks (a measured run's first steps are bias-corrected)"}
STEP_COEFFICIENTS = ("lr", "eps", "weight_decay")     # observed at the first step only (`Cell.regime`)
COVERED = {Outcome.CONSISTENT, Outcome.BOUNDED, Outcome.ONSET, Outcome.PASSED}     # what credits a cell
UNEXERCISED = (f"its eps rests on `{UPPER_ONLY_EPS.name}`: rows check its execution, none its derived exponent "
               "(#586 credits the structural worst case)")
INIT, FIRST_STEP = "init", "first step"     # the regime a coefficient's checks observe (`Cell.regime`)
TRAINED_UNCHECKED = ("trained regime unchecked: its checks observe the first step (a gradient law that holds there and "
                     "fails once the gradient grows is not seen)")
TRAINING_READING = ("its first-step gradient is compared with the training reading, which a first step cannot "
                    "confirm")
GRADIENT_CHECKS = frozenset({"param", "eps"})   # the checks comparing the measured gradient with a reading
# the checks whose derived exponent is a coefficient's plus a reading: moved one for one by it
DIRECT = {"param": "multiplier", "damped": "eps"}


@dataclass(frozen=True)
class Cell:
    status: Outcome
    reason: str = ""                # what was measured or not, and why
    checks: tuple[str, ...] = ()    # the checks reading it (`Check.__str__`)
    regime: str = ""                # what its checks observe: the init, or the first step (trained regime unchecked)
    lost: tuple[tuple[Unresolved, str], ...] = ()   # its rows measured but not read, by kind, either sweep's


def _outcome(check, level: float) -> Outcome:
    if check.refuted is not None:           # the run refutes the premise its derived exponent rests on, as `gate`
        return Outcome.FAILED
    if check.undetermined is not None:
        return Outcome.UNDETERMINED
    if check.failure(SMALL_SIZES, level) is not None:
        return Outcome.FAILED
    if check.unmeasured is not None:        # units the run could not read: unresolved, as `gate` leaves it
        return Outcome.UNDETERMINED
    if not isinstance(check, Finding) and check.power(DEPARTURE, level) < POWER:
        return Outcome.UNDERPOWERED
    return Outcome.BOUNDED if check.side is not None else Outcome.PASSED


def cleared(sits: tuple[float, float], accepts: tuple[float, float], move: float) -> bool:
    """Whether ``move`` takes every true error a correct row may hold (``sits``, `Check.unfaulted`) out of what its gate
    accepts (``accepts``, `Check.acceptance`) by `DEPARTURE`, what the powered gate fails at `POWER`."""
    past = sits[0] + move - accepts[1] if move > 0 else accepts[0] - sits[1] - move
    return past >= DEPARTURE - SLOPE_ROUNDING


def identified(check, moved: Mapping[int, float | None]) -> set[str]:
    """The sides of a coefficient ``check`` identifies: ``moved`` (+1 / -1: the coefficient's exponent moved up / down
    by `ALTERNATIVE`) is how far its derived exponent moves there, None where it has none; a side counts where that
    move is `cleared` from every error a correct row may hold against its gate at the allowance."""
    sits, accepts = check.unfaulted(), check.acceptance(SMALL_SIZES)
    return {SIDES[0] if direction > 0 else SIDES[1] for direction, move in moved.items()
            if move is not None and cleared(sits, accepts, move)}


class _Shifts:
    """Each check's derived exponent with one coefficient of one parameter moved by +-`ALTERNATIVE`, read as the checks
    read theirs (`readings.reading`, `validate.own_change`), against the unmoved one: how far it moves."""

    def __init__(self, derivation, rules: Mapping, axis: str, ratios):
        self.d, self.rules, self.axis, self.ratios = derivation, rules, axis, ratios
        self.memo = {}
        self.unread = {}        # (parameter, coefficient) -> why a reading with it moved does not evaluate

    def at(self, ratios) -> _Shifts:
        """These shifts read over ``ratios``, sharing the memo: a reading does not depend on the ratios."""
        other = copy(self)
        other.ratios, other.unread = ratios, {}
        return other

    def _scales(self, param: str, coefficient: str | None, direction: int):
        if coefficient is None:
            return self.d.scales
        s = self.d.scales[param]
        step = Mono.of(**{self.axis: direction * ALTERNATIVE})
        return {**self.d.scales, param: replace(s, **{part: None if getattr(s, part) is None else getattr(s, part) + step
                                                      for part in MOVES[coefficient]})}

    def _exponent(self, param: str, coefficient: str | None, direction: int, quantity: str, name: str):
        own = quantity == "own"
        key = (param if own or coefficient is not None else None, coefficient, direction, own)   # unmoved: shared
        if key not in self.memo:
            scales = self._scales(param, coefficient, direction)
            try:
                self.memo[key] = (own_change(self.d, param, self.axis, [op.output.name for op in param_uses(
                    self.d.graph, param)], scales) if own else reading(self.d, scales)), None
            except UNSOLVED as error:
                self.memo[key] = None, f"{type(error).__name__}: {error}"
        found, why = self.memo[key]
        if why is not None:
            self.unread[param, coefficient] = why
        m = found if own else None if found is None else getattr(found, quantity).get(name)
        return None if m is None else engine_slope(m, self.axis, self.ratios)

    def moved(self, param: str, coefficient: str, quantity: str, name: str) -> dict[int, float | None]:
        if quantity in DIRECT:
            return {1: ALTERNATIVE, -1: -ALTERNATIVE} if coefficient == DIRECT[quantity] else {1: None, -1: None}
        if coefficient not in MOVES:
            return {1: None, -1: None}
        if quantity == "update":        # mu plus terms the moved coefficient does not move (`validate.first_update`)
            # a multiplier also scales the stored gradient the step reads, by the step's degree e in it, which the
            # gradient check (read at the emitted multiplier) does not take out
            reads = step_degree(*self.rules[param].update[:2]) if coefficient == "multiplier" else 0
            mu = self.d.scales[param].mu
            return {direction: engine_slope(self._scales(param, coefficient, direction)[param].mu, self.axis,
                                            self.ratios) - engine_slope(mu, self.axis, self.ratios)
                    + float(reads) * direction * ALTERNATIVE for direction in (1, -1)}
        base = self._exponent(param, None, 0, quantity, name)
        return {direction: None if base is None or (found := self._exponent(param, coefficient, direction, quantity,
                                                                              name)) is None else found - base
                for direction in (1, -1)}


def _cell(param: str, coefficient: str, keys, found: list, level: float, why: Mapping) -> Cell:
    """A coefficient's verdict from the checks reading it (``found``: (key, check, the `_Shifts` at its ratios) for
    ``keys``): failed if any fails; passed or bounded on the sides its powered identifying checks close
    (`identified`); else underpowered or undetermined if an identifying one is; else consistent if a consistency or
    non-identifying check passes. The keys no check measures are named with why (``why`` must hold every one: a
    missing reason raises)."""
    measured = {k for k, _, _ in found}
    missing = [k for k in keys if k not in measured]
    if unexplained := [k for k in missing if k not in why]:
        raise ValueError(f"{param} {coefficient}: no recorded reason why {unexplained} are not measured")
    unmeasured = "; ".join(f"unmeasured {q} {n}: {why[(q, n)]}" for q, n in missing)
    checks = tuple(str(c) for _, c, _ in found)
    if not found:
        return Cell(Outcome.UNCHECKED, unmeasured or UNREAD.get(coefficient) or
                    f"no quantity reads its {coefficient} ({param} has no use the graph records)")
    outcomes = [_outcome(c, level) for _, c, _ in found]
    if failed := [c for (_, c, _), outcome in zip(found, outcomes) if outcome is Outcome.FAILED]:
        return Cell(Outcome.FAILED, "; ".join(f"fails: {c}" for c in failed), checks)
    closed, identifying, read = set(), [], []     # closed: the sides a powered identifying check closes
    for (k, c, shifts), outcome in zip(found, outcomes):
        if k[0] in CONSISTENCY or k[0] == "signal":
            continue
        sides = identified(c, shifts.moved(param, coefficient, k[0], k[1]))
        if not sides:
            unread = shifts.unread.get((param, coefficient)) or shifts.unread.get((param, None))     # moved or not
            read.append(f"{k[0]} {k[1]}: " + (f"its reading with it moved does not evaluate ({unread})" if unread
                                                else f"does not separate at {ALTERNATIVE:g} in its exponent"))
            continue
        identifying.append(outcome)
        if outcome in (Outcome.PASSED, Outcome.BOUNDED):
            closed |= sides
    notes = "; ".join(filter(None, (*read, unmeasured)))
    seen = "; ".join(f"a {side} {coefficient} by {ALTERNATIVE:g} in its exponent is detected at power {POWER:g}"
                     for side in SIDES if side in closed)
    if len(closed) == len(SIDES):
        return Cell(Outcome.PASSED, "; ".join(filter(None, (seen, notes))), checks)
    if closed:
        (side,) = closed
        open_side = SIDES[1 - SIDES.index(side)]
        return Cell(Outcome.BOUNDED, "; ".join(filter(None, (seen, f"a {open_side} {coefficient} is not tested",
                                                             notes))), checks)
    for status in (Outcome.UNDERPOWERED, Outcome.UNDETERMINED):
        if status in identifying:
            return Cell(status, notes, checks)
    consistent = [CONSISTENCY[k[0]] for (k, _, _), outcome in zip(found, outcomes) if k[0] in CONSISTENCY
                  and outcome in (Outcome.PASSED, Outcome.BOUNDED)]
    if consistent:
        return Cell(Outcome.CONSISTENT, "; ".join(filter(None, (*dict.fromkeys(consistent), notes))), checks)
    for status in (Outcome.UNDERPOWERED, Outcome.UNDETERMINED):
        if status in outcomes:
            return Cell(status, notes, checks)
    return Cell(Outcome.UNCHECKED, "; ".join(filter(None, ("no check identifies it", notes))), checks)


def _merged_rows(keys, base: Mapping, shifts: _Shifts, past, level: float) -> tuple[list, list, list]:
    """``keys``' checks, row by row, from the base sweep (``base``, by key) and the run past every meeting it crosses
    (``past``: its checks by key and `_Shifts`, or None; `validate.PastSweep`):
    - a row unread or undetermined in the base sweep (not refuted there) that the past run reads whole (every unit
      read, a verdict not undetermined, `_outcome`) is read from that run (``moved``);
    - else the base row is judged, the past row kept beside it where it fails or where the base sweep has none;
    - a past row measured but not read (`Check.unresolved`) beside a judged base row is returned as ``lost``."""
    later, beyond = past or ({}, None)
    found, moved, lost = [], [], []
    for k in keys:
        mine, theirs = base.get(k), later.get(k)
        if (theirs is not None and theirs.unmeasured is None and _outcome(theirs, level) is not Outcome.UNDETERMINED
                and (mine is None or (mine.undetermined is not None and mine.refuted is None))):
            found.append((k, theirs, beyond))
            moved.append(k)
            continue
        if mine is not None:
            found.append((k, mine, shifts))
        if theirs is not None and (mine is None or _outcome(theirs, level) is Outcome.FAILED):
            found.append((k, theirs, beyond))
        elif theirs is not None and theirs.unresolved:
            lost.append(theirs)
    return found, moved, lost


def _at_regime(cell: Cell, stepped: bool, training: bool) -> Cell:
    """``cell`` with the regime its checks observe: a step coefficient's, or a gradient compared with the training
    reading, never plainly passed (`Outcome.ONSET`), saying what stays unchecked."""
    if not cell.checks:
        return cell
    notes = [cell.reason] if cell.reason else []
    notes += [TRAINED_UNCHECKED] if stepped else []
    notes += [TRAINING_READING] if training else []
    status = Outcome.ONSET if cell.status is Outcome.PASSED and (stepped or training) else cell.status
    return Cell(status, "; ".join(notes), cell.checks, FIRST_STEP if stepped else INIT)


def coverage(derivation, rules: Mapping, result: ModuleConformance | None, axes, refused: str = "") \
        -> dict[str, dict[str, dict[str, Cell]]]:
    """By parameter, coefficient with a value (`COEFFICIENTS`) and axis, its `Cell`. ``result``: None when conformance
    refused the module (``refused``: why); an axis missing from it is refused with that reason too. A refused rule's
    (`Rule.refused`) measured cell is `Outcome.NOT_DERIVED` unless it failed."""
    graph = derivation.graph
    zero = _structural_zeros(graph)
    structural = {}
    for op in graph.ops:
        for q in ON_USES:
            if zero(q, op.output.name):
                structural[q, op.output.name] = f"its {q} is identically zero at the first step (`onset`)"
        if op.param is not None and zero("damped", op.param.name):
            structural["damped", op.param.name] = "its first step is identically zero (`onset`): eps damps nothing"
    shifts = {axis: _Shifts(derivation, rules, axis, result.ratios[axis]) for axis in axes
              if result is not None and axis in result}
    base = {axis: {(c.quantity, c.name): c for c in result[axis]} for axis in shifts}
    # a row the base sweep leaves unread may be read from the run past every meeting it crosses (`_merged_rows`)
    past = {axis: ({(c.quantity, c.name): c for c in result.past[axis][axis]},
                   shifts[axis].at(result.past[axis].ratios[axis])) for axis in shifts
            if axis in result.past}
    out = {}
    for name, rule in rules.items():
        uses = [op.output.name for op in param_uses(graph, name)]
        out[name] = {}
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                continue
            keys = [(q, y) for q in READS[coefficient] for y in (uses if q in ON_USES else [name])]
            out[name][coefficient] = cells = {}
            for axis in axes:
                if isinstance(value, Undetermined):
                    cells[axis] = Cell(Outcome.UNDETERMINED, "the theory leaves the coefficient open")
                elif result is None or axis not in result:
                    cells[axis] = Cell(Outcome.REFUSED, refused)
                else:
                    found, moved, beside = _merged_rows(keys, base[axis], shifts[axis], past.get(axis), result.level)
                    lost = tuple((kind, str(c)) for c in (*(c for _, c, _ in found), *beside)
                                 for kind in sorted(c.unresolved, key=lambda k: k.name))
                    hidden = {(u.quantity, u.name): u.reason for u in result.unobservable if u.axis == axis}
                    why = {**structural, **hidden, **result.unchecked.get(axis, {})}
                    cell = _cell(name, coefficient, keys, found, result.level, why)
                    training = (result.gradient_scale is GradientScale.TRAINING
                                and GRADIENT_CHECKS & {q for q, _ in keys})
                    cell = _at_regime(cell, coefficient in STEP_COEFFICIENTS, training)
                    runs = (result, result.past[axis]) if moved else (result,)
                    executed = [t for run in runs if (t := run.transfers.get(axis, {}).get((name, coefficient)))]
                    note = (f"rows {', '.join(f'{q} {n}' for q, n in moved)} measured at {axis} ratios "
                            f"{result.past[axis].ratios[axis]}, past every meeting its first sweep crosses"
                            if moved else "")
                    sweep = result.sweeps.get(axis)
                    if lost and sweep is not None and (sweep.refused or sweep.unplaced):   # why the rows stay lost
                        note = "; ".join(filter(None, (note, f"second sweep {sweep}")))
                    cell = replace(cell, reason="; ".join(filter(None, (note, *executed, cell.reason))), lost=lost)
                    if coefficient == "eps" and UPPER_ONLY_EPS in rule.assumes and cell.status in COVERED:
                        cell = replace(cell, status=Outcome.UNCHECKED,
                                       reason="; ".join(filter(None, (f"not exercised: {UNEXERCISED}", cell.reason))))
                    cells[axis] = cell if not rule.refused or cell.status is Outcome.FAILED else Cell(
                        Outcome.NOT_DERIVED, f"measured, not derived: {rule.refused[0]}", cell.checks, cell.regime,
                        lost)
    return out


def counts(cells: Mapping) -> Counter:
    """Cells per status over a `coverage` result."""
    return Counter(cell.status for by_coef in cells.values() for by_axis in by_coef.values()
                   for cell in by_axis.values())
