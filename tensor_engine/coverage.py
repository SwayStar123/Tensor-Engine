"""Each emitted coefficient's executed conformance per scaling axis (`module_conformance`, `verification.Outcome`).

The checks of the quantities a coefficient sets read it (`READS`); one credits it only on the sides it identifies
(`identified`: moving the coefficient's exponent moves the check's derived exponent), and the cell names the
coefficient departure each side detects at `POWER`.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace

from .bounds import LOWER, UPPER
from .exponents import Mono
from .parameterization import COEFFICIENTS
from .sde import Undetermined
from .verification import Outcome
from .validate import (DEPARTURE, ERROR_RATE, POWER, SMALL_SIZES, Finding, ModuleConformance, _structural_zeros,
                       UNSOLVED, engine_slope, n_tests, own_change, param_uses, reading)

# coefficient -> the quantities that read it: on a use's output (`ON_USES`) or on the parameter (the rest)
READS = {"init_std": ("forward", "init"), "multiplier": ("forward", "init", "own", "param"),
         "lr": ("delta", "own", "step", "signal"), "eps": ("eps", "signal"), "weight_decay": ("decay", "signal"),
         "one_minus_beta1": (), "one_minus_beta2": ()}
ON_USES = frozenset({"forward", "delta"})
# the parameter scales a coefficient moves (`rules.ParamScales`; a step's grown part moves with it)
MOVES = {"init_std": ("sigma",), "lr": ("mu", "grown"), "multiplier": ("sigma", "mu", "grown")}
# checks of a coefficient's execution or of the law it follows, never of its value: consistency at best
CONSISTENCY = {
    "init": "its executed init scale is the derived one (its effect on its uses is not isolated)",
    "eps": "the emitted eps follows the optimizer's eps law at the measured gradient (the statistic eps is added to "
           "is not measured)",
    "decay": "the first step's decay is within the whole step's change (the equilibrium radius the rule sizes it at "
             "is not measured)",
    "step": "its own step is within the whole step's change"}
SIDES = ("larger", "smaller")
UNREAD = {"one_minus_beta1": "no check reads the moment clocks (a measured run's first steps are bias-corrected)",
          "one_minus_beta2": "no check reads the moment clocks (a measured run's first steps are bias-corrected)"}


@dataclass(frozen=True)
class Cell:
    status: Outcome
    reason: str = ""                # what was measured or not, and why
    checks: tuple[str, ...] = ()    # the checks reading it (`Check.__str__`)


def _outcome(check, level: float) -> Outcome:
    if check.undetermined is not None:
        return Outcome.UNDETERMINED
    if check.failure(SMALL_SIZES, level) is not None:
        return Outcome.FAILED
    if not isinstance(check, Finding) and check.power(DEPARTURE, level) < POWER:
        return Outcome.UNDERPOWERED
    return Outcome.BOUNDED if check.side is not None else Outcome.PASSED


def identified(check, moved: Mapping[int, float | None]) -> dict[str, float]:
    """The sides of a coefficient ``check`` identifies, each with its gain: ``moved`` (+1 / -1: the coefficient's
    exponent moved up / down by `DEPARTURE`) is how far its derived exponent moves, None where it has none; a move of
    at least half the departure counts where the gate is closed on its side (an UPPER bound is open below)."""
    sides = {}
    for direction, move in moved.items():
        if move is not None and abs(move) >= DEPARTURE / 2 and check.side != (LOWER if move > 0 else UPPER):
            sides[SIDES[0] if direction > 0 else SIDES[1]] = abs(move) / DEPARTURE
    return sides


class _Shifts:
    """Each check's derived exponent with one coefficient of one parameter moved by +-`DEPARTURE`, read as the checks
    read theirs (`validate.reading`, `validate.own_change`), against the unmoved one: how far it moves."""

    def __init__(self, derivation, axis: str, ratios):
        self.d, self.axis, self.ratios = derivation, axis, ratios
        self.memo = {}
        self.unread = {}        # (parameter, coefficient) -> why a reading with it moved does not evaluate

    def _scales(self, param: str, coefficient: str | None, direction: int):
        if coefficient is None:
            return self.d.scales
        s = self.d.scales[param]
        step = Mono.of(**{self.axis: direction * DEPARTURE})
        return {**self.d.scales, param: replace(s, **{part: None if getattr(s, part) is None else getattr(s, part) + step
                                                      for part in MOVES[coefficient]})}

    def _exponent(self, param: str, coefficient: str | None, direction: int, quantity: str, name: str):
        key = (param, coefficient, direction, quantity if quantity == "own" else None)
        if key not in self.memo:
            scales = self._scales(param, coefficient, direction)
            try:
                self.memo[key] = (own_change(self.d, param, self.axis, [op.output.name for op in param_uses(
                    self.d.graph, param)], scales) if quantity == "own" else reading(self.d, scales))
            except UNSOLVED as error:
                self.memo[key] = None
                self.unread[param, coefficient] = f"{type(error).__name__}: {error}"
        found = self.memo[key]
        m = found if quantity == "own" else None if found is None else getattr(found, quantity).get(name)
        return None if m is None else engine_slope(m, self.axis, self.ratios)

    def moved(self, param: str, coefficient: str, quantity: str, name: str) -> dict[int, float | None]:
        if quantity == "param":         # its derived exponent adds the rule's multiplier: one for one
            return {1: DEPARTURE, -1: -DEPARTURE} if coefficient == "multiplier" else {1: None, -1: None}
        if coefficient not in MOVES:
            return {1: None, -1: None}
        base = self._exponent(param, None, 0, quantity, name)
        return {direction: None if base is None or (found := self._exponent(param, coefficient, direction, quantity,
                                                                              name)) is None else found - base
                for direction in (1, -1)}


def _cell(param: str, coefficient: str, keys, by_key: Mapping, level: float, why: Mapping, shifts: _Shifts) -> Cell:
    """A coefficient's verdict from the checks reading it (``keys``): failed if any fails; passed or bounded on the
    sides its powered identifying checks close (`identified`); else underpowered or undetermined if an identifying one
    is; else consistent if a consistency or non-identifying check passes. The keys no check measures are named with
    why (``why`` must hold every one: a missing reason raises)."""
    found = [(k, by_key[k]) for k in keys if k in by_key]
    missing = [k for k in keys if k not in by_key]
    if unexplained := [k for k in missing if k not in why]:
        raise ValueError(f"{param} {coefficient}: no recorded reason why {unexplained} are not measured")
    unmeasured = "; ".join(f"unmeasured {q} {n}: {why[(q, n)]}" for q, n in missing)
    checks = tuple(str(c) for _, c in found)
    if not found:
        return Cell(Outcome.UNCHECKED, unmeasured or UNREAD.get(coefficient) or
                    f"no quantity reads its {coefficient} ({param} has no use the graph records)")
    outcomes = {k: _outcome(c, level) for k, c in found}
    if failed := [c for k, c in found if outcomes[k] is Outcome.FAILED]:
        return Cell(Outcome.FAILED, "; ".join(f"fails: {c}" for c in failed), checks)
    gains, identifying, read = {}, [], []     # gains: per side, the largest gain of a powered identifying check
    for k, c in found:
        if k[0] in CONSISTENCY or k[0] == "signal":
            continue
        sides = identified(c, shifts.moved(param, coefficient, k[0], k[1]))
        if not sides:
            why = shifts.unread.get((param, coefficient)) or shifts.unread.get((param, None))     # moved or not
            read.append(f"{k[0]} {k[1]}: " + (f"its reading with it moved does not evaluate ({why})" if why
                                                else "does not move with it"))
            continue
        identifying.append(outcomes[k])
        if outcomes[k] in (Outcome.PASSED, Outcome.BOUNDED):
            for side, gain in sides.items():
                gains[side] = max(gains.get(side, 0.0), gain)
    notes = "; ".join(filter(None, (*read, unmeasured)))
    # its checks see an error of the allowance plus `DEPARTURE` at `POWER`: a coefficient off by that over the gain
    seen = "; ".join(f"a {side} {coefficient} by {(SMALL_SIZES + DEPARTURE) / gain:.2g} in its exponent is detected"
                     for side, gain in gains.items())
    if len(gains) == len(SIDES):
        return Cell(Outcome.PASSED, "; ".join(filter(None, (seen, notes))), checks)
    if gains:
        (side,) = gains
        open_side = SIDES[1 - SIDES.index(side)]
        return Cell(Outcome.BOUNDED, "; ".join(filter(None, (seen, f"a {open_side} {coefficient} is not tested",
                                                             notes))), checks)
    for status in (Outcome.UNDERPOWERED, Outcome.UNDETERMINED):
        if status in identifying:
            return Cell(status, notes, checks)
    consistent = [CONSISTENCY[k[0]] for k, c in found if k[0] in CONSISTENCY
                  and outcomes[k] in (Outcome.PASSED, Outcome.BOUNDED)]
    if consistent:
        return Cell(Outcome.CONSISTENT, "; ".join(filter(None, (*dict.fromkeys(consistent), notes))), checks)
    for status in (Outcome.UNDERPOWERED, Outcome.UNDETERMINED):
        if status in outcomes.values():
            return Cell(status, notes, checks)
    return Cell(Outcome.UNCHECKED, "; ".join(filter(None, ("no check identifies it", notes))), checks)


def coverage(derivation, rules: Mapping, result: ModuleConformance | None, axes, refused: str = "") \
        -> dict[str, dict[str, dict[str, Cell]]]:
    """By parameter, coefficient with a value (`COEFFICIENTS`) and axis, its `Cell`. ``result``: None when conformance
    refused the module (``refused``: why); an axis missing from it is refused with that reason too."""
    graph = derivation.graph
    zero = _structural_zeros(graph)
    structural = {}
    for op in graph.ops:
        if op.param is not None and op.param.zero_init:
            structural["forward", op.output.name] = "zero init: its use's forward is its grown size, not compared"
        for q in ON_USES:
            if zero(q, op.output.name):
                structural[q, op.output.name] = f"its {q} is identically zero at the first step (`onset`)"
    shifts = {axis: _Shifts(derivation, axis, result.ratios[axis]) for axis in axes
              if result is not None and axis in result}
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
                    checks = result[axis]
                    level = ERROR_RATE / max(n_tests(checks), 1)
                    hidden = {(u.quantity, u.name): u.reason for u in result.unobservable if u.axis == axis}
                    why = {**structural, **hidden, **result.unchecked.get(axis, {})}
                    cells[axis] = _cell(name, coefficient, keys, {(c.quantity, c.name): c for c in checks}, level,
                                        why, shifts[axis])
    return out


def counts(cells: Mapping) -> Counter:
    """Cells per status over a `coverage` result."""
    return Counter(cell.status for by_coef in cells.values() for by_axis in by_coef.values()
                   for cell in by_axis.values())
