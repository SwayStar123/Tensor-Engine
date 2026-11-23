"""Which executed conformance checks verify each emitted coefficient, per scaling axis (`module_conformance`).

A coefficient of parameter P is read by the checks of the quantities it sets (`READS`): on each use's output (the
forward size its init and multiplier set, the change its lr sets) or on P itself (its gradient, its own step's and its
decay's effect on the loss inputs, its eps against the measured gradient); a step's coefficients fail where its
gradient is float rounding residue (`ModuleConformance.signal`). A cell no check reads says why: a refused
axis, a quantity no node observes, or the reason the measurement recorded (`ModuleConformance.unchecked`); a cell read
only by one-sided checks is bounded, not passed (`verification.Outcome`).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from .parameterization import PRODUCT_COEFFICIENTS
from .sde import Undetermined
from .verification import Outcome
from .validate import ERROR_RATE, SMALL_SIZES, Check, ModuleConformance, _structural_zeros, n_tests, param_uses

# coefficient -> the quantities it sets: on a use's output (forward, delta) or on the parameter (the rest)
READS = {"init_std": ("forward",), "multiplier": ("forward", "param"), "lr": ("delta", "step"), "eps": ("eps",),
         "weight_decay": ("decay",)}
ON_USES = frozenset({"forward", "delta"})
STEP_COEFFICIENTS = ("lr", "eps", "weight_decay")     # void where the gradient is rounding residue (`signal`)


@dataclass(frozen=True)
class Cell:
    status: Outcome
    reason: str = ""                # why unchecked, refused or undetermined, and what of it no check measures
    checks: tuple[str, ...] = ()    # the checks reading it (`Check.__str__`)


def _outcome(check: Check, level: float) -> Outcome:
    if check.undetermined is not None:
        return Outcome.UNDETERMINED
    if check.failure(SMALL_SIZES, level) is not None:
        return Outcome.FAILED
    if check.seeds_needed(SMALL_SIZES, level) is not None:
        return Outcome.UNDERPOWERED
    return Outcome.BOUNDED if check.side is not None else Outcome.PASSED


def _cell(keys, by_key: Mapping, level: float, why: Mapping) -> Cell:
    """The worst outcome of the checks reading it (passed if any passing one is two-sided, else bounded); the keys no
    check measures are named with why."""
    found = [by_key[k] for k in keys if k in by_key]
    missing = [k for k in keys if k not in by_key]
    unmeasured = "; ".join(dict.fromkeys(why.get(k, f"no check measures {k[0]}") for k in missing))
    if not found:
        return Cell(Outcome.UNCHECKED, unmeasured)
    outcomes = {_outcome(c, level) for c in found}
    worst = min(outcomes, key=list(Outcome).index)
    if worst is Outcome.BOUNDED and Outcome.PASSED in outcomes:    # its checks read distinct quantities (`READS`):
        worst = Outcome.PASSED                                      # a two-sided one closes the open side
    reasons = [c.undetermined for c in found if c.undetermined] if worst is Outcome.UNDETERMINED else []
    reasons += [f"unmeasured {', '.join(f'{q} {n}' for q, n in missing)}: {unmeasured}"] if missing else []
    return Cell(worst, "; ".join(reasons), tuple(map(str, found)))


def coverage(derivation, rules: Mapping, result: ModuleConformance | None, axes, refused: str = "") \
        -> dict[str, dict[str, dict[str, Cell]]]:
    """By parameter, coefficient with a value (`PRODUCT_COEFFICIENTS`) and axis, its `Cell`. ``result``: None when
    conformance refused the module (``refused``: why); an axis missing from it is refused with that reason too."""
    graph = derivation.graph
    zero = _structural_zeros(graph)
    structural = {}
    for op in graph.ops:
        if op.param is not None and op.param.zero_init:
            structural["forward", op.output.name] = "zero init: its use's forward is its grown size, not compared"
        for q in ON_USES:
            if zero(q, op.output.name):
                structural[q, op.output.name] = f"its {q} is identically zero at the first step (`onset`)"
    out = {}
    for name, rule in rules.items():
        uses = [op.output.name for op in param_uses(graph, name)]
        out[name] = {}
        for coefficient in PRODUCT_COEFFICIENTS:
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
                    cell = _cell(keys, {(c.quantity, c.name): c for c in checks}, level, why)
                    ratio = result.signal.get(axis, {}).get(name)
                    if coefficient in STEP_COEFFICIENTS and ratio is not None and ratio < 1:
                        cell = Cell(Outcome.FAILED, f"its gradient is float rounding residue ({ratio:.2g} of the "
                                    "rounding error): the loss does not depend on it", cell.checks)
                    cells[axis] = cell
    return out


def counts(cells: Mapping) -> Counter:
    """Cells per status over a `coverage` result."""
    return Counter(cell.status for by_coef in cells.values() for by_axis in by_coef.values()
                   for cell in by_axis.values())
