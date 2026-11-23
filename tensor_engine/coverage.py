"""Which executed conformance checks verify each emitted coefficient, per scaling axis (`module_conformance`).

A coefficient of parameter P is read by the checks of the quantities it sets (`READS`): on each use's output (the
forward size its init and multiplier set, the change its lr sets) or on P itself (its gradient, its own step's and its
decay's effect on the loss inputs, its eps against the measured gradient). A cell no check reads says why: a refused
axis, a quantity no node observes, or the reason the measurement recorded (`ModuleConformance.unchecked`).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from .parameterization import PRODUCT_COEFFICIENTS
from .sde import Undetermined
from .validate import ERROR_RATE, SMALL_SIZES, Check, ModuleConformance, _structural_zeros, n_tests, param_uses

# coefficient -> the quantities it sets: on a use's output (forward, delta) or on the parameter (the rest)
READS = {"init_std": ("forward",), "multiplier": ("forward", "param"), "lr": ("delta", "step"), "eps": ("eps",),
         "weight_decay": ("decay",)}
ON_USES = frozenset({"forward", "delta"})


class Status(Enum):
    FAILED = "failed"               # a check reading it fails beyond its calibrated band
    UNDETERMINED = "undetermined"   # its coefficient, or a check reading it, has no exponent over the range
    UNDERPOWERED = "underpowered"   # no failure, but a check's noise would hide a deviation the allowance admits
    PASSED = "passed"
    REFUSED = "refused"             # conformance refused the module along this axis
    UNCHECKED = "unchecked"         # no check reads it on this model


@dataclass(frozen=True)
class Cell:
    status: Status
    reason: str = ""                # why unchecked, refused or undetermined
    checks: tuple[str, ...] = ()    # the checks reading it (`Check.__str__`)


def _status(check: Check, level: float) -> Status:
    if check.undetermined is not None:
        return Status.UNDETERMINED
    if check.failure(SMALL_SIZES, level) is not None:
        return Status.FAILED
    return Status.UNDERPOWERED if check.seeds_needed(SMALL_SIZES, level) is not None else Status.PASSED


def _cell(keys, by_key: Mapping, level: float, why: Mapping) -> Cell:
    found = [by_key[k] for k in keys if k in by_key]
    if not found:
        reasons = dict.fromkeys(why[k] for k in keys if k in why)
        return Cell(Status.UNCHECKED, "; ".join(reasons) or f"no check measures {', '.join(sorted({q for q, _ in keys}))}")
    statuses = {_status(c, level) for c in found}
    worst = min(statuses, key=list(Status).index)
    reason = "; ".join(c.undetermined for c in found if c.undetermined) if worst is Status.UNDETERMINED else ""
    return Cell(worst, reason, tuple(map(str, found)))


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
                    cells[axis] = Cell(Status.UNDETERMINED, "the theory leaves the coefficient open")
                elif result is None or axis not in result:
                    cells[axis] = Cell(Status.REFUSED, refused)
                else:
                    checks = result[axis]
                    level = ERROR_RATE / max(n_tests(checks), 1)
                    why = {**structural, **{(u.quantity, u.name): u.reason for u in result.unobservable if u.axis == axis},
                           **result.unchecked.get(axis, {})}
                    cells[axis] = _cell(keys, {(c.quantity, c.name): c for c in checks}, level, why)
    return out


def counts(cells: Mapping) -> Counter:
    """Cells per status over a `coverage` result."""
    return Counter(cell.status for by_coef in cells.values() for by_axis in by_coef.values()
                   for cell in by_axis.values())
