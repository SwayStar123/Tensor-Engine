"""Planted faults of the copy-deviation audits (`tests/copy_deviation_audit.py`): each the engine with one reading of
`tensor_engine.copies` reverted."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from tensor_engine import copies, solve
from tests import copy_deviation_audit as audit
from tests.plants import Plant


def _without(owner, name: str, replacement, check, *args):
    """``check(*args)`` with ``owner.name`` replaced: the reading it reverts."""
    with mock.patch.object(owner, name, replacement):
        return check(*args)


def _exact_only_at_init(graph, op, *args):
    """The LP's old `solve._deviation_var`: copies exact at init carry no deviation, whatever their updates."""
    return None if op.output.name in args[-1].exact else _DEVIATION_VAR(graph, op, *args)


_DEVIATION_VAR = solve._deviation_var
_NOTHING = lambda *args: []  # noqa: E731


def _executed(build, probe: str, seam: str) -> Plant:
    """One step's executed change against the derived trained deviation, the fault without the reading ``seam``."""
    case = audit.Case(build, probe, audit.TRAINED, executed=True)
    return Plant(lambda: _without(copies, seam, _NOTHING, audit.deviation_misses, case),
                 lambda: audit.deviation_misses(case), slow=True)


_GATE = audit.Case(audit.PerCopyKeyGate, "sum_1", audit.INIT, Fraction(0))
_SINKHORN = audit.Case(audit.fixed_sum_mix, "mixed", audit.INIT)
_ZERO_MAP = audit.Case(audit.zero_init_map, "W_zero", audit.INIT)

PLANTS = {
    "tests.copy_deviation_audit:deviation_misses": (
        # per-copy draws met by a coherent change, read at the init reading (CLT)
        _executed(audit.FrozenReadouts, "w", "draws_meet_changes"),
        _executed(audit.NormGain, "mean", "update_meets_curved"),
        # an init part met by the shared update through a linear op, dropped
        _executed(audit.OuterGain, "mean", "init_meets_linear"),
        # a fixed-sum mixing's deviation through its forward rule: the exact cancellation lost
        Plant(lambda: _without(copies, "own_reading", lambda op, axis: False, audit.deviation_misses, _SINKHORN),
              lambda: audit.deviation_misses(_SINKHORN), slow=True),
        # the init-only pass reading live updates
        Plant(lambda: _without(solve, "at_init", lambda scales: scales, audit.deviation_misses, _ZERO_MAP),
              lambda: audit.deviation_misses(_ZERO_MAP), slow=True),
        # every init deviation through the change rule (the aligned reduction): the gate's exponent 1/2, infeasible
        Plant(lambda: _without(copies, "linear_in", lambda op, axis: frozenset(), audit.deviation_misses, _GATE),
              lambda: audit.deviation_misses(_GATE), slow=True),
    ),
    "tests.copy_deviation_audit:lp_misses_deviation": Plant(
        lambda: _without(solve, "_deviation_var", _exact_only_at_init, audit.lp_misses_deviation, audit.gained_mix()),
        lambda: audit.lp_misses_deviation(audit.gained_mix()), slow=True),
    "tests.copy_deviation_audit:surviving_product_missed": Plant(
        lambda: _without(copies, "init_meets_own", _NOTHING, audit.surviving_product_missed),
        audit.surviving_product_missed),
}
