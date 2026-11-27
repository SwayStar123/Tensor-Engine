"""Planted faults of the copy-deviation audits (`tests/copy_deviation_audit.py`): each the engine with one reading of
`tensor_engine.copies` reverted."""
from __future__ import annotations

from unittest import mock

from tensor_engine import copies, solve
from tensor_engine.primitives.base import PARAM
from tests import copy_deviation_audit as audit
from tests.plants import Plant


def _without(owner, name: str, replacement, check, *args):
    """``check(*args)`` with ``owner.name`` replaced: the reading it reverts."""
    with mock.patch.object(owner, name, replacement):
        return check(*args)


def _exact_only_at_init(graph, op, *args):
    """The LP's old `solve._deviation_var`: copies exact at init carry no deviation, whatever their updates."""
    return None if op.output.name in args[-1].exact else _DEVIATION_VAR(graph, op, *args)


def _linear_in_parameter_excluded(op, xs, inits, p, flow, run):
    """The old `copies.update_meets_curved`: no bound where op is linear in its parameter (a lookup)."""
    return [] if PARAM in copies.linear_in(op, flow.axis) else _UPDATE_MEETS_CURVED(op, xs, inits, p, flow, run)


_DEVIATION_VAR, _UPDATE_MEETS_CURVED = solve._deviation_var, copies.update_meets_curved
_NOTHING = lambda *args: []  # noqa: E731


def _executed(build, probe: str, seam: str) -> Plant:
    """One step's executed change against the derived trained deviation, the fault without the reading ``seam``."""
    case = audit.Case(build, probe, audit.TRAINED, executed=True)
    return Plant(lambda: _without(copies, seam, _NOTHING, audit.deviation_misses, case),
                 lambda: audit.deviation_misses(case), slow=True)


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
        Plant(lambda: _without(copies, "deviation_rule", lambda op, axis: False, audit.deviation_misses, _SINKHORN),
              lambda: audit.deviation_misses(_SINKHORN), slow=True),
        # the init-only pass reading live updates
        Plant(lambda: _without(solve, "at_init", lambda scales: scales, audit.deviation_misses, _ZERO_MAP),
              lambda: audit.deviation_misses(_ZERO_MAP), slow=True),
        # every init deviation through the change rule (the aligned reduction): the gate's exponent 1/2, infeasible
        Plant(lambda: _without(copies, "linear_in", lambda op, axis: frozenset(), audit.deviation_misses, audit.GATE),
              lambda: audit.deviation_misses(audit.GATE), slow=True),
    ),
    "tests.copy_deviation_audit:lp_misses_deviation": Plant(
        lambda: _without(solve, "_deviation_var", _exact_only_at_init, audit.lp_misses_deviation, audit.gained_mix()),
        lambda: audit.lp_misses_deviation(audit.gained_mix()), slow=True),
    "tests.copy_deviation_audit:surviving_product_missed": tuple(
        Plant(lambda drawn=drawn: _without(copies, "init_meets_own", _NOTHING, audit.surviving_product_missed, drawn),
              lambda drawn=drawn: audit.surviving_product_missed(drawn)) for drawn in (False, True)),
    "tests.copy_deviation_audit:lookup_update_missed": Plant(
        lambda: _without(copies, "update_meets_curved", _linear_in_parameter_excluded, audit.lookup_update_missed),
        audit.lookup_update_missed),
}
