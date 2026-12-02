"""Planted faults of the copy-deviation audits (`tests/copy_deviation_audit.py`): each the engine with one reading of
`tensor_engine.copies` reverted."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

from collections import Counter
from types import SimpleNamespace

from tensor_engine import copies, solve
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.hyper_residual import DEVIATION_DELTA, conformance_graph
from tensor_engine.rulelang import (NOTHING, Absent, And, Cat, Change, DeviatingAlong, Each, Else, If, Item, Le, MaxOf,
                                    Not, Or, Ref, Var)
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


def _distinct(items=()) -> Counter:
    """A `Counter` that counts each term once: the set difference `copies.init_meets_own` once took."""
    return Counter(dict.fromkeys(items, 1))


def _mixing():
    """The Sinkhorn mixing of `audit.fixed_sum_mix` and its copy axis."""
    graph = audit.fixed_sum_mix()
    return graph.tensors["mixed"].producer, "n"


def _mixing_arm():
    """The arm the Sinkhorn mixing's change rule takes for deviations along its copy axis."""
    op, axis = _mixing()
    (arm,) = copies._own_arms(copies.of(op).rule_set.delta, op, axis)
    return arm


def _deviation_rule_of(delta, op, axis):
    """`copies.deviation_rule` on op with ``delta`` its change rule."""
    with mock.patch.object(copies, "of", lambda op: SimpleNamespace(rule_set=SimpleNamespace(delta=delta))):
        return copies.deviation_rule(op, axis)


def _trained_parts_only(op, xs, inits, trains, changes, p, flow, run):
    """`copies.init_meets_own` with no operand's change met (only the others' trained parts)."""
    return _INIT_MEETS_OWN(op, xs, inits, trains, {c: [None] * len(xs) for c in changes}, p, flow, run)


_DEVIATION_VAR, _UPDATE_MEETS_CURVED, _INIT_MEETS_OWN = (solve._deviation_var, copies.update_meets_curved,
                                                         copies.init_meets_own)
_NOTHING = lambda *args: []  # noqa: E731


def _executed(build, probe: str, seam: str) -> Plant:
    """One step's executed change against the derived trained deviation, the fault without the reading ``seam``."""
    case = audit.Case(build, probe, audit.TRAINED, executed=True)
    return Plant(lambda: _without(copies, seam, _NOTHING, audit.deviation_misses, case),
                 lambda: audit.deviation_misses(case), slow=True)


def _uncapped_in(context: type, check, *args):
    """``check(*args)`` with the copy deviations uncapped (`copies.capped` the identity) in ``context``'s pass only (the
    LP's `solve._LPContext` or the evaluation's `solve._EvalContext`): the two caps disagreeing."""
    real = copies.capped

    def capped(op, terms, cap, ctx, part):
        return terms if isinstance(ctx, context) else real(op, terms, cap, ctx, part)
    return _without(copies, "capped", capped, check, *args)


def _whole_share(check, *args):
    """``check(*args)`` with a centered change read at the whole change's built share (the assumptions' own)."""
    real = copies.trained_terms

    def whole(op, xs, inits, trains, changes, p, update, ctx, flow):
        with mock.patch.object(copies, "Propagation", lambda: ctx.assumptions.propagation):
            return real(op, xs, inits, trains, changes, p, update, ctx, flow)
    with mock.patch.object(copies, "trained_terms", whole):
        return check(*args)


def _no_stream_deviation(check, *args):
    """``check(*args)`` with the LP registering no stream variable at an exact stream start (the old build)."""
    return _without(copies, "deviating_streams", lambda *a: frozenset(), check, *args)


def _deviating(graph, op, tensors, exact, per_copy) -> bool:
    return (op.output.name in tensors and op.output.name not in exact) or (
        op.param is not None and op.param.name in per_copy and graph.params[op.param.name].trainable)


def _stream_ops_only(graph, tensors, exact, per_copy) -> frozenset:
    """The streams one of whose own ops deviates at init or updates a per-copy parameter (the branch unread)."""
    return frozenset(graph.stream_of(o.output).name for o in graph.ops
                     if solve._in_stream(o) and _deviating(graph, o, tensors, exact, per_copy))


def _upstream_only(graph, tensors, exact, per_copy) -> frozenset:
    """The streams an op their ops are computed from deviates at (no other stream's feedback followed)."""
    ops = {}
    for o in graph.ops:
        if solve._in_stream(o):
            ops.setdefault(graph.stream_of(o.output).name, []).append(o.output)
    return frozenset(s for s, outs in ops.items()
                     if any(_deviating(graph, o, tensors, exact, per_copy) for o in solve.upstream_ops(outs)))


_MHC = conformance_graph(eps=0.0)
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
    ),
    # every init deviation through the change rule (the aligned reduction): the gate's exponent 1/2 before the cap
    "tests.copy_deviation_audit:gate_reading_misses": Plant(
        lambda: _without(copies, "linear_in", lambda op, axis: frozenset(), audit.gate_reading_misses),
        audit.gate_reading_misses, slow=True),
    "tests.copy_deviation_audit:lp_misses_deviation": (
        Plant(lambda: _without(solve, "_deviation_var", _exact_only_at_init, audit.lp_misses_deviation,
                               audit.gained_mix()),
              lambda: audit.lp_misses_deviation(audit.gained_mix()), slow=True),
        # a repeated mHC stream starting from exact copies: its variable registered after its consumers
        Plant(lambda: _no_stream_deviation(audit.lp_misses_deviation, _MHC),
              lambda: audit.lp_misses_deviation(_MHC), slow=True),
        # a stream whose branch alone updates a per-copy parameter: the stream ops' own parameters do not tell it
        Plant(lambda: _without(copies, "deviating_streams", _stream_ops_only, audit.lp_misses_deviation,
                               audit.branch_biased_stream()),
              lambda: audit.lp_misses_deviation(audit.branch_biased_stream()), slow=True)),
    "tests.copy_deviation_audit:mixing_drops_stream_deviation": (
        Plant(lambda: _no_stream_deviation(audit.mixing_drops_stream_deviation, _MHC, "stream", "B"),
              lambda: audit.mixing_drops_stream_deviation(_MHC, "stream", "B"), slow=True),
        # a stream deviating only through another stream's feedback: the upstream walk misses that stream's update
        Plant(lambda: _without(copies, "deviating_streams", _upstream_only, audit.mixing_drops_stream_deviation,
                               audit.cross_fed_streams(), "A", "M"),
              lambda: audit.mixing_drops_stream_deviation(audit.cross_fed_streams(), "A", "M"), slow=True)),
    # the LP's deviation of the probe uncapped: its over-stated row bounds R's init (n^-1 for the CLT n^-1/2)
    "tests.copy_deviation_audit:probe_constrained_by_copies": Plant(
        lambda: _uncapped_in(solve._LPContext, audit.probe_constrained_by_copies), audit.probe_constrained_by_copies,
        slow=True),
    # the evaluation's uncapped: the probe's trained deviation width^1/2 above its scale
    "tests.copy_deviation_audit:deviation_above_scale": Plant(
        lambda: _uncapped_in(solve._EvalContext, audit.deviation_above_scale, audit.detached_probe()),
        lambda: audit.deviation_above_scale(audit.detached_probe()), slow=True),
    # the LP's deviations uncapped: the stream's init deviation row bounds it above the stream's scale
    "tests.copy_deviation_audit:stream_deviation_refused": Plant(
        lambda: _uncapped_in(solve._LPContext, audit.stream_deviation_refused), audit.stream_deviation_refused,
        slow=True),
    "tests.copy_deviation_audit:centered_readout_understated": Plant(
        lambda: _whole_share(audit.centered_readout_understated), audit.centered_readout_understated),
    "tests.copy_deviation_audit:surviving_product_missed": tuple(
        Plant(lambda case=case: _without(copies, "init_meets_own", _NOTHING, audit.surviving_product_missed, *case),
              lambda case=case: audit.surviving_product_missed(*case))
        for case in ((False, Fraction(-2)), (True, Fraction(-2)), (True, Fraction(-1)))) + (
        # products told by a set difference: one equal in value to an init term (dM ~ M) subtracted away
        Plant(lambda: _without(copies, "Counter", _distinct, audit.surviving_product_missed, False, Fraction(-1)),
              lambda: audit.surviving_product_missed(False, Fraction(-1))),),
    # the product run fed the trained parts only: an off-flow operand's change never met
    "tests.copy_deviation_audit:branch_change_missed": Plant(
        lambda: _without(copies, "init_meets_own", _trained_parts_only, audit.branch_change_missed),
        audit.branch_change_missed),
    "tests.copy_deviation_audit:lookup_update_missed": Plant(
        lambda: _without(copies, "update_meets_curved", _linear_in_parameter_excluded, audit.lookup_update_missed),
        audit.lookup_update_missed),
    "tensor_engine.copies:deviation_rule": tuple(
        Plant(lambda delta=delta: _deviation_rule_of(delta, *_mixing()), lambda: copies.deviation_rule(*_mixing()),
              raises=DerivationError)
        # a max inside the deviation arm; one around it, collapsing the arm's terms all the same
        for delta in (If(DeviatingAlong("copy_axis"), MaxOf(Change(0)), NOTHING),
                      MaxOf(If(DeviatingAlong("copy_axis"), Cat(Change(0), Change(1)), NOTHING)))),
    "tensor_engine.copies:_monotone": tuple(
        Plant(lambda arm=arm, lets=lets: copies._monotone(arm, lets),
              lambda: (copies._monotone(_mixing_arm(), copies._lets(copies.of(_mixing()[0]).rule_set.delta))
                       or copies._monotone(DEVIATION_DELTA, copies._lets(DEVIATION_DELTA))
                       # an absence that reads no slot is a free condition
                       or copies._monotone(If(Or(Absent(Var("mu")), Absent(Change(0))), NOTHING, Change(0)), {})))
        for arm, lets in ((MaxOf(Change(0)), {}),
                          # a slot read hidden behind a Let
                          (MaxOf(Ref("slot")), {"slot": [Change(0)]}),
                          # the slots read as a list
                          (MaxOf(Each(Item("change"))), {}),
                          # a fallback: the second slot's terms dropped where the first is present
                          (Else(Change(0), Change(1)), {}),
                          # terms emitted under a negated absence
                          (If(Not(Absent(Change(0))), NOTHING, Change(1)), {}),
                          # a branch on a slot's value
                          (If(Le(Change(0), Change(1)), Change(0), Change(1)), {}),
                          # terms emitted while one slot is absent and another present
                          (If(And(Absent(Change(0)), Not(Absent(Change(1)))), Change(2), NOTHING), {}),
                          # the absence's own arm, which presence swaps out
                          (If(Absent(Change(0)), Change(2), Change(1)), {}))),
}
