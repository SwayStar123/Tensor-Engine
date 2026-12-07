"""Planted faults of `tensor_engine.copies`' deviation rule and its monotonicity check."""
from __future__ import annotations

from unittest import mock

from types import SimpleNamespace

from tensor_engine import copies
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.hyper_residual import DEVIATION_DELTA
from tensor_engine.rulelang import (NOTHING, Absent, And, Cat, Change, DeviatingAlong, Each, Else, If, Item, Le, MaxOf,
                                    Not, Or, Ref, Var)
from tests import copy_deviation_audit as audit
from tests.plants import Plant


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


PLANTS = {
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
