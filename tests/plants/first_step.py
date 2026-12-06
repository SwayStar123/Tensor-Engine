"""Plants of `tensor_engine.validate`'s first-step side: the update rows, the alignment premise's readings, the damped
rows' units and their float64 re-reads."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from tensor_engine import validate as V
from tensor_engine.calculus import ADAM, Constraint
from tensor_engine.damped import Sizes
from tensor_engine.errors import UnsupportedMeasurementError as U
from tensor_engine.exponents import Mono
from tensor_engine.validate import AtRoundoff, Check, Executed, ShippedModel, gate
from tests.plants import Plant, guards
from tests.plants.validate import _cheap, _fitted, _mlp_measured
from tests.test_conformance import MLP_SIZES
from tests.test_first_step_alignment import RATIOS, _derived, _nus

KEY = ("param", "W")
NULL_FIRST = {KEY: (True, False)}       # its gradient's first block null


@cache
def _update_args(measured) -> tuple:
    """The arguments `_checks` hands `_update_checks` on ``measured``'s MLP run."""
    with mock.patch.object(V, "_update_checks", wraps=V._update_checks) as spy:
        _fitted(measured=measured)
    return spy.call_args.args


def _updated(edit=lambda data: data, measured=_mlp_measured, unstepped: bool = False, constrained: bool = False,
             remainders: frozenset | None = None, crossed: tuple | None = None) -> list:
    """`_update_checks` of ``measured``'s run, its data through ``edit``; with ``unstepped``, read as measured at no
    first step; with ``constrained``, every class kept on a bare `Constraint` (a retraction no first step reads);
    ``remainders``: the parameters whose eps is sized on a cancellation remainder (default: the run's); ``crossed``:
    the damping crossovers located (default: `validate.damped_crossings`')."""
    d, rules, axis, ratios, data, checks, grads, executed, measured_remainders = _update_args(measured)
    remainders = measured_remainders if remainders is None else remainders
    if unstepped:
        executed = replace(executed, first_step=None)
    with (mock.patch.object(type(ADAM), "manifold_for", lambda self, p, g: Constraint()) if constrained
          else nullcontext()), (nullcontext() if crossed is None
                                else mock.patch.object(V, "damped_crossings", lambda *args: list(crossed))):
        return V._update_checks(d, rules, axis, ratios, edit(data), checks, grads, executed, remainders)


def _row(checks, name: str):
    """``name``'s update row."""
    (row,) = (c for c in checks if (c.quantity, c.name) == ("update", name))
    return row


def _update_edit(edit):
    """Data with W_h1's update row at the i-th ratio replaced by ``edit(i, r, seeds)``."""
    key = ("update", "W_h1")
    return lambda data: {r: {**found, key: edit(i, r, found[key])} for i, (r, found) in enumerate(data.items())}


STEEPER_UPDATE = _update_edit(lambda i, r, v: tuple(x * r ** 0.5 for x in v))     # a displacement 1/2 steeper
SHALLOWER_UPDATE = _update_edit(lambda i, r, v: tuple(x * r ** -0.5 for x in v))   # 1/2 shallower: as eps damps it
ZERO_SEED = _update_edit(lambda i, r, v: (0.0, *v[1:]))                             # one seed's zero: no log-slope
SAME = _update_edit(lambda i, r, v: v)


def _crossing(data):
    """W_h1's update scaled by an Adam step's share of its undamped size at |g| / eps = 1 - 0.99 r0 / r (r0 the first
    ratio): a damping regime crossing over the ratios."""
    first = min(data)
    return _update_edit(lambda i, r, v: tuple(y * (1 - 0.99 * first / r) / (2 - 0.99 * first / r) for y in v))(data)


def _aligned(slope: float) -> tuple:
    """`aligned_rows` of an own row whose seeds' overlaps scale as ratio^(2 slope) in 1 + nu."""
    executed = Executed(tuple(np.log(RATIOS)), None, True, alignment={"W": _nus(slope, 0.01)})
    return V.aligned_rows([Check("own", "W", 0.0, 0.0, 0.01, 8)], executed, V.ERROR_RATE, V.SMALL_SIZES)


class Unrecorded(ShippedModel):
    """A model recording no execution of any op."""
    def executions(self, ops, seed):
        return {op: "not recorded by the plant" for op in ops}


def _first_inputs(model) -> object:
    """`first_step_alignment` of ``model`` at the base build (4 rows), each stating class's overlaps replaced by its
    first use's recorded inputs read (`inputs`), so their refusal reaches the caller."""
    def overlaps(graph, name, inputs, size):
        return tuple(0.5 for _ in inputs(V.param_uses(graph, name)[0]))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(V, "_alignment_overlaps", overlaps)
        return V.first_step_alignment(model(_derived(4), ADAM, batch=4, seq=1))


EPS_RULES = {"W": SimpleNamespace(eps=Mono.of(width=-1))}


def _rendered(power: float, level: float = 1, opened: frozenset = frozenset(), later: float = 1) -> tuple:
    """`rendered_eps` of W's eps built by two seeds as ``level`` x 1e-8 x width^power at ratios 1, 2, 4 (the second
    seed's x ``later``) against its rule's 1e-8 x width^-1, or its base 1e-8 where ``opened`` holds it."""
    return V.rendered_eps({r: tuple(V.Built({"W": (k * level * 1e-8 * r ** power,)}, {"width": Fraction(r)}, 1e-8,
                                            opened) for k in (1, later)) for r in (1, 2, 4)}, EPS_RULES)


ROWS = Sizes(torch.ones(4), torch.ones(4), True, 1e-7)        # a use keyed by its 4 stored rows
WHOLE = Sizes(torch.ones(4), torch.ones(4), False, 1e-7)
HALVES = [(Fraction(0), Fraction(1, 2)), (Fraction(1, 2), Fraction(1))]


def _agrees(a, b) -> object:
    """`_same_path` of one unit, a in float32 and b in float64: `agrees`' verdict."""
    return V._same_path([a], [b])


PLANTS = {
    "tensor_engine.validate:_update_checks": (
        Plant(lambda: _updated(STEEPER_UPDATE), _updated, fired=lambda out: bool(V.fired(out, MLP_SIZES)),
              silent=lambda out: bool(out) and gate(out, MLP_SIZES) == ([], [])),
        # an eps sized on a cancellation remainder (`UPPER_ONLY_EPS`) may damp the step: a lower one passes
        Plant(lambda: _updated(SHALLOWER_UPDATE, remainders=frozenset()),
              lambda: _updated(SHALLOWER_UPDATE, remainders=frozenset({"W_h1"})),
              fired=lambda out: bool(V.fired(out, MLP_SIZES)),
              silent=lambda out: bool(out) and gate(out, MLP_SIZES) == ([], [])),
        # ... unless a crossover of its damping is located over the ratios: then the row is undetermined
        Plant(lambda: _updated(SHALLOWER_UPDATE, remainders=frozenset({"W_h1"}), crossed=("a located crossover",)),
              lambda: _updated(SHALLOWER_UPDATE, remainders=frozenset({"W_h1"})),
              fired=lambda out: _row(out, "W_h1").undetermined is not None,
              silent=lambda out: _row(out, "W_h1").undetermined is None and gate(out, MLP_SIZES) == ([], [])),
        *guards(_updated, (SAME, _cheap), {(SAME, _cheap, True): ValueError, (ZERO_SEED, _cheap): U,
                                           (SAME, _cheap, False, True): ValueError})),
    # a misrendered exponent or level, at any seed; an eps held open executes at its base value (`_executed_rules`)
    "tensor_engine.validate:rendered_eps": tuple(
        Plant(fault, clean, fired=lambda out: out[0][0].failed is not None,
              silent=lambda out: out[0][0].failed is None and not out[1])
        for fault, clean in ((lambda: _rendered(-0.5), lambda: _rendered(-1)),
                             (lambda: _rendered(-1, level=2), lambda: _rendered(-1)),
                             (lambda: _rendered(-1, later=2), lambda: _rendered(-1)),
                             (lambda: _rendered(-1, opened=frozenset({"W"})),
                              lambda: _rendered(0, opened=frozenset({"W"}))))),
    "tensor_engine.validate:aligned_rows": Plant(lambda: _aligned(0.5), lambda: _aligned(0.0),
                                                 fired=lambda out: bool(out[1].refuted and out[0][0].undetermined),
                                                 silent=lambda out: out[1].confirmed and not out[0][0].undetermined),
    "tensor_engine.validate:first_step_alignment": Plant(
        *(lambda batch=batch: V.first_step_alignment(ShippedModel(_derived(batch), ADAM, batch=batch, seq=1))
          for batch in (64, 4)), fired=lambda found: bool(found.partial)),      # 64 rows lead their overlaps
    "tensor_engine.validate:first_step_alignment.<locals>.inputs": Plant(lambda: _first_inputs(Unrecorded),
                                                                         lambda: _first_inputs(ShippedModel), raises=U),
    "tensor_engine.validate:_same_path": (
        Plant(lambda: V._same_path([1.0], [1.0, 1.0]), lambda: V._same_path([1.0], [1.0])),
        Plant(lambda: V._same_path([1.0, None], [1.0, 0.5]),
              lambda: V._same_path([1.0, None, AtRoundoff(1e-9)], [1.0, None, 0.5]))),
    "tensor_engine.validate:_same_path.<locals>.agrees": tuple(
        Plant(lambda a=a, b=b: _agrees(a, b), lambda: _agrees(1.0, 1.0 + 1e-4))
        for a, b in ((None, 1.0), (1.0, None), (1.0, AtRoundoff(1.0)), (1.0, 1.01))),
    "tensor_engine.validate:_by_ratio": guards(V._by_ratio, ({"W": {1: 0.1, 2: 0.2}}, (1, 2)),
                                               [({"W": {1: 0.1}}, (1, 2))]),
    "tensor_engine.validate:_copies_pooled": guards(
        lambda copies: V._copies_pooled(KEY, copies, NULL_FIRST, {}, False), ({"a": (0, 1.0), "b": (1, 4.0)},),
        [({"a": (None, 1.0)},), ({"a": (0, 1.0), "b": (0, 4.0)},)], U),
    "tensor_engine.validate:_unit_rows": guards(V._unit_rows, ([ROWS], True, HALVES), [
        ([ROWS], True, "its slice reads no block of its rows"), ([ROWS], False, HALVES), ([ROWS, ROWS], True, HALVES),
        ([ROWS], True, [(Fraction(0), Fraction(1, 3))])], U),
    "tensor_engine.validate:damped_units": guards(
        V.damped_units, ([(True, [[WHOLE]])], None),
        [([(True, [[Sizes(torch.full((4,), math.inf), torch.ones(4), False, 1e-7)]])], None)], U),
    "tensor_engine.validate:limiting_unit": guards(V.limiting_unit, ([(1.0, 2.0), (1.0, 3.0)],),
                                                   [([(1.0, 2.0), (1.0,)],)], U),
}

NOT_CHECKS = {
    "tensor_engine.validate:first_step_rows": "whether `measure` records the first-step rows, a lookup of its step",
    "tensor_engine.validate:first_step_reads_counts": "whether a first-step row reads the counts, an optimizer lookup",
    "tensor_engine.validate:states_first_step_alignment": "whether a class's own row reads the premise, a lookup",
    "tensor_engine.validate:_structural_zeros.<locals>.moves_loss": "whether a lone step reaches the loss, a graph "
                                                                    "lookup",
    "tensor_engine.validate:_structural_zeros.<locals>.moves_uses": "whether a lone step reaches its uses, a graph "
                                                                    "lookup",
}
