"""Re-readings of a derivation that validation compares measurements with: its rows at other scales or assumptions, and
its first step's orders."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from . import fixpoint
from .onset import orders, reading_key
from .provenance import scoped, zero_set
from .rules import reselects
from .solve import Derivation, eps_sized_for, evaluate


def reading(d: Derivation, scales: Mapping, **assumptions) -> Derivation:
    """``d``'s rows with ``scales`` in place of its own (and ``assumptions`` changed), its propagation and grown starts
    re-derived at them, read in its zero set with top-k selections held (as `validate.held_reading`)."""
    changed = replace(d.assumptions, **assumptions, propagation=None, grown_starts=None,
                      held_selection=d.assumptions.held_selection or any(map(reselects, d.graph.ops)))
    with scoped(zero_set(d)), fixpoint.memoized():
        return evaluate(d.graph, scales, changed, d.evaluated_factors)


def step_one_orders(d: Derivation, optimizer, damping: bool = True):
    """`onset.orders` damped by the eps the executed rules size (`eps_sized_for`, as `parameterize` does: an unsized eps
    would read the training gradient), or undamped (``damping`` False), memoised on ``d``."""
    key = ("step one orders", optimizer, damping, reading_key(d))
    if key not in d.orders_memo:
        d.orders_memo[key] = orders(eps_sized_for(d, optimizer), optimizer, damping)
    return d.orders_memo[key]
