"""Per-coefficient narrowing by exact enumeration over declared finite families (`assumptions.FAMILIES`).

`verification.statuses` charges every coefficient with every premise: no dataflow slice is sound (a backward pass moves
built shares, and through them init exponents). Here each charged premise with a declared family is re-derived through
the shipped path (`derive_for`, then `parameterize`) under every joint choice of its alternatives other than the
nominal's (a *world*, run once each). A coefficient sheds a set D of such premises when every world varying only
premises in D renders it as the nominal does (a refusal is a value) and charges it no premise the nominal does not. A
premise with no family stays charged; so does a dropped premise's family adequacy (`adequacy`) unless its family is
exhaustive.
"""
from __future__ import annotations

import functools
import itertools
import math
import multiprocessing
from collections.abc import Callable
from dataclasses import dataclass, replace

from .assumptions import FAMILIES, Assumptions, Stated, world
from .calculus import DecayRadius, Optimizer
from .errors import DerivationError
from .graph import Graph
from .parameterization import Gauge, MultiplierFree, Rule, parameterize
from .solve import derive_for
from .verification import Level, Verification, weakest

ADEQUACY = "family adequacy of "      # the `assumptions.STEMS` entry of `adequacy`'s names


def adequacy(name: str) -> Stated:
    """What dropping ``name`` leaves charged where its family is not exhaustive: the run is one of its readings."""
    family = FAMILIES[name]
    return Stated(f"{ADEQUACY}{name}", f"the run is described by `{name}` read at one of "
                                       f"{', '.join(map(str, family.alternatives))}: {family.why}")


@dataclass(frozen=True)
class Narrowed:
    """`narrowed`'s result: the rules with each coefficient's narrowed `Verification`, the family premises enumerated,
    the worlds run, and (by rule and coefficient) the premises each sheds."""
    rules: dict[str, Rule]
    enumerated: tuple[str, ...]
    worlds: int
    shed: dict[tuple[str, str], tuple[str, ...]]


@dataclass(frozen=True)
class Task:
    """What every world derives and renders: `derive_for`'s and `parameterize`'s arguments (``training``: the
    derivation's `TrainingScale`s, or None)."""
    graph: Graph
    optimizer: Optimizer
    assumptions: Assumptions = Assumptions()
    init_independent_of: tuple[str, ...] = ()
    init: dict | None = None
    gauge: Gauge = MultiplierFree()
    training: Callable | None = None
    decay_radius: DecayRadius | str = DecayRadius.UPDATE

    def derivation(self):
        return derive_for(self.graph, self.optimizer, self.assumptions, self.init_independent_of, self.init)

    def rules(self, d) -> dict[str, Rule]:
        return parameterize(d, self.optimizer, self.gauge, None if self.training is None else self.training(d),
                            self.decay_radius)


def _rendered(rules) -> dict:
    """By (rule, coefficient): its value and the premises charged to it."""
    return {(name, c): (getattr(rule, c), frozenset(v.stated)) for name, rule in rules.items()
            for c, v in rule.verification.items()}


def _world(task: Task, choices: tuple) -> dict | str:
    """One world's `_rendered` coefficients, or its refusal."""
    try:
        with world(dict(choices)):
            return _rendered(task.rules(task.derivation()))
    except (DerivationError, ValueError) as error:      # the engine's refusals: a value no rendered one equals
        return f"refused: {type(error).__name__}: {error}"


def narrowed(task: Task, budget: int = 64, workers: int = 1) -> Narrowed:
    """``task``'s rules, each coefficient charged only with the premises some enumerated world needs (module doc).
    ``budget``: the most worlds run; ValueError beyond it (nothing is narrowed on a partial enumeration)."""
    d = task.derivation()
    rules = task.rules(d)
    charged = dict.fromkeys(n for rule in rules.values() for v in rule.verification.values() for n in v.stated)
    # the alternatives other than the nominal reading: a family with none left is not exercised
    axes = {n: [a for a in FAMILIES[n].alternatives if a != getattr(d.assumptions, FAMILIES[n].field)]
            for n in charged if n in FAMILIES}
    enumerated = tuple(n for n, alternatives in axes.items() if alternatives)
    if (size := math.prod(len(axes[n]) + 1 for n in enumerated)) > budget:
        raise ValueError(f"{size} worlds over {', '.join(enumerated)} exceed the budget of {budget}")
    keys = [tuple(c for c in combo if c is not None)
            for combo in itertools.product(*([None, *((n, a) for a in axes[n])] for n in enumerated))][1:]
    one = functools.partial(_world, task)
    if workers > 1:     # spawned: no forked threads; a world changes only `solve._for`'s assumptions, which key caches
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            found = dict(zip(keys, pool.map(one, keys, chunksize=1)))
    else:
        found = {key: one(key) for key in keys}
    found[()] = _rendered(rules)
    shed = {key: dropped for key, (_, stated) in found[()].items() if stated
            if (dropped := _shed(key, enumerated, found))}
    out = {name: replace(rule, verification={c: _narrow(v, shed.get((name, c), ()))
                                             for c, v in rule.verification.items()}) for name, rule in rules.items()}
    return Narrowed(out, enumerated, len(found), shed)


def _shed(key, enumerated, found) -> tuple[str, ...]:
    """A maximal set (greedy in ``enumerated``'s order; valid sets are closed under subsets, so it is sound) every world
    varying only its premises leaves ``key`` at its nominal value with no premise the nominal does not charge it."""
    value, charged = found[()][key]
    dropped: list[str] = []
    for name in enumerated:
        trial = {*dropped, name}
        if all(isinstance(rendered, dict) and key in rendered and rendered[key][0] == value
               and rendered[key][1] <= charged
               for choices, rendered in found.items() if {n for n, _ in choices} <= trial):
            dropped.append(name)
    return tuple(dropped)


def _narrow(v: Verification, dropped: tuple[str, ...]) -> Verification:
    if not dropped or v.level is not Level.STATED:
        return v
    left = (*(n for n in v.stated if n not in dropped),
            *(f"{ADEQUACY}{n}" for n in dropped if not FAMILIES[n].exhaustive))
    return replace(v, stated=left, level=weakest(left, v.issues, v.uncredited))
