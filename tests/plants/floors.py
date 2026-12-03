"""Plants of the floored divisors' checks, on the models their own tests (`tests.test_norm_eps_dominance`) refute."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import floor_attained
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.measurable import EVERY, rows
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import (STEP_FIELDS, Confirmed, _read, crossings, factor_branches,
                                           require_branch, require_factor_branch)
from tensor_engine.primitives.base import floor_certificate, other_eps
from tensor_engine.primitives.route import SelectionTail
from tensor_engine.validate import CheckReading, ShippedModel, floor_branch, own_floor_rows, upstream_floor_rows
from tests import test_norm_eps_dominance as eps
from tests.plants import Plant, guards

NOT_CHECKS = {
    "tensor_engine.measurable:weakest": "the weakest of row-floor level labels",
    "tensor_engine.measurable:jointly": "the joint level of row-floor level labels",
    "tensor_engine.primitives.base:InitRows.init_rows": "unplantable, found by its annotation only: the default always "
                                                        "raises NotImplementedError (a primitive without a row rule), "
                                                        "so no clean case returns",
}
NONE = {"fired": lambda level: level is None, "silent": lambda level: level is not None}   # None: no floor derived


def _op(d, name: str):
    return next(op for op in d.graph.ops if op.output.name == name)


@cache
def _certified():
    """A norm of a fresh linear output: every output row is certified at init."""
    d = derive_for(eps._scaled_mlp(ONE, 1.0), ADAM)
    return _op(d, "norm"), d


@cache
def _sums():
    """h = W_in x, b = W_mid h; a fresh sum h + b, an echo sum h + (copy of h), and a norm of the raw input."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    x = g.input("x", d_in)
    h = g.linear(x, n, "W_in")
    s, c = g.add(h, g.linear(h, n, "W_mid"), "fresh_sum"), g.add(h, g.scale(h, ONE, "copy"), "echo_sum")
    g.loss(g.linear(g.add(g.norm(s, "fresh_norm", eps=1e-6), g.norm(c, "echo_norm", eps=1e-6)), d_out, "W_out"),
           CROSS_ENTROPY)
    g.loss(g.linear(g.norm(x, "raw_norm", eps=1e-6), d_out, "W_raw"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _rows(method: str, *names, level=EVERY):
    """``method`` of `measurable.Rows` on `_sums`'s tensors ``names`` at rows over the first one's last dim (`kept`:
    the second one a step reading the first)."""
    d = _sums()
    found, t = rows(d), d.graph.tensors
    over = (t[names[0]].dims[-1],)
    if method == "of":
        return found.of(t[names[0]], over)
    if method == "kept":
        return found.kept(t[names[0]], over, level, [t[names[1]]])
    if method == "fresh":
        return found.fresh(t[names[0]], [t[name] for name in names[1:]], over)
    return found.summed([(t[name], d.forward[name]) for name in names], over)


def _certificate(name: str, side: str = "output"):
    d = _sums()
    return floor_certificate(_op(d, name), d, side)


@cache
def _machine():
    """h at float64's default eps."""
    d = derive_for(eps._machine_premised(torch.float64), ADAM)
    return _op(d, "h"), d


@cache
def _ended():
    """B's W_out: its eps-free branch ends at 100x the base width."""
    return parameterize(derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM)["W_out"]


def _varied(**fields):
    """`_ended`'s rule, its end's ``fields`` replaced."""
    rule = _ended()
    (end,) = rule.past_crossover
    return replace(rule, past_crossover=(replace(end, **fields),)) if fields else rule


@cache
def _free():
    """A free factor after a norm whose branch ends at ~3.16x the base width."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


@cache
def _floor_bound() -> ShippedModel:
    """B: floor-bound as built (confirmed), above its floor with its rows scaled by 1e3."""
    d = derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-4), ADAM)
    return ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4)


def _upstream(input_factor: float):
    d = derive_for(eps._premised(input_factor), ADAM)
    return upstream_floor_rows(ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True),
                               seeds=eps.SEEDS)


def _shipped(ratios) -> ShippedModel:
    """B executed at ``ratios`` to its base build: its eps-free branch ends at 100x the base width."""
    d = derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-1), ADAM)
    return ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4, ratios=ratios)


def _own(width: float):
    """B's divisor's own rows at ``width`` times its base width."""
    return own_floor_rows(_shipped({"width": width}), seeds=eps.SEEDS)


def _unexecuted():
    """B's model whose executions return nothing."""
    return floor_branch(eps.Replayed(_floor_bound().derivation, lambda ops, seed: {}), seeds=1)


def _branch(factor: float = 1.0):
    shipped = _floor_bound()
    return floor_branch(shipped if factor == 1.0 else eps._at_scale(shipped, factor), seeds=eps.SEEDS)


_JOINT = (("width", Fraction(-2)), ("depth", Fraction(-2)))     # a moment falling along both axes
_TAIL = SelectionTail("norm", (Fraction(1), (("width", Fraction(1)),)), (Fraction(1), ()), (Fraction(1), ()),
                      why="a selection's tail")      # unlocated: refused wherever its count moves


PLANTS = {
    "tensor_engine.assumptions:floor_attained": guards(floor_attained, ("output", "n"), [("bogus", "n")]),
    "tensor_engine.primitives.base:floor_certificate": (
        Plant(lambda: floor_certificate(*_certified(), "gradient"), lambda: floor_certificate(*_certified(), "output"),
              **NONE),
        Plant(lambda: _certificate("echo_norm"), lambda: _certificate("fresh_norm"), **NONE),
        Plant(lambda: _certificate("raw_norm"), lambda: _certificate("fresh_norm"), **NONE)),
    "tensor_engine.measurable:Rows.of": (Plant(lambda: _rows("of", "x"), lambda: _rows("of", "fresh_sum"), **NONE),
                                         Plant(lambda: _rows("of", "echo_sum"), lambda: _rows("of", "fresh_sum"),
                                               **NONE)),
    "tensor_engine.measurable:Rows.kept": Plant(lambda: _rows("kept", "W_in", "fresh_sum", level=None),
                                                lambda: _rows("kept", "W_in", "fresh_sum"), **NONE),
    "tensor_engine.measurable:Rows.fresh": Plant(lambda: _rows("fresh", "W_in", "W_mid"),
                                                 lambda: _rows("fresh", "W_mid", "W_in"), **NONE),
    "tensor_engine.measurable:Rows.summed": Plant(lambda: _rows("summed", "W_in", "copy"),
                                                  lambda: _rows("summed", "W_in", "W_mid"), **NONE),
    "tensor_engine.primitives.base:other_eps": Plant(lambda: other_eps(*_machine(), torch.float32),
                                                     lambda: other_eps(*_machine(), torch.float64)),
    "tensor_engine.parameterization:require_branch": (
        *guards(lambda width: require_branch(_ended(), {"width": width}, STEP_FIELDS), (64,), [(128,)],
                raises=DerivationError),
        *guards(lambda fields, width, held, at: require_branch(_varied(**fields), {"width": width}, STEP_FIELDS,
                                                               _read(held, {"width": at})),
                ({}, 128, {"norm"}, 128),     # admitted on its own rows read at this build; without each condition,
                [({}, 128, {"another"}, 128), ({}, 128, {"norm"}, 64),      # refused
                 ({"branch": "eps-free"}, 128, {"norm"}, 128), ({"side": "below"}, 64, {"norm"}, 64),
                 ({"tail": _TAIL}, 128, {"norm"}, 128)],
                raises=DerivationError),
        *guards(lambda width, depth: require_branch(_varied(larger_only=True, orders=_JOINT), {"width": width,
                                                    "depth": depth}, STEP_FIELDS),
                (4, 1), [(4, 0.25)], raises=DerivationError),      # a joint read past a larger-only moment's base
        *guards(lambda depth: require_branch(_varied(larger_only=True), {"width": 2, "depth": depth}, STEP_FIELDS),
                (1,), [(0.5,)], raises=DerivationError),     # sources {0, +1} along depth: unrecorded, still smaller
        *guards(lambda at: require_branch(_varied(premise=("up",)), {"width": 2}, STEP_FIELDS,
                                          _read({"up"}, {"width": at})),
                (2,), [(4,)], raises=DerivationError)),     # a premise confirmed at another build confirms none
    "tensor_engine.parameterization:Confirmed.__new__": guards(       # a confirmation built from names, not read
        lambda build: build({"norm"}, {"width": 2}), (_read,), [(Confirmed,)]),
    "tensor_engine.parameterization:crossings": guards(      # names no check read: not a confirmation
        lambda confirmed: crossings(_ended().past_crossover, {"width": 128}, confirmed),
        (_read({"norm"}, {"width": 128}),), [(frozenset({"norm"}),), (None,)]),
    "tensor_engine.validate:CheckReading.__post_init__": guards(      # a held_at that is not the reading's own
        lambda names, at: CheckReading({"norm": (2.0,)}, {}, at={"width": 128}, held_at=_read(names, {"width": at})),
        ({"norm"}, 128), [({"norm"}, 64), ({"another"}, 128)]),
    "tensor_engine.parameterization:require_factor_branch": guards(
        lambda names, width: require_factor_branch(factor_branches(_free()), names, {"width": width}), (("free",), 2),
        {(("free",), 100): DerivationError, (("ghost",), 2): ValueError}),
    "tensor_engine.validate:floor_branch": Plant(lambda: _branch(1e3), _branch),
    "tensor_engine.validate:upstream_floor_rows": Plant(lambda: _upstream(1e-5), lambda: _upstream(1.0)),
    "tensor_engine.validate:own_floor_rows": Plant(lambda: _own(128), lambda: _own(1)),
    "tensor_engine.validate:_reads.<locals>.register.<locals>.at_base_only": (
        Plant(lambda: floor_branch(_shipped({"width": 2})), _branch, raises=ValueError),
        Plant(lambda: _branch(1e3), _branch)),      # its reading at the base build passes through
    "tensor_engine.validate:_row_margins": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(_unexecuted, _branch, raises=ValueError)),
}
