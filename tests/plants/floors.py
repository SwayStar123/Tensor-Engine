"""Plants of the floored divisors' checks, on the models their own tests (`tests.test_norm_eps_dominance`) refute."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache

import torch

from tensor_engine import ADAM, derive_for, far_side, parameterize
from tensor_engine.assumptions import floor_attained
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.measurable import EVERY, rows
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.evidence import _MINT, Build, Evidence, _read, build_key
from tensor_engine.parameterization import (STEP_FIELDS, _held, factor_branches, require_branch,
                                           require_factor_branch)
from tensor_engine.model_zoo.models import readout_into_stack
from tensor_engine.primitives.base import EPS_DOMINATED, EPS_FREE, floor_bound, floor_certificate, other_eps
from tensor_engine.primitives.route import SelectionTail
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import CheckReading, ShippedModel, floor_branch, own_floor_rows, upstream_floor_rows
from tests import test_norm_eps_dominance as eps
from tests.test_far_side import _declared_chain, _flattening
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
    """B's gain: its eps-free branch ends at 100x the base width, past which its step takes the far side's."""
    return parameterize(_b(), ADAM)["norm"]


@cache
def _b():
    return derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-1), ADAM)


def _inconsistency(case: str):
    """`far_side.inconsistency` on B's far side (clean), on an eps-dominated branch declared on an L2 norm's growing
    moment, on `readout_into_stack`'s far side, whose trained moment leaves its branch, and on a chain whose earlier
    declared divisor is inconsistent (``earlier`` names it, ``later`` only the consistent one), and on a moment flat
    past a later flip (``flat``: just flipped, at its eps; ``flattened``: flipped earlier, on its branch)."""
    if case in ("earlier", "later"):
        d = _declared_chain({"n1": EPS_FREE, "n2": EPS_DOMINATED})
        return far_side.inconsistency(d, ["n1", "n2"] if case == "earlier" else ["n2"], ["n2"], "width", "past")
    if case == "clean":
        (regime,) = far_side.chain(_b(), "width", "past").regimes
        return far_side.inconsistency(regime.derivation, ["norm"], ["norm"], "width", "past")
    if case in ("flat", "flattened"):   # n2 flat past n1's flip: just flipped (at its eps), or flipped earlier
        d = derive_for(_flattening({"n1": EPS_DOMINATED, "n2": EPS_FREE}), ADAM)
        return far_side.inconsistency(d, ["n1", "n2"], ["n1", "n2"] if case == "flat" else ["n1"], "width", "past")
    if case == "grows":
        grows = derive_for(eps._scaled_mlp(ONE, 1e-1, kind="l2", branch=EPS_DOMINATED), ADAM)
        return far_side.inconsistency(grows, ["norm"], ["norm"], "width", "past")
    stack = readout_into_stack()
    op = next(op for op in stack.ops if op.output.name == "mid.norm")
    op.attrs["branch"] = EPS_DOMINATED
    return far_side.inconsistency(derive_for(stack, ADAM), ["mid.norm"], ["mid.norm"], "outer", "past")


def _varied(**fields):
    """`_ended`'s rule, its end's ``fields`` replaced."""
    rule = _ended()
    (end,) = rule.past_crossover
    return replace(rule, past_crossover=(replace(end, **fields),)) if fields else rule


def _build(width: float | None) -> Build | None:
    """The synthetic build at ``width`` (`eps._evidence`'s; None: none)."""
    return None if width is None else eps._evidence((), {"width": width})["build"]


def _read_at(held, at: float, width: float) -> dict:
    """Evidence of ``held`` read at the synthetic build at ``at``, applied at the one at ``width``."""
    return {"confirmed": eps._evidence(held, {"width": at})["confirmed"], "build": _build(width)}


def _default_eps() -> Graph:
    """`eps._scaled_mlp` with its norm's epsilon its dtype's default."""
    g = eps._scaled_mlp(Mono.of(width=-1), 1e-1)
    next(op for op in g.ops if op.kind == "norm").attrs["default_eps"] = True
    return g


@cache
def _feed():
    d = derive_for(eps._gelu_feed(1.0), ADAM)
    return d, parameterize(d, ADAM)


def _bridged(change: str | None):
    """The bridge's groups for the GELU feed's model at 2x in float64 with its norm held at its build there, the model
    or call ``change``d: another base size, dtype, graph, or an extra parameter."""
    d, rules = _feed()
    base = {name: dim.base_size for name, dim in d.graph.dims.items()} | ({"hidden": 64} if change == "base" else {})
    model = GraphModel(d.graph, d, rules, Shape(base, {"width": 2.0}, {}))
    model = model.half() if change == "dtype" else model.double()
    params = dict(model.params) | ({"ghost": torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))}
                                   if change == "extra" else {})
    build = Build.of(d.graph, {"width": 2.0}, torch.float64)
    return param_groups(params, rules, {"width": 2.0}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                        engine_name=lambda key: key.rsplit("__", 1)[0], confirmed=_read({"norm"}, build),
                        build=build, graph=eps._gelu_feed(1.0) if change == "graph" else None, stock=True)


def _declared_op(epsilon: float):
    """A norm declaring its eps-dominated branch, with epsilon ``epsilon`` (0: no floored divisor)."""
    g = Graph()
    return g.norm(g.input("x", g.dim("in", base_size=16)), "norm", eps=epsilon, branch=EPS_DOMINATED).producer


@cache
def _free():
    """A free factor after a gainless norm whose branch ends at ~3.16x the base width, past which it grows."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1, gain=False), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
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


def _declared(base_factor: float):
    """B with its norm declared eps-dominated, built with multiplier ``base_factor`` (1e-1: its moment above eps)."""
    d = derive_for(eps._scaled_mlp(Mono.of(width=-1), base_factor, branch=EPS_DOMINATED), ADAM)
    return floor_branch(ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4), seeds=eps.SEEDS)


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
                                                               **_read_at(held, at, width)),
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
                                          **_read_at({"up"}, at, 2)),
                (2,), [(4,)], raises=DerivationError)),     # a premise confirmed at another build confirms none
    "tensor_engine.evidence:Evidence.__post_init__": guards(       # evidence built from names, not minted by a check
        lambda mint: Evidence(frozenset({"norm"}), "a key", mint), (_MINT,), [(None,)]),
    "tensor_engine.evidence:build_key": guards(      # a default epsilon read with no dtype
        lambda dtype: build_key(Build.of(_default_eps(), {"width": 2}, dtype)), (torch.float32,), [(None,)]),
    "tensor_engine.parameterization:_held": guards(      # names no check read; evidence without its build, or at others
        lambda confirmed, width: _held(confirmed, {"width": 128}, _build(width)),
        (_read_at({"norm"}, 128, 128)["confirmed"], 128),
        [(frozenset({"norm"}), 128), (_read_at({"norm"}, 128, 128)["confirmed"], None),
         (_read_at({"norm"}, 128, 128)["confirmed"], 64)]),
    "tensor_engine.torch_bridge:_of_build": guards(       # parameters that are not the evidence's build's
        _bridged, (None,), [("base",), ("dtype",), ("graph",), ("extra",)], raises=ValueError),
    "tensor_engine.validate:CheckReading.__post_init__": guards(      # a held_at that is not the reading's own
        lambda names: CheckReading({"norm": (2.0,)}, {}, at={"width": 128}, held_at=_read_at(names, 128, 128)[
            "confirmed"]), ({"norm"},), [({"another"},)]),
    "tensor_engine.parameterization:require_factor_branch": guards(
        lambda names, width: require_factor_branch(factor_branches(_free()), names, {"width": width}), (("free",), 2),
        {(("free",), 100): DerivationError, (("ghost",), 2): ValueError}),
    "tensor_engine.primitives.base:floor_bound": Plant(lambda: floor_bound(_declared_op(0)),
                                                       lambda: floor_bound(_declared_op(1e-6)), raises=DerivationError),
    "tensor_engine.validate:floor_branch": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(lambda: _declared(1e-1), lambda: _declared(1e-4))),
    "tensor_engine.far_side:inconsistency": (Plant(lambda: _inconsistency("grows"), lambda: _inconsistency("clean")),
                                             Plant(lambda: _inconsistency("trained"), lambda: _inconsistency("clean")),
                                             Plant(lambda: _inconsistency("earlier"), lambda: _inconsistency("later")),
                                             Plant(lambda: _inconsistency("flat"),
                                                   lambda: _inconsistency("flattened"))),
    "tensor_engine.validate:upstream_floor_rows": Plant(lambda: _upstream(1e-5), lambda: _upstream(1.0)),
    "tensor_engine.validate:own_floor_rows": Plant(lambda: _own(128), lambda: _own(1)),
    "tensor_engine.validate:_reads.<locals>.register.<locals>.at_base_only": (
        Plant(lambda: floor_branch(_shipped({"width": 2})), _branch, raises=ValueError),
        Plant(lambda: _branch(1e3), _branch)),      # its reading at the base build passes through
    "tensor_engine.validate:_row_margins": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(_unexecuted, _branch, raises=ValueError)),
}
