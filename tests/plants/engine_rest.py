"""Planted faults of the rest of the engine's checks: refusals of the derivation's helpers, the limit calculator's
guards, the parametric certificates' structure checks and lint's guard."""
from __future__ import annotations

import functools
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import torch

from tensor_engine import ADAM, SGD, derive_for, lint, parameterize, provenance
from tensor_engine import exchange, min_width, own_rows
from tensor_engine.calculus import ADAM_MINI, MUON, SHAMPOO, Chain, Identity
from tensor_engine.claims.coefficient_certificates import _unsupported_norm
from tensor_engine.compounding import entry_root_law
from tensor_engine.cross_arch import _Unit, _unlike
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph, Reduction
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack, readout_into_stack, two_heads
from tensor_engine.parametric import (AtlasEmpty, AtlasLeaf, AtlasSplit, DisjunctiveCertificate, ParameterRegion,
                                      ParametricFamily, ParametricPin, ParametricRow, RegionalCertificate)
from tensor_engine.parametric_verify import _check_certificate, _check_family_part, _check_tree
from tensor_engine.sde import Undetermined
from tensor_engine.seeded import _between
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import FEWER, check_robust
from tensor_engine.tp.program import LimitRefusal
from tensor_engine.tp.tape import check_regroups
from tensor_engine.uniqueness import _forward_term_problem
from tensor_engine.update_norms import ADAFACTOR, Clipped
from tests.min_width_checks import residual_mlp
from tests.plants import Plant
from tests.test_op_order import pair
from tests.test_tp_primitives import _buffer_limit_model
from tests.tp_models import tied_depth_writes

NOT_CHECKS = {
    "tensor_engine.tp.tape:Tape.checkpoint": "a recompute checkpoint of the tape (runs fn unrecorded), not a check",
    "tensor_engine.provenance:capped_share": "builds the bounded note of a share past the cap `solve` decided",
    "tensor_engine.roles:_worst": "combines a sum's parts' rests (unproved over mean zero), deciding nothing",
    "tensor_engine.roles:per_block_copy": "the stream whose blocks hold their own copy of a parameter, or None",
    "tensor_engine.param_geometry:_support": "a parameter's gradient support from its uses', or None",
    "tensor_engine.claims.recurrence:_variant": "a delta-rule role name's variant, or None where it has none",
    "tensor_engine.claims.recurrence:_without_beta": "a delta-rule role name at beta = 1, or None where it vanishes",
    "tensor_engine.claim_readers:_imports.<locals>.engine": "the engine module a dotted import names, or None",
    "tensor_engine.rulelang.semantics:_str": "evaluates a rule-language string term, or passes a literal through",
    "tensor_engine.fused_reference:operand_role": "the role of a fused op's shared operand, a name lookup",
    "tensor_engine.fx_ops:op_key": "an fx node's op name, a name lookup",
    "tensor_engine.linting:_unused": "lint finding (advice): parameters the traced forward never reads",
    "tensor_engine.linting:dead": "lint findings (advice): dead parameters by liveness",
    "tensor_engine.linting:_conflicts": "lint findings (advice): the derivation's desiderata conflicts",
    "tensor_engine.linting:_vanishing": "lint findings (advice): stream updates vanishing with depth",
    "tensor_engine.linting:_fading": "lint findings (advice): stream writes fading with depth",
    "tensor_engine.linting:_lazy": "lint findings (advice): parameters training lazily",
    "tensor_engine.linting:_gauges": "lint findings (advice): the gauge directions of the rules",
    "tensor_engine.linting:_placements": "lint findings (advice): fixed multipliers away from the derived ones",
    "tensor_engine.linting:_starved": "lint findings (advice): parameters whose data exposure vanishes",
    "tensor_engine.linting:_seeded": "lint findings (advice): seeded pair modes",
    "tensor_engine.linting:_order_choices": "lint findings (advice): the solve's tie-break statements",
    "tensor_engine.linting:_undetermined": "lint findings (advice): coefficients the theory leaves open",
    "tensor_engine.linting:_conformance": "lint findings (advice): coefficients failing executed conformance",
    "tensor_engine.linting:_not_maximal": "lint findings (advice): parameters not at their maximal update",
    "tensor_engine.linting:_not_derived": "lint findings (advice): coefficients not derived",
    "tensor_engine.precision.lint:precision_findings": "lint findings (advice): number formats against the exponents",
}


# ---- the limit calculator ---------------------------------------------------------------------------------------
@functools.cache
def _limit(growing: bool, family: bool):
    """A limit model whose op ``mapped`` adds the buffer ``table`` (a fixed array, or a declared family of one value
    per coordinate), on a growing width if ``growing``, and that op's input axes and shape."""
    from tensor_engine.buffers import BufferFamily
    table = BufferFamily("constant three", lambda op, ctx: torch.full((ctx.size(op.inputs[0].dims[-1]),), 3.0,
                                                                      dtype=torch.float64)) if family else torch.ones(6)
    model, op = _buffer_limit_model("offset", {"buffer": "table", "physical_rank": 3, "buffer_axis": 2},
                                    growing=growing, buffers={"table": table})
    size = 8 if growing else 6
    return model, op, model.act_axes(op.inputs[0]), (2, 3, size)


def _table(table: torch.Tensor, growing: bool = False, family: bool = False):
    model, op, axes, shape = _limit(growing, family)
    return model.check_table(op, table, axes, shape)


def _regroup(heads: int):
    """A reshape of a width-8 output into heads x 4."""
    g = Graph()
    d, h, head_dim = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim", base_size=4)
    split = g.reshape(g.linear(g.input("x", g.dim("in")), d, "W"), (h, head_dim), "split")
    g.loss(g.linear(split, g.dim("out"), "V"))
    return check_regroups(g, {"in": 3, "d": 8, "heads": heads, "head_dim": 4, "out": 2})


# ---- arguments of a check's calls inside the engine ---------------------------------------------------------------
def _calls(owner, name: str, run) -> list:
    """The (args, kwargs) of every call of ``owner.name`` while ``run()`` runs."""
    with mock.patch.object(owner, name, wraps=getattr(owner, name)) as spy:
        run()
    return [(call.args, call.kwargs) for call in spy.call_args_list]


def _model(graph):
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4, "vocab": 50}, {"width": 1.0, "depth": 2.0}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape).double()


@functools.cache
def _grows_args(fault: str | None):
    """The arguments of `min_width._grows` on the last chain of an MLP (or the residual MLP): its hidden matrix's init
    off by width^1/2 (``"sigma"``), its first matrix's (``"output"``); of the residual MLP (``"residual"``), one of its
    multipliers scaling with width (``"multiplier"``)."""
    if fault in ("residual", "multiplier"):
        graph = residual_mlp(2, "tanh")
        if fault == "multiplier":
            graph.tensors["s0"].producer.attrs["factor"] = Mono.of(depth=Fraction(-1, 2), width=Fraction(-1, 2))
        model = _model(graph)
    else:
        model = _model(mlp(depth=2, biases=False))
        if fault is not None:
            name = {"sigma": "W_h1", "output": "W_in"}[fault]
            rule = model.rules[name]
            model.rules[name] = replace(rule, init_std=rule.init_std + Mono.of(width=Fraction(1, 2)))
    return _calls(min_width, "_grows", lambda: min_width.min_widths(model, 2.0, 0.25))[-1][0]


def _gain_graph(law: str | None, pretrained: bool = False) -> Graph:
    """A tied use reading its own rows through a gain (`tests.test_depth_tied`), drawn from ``law`` if any."""
    g = Graph()
    hidden, code = g.dim("hidden", width=1), g.dim("code")
    if law is not None:
        g.init_laws["gg"] = law
    a = g.gain(g.linear(g.linear(g.input("x", g.dim("in")), code, "V1"), hidden, "Wt"), "ga", dims=(hidden,),
               param_name="gg")
    g.loss(g.linear(a, code, "Wf", shared="Wt"))
    if pretrained:
        g.freeze("Wt", pretrained=True)
    return g


# a tied use's own rows: read through a constant gain; faults: a drawn gain, a pretrained weight, a copy per block
OWN_ROWS = {"constant gain": lambda: _gain_graph(None), "drawn gain": lambda: _gain_graph("normal"),
            "pretrained": lambda: _gain_graph(None, pretrained=True),
            "copy per block": lambda: tied_depth_writes(writes=1, in_block=True)}


@functools.cache
def _missing_args(case: str):
    graph = OWN_ROWS[case]()
    return _calls(own_rows, "_missing", lambda: own_rows.own_rows(graph, provenance.init_provenance(graph)))[-1][0]


def _missing(case: str):
    return own_rows._missing(*_missing_args(case))


@functools.cache
def _departure_args(optimizer):
    """The arguments of `exchange._departure` on the contraction pair, and the derivation's exchange."""
    return _calls(exchange, "_departure", lambda: derive_for(pair("contract"), optimizer))[-1][0]


def _departure(optimizer=ADAM, exchanged=None, rule_change=None):
    d, rules, laws, other, optimizer, traded = _departure_args(optimizer)
    if rule_change is not None:
        rules = {**rules, "U": replace(rules["U"], **rule_change(rules["U"]))}
    if exchanged is not None:
        traded = replace(traded, params=exchanged)
    return exchange._departure(d, rules, laws, other, optimizer, traded)


# ---- small hand-built inputs -------------------------------------------------------------------------------------
def _op(graph: Graph, name: str):
    return graph.tensors[name].producer


def _ramp(*moves: int) -> list[Mono]:
    return [Mono.of(t=m) for m in moves]


def _terms(after, output_after=1):
    op = _op(mlp(), "h0")
    return _forward_term_problem(op, _ramp(0, 1), after, Mono.of(t=0), Mono.of(t=output_after))


def _norm(kind: str = "rms", executed: bool = False):
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    over = Reduction.of(g, x.dims, "n", executed=((1,), 2)) if executed else None
    return _unsupported_norm(_op(g, g.norm(x, "n", gain=False, over=over, kind=kind).name))


def _unit(**change) -> _Unit:
    return replace(_Unit(("a",), ("rms",), None, None, None, (), "g", None), **change)


FAMILY = ParametricFamily(("x", "y"), ("w",), (), (), (0,))
ROW = ParametricRow({0: Fraction(1)}, (Fraction(0), (Fraction(1),)))
PIN = ParametricPin(1, (Fraction(0), (Fraction(0),)))


def _part(rows=(ROW,), pins=(PIN,), inherited=frozenset()):
    return _check_family_part(FAMILY, rows, pins, "", set(inherited))


def _region(width: int = 1) -> ParameterRegion:
    return ParameterRegion(nonnegative=((Fraction(0), (Fraction(1),) * width),))


def _regional(width: int = 1) -> RegionalCertificate:
    return RegionalCertificate(_region(width), (), (), ())


def _split(form_width: int = 1, leaf=0, node=None) -> AtlasSplit:
    return AtlasSplit((Fraction(0), (Fraction(1),) * form_width), AtlasLeaf(leaf), AtlasEmpty(),
                      node if node is not None else AtlasLeaf(1))


@functools.cache
def _dead_derivation():
    return derive_for(_dead_chain(), ADAM)


def _dead_chain() -> Graph:
    """W_in's gradient is cut by a stop-gradient: dead."""
    g = Graph()
    h = g.stop_gradient(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "cut")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


PLANTS = {
    "tensor_engine.tp.compare:check_robust": (
        Plant(fault=lambda: check_robust(1), clean=lambda: check_robust(2, {"virtual": FEWER, "sample": 2 * FEWER}),
              raises=ValueError),
        Plant(fault=lambda: check_robust(2, {"virtual": FEWER + 1, "sample": FEWER}),
              clean=lambda: check_robust(0, {"virtual": FEWER + 1, "sample": FEWER}), raises=ValueError)),
    "tensor_engine.tp.program:LimitModel.check_table": (
        Plant(fault=lambda: _table(torch.ones(1, 1, 1, 6)), clean=lambda: _table(torch.ones(6)), raises=ValueError),
        Plant(fault=lambda: _table(torch.tensor(3.0), True, True), clean=lambda: _table(torch.full((8,), 3.0), True, True),
              raises=ValueError),
        Plant(fault=lambda: _table(torch.ones(7), True, True), clean=lambda: _table(torch.ones(8), True, True),
              raises=ValueError),
        Plant(fault=lambda: _table(torch.ones(8), True), clean=lambda: _table(torch.ones(1), True), raises=LimitRefusal),
        Plant(fault=lambda: _table(torch.ones(4)), clean=lambda: _table(torch.ones(1)), raises=ValueError)),
    "tensor_engine.tp.tape:check_regroups": Plant(fault=lambda: _regroup(3), clean=lambda: _regroup(2),
                                                  raises=ValueError),
    "tensor_engine.seeded:_between": tuple(
        Plant(fault=lambda graph=graph, name=name: _between(_op(graph(), name), 0),
              clean=lambda graph=graph, name=clean: _between(_op(graph(), name), 0))
        for graph, name, clean in ((lambda: two_heads(True), "h1_detached", "h1"), (prenorm_mlp_stack, "stream", "act"),
                                   (lambda: readout_into_stack(frozen=True), "mid.up", "W_in"))),
    "tensor_engine.min_width:_grows": tuple(
        Plant(fault=lambda fault=fault: min_width._grows(*_grows_args(fault)),
              clean=lambda clean=clean: min_width._grows(*_grows_args(clean)))
        for fault, clean in (("sigma", None), ("output", None), ("multiplier", "residual"))),
    "tensor_engine.own_rows:_missing": tuple(
        Plant(fault=lambda case=case: _missing(case), clean=lambda: _missing("constant gain"))
        for case in OWN_ROWS if case != "constant gain"),
    "tensor_engine.uniqueness:_forward_term_problem": (
        Plant(fault=lambda: _terms(_ramp(1)), clean=lambda: _terms(_ramp(1, 2))),
        Plant(fault=lambda: _terms(_ramp(1, 3)), clean=lambda: _terms(_ramp(1, 2))),
        Plant(fault=lambda: _terms(_ramp(1, 2), output_after=2), clean=lambda: _terms(_ramp(1, 2)))),
    "tensor_engine.exchange:_departure": (
        Plant(fault=lambda: _departure(Chain(Clipped(Identity(), d=1))), clean=_departure),
        Plant(fault=lambda: _departure(exchanged=("U",)), clean=_departure),
        Plant(fault=lambda: _departure(rule_change=lambda rule: {"lr": rule.lr + Mono.of(width=-1)}),
              clean=_departure)),
    "tensor_engine.cross_arch:_unlike": (
        Plant(fault=lambda: _unlike([_unit(), _unit(names=("b",), geometry=("l2",))]),
              clean=lambda: _unlike([_unit(), _unit(names=("b",), forward=(Mono(),))])),
        Plant(fault=lambda: _unlike([_unit(first_step=Undetermined("x")), _unit(first_step=Undetermined("x"))]),
              clean=lambda: _unlike([_unit(), _unit(names=("b",))]))),
    "tensor_engine.compounding:entry_root_law": tuple(
        Plant(fault=lambda optimizer=optimizer: entry_root_law(optimizer.transform),
              clean=lambda: entry_root_law(ADAM.transform))
        for optimizer in (SHAMPOO, MUON, ADAM_MINI, ADAFACTOR)),
    "tensor_engine.claims.coefficient_certificates:_unsupported_norm": tuple(
        Plant(fault=fault, clean=_norm) for fault in (lambda: _norm("layer"), lambda: _norm("l2"),
                                                      lambda: _norm(executed=True))),
    "tensor_engine.parametric_verify:_check_family_part": tuple(
        Plant(fault=fault, clean=_part) for fault in (
            lambda: _part(rows=(replace(ROW, form={2: Fraction(1)}),)),
            lambda: _part(pins=(replace(PIN, variable=-1),)),
            lambda: _part(rows=(replace(ROW, bound=(Fraction(0), (Fraction(1), Fraction(1)))),)),
            lambda: _part(pins=(PIN, PIN)),
            lambda: _part(inherited={1}))),
    "tensor_engine.parametric_verify:_check_certificate": (
        Plant(fault=lambda: _check_certificate(_regional(2), 1, ""), clean=lambda: _check_certificate(_regional(), 1, "")),
        Plant(fault=lambda: _check_certificate(DisjunctiveCertificate(_region(), _regional(), losing=(_regional(2),)),
                                               1, ""),
              clean=lambda: _check_certificate(DisjunctiveCertificate(_region(), _regional(), losing=(_regional(),)),
                                               1, ""))),
    "tensor_engine.parametric_verify:_check_tree": tuple(
        Plant(fault=lambda tree=tree: _check_tree(tree, 1, "root"), clean=lambda: _check_tree(_split(), 1, "root"))
        for tree in (_split(leaf=0.0), _split(node="leaf"), _split(form_width=2))),
    "tensor_engine.linting:lint": (
        Plant(fault=lambda: lint(_dead_chain()), clean=lambda: lint(readout_into_stack(frozen=True)),
              fired=lambda found: any(f.kind == "dead" for f in found), silent=lambda found: found == []),
        Plant(fault=lambda: lint(_dead_chain(), derivation=_dead_derivation()),
              clean=lambda: lint(_dead_derivation().source, derivation=_dead_derivation()), raises=ValueError)),
}
