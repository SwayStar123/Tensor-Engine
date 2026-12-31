"""Planted faults of the rest of the engine's checks: refusals of the derivation's helpers, the limit calculator's
guards, the parametric certificates' structure checks and lint's guard."""
from __future__ import annotations

import functools
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch

from tensor_engine import ADAM, SGD, MultiplierFree, derive_for, lint, lp, parameterize, provenance, solve
from tensor_engine import exchange, linting, min_width, own_rows
from tensor_engine.calculus import ADAM_MINI, MUON, SHAMPOO, Chain, Identity
from tensor_engine.claims import coefficient_certificates as cc
from tensor_engine.claims.coefficient_certificates import _exchangeable_producer, _unsupported_norm
from tensor_engine.compounding import entry_root_law
from tensor_engine.desiderata import Desideratum
from tensor_engine.exponents import Affine, Envelope, Mono, Var
from tensor_engine.graph import Graph, Reduction
from tensor_engine.lp import SearchNode
from tensor_engine.model_zoo.models import deep_transformer, mlp, prenorm_mlp_stack, readout_into_stack, two_heads
from tensor_engine.parametric import (AtlasEmpty, AtlasLeaf, AtlasSplit, DisjunctiveCertificate, InfeasibleCertificate,
                                      ParameterRegion, ParametricBranch, ParametricFamily, ParametricPin, ParametricRow,
                                      RegionalCertificate)
from tensor_engine.parametric_explore import explore
from tensor_engine.parametric_verify import (_check_certificate, _check_family_part, _check_tree,
                                             _verify_enumerated_disjunction, _verify_status, verify_atlas,
                                             verify_region)
from tensor_engine.roles import MEAN_ZERO, _worst
from tensor_engine.netsor import Combine
from tensor_engine.seeded import _between
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import FEWER, check_robust
from tensor_engine.tp.program import LimitModel, LimitRefusal
from tensor_engine.tp.tape import check_regroups
from tensor_engine.uniqueness import _forward_term_problem
from tensor_engine.update_norms import ADAFACTOR, Clipped
from tests.min_width_checks import residual_mlp
from tests.plants import Plant, calls
from tests.test_lint import _mlp_trace, _readout, top1_graph
from tests.test_op_order import pair
from tests.test_parametric_lp import b6_atlas
from tests.tp_primitive_cases import _buffer_limit_model
from tests.tp_models import dense_tanh_mlp, tied_depth_writes
from tools.coefficient_certificates import SHIPPED as COEFFICIENT_DERIVATIONS, certify as coefficient_certify
from tests.solver_corpus import NEGATIVE_DELTA, certificates as solver_certificates, perturbed

NOT_CHECKS = {
    "tensor_engine.validate:_checks.<locals>.undetermined": "builds an undetermined row; `_checks` decides it",
    "tensor_engine.provenance:capped_share": "builds the bounded note of a share past the cap `solve` decided",
    "tensor_engine.roles:per_block_copy": "the stream whose blocks hold their own copy of a parameter, or None",
    "tensor_engine.param_geometry:_support": "a parameter's gradient support from its uses', or None",
    "tensor_engine.claims.recurrence:_variant": "a delta-rule role name's variant, or None where it has none",
    "tensor_engine.claims.recurrence:_without_beta": "a delta-rule role name at beta = 1, or None where it vanishes",
    "tensor_engine.claim_readers:_imports.<locals>.engine": "the engine module a dotted import names, or None",
    "tensor_engine.rulelang.semantics:_str": "evaluates a rule-language string term, or passes a literal through",
    "tensor_engine.fused_reference:operand_role": "the role of a fused op's shared operand, a name lookup",
    "tensor_engine.fx_ops:op_key": "an fx node's op name, a name lookup",
    "tests.primcheck_audit:replay_test.<locals>.test_checked_replays":
        "runs `checked_witnesses` on each dump of a replay group, which decides",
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
    "tensor_engine.linting:_finite_width_finding": "builds the finding of a read `linting._finite_width` decided",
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
def _model(graph):
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4, "vocab": 50}, {"width": 1.0, "depth": 2.0}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape).double()


class _Captured(Exception):
    """Carries `min_width._grows`'s arguments out: the width search after it is not what the plant exercises."""


def _grows_of(model, wanted) -> tuple:
    """The arguments of the first `min_width._grows` call of ``model``'s min_widths whose steps ``wanted`` accepts."""
    def spy(*args):
        if wanted(args[1]):
            raise _Captured(*args)
        return "not the wanted chain"
    try:
        with mock.patch.object(min_width, "_grows", spy):
            min_width.min_widths(model, 2.0, 0.25)
    except _Captured as found:
        return found.args
    raise AssertionError("no `_grows` call with the wanted steps")


def _scaled(steps) -> list:
    return [step for step in steps if isinstance(step.instruction, Combine) and step.op.attrs.get("factor")]


@functools.cache
def _grows_args(fault: str | None):
    """The arguments of `min_width._grows` on a chain of an MLP (or the last block of a residual MLP): its hidden
    matrix's init off by width^1/2 (``"sigma"``), its first matrix's (``"output"``)."""
    if fault == "residual":
        return _grows_of(_model(residual_mlp(2, "tanh")), _scaled)
    model = _model(mlp(depth=2, biases=False))
    if fault is not None:
        name = {"sigma": "W_h1", "output": "W_in"}[fault]
        rule = model.rules[name]
        model.rules[name] = replace(rule, init_std=rule.init_std + Mono.of(width=Fraction(1, 2)))
    return _grows_of(model, lambda steps: any(step.op.param.name == "W_h1" for step in steps if step.op.param))


def _grows_multiplier():
    """`_grows` of the residual MLP with one of its stream multipliers scaling with width (set on the clean model's
    op: deriving the multiplier-faulted graph only adds cost)."""
    model, steps, matrices, dims = _grows_args("residual")
    step = _scaled(steps)[0]
    with mock.patch.dict(step.op.attrs, factor=step.op.attrs["factor"] + Mono.of(width=Fraction(-1, 2))):
        return min_width._grows(model, steps, matrices, dims)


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


def _softmaxed_rows() -> Graph:
    """A tied use's own rows read through a feature softmax, which has no own-component rule."""
    g = Graph()
    hidden, code = g.dim("hidden", width=1), g.dim("code")
    h = g.linear(g.linear(g.input("x", g.dim("in")), code, "V1"), hidden, "Wt")
    g.loss(g.linear(g.feature_softmax(h, hidden, name="soft"), code, "Wf", shared="Wt"))
    return g


def _transposed_twice() -> Graph:
    """A square weight, then its transpose twice: the second transposed use reads the weight again."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.linear(g.input("x", g.dim("in")), d, "V1"), d, "Wt")
    again = g.linear(h, d, "Wm", shared="Wt", parameter_transpose=True)
    g.loss(g.linear(again, d, "Wf", shared="Wt", parameter_transpose=True))
    return g


# a tied use's own rows, read through a constant gain (no refusal); faults: each refusal and what it says
OWN_ROWS = {"constant gain": (lambda: _gain_graph(None), None),
            "drawn gain": (lambda: _gain_graph("normal"), "gg is a random draw at init"),
            "pretrained": (lambda: _gain_graph(None, pretrained=True), "Wt is pretrained"),
            "copy per block": (lambda: tied_depth_writes(writes=1, in_block=True), "has a copy per block"),
            "two lookups": (lambda: tied_depth_writes(writes=2), "embed has 2 upstream uses in the other orientation"),
            "read again": (_transposed_twice, "its input reads Wt again through Wm"),
            "no own rule": (_softmaxed_rows, "feature_softmax soft, which has no own-component rule")}


def _says(fault, clean, message: str) -> Plant:
    """A why-string check: the fault's names ``message``, the clean case has none."""
    return Plant(fault, clean, fired=lambda why: message in (why or ""), silent=lambda why: why is None)


@functools.cache
def _missing_args(case: str):
    graph = OWN_ROWS[case][0]()
    return calls(own_rows, "_missing", lambda: own_rows.own_rows(graph, provenance.init_provenance(graph)))[-1][0]


def _missing(case: str):
    return own_rows._missing(*_missing_args(case))


@functools.cache
def _departure_args(optimizer):
    """The arguments of `exchange._departure` on the contraction pair, and the derivation's exchange."""
    return calls(exchange, "_departure", lambda: derive_for(pair("contract"), optimizer))[-1][0]


def _departure(optimizer=ADAM, exchanged=None, rule_change=None, point=None, unruled=None):
    """``point``: the order's point as a change of (midpoint, point); ``unruled``: a parameter the midpoint's rules
    leave out."""
    d, rules, laws, other, optimizer, traded = _departure_args(optimizer)
    if rule_change is not None:
        rules = {**rules, "U": replace(rules["U"], **rule_change(rules["U"]))}
    if exchanged is not None:
        traded = replace(traded, params=exchanged)
    if point is not None:
        other = point(d, other)
    rules = {name: rule for name, rule in rules.items() if name != unruled}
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


def _limit_run(virtual: int):
    g = dense_tanh_mlp()
    d = derive_for(g, ADAM)
    x = torch.randn(4, 1, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    run = LimitModel(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8}, base_lr=0.02,
                     virtual=virtual, sample=64).train(tokens, targets, 3, inputs={"x": x})
    return g, d, run


@functools.cache
def _limit_runs():
    """A limit run whose bases saturate, and the run at the particle count that clears them."""
    g, d, run = _limit_run(1)
    return (g, d, run), _limit_run(max(s.clearing for s in run.rank_saturated.values()))


LINTED = {      # lint runs whose sub-checks' arguments the plants replay
    "zero readout": lambda: lint(_readout(True)),           # W's gradient reached only through a zero-init weight
    "readout": lambda: lint(_readout(False)),
    "top-1 router": lambda: lint(top1_graph(), sizes={"experts": 4, "top": 1}),     # never stepped
    "saturated": lambda: (lambda g, d, run: lint(g, derivation=d, limit=run))(*_limit_runs()[0]),
    "cleared": lambda: (lambda g, d, run: lint(g, derivation=d, limit=run))(*_limit_runs()[1]),
    "batch 256": lambda: lint(_mlp_trace(256), scale={"width": 64}),     # a sign read before its crossover
    "batch 4": lambda: lint(_mlp_trace(4), scale={"width": 64}),
}


@functools.cache
def _lint_args(check: str, run: str):
    (call,) = calls(linting, check, LINTED[run])
    return call


def _linted(check: str, run: str):
    """`linting.<check>` on the arguments `lint` gave it in the ``run`` of `LINTED`."""
    args, kwargs = _lint_args(check, run)
    return getattr(linting, check)(*args, **kwargs)


def _lints(check: str, fault: str, clean: str, kind: str) -> Plant:
    return Plant(lambda: _linted(check, fault), lambda: _linted(check, clean),
                 fired=lambda found: any(f.kind == kind for f in found), silent=lambda found: found == [])


@functools.cache
def _logits(tied=False):
    """The loss input and certificate configuration of an untied MLP, or of a transformer reading its logits through
    the tied embedding."""
    graph = deep_transformer(tied=True) if tied else mlp()
    d = derive_for(graph, SGD)
    (t,) = d.graph.loss_inputs
    return t, cc.Config(d.graph, d, parameterize(d, SGD, MultiplierFree()))


def _producer(fault=None):
    """`_exchangeable_producer` on the untied MLP's logits; ``fault`` "act": a hidden activation in their place,
    "bias": the class bias used twice."""
    t, cfg = _logits()
    if fault == "act":
        t = next(op.output for op in cfg.graph.ops if op.kind == "act")
    if fault == "bias":
        cfg = SimpleNamespace(graph=SimpleNamespace(ops=(*cfg.graph.ops, t.producer)), d=cfg.d)
    return _exchangeable_producer(t, cfg)


PLANTS = {
    "tensor_engine.tp.compare:check_robust": (
        Plant(fault=lambda: check_robust(1), clean=lambda: check_robust(2, {"virtual": FEWER, "sample": 2 * FEWER}),
              raises=ValueError),
        Plant(fault=lambda: check_robust(2, {"virtual": FEWER + 1, "sample": FEWER}),
              clean=lambda: check_robust(0, {"virtual": FEWER + 1, "sample": FEWER}), raises=ValueError)),
    "tensor_engine.tp.program:LimitModel.check_table": (
        Plant(fault=lambda: _table(torch.ones(1, 1, 1, 6)), clean=lambda: _table(torch.ones(6)), raises=ValueError),
        Plant(fault=lambda: _table(torch.tensor(3.0), True, True),
              clean=lambda: _table(torch.full((8,), 3.0), True, True), raises=ValueError),
        Plant(fault=lambda: _table(torch.ones(7), True, True), clean=lambda: _table(torch.ones(8), True, True),
              raises=ValueError),
        Plant(fault=lambda: _table(torch.ones(8), True), clean=lambda: _table(torch.ones(1), True),
              raises=LimitRefusal),
        Plant(fault=lambda: _table(torch.ones(4)), clean=lambda: _table(torch.ones(1)), raises=ValueError)),
    "tensor_engine.tp.tape:check_regroups": Plant(fault=lambda: _regroup(3), clean=lambda: _regroup(2),
                                                  raises=ValueError),
    "tensor_engine.seeded:_between": tuple(
        Plant(fault=lambda graph=graph, name=name: _between(_op(graph(), name), 0),
              clean=lambda graph=graph, name=clean: _between(_op(graph(), name), 0))
        for graph, name, clean in ((lambda: two_heads(True), "h1_detached", "h1"), (prenorm_mlp_stack, "stream", "act"),
                                   (lambda: readout_into_stack(frozen=True), "mid.up", "W_in"))),
    "tensor_engine.min_width:_grows": (
        *(Plant(fault=lambda fault=fault: min_width._grows(*_grows_args(fault)),
                clean=lambda: min_width._grows(*_grows_args(None))) for fault in ("sigma", "output")),
        Plant(fault=_grows_multiplier, clean=lambda: min_width._grows(*_grows_args("residual")))),
    "tensor_engine.own_rows:_missing": tuple(
        _says(lambda case=case: _missing(case), lambda: _missing("constant gain"), message)
        for case, (_, message) in OWN_ROWS.items() if message),
    "tensor_engine.uniqueness:_forward_term_problem": (
        Plant(fault=lambda: _terms(_ramp(1)), clean=lambda: _terms(_ramp(1, 2))),
        Plant(fault=lambda: _terms(_ramp(1, 3)), clean=lambda: _terms(_ramp(1, 2))),
        Plant(fault=lambda: _terms(_ramp(1, 2), output_after=2), clean=lambda: _terms(_ramp(1, 2)))),
    "tensor_engine.exchange:_departure": tuple(
        _says(lambda change=change: _departure(**change), _departure, message) for change, message in (
            ({"exchanged": ("U",)}, "scales do not move as one rescaling"),
            # W stays at the midpoint: U's move alone rescales the contraction
            ({"point": lambda d, other: replace(other, scales={**other.scales, "W": d.scales["W"]})},
             "no exact, stream-preserving, unconditional loss rescaling"),
            ({"point": lambda d, other: replace(other, unsettled=("no fixed point",))}, "it renders no rules"),
            ({"unruled": "A"}, "it rules other parameters"),
            ({"optimizer": Chain(Clipped(Identity(), d=1))}, "step is not covariant"),
            ({"rule_change": lambda rule: {"lr": rule.lr + Mono.of(width=-1)}},
             "U's rule is not the midpoint's moved"))),
    "tensor_engine.compounding:entry_root_law": tuple(
        Plant(fault=lambda optimizer=optimizer: entry_root_law(optimizer.transform),
              clean=lambda: entry_root_law(ADAM.transform))
        for optimizer in (SHAMPOO, MUON, ADAM_MINI, ADAFACTOR)),
    "tensor_engine.claims.coefficient_certificates:_exchangeable_producer": tuple(
        Plant(fault=fault, clean=_producer) for fault in (lambda: _exchangeable_producer(*_logits(tied=True)),
                                                          lambda: _producer("act"), lambda: _producer("bias"))),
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
        Plant(fault=lambda: _check_certificate(_regional(2), 1, ""),
              clean=lambda: _check_certificate(_regional(), 1, "")),
        Plant(fault=lambda: _check_certificate(DisjunctiveCertificate(_region(), _regional(), losing=(_regional(2),)),
                                               1, ""),
              clean=lambda: _check_certificate(DisjunctiveCertificate(_region(), _regional(), losing=(_regional(),)),
                                               1, ""))),
    "tensor_engine.parametric_verify:_check_tree": (
        *(Plant(fault=lambda tree=tree: _check_tree(tree, 1, "root"), clean=lambda: _check_tree(_split(), 1, "root"))
          for tree in (_split(leaf=0.0), _split(node="leaf"), _split(form_width=2), "leaf")),
        Plant(fault=lambda: _check_tree(AtlasLeaf(0.0), 1, "root"), clean=lambda: _check_tree(AtlasLeaf(0), 1, "root"))),
    "tensor_engine.linting:lint": (
        Plant(fault=lambda: lint(_dead_chain()),
              # zero writes would make mid.up's gradient one-sided, a true finding
              clean=lambda: lint(readout_into_stack(frozen=True, zero_writes=False)),
              fired=lambda found: any(f.kind == "dead" for f in found), silent=lambda found: found == []),
        Plant(fault=lambda: lint(mlp(), scale={"width": 64}), clean=LINTED["batch 256"], raises=ValueError),
        Plant(fault=lambda: lint(_dead_chain(), derivation=_dead_derivation()),
              clean=lambda: lint(_dead_derivation().source, derivation=_dead_derivation()), raises=ValueError),
        Plant(fault=lambda: lint(mlp(2, "relu"), limit=_limit_runs()[0][2]), clean=LINTED["saturated"],
              raises=ValueError)),
    "tensor_engine.linting:_one_sided": _lints("_one_sided", "zero readout", "readout", "one_sided"),
    "tensor_engine.linting:_unstepped": _lints("_unstepped", "top-1 router", "readout", "dead"),
    "tensor_engine.linting:_rank_saturated": _lints("_rank_saturated", "saturated", "cleared", "rank_saturation"),
    "tensor_engine.linting:_finite_width": _lints("_finite_width", "batch 256", "batch 4", "finite_width"),
}


# ---- exact LP and search certificates ----------------------------------------------------------------------------
def _finds(message: str) -> dict:
    """A problem list's reading: it names ``message`` (a fault), it is empty (the clean case)."""
    return {"fired": lambda problems: any(message in problem for problem in problems),
            "silent": lambda problems: problems == []}


def _problems(fault, clean, message: str) -> Plant:
    return Plant(fault, clean, **_finds(message))


def _problem(fault, clean, message: str) -> Plant:
    """`_problems`, the problem list being ``message`` alone (no caller's prefix on it)."""
    return Plant(fault, clean, fired=lambda problems: problems == [message], silent=lambda problems: problems == [])


def _piece():
    """A solve's certificate with pins and lexicographic stages, from the certified MLP with a positions axis."""
    return solver_certificates("MlpPositionsAdam")[3][2]


def _piece_union(piece: bool):
    """`lp.verify` of a union-piece certificate (its rows past `base_row_count` restrict it: the certified SGD MLP's),
    asked as a piece or not."""
    return lp.verify(solver_certificates("MlpSgd")[3][0], piece=piece)


def _verified(change=lambda c: c, **request):
    return lp.verify(change(_piece()), piece=request.pop("piece", True), **request)


def _repinned(c):
    pin, value = next(iter(c.pin_values.items()))
    return replace(c, point=[x + 1 if i == pin else x for i, x in enumerate(c.point)])


def _stage(c, dual):
    """``c`` with its first stage's multipliers replaced by ``dual(old)``."""
    (target, old), *rest = c.steps
    return replace(c, steps=[(target, dual(old)), *rest])


V = Var("mu", "weight")


def alternative(bound: int, sign: int) -> Affine:
    """sign * mu[weight] <= sign * bound, at width 1."""
    return Affine(Mono.of(width=-bound * sign), ((V, Fraction(sign)),))


@functools.cache
def _search(*alternatives: tuple[int, int], result: bool = True, pinned: bool = False):
    """The certified search of mu[weight] <= 3 over one disjunction of ``alternatives`` (bound, sign); ``pinned``: with
    a second variable, pinned at 0."""
    desideratum = Desideratum("stability", tuple(alternative(*a) for a in alternatives), "a split")
    pins = {Var("sigma", "weight"): Fraction(0)} if pinned else {}
    return solve._certify_branches([(alternative(3, 1), "upper")], [V, *pins], [V], "width", pins, (desideratum,),
                                   {V: Fraction(1), **pins} if result else None)


def _accepted():
    """mu <= 1 or mu >= 5 under mu <= 3: a split into a feasible leaf (mu = 1) and an infeasible one."""
    return _search((1, 1), (5, -1))


def _pinned():
    return _search((1, 1), (5, -1), pinned=True)


def _rejected():
    """mu >= 5 or mu >= 6 under mu <= 3: every leaf infeasible."""
    return _search((5, -1), (6, -1), result=False)


def _empty():
    """The infeasible leaf mu <= 3, mu >= 5 and its witness."""
    return _rejected().tree.children[0].leaf


def _child(s, k: int, node):
    """``s`` with its root split's ``k``-th child replaced by ``node(child)``."""
    children = list(s.tree.children)
    children[k] = node(children[k])
    return replace(s, tree=replace(s.tree, children=children))


def _leaf(s, k: int, change):
    return _child(s, k, lambda node: replace(node, leaf=change(node.leaf)))


def _disjoined(s, alternatives):
    """``s`` with one more disjunction, ``alternatives``, which no node splits on."""
    return replace(s, disjunctions=[*s.disjunctions, alternatives], disjunction_whys=[*s.disjunction_whys, "added"])


UNSHIFTED = [({0: Fraction(1)}, Fraction(1)), ({0: Fraction(1)}, Fraction(7))]


def _merged_unshifted(s):
    return replace(_disjoined(s, UNSHIFTED), tree=replace(s.tree, split=(0, 1)))


def _pruned(s):
    return replace(s, tree=replace(s.tree, children=s.tree.children[:1]))


def _resplit(s):
    """The feasible leaf under a second split on the root's disjunction."""
    return _child(s, 0, lambda node: SearchNode(split=(0,), children=[node, node]))


# the search tree corruptions `_verify_search` refuses, each with its problem
SEARCH_FAULTS = {
    "leaf also contains a split": lambda: _child(_accepted(), 0, lambda node: replace(node, split=(0,))),
    "neither a split nor a leaf": lambda: _child(_accepted(), 0, lambda node: SearchNode()),
    "is empty, absent or repeated": lambda: _resplit(_accepted()),
    "merges disjunctions that are not shifted": lambda: _merged_unshifted(_accepted()),
    "children, expected": lambda: _pruned(_accepted()),
    "primal": lambda: _leaf(_accepted(), 0, lambda leaf: perturbed(leaf, -NEGATIVE_DELTA)),
    "remaining disjunction": lambda: _disjoined(_accepted(), [({0: Fraction(1)}, Fraction(0))]),
    "rejected search contains a feasible leaf": lambda: replace(_accepted(), result=None),
    "accepted search contains no feasible leaf": lambda: replace(_rejected(), result=[Fraction(1)]),
    "violates a requested row": lambda: replace(_accepted(), result=[Fraction(4)]),
    "violates a disjunction": lambda: replace(_accepted(), result=[Fraction(2)]),
    "differs from the certified maximum": lambda: replace(_accepted(), result=[Fraction(0)]),
}


def _search_problems(certificate, rows=None):
    return lp._verify_search(certificate, rows=rows, objectives=None, pins=None)


@functools.cache
def _coefficients():
    return coefficient_certify(COEFFICIENT_DERIVATIONS["MlpSgd"])[3]


def _coefficient(change=lambda c: c):
    return cc.verify(change(_coefficients()))


def _claimed(bound):
    def apply(c):
        label, expr, _ = c.coefs[0]
        return cc.Certificate(c.names, c.box, [(label, expr, bound(c.coefs[0][2])), *c.coefs[1:]])
    return apply


CERTIFICATES = {
    "tensor_engine.lp:verify": (
        _problems(lambda: _piece_union(False), lambda: _piece_union(True), "piece certificate"),
        _problems(lambda: _verified(rows=_piece().rows[1:]), _verified, "rows differ"),
        _problems(lambda: _verified(lambda c: replace(c, disjunctions=[*c.disjunctions, [({}, Fraction(-1))]])),
                  _verified, "has no satisfied alternative"),
        _problems(lambda: _verified(lambda c: replace(c, levels=[*c.levels, Fraction(1)])), _verified,
                  "positive desideratum violation level"),
        _problems(lambda: _verified(pins={i: v + 1 for i, v in _piece().pin_values.items()}), _verified,
                  "pin values differ"),
        _problems(lambda: _verified(objectives=_piece().objectives[1:]), _verified, "objective stages"),
        _problems(lambda: _verified(lambda c: replace(c, pins=c.pins[1:])), _verified, "certificate pins differ"),
        _problems(lambda: _verified(_repinned), _verified, "certificate value differs"),
        _problems(lambda: _verified(lambda c: perturbed(c, NEGATIVE_DELTA)), _verified, "violated"),
        _problems(lambda: _verified(lambda c: _stage(c, lambda dual: {**dual, len(c.rows) - 1: Fraction(-1)})),
                  _verified, "negative dual multiplier"),
        _problems(lambda: _verified(lambda c: _stage(c, lambda dual: {r: 2 * y for r, y in dual.items()})),
                  _verified, "dual leaves free coefficients"),
        _problems(lambda: _verified(lambda c: perturbed(c, -NEGATIVE_DELTA)), _verified, "primal"),
        *(_problems(lambda change=change: lp.verify(change(_empty())), lambda: lp.verify(_empty()), message)
          for change, message in (
              (lambda leaf: replace(leaf, steps=[(0, {})]), "carries objective stages"),
              (lambda leaf: replace(leaf, infeasible={**leaf.infeasible, 0: Fraction(-1)}), "negative multiplier"),
              (lambda leaf: replace(leaf, infeasible=dict(list(leaf.infeasible.items())[:1])),
               "leaves free coefficients"),
              (lambda leaf: replace(leaf, rows=[(leaf.rows[0][0], Fraction(6)), *leaf.rows[1:]]),
               "does not prove a contradiction"))),
        _problems(lambda: lp.verify(replace(_accepted(), result=[Fraction(0)])), lambda: lp.verify(_accepted()),
                  "differs from the certified maximum")),
    "tensor_engine.lp:_verify_search": (
        *(_problems(lambda fault=fault: _search_problems(fault()), lambda: _search_problems(_accepted()), message)
          for message, fault in SEARCH_FAULTS.items()),
        _problems(lambda: _search_problems(_accepted(), rows=[]), lambda: _search_problems(_accepted()), "rows differ"),
        _problems(lambda: _search_problems(replace(_pinned(), result=[Fraction(1), Fraction(1)])),
                  lambda: _search_problems(_pinned()), "differs from a requested pin"),
        _problems(lambda: _search_problems(replace(_accepted(), result=[Fraction(1), Fraction(0)])),
                  lambda: _search_problems(_accepted()), "wrong dimension"),
        _problems(lambda: _search_problems(replace(_accepted(), levels=[Fraction(5)])),
                  lambda: _search_problems(_accepted()), "levels differ")),
    "tensor_engine.claims.coefficient_certificates:verify": (
        _problems(lambda: _coefficient(lambda c: cc.Certificate(
            c.names, {**c.box, c.names[0]: (Fraction(1), Fraction(0))}, c.coefs)), _coefficient, "is empty"),
        _problems(lambda: _coefficient(lambda c: cc.Certificate(c.names, c.box, [
            (c.coefs[0][0], cc.theta("absent"), c.coefs[0][2])])), _coefficient, "interval evaluation fails"),
        _problems(lambda: _coefficient(_claimed(lambda bound: (bound[1] * 2, bound[1] * 3))), _coefficient,
                  "not inside the claimed"),
        _problems(lambda: _coefficient(_claimed(lambda bound: (-bound[1], bound[1]))), _coefficient, "contains 0")),
}


# ---- parametric certificates and atlases -------------------------------------------------------------------------
def form(constant=0, *coefficients) -> tuple:
    return Fraction(constant), tuple(Fraction(c) for c in coefficients)


def _region_problems(change_family=lambda f: f, change=lambda c: c):
    family, pieces = B6
    return verify_region(change_family(family), change(pieces[0]))


def _family_with(**fields):
    return lambda family: replace(family, **fields)


def _certificate_with(**fields):
    return lambda certificate: replace(certificate, **fields)


ABSENT_ROW = (ParametricRow({5: Fraction(1)}, form(0, 0, 0)),)


ATLASES = {}     # a family's repr -> its atlas (a family holds dicts: unhashable)


def _explored(family):
    """``family``'s atlas, explored once."""
    key = repr(family)
    if key not in ATLASES:
        ATLASES[key] = explore(family)
    return ATLASES[key]


B6 = b6_atlas()     # x <= u - 1.499 v, x <= -u + 1.501 v, x <= 0 over (u, v) and its three regional certificates


def _status(family, change=lambda c: c):
    return _verify_status(family, change(_explored(family).regions[0]))


INFEASIBLE = ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, form(-1, 0)),
                                               ParametricRow({0: Fraction(-1)}, form(-1, 0))), (), (0,))
UNBOUNDED = ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(-1)}, form(0, 0)),), (), (0,))
# x <= u, x <= v; x >= u or x >= v: one relaxation atlas whose choices pick a branch per region
CHOSEN = ParametricFamily(
    ("x",), ("u", "v"),
    (ParametricRow({0: Fraction(1)}, form(0, 1, 0)), ParametricRow({0: Fraction(1)}, form(0, 0, 1))), (), (0,),
    ((ParametricBranch(rows=(ParametricRow({0: Fraction(-1)}, form(0, -1, 0)),)),
      ParametricBranch(rows=(ParametricRow({0: Fraction(-1)}, form(0, 0, -1)),))),))
# x <= 0 or x unbounded: the enumerated disjunction's winner is the unbounded branch
EITHER = ParametricFamily(("x",), ("u",), (), (), (0,),
                          ((ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, form(0, 0)),)),
                            ParametricBranch()),))
# x <= 0 or x <= 1: the winner is the second branch
BOUNDED = replace(EITHER, disjunctions=((ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, form(0, 0)),)),
                                         ParametricBranch(rows=(ParametricRow({0: Fraction(1)}, form(1, 0)),))),))


def _chosen_certificate():
    """`CHOSEN`'s first relaxation certificate (a branch chosen per disjunction)."""
    return next(c for c in _explored(CHOSEN).regions if isinstance(c, DisjunctiveCertificate) and c.choices is not None)


def _chosen(change=lambda c: c):
    return _verify_status(CHOSEN, change(_chosen_certificate()))


def _swapped(certificate, winner=None, inner=None):
    """``certificate`` with its winner and losing branch exchanged."""
    return replace(certificate, winner=1 - certificate.winner if winner is None else winner,
                   certificate=certificate.losing[0] if inner is None else inner, losing=(certificate.certificate,))


def _enumerated(family=EITHER, change=lambda c: c):
    return _verify_enumerated_disjunction(family, change(_explored(family).regions[0]))


def _atlas(family, change=lambda atlas: atlas):
    return verify_atlas(family, change(_explored(family)))


SYMBOLIC = ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, Mono.of(u=1)),), (), (0,))
PIECEWISE = ParametricFamily(("x",), ("u",), (ParametricRow({0: Fraction(1)}, Envelope(((Mono(), Mono.of(u=1)),))),),
                             (), (0,))


def _regions(atlas, change):
    return replace(atlas, regions=(change(atlas.regions[0]), *atlas.regions[1:]))


PARAMETRIC = {
    "tensor_engine.parametric_verify:verify_region": tuple(
        _problems(lambda family=family, change=change: _region_problems(family, change), _region_problems, message)
        for family, change, message in (
            (lambda f: f, _certificate_with(primal=(form(0, 1, 1, 1),)), "wrong parameter dimension"),
            (lambda f: f, _certificate_with(primal=()), "primal map has the wrong dimension"),
            (lambda f: f, _certificate_with(duals=()), "stage dual count"),
            (lambda f: f, _certificate_with(stage_values=()), "stage value count"),
            (_family_with(pins=(ParametricPin(0, form(0, 5, 5)),)), lambda c: c,
             "is not reproduced by the primal map"),
            (lambda f: f, _certificate_with(primal=(form(0, 2, Fraction(-1499, 1000)),)), "is not a region guard"),
            (lambda f: f, _certificate_with(duals=({9: Fraction(1)},)), "dual refers to an absent row"),
            (lambda f: f, _certificate_with(duals=({0: Fraction(2), 1: Fraction(-1)},)), "negative dual multiplier"),
            (lambda f: f, _certificate_with(duals=({0: Fraction(2)},)), "dual leaves free coefficients"),
            (lambda f: f, _certificate_with(stage_values=(form(0, 1, 1),)), "value is not the primal objective map"),
            (lambda f: f, _certificate_with(duals=({1: Fraction(1)},)), "primal and dual affine values differ"))),
    "tensor_engine.parametric_verify:_verify_status": (
        # its own structure guards, which `verify_region` relies on (`verify_atlas`'s pre-check is planted below)
        *(_problem(lambda family=family: _verify_status(family, B6[1][0]), lambda: _verify_status(B6[0], B6[1][0]),
                   message)
          for family, message in (
              (replace(B6[0], rows=ABSENT_ROW), "row refers to an absent variable"),
              (replace(B6[0], pins=(ParametricPin(3, form(0, 0, 0)),)), "pin refers to an absent variable"),
              (replace(B6[0], order=(4,)), "objective order refers to an absent variable"),
              (replace(B6[0], pins=(ParametricPin(0, form(0, 0, 0)),) * 2), "family pins a variable more than once"),
              (replace(B6[0], order=(0, 0)), "objective order repeats a variable"),
              (replace(B6[0], disjunctions=CHOSEN.disjunctions),
               "regional certificate does not resolve the family's disjunctions"))),
        _problems(lambda: _verify_status(replace(CHOSEN, disjunctions=()), _chosen_certificate()), _chosen,
                  "no family disjunction to resolve"),
        # an enumerated disjunction's problems are `_verify_enumerated_disjunction`'s
        _problem(lambda: _status(EITHER, _certificate_with(losing=())), lambda: _status(EITHER),
                 "a losing branch certificate is missing"),
        _problems(lambda: _chosen(_certificate_with(choices=(0, 0))), _chosen, "choice count differs"),
        _problems(lambda: _chosen(lambda c: replace(c, certificate=replace(c.certificate, duals=({0: Fraction(2)},)))),
                  _chosen, "relaxation: "),
        _problems(lambda: _chosen(lambda c: replace(c, certificate=InfeasibleCertificate(c.region, {}))), _chosen,
                  "no finite primal map"),
        _problems(lambda: _chosen(_certificate_with(choices=(7,))), _chosen, "refers to an absent branch"),
        _problems(lambda: _chosen(lambda c: replace(c, choices=(1 - c.choices[0],))), _chosen,
                  "is not a region guard"),
        _problems(lambda: _status(INFEASIBLE, lambda c: replace(c, multipliers={7: Fraction(1)})),
                  lambda: _status(INFEASIBLE), "refers to an absent row"),
        _problems(lambda: _status(INFEASIBLE, _certificate_with(region=ParameterRegion(nonnegative=(form(0, 1, 1),)))),
                  lambda: _status(INFEASIBLE), "wrong parameter dimension"),
        _problems(lambda: _status(INFEASIBLE, lambda c: replace(c, multipliers={**c.multipliers, 0: Fraction(-1)})),
                  lambda: _status(INFEASIBLE), "negative multiplier"),
        _problems(lambda: _status(INFEASIBLE, lambda c: replace(c, multipliers={0: Fraction(1)})),
                  lambda: _status(INFEASIBLE), "leaves free coefficients"),
        _problems(lambda: _status(INFEASIBLE, lambda c: replace(c, multipliers={})), lambda: _status(INFEASIBLE),
                  "not contradictory"),
        _problems(lambda: _verify_status(replace(INFEASIBLE, disjunctions=CHOSEN.disjunctions),
                                         _explored(INFEASIBLE).regions[0]),
                  lambda: _status(INFEASIBLE), "does not resolve the family's disjunctions"),
        _problems(lambda: _verify_status(replace(UNBOUNDED, disjunctions=CHOSEN.disjunctions),
                                         _explored(UNBOUNDED).regions[0]),
                  lambda: _status(UNBOUNDED), "does not resolve the family's disjunctions"),
        *(_problems(lambda change=change: _status(UNBOUNDED, change), lambda: _status(UNBOUNDED), message)
          for change, message in (
              (_certificate_with(stage=3), "refers to an absent stage"),
              (_certificate_with(direction=()), "direction has the wrong dimension"),
              (_certificate_with(witness=(form(0, 1, 1),)), "wrong parameter dimension"),
              (_certificate_with(witness=()), "no feasible regional witness"),
              (_certificate_with(witness=(form(-1, 0),)), "finite prefix: row 0 feasibility is not a region guard"),
              (_certificate_with(direction=(Fraction(-1),)), "violates row"),
              (_certificate_with(direction=(Fraction(0),)), "does not increase"))),
        _problems(lambda: _verify_status(replace(UNBOUNDED, pins=(ParametricPin(0, form(0, 0)),)),
                                         _explored(UNBOUNDED).regions[0]),
                  lambda: _status(UNBOUNDED), "moves a fixed coordinate")),
    "tensor_engine.parametric_verify:_verify_enumerated_disjunction": (
        _problems(lambda: _verify_enumerated_disjunction(replace(EITHER, disjunctions=((),)),
                                                         _explored(EITHER).regions[0]),
                  _enumerated, "winner refers to an absent"),
        _problems(lambda: _enumerated(change=_certificate_with(winner=None)), _enumerated,
                  "winner refers to an absent"),
        _problems(lambda: _enumerated(change=_certificate_with(losing=())), _enumerated, "losing branch certificate"),
        _problems(lambda: _enumerated(change=lambda c: replace(c, certificate=replace(c.certificate, stage=4))),
                  _enumerated, "winner: "),
        _problems(lambda: _enumerated(change=lambda c: replace(c, losing=(replace(c.losing[0], duals=({}, )),))),
                  _enumerated, "branch 0: stage x: dual leaves free coefficients"),
        _problems(lambda: _enumerated(change=_swapped), _enumerated, "unbounded branch can beat"),
        _problems(lambda: _enumerated(BOUNDED, lambda c: _swapped(c, c.winner, InfeasibleCertificate(c.region, {}))),
                  lambda: _enumerated(BOUNDED), "feasible branch beats the infeasible winner"),
        _problems(lambda: _enumerated(BOUNDED, _swapped), lambda: _enumerated(BOUNDED), "bound can beat")),
    "tensor_engine.parametric_verify:verify_atlas": (
        _problem(lambda: verify_atlas(replace(B6[0], rows=ABSENT_ROW), _explored(B6[0])),
                 lambda: _atlas(B6[0]), "row refers to an absent variable"),
        _problems(lambda: _atlas(B6[0], lambda atlas: replace(atlas, tree=_split(form_width=3))),
                  lambda: _atlas(B6[0]), "split-tree form has the wrong parameter dimension"),
        _problems(lambda: _atlas(B6[0], lambda atlas: _regions(atlas, _certificate_with(duals=({0: Fraction(2)},)))),
                  lambda: _atlas(B6[0]), "region 0: stage x: dual leaves free coefficients"),
        _problems(lambda: _atlas(SYMBOLIC, lambda atlas: _regions(atlas, _certificate_with(
            region=ParameterRegion(positive=(form(-1, 0),))))), lambda: _atlas(SYMBOLIC), "no representative point"),
        _problems(lambda: _atlas(PIECEWISE, lambda atlas: _regions(atlas, _certificate_with(region=ParameterRegion()))),
                  lambda: _atlas(PIECEWISE), "active piece is not guarded"),
        _problems(lambda: verify_atlas(B6[0], ()), lambda: verify_atlas(*B6), "does not cover"),
        _problems(lambda: verify_atlas(B6[0], B6[1][::2]), lambda: verify_atlas(*B6), "does not cover"),
        # a region without guards covers the cone: its certificate's problems are the atlas's
        _problem(lambda: verify_atlas(UNBOUNDED, (replace(_explored(UNBOUNDED).regions[0], direction=(Fraction(0),)),)),
                 lambda: verify_atlas(UNBOUNDED, _explored(UNBOUNDED).regions),
                 "region 0: stage x does not increase along unbounded direction"),
        _problems(lambda: _atlas(B6[0], lambda atlas: replace(atlas, tree=AtlasEmpty())), lambda: _atlas(B6[0]),
                  "empty leaf is feasible"),
        _problems(lambda: _atlas(B6[0], lambda atlas: replace(atlas, tree=AtlasLeaf(9))), lambda: _atlas(B6[0]),
                  "leaf refers to an absent region"),
        _problems(lambda: _atlas(B6[0], lambda atlas: replace(atlas, tree=AtlasLeaf(0))), lambda: _atlas(B6[0]),
                  "leaf is not inside region")),
}



# ---- a sum's rest over the blocks ------------------------------------------------------------------------------
REST = {"fired": lambda rest: rest not in (None, MEAN_ZERO), "silent": lambda rest: rest in (None, MEAN_ZERO)}


REST_OF_SUM = {
    "tensor_engine.roles:_worst": Plant(
        lambda: _worst([MEAN_ZERO, "a per-layer buffer read", None]), lambda: _worst([MEAN_ZERO, None]), **REST),
}


PLANTS |= CERTIFICATES | PARAMETRIC | REST_OF_SUM
