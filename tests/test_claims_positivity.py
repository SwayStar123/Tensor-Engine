"""Area Positivity: nondegeneracy (lower-bound) claims and the ATTAINS table (tensor_engine/claims/positivity.py).

* Every lower-bound claim's exponent reading IS the term of the upper-bound claim it attains (shared `terms`), so it
  is the term the rule emits (the upper-bound claims are tied to the rules by test_claims_<area>.py).
* ATTAINS is complete and has no stale entries: its keys are exactly the (op kind, direction, source, term, role) the
  rules return when run on symbolic inputs over a broad set of graphs and assumptions (see the section below), and
  every op kind each rule handles has at least one entry per direction.
* Its values are well formed: "exact", "lower: <claim>" naming a claim that bounds that term, or "upper_only: <reason>".
* Numeric spot checks of the lower bounds (exact second moments by enumeration / small Monte Carlo on CPU).
The lower-bound claims are not read by any rule (they certify attainment, they do not set exponents), so there is no
rule routing for this area.
"""
from __future__ import annotations

import inspect
import math
import types
import typing
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from typing import Callable, NamedTuple
from unittest import mock

import pytest
import torch

from tensor_engine import (ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive_for, primitives, roles, rules,
                           torch_ops)
from tensor_engine.claims import (ADD_FORWARD, ATTEND_MEAN_PLUS_NOISE, CLAIMS, CONTRACT_SELF_DIAGONAL, L2_NORM_BACKWARD,
                                  L2_NORM_OUTPUT, LERP_FORWARD, MUL_FORWARD, NORMALIZED_RESIDUAL_FORWARD,
                                  RMS_NORM_BACKWARD, RMS_NORM_OUTPUT, SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT,
                                  positivity)
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import attainment
from tensor_engine.onset import DegenerateInit, zero_at_init
from tensor_engine.provenance import memoized
from tensor_engine.claims.positivity import (ATTAIN_KINDS, ATTAINS, ATTEND_NOISE_LOWER, CONTRACT_SELF_LOWER,
                                             L2_NORM_BACKWARD_LOWER_INIT, L2_NORM_OUTPUT_LOWER, LERP_LOWER,
                                             MUL_LOWER_GLU, NONCANCEL_CORRELATED, NORMALIZED_RESIDUAL_FORWARD_LOWER,
                                             OFFSET_LOWER,
                                             RMS_NORM_BACKWARD_LOWER_INIT, RMS_NORM_OUTPUT_LOWER,
                                             SOFTMAX_BACKWARD_LOWER_INIT, SOFTMAX_SPREAD_LOWER, attains)
from tensor_engine.graph import Tensor, total_size
from tensor_engine.solve import resolve_assumptions
from tensor_engine.primitives.base import entry_tail
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_residual_graph
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.route import moe_block
from tests.models_pretrained import pretrained, pretrained_deep, pretrained_mlp, pretrained_ngpt
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tests.test_transpose_bounds import CHEBYSHEV, TAIL

F = Fraction
DIRECTIONS = ("forward", "delta", "backward", "param_activation")

# ----- each lower-bound claim reads the exponent of the term it attains ------------------------------------------

ATTAINED = [
    (NONCANCEL_CORRELATED, ADD_FORWARD, [0, 1]),
    (OFFSET_LOWER, ADD_FORWARD, [0, 1]),
    (RMS_NORM_OUTPUT_LOWER, RMS_NORM_OUTPUT, [0]),
    (L2_NORM_OUTPUT_LOWER, L2_NORM_OUTPUT, [0]),
    (RMS_NORM_BACKWARD_LOWER_INIT, RMS_NORM_BACKWARD, [0]),
    (L2_NORM_BACKWARD_LOWER_INIT, L2_NORM_BACKWARD, [0]),
    (SOFTMAX_SPREAD_LOWER, SOFTMAX_UNIFORM_INIT, [0]),
    (ATTEND_NOISE_LOWER, ATTEND_MEAN_PLUS_NOISE, [1]),
    (SOFTMAX_BACKWARD_LOWER_INIT, SOFTMAX_DERIVATIVE, [0]),
    (CONTRACT_SELF_LOWER, CONTRACT_SELF_DIAGONAL, [0]),
    (LERP_LOWER, LERP_FORWARD, [0, 1]),
    (MUL_LOWER_GLU, MUL_FORWARD, [0]),
    (NORMALIZED_RESIDUAL_FORWARD_LOWER, NORMALIZED_RESIDUAL_FORWARD, [0]),
]


@pytest.mark.parametrize("lower, upper, idx", ATTAINED, ids=[c.name for c, _, _ in ATTAINED])
def test_lower_claim_reads_the_attained_terms(lower, upper, idx):
    assert lower.terms == tuple(upper.terms[i] for i in idx)
    for i in idx:   # and ATTAINS points from the upper claim's term to this lower claim (or names it as exact)
        entries = [v for key, v in ATTAINS.items() if key[2] == upper.name and key[3] == i]
        assert entries


X, G, SIGMA = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 5)), Mono.of(width=F(-1, 4))


class _Ctx:
    assumptions = Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _norm_ops(kind):
    g = Graph()
    h = g.input("x", g.dim("d", width=1))
    g.norm(g.norm(h, "a", kind=kind), "b", gain=False, kind=kind)
    return [op for op in g.ops if op.kind == "norm"]


@pytest.mark.parametrize("kind, lower", [("rms", RMS_NORM_OUTPUT_LOWER), ("l2", L2_NORM_OUTPUT_LOWER)])
def test_norm_output_lower_matches_the_rule(kind, lower):
    for op in _norm_ops(kind):
        p = rules.ParamScales(SIGMA, None) if op.param is not None else None
        inputs = {"gain": SIGMA if p else Mono()}
        if kind == "l2":
            inputs["size"] = op.attrs["over"].size
        assert lower.exponent(**inputs) == rules.forward(op, [X], p, _Ctx())


@pytest.mark.parametrize("kind, lower", [("rms", RMS_NORM_BACKWARD_LOWER_INIT), ("l2", L2_NORM_BACKWARD_LOWER_INIT)])
def test_norm_backward_lower_matches_the_rule(kind, lower):
    for op in _norm_ops(kind):
        p = rules.ParamScales(SIGMA, None) if op.param is not None else None
        inputs = {"g": G, "gain": SIGMA if p else Mono(), "x": X}
        if kind == "l2":
            inputs["size"] = op.attrs["over"].size
        assert lower.exponent(**inputs) == rules.backward(op, [X], G, p, None, Assumptions())


def _attention_graph(self_contract=False):
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, q if self_contract else k, over=head_dim, name="scores", scale=None)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(o, vocab, "unembed"))
    return g


def test_attention_lower_claims_match_the_rules():
    g = _attention_graph(self_contract=True)
    ops = {op.kind: op for op in g.ops}
    keys = ops["softmax"].attrs["keys"]
    assert SOFTMAX_SPREAD_LOWER.exponent(keys=keys) == rules.forward(ops["softmax"], [Mono()], None, _Ctx())
    assert SOFTMAX_BACKWARD_LOWER_INIT.exponent(v=G, keys=keys) == rules.backward(
        ops["softmax"], [Mono()], G, None, None, Assumptions())
    # attend: the noise term (the second of the rule's pruned max, at value_independence 1 both terms coincide)
    noise = ATTEND_NOISE_LOWER.exponent(size=keys, weight=-keys, noise=X)
    assert noise[0] in rules.forward(ops["attend"], [-keys, X], None, _Ctx())
    over = total_size(ops["contract"].attrs["over"])
    assert CONTRACT_SELF_LOWER.exponent(a=X, b=X, size=over, factor=SIGMA) == CONTRACT_SELF_DIAGONAL.exponent(
        a=X, b=X, size=over, factor=SIGMA)


def test_lerp_and_mul_lower_claims_match_the_rules():
    g = Graph()
    d = g.dim("d", width=1)
    a, b = g.input("a", d), g.input("b", d)
    g.lerp(a, b, "mix", "w")
    g.mul(a, b, "prod")
    ops = {op.output.name: op for op in g.ops}
    A, B = Mono.of(width=F(1, 5)), Mono.of(width=F(-1, 3))
    rule = rules.forward(ops["mix"], [A, B], rules.ParamScales(SIGMA, None), _Ctx())
    assert LERP_LOWER.exponent(a=A, b=B, sigma=SIGMA) == rule[:2]
    assert MUL_LOWER_GLU.exponent(a=A, b=B) == rules.forward(ops["prod"], [A, B], None, _Ctx())


def test_attention_common_value_term_stays_upper_only():
    key = ("attend", "forward", "attend_mean_plus_noise", 0, "x0+x1")
    assert attains(*key) == (
        "upper_only", "value_independence specifies a scale but does not establish a nonzero common component")


# ----- ATTAINS: complete and well formed --------------------------------------------------------------------------
#
# The keys are derived, not listed: every rule is run on symbolic inputs (`attainment.Symbolic`, which attributes each
# returned term to its claim term and role) for every op of a broad set of graphs, under many assumption sets,
# parameter variants (random / zero init, with / without a grown part, live / frozen) and change channels. ATTAINS
# must have exactly these keys.

_sym = attainment.sym


SYM_ASSUMPTIONS = ([Assumptions(), Assumptions(gradient_scale="init", propagation=Propagation(default=None)),
                    Assumptions(activation_alignment="independent", value_independence="1/2")]
                   + [Assumptions(update_alignment=s, gradient_scale=gs) for s in ("flat", "sign", "independent", "1/2")
                      for gs in ("training", "init")])


def _zero_initialisable(op) -> bool:
    """The op's builder can zero-initialise its parameter (it takes ``zero_init``)."""
    return any("zero_init" in inspect.signature(getattr(Graph, b)).parameters for b in primitives.of(op).builders)


def _param_variants(op):
    if op.param is None:
        return [None]
    s, m, gr = _sym("sigma"), _sym("mu"), _sym("grown")
    variants = [rules.ParamScales(s, m, gr), rules.ParamScales(s, m, None)]
    if _zero_initialisable(op):
        variants.append(rules.ParamScales(None, m, gr))       # zero init
    if op.param.pretrained:
        variants.append(rules.ParamScales(s, None, gr))       # frozen after training: its grown part acts as an update
    return variants


def _presence(n):
    """Which of an op's n input changes are present: all of them, each one alone, and each one alone absent (n = 1:
    present, absent; n = 2: both, either)."""
    if n == 1:
        return [(True,), (False,)]
    patterns = [(True,) * n] + [tuple(i == j for i in range(n)) for j in range(n)] +         [tuple(i != j for i in range(n)) for j in range(n)]
    return list(dict.fromkeys(patterns))


def _calls(op):
    """(direction, channel, dx sign, which changes are present) to run for an op."""
    n, m = len(op.inputs), len(rules.operands(op))     # a delta reads its operands (`rules.operands`)
    out = [("forward", None, 1, (True,) * n), ("backward", None, 1, (True,) * n)]
    if op.param is not None:
        out.append(("param_activation", None, 1, (True,) * n))
    # a negative change exercises the branches that compare the change with the input (the norm's relative change)
    out += [("delta", str(c), s, pr) for c in rules.CHANGE_CHANNELS + (rules.Channel.DEVIATION,) for s in (1, -1)
            for pr in _presence(m)]
    # the noise channels (a fresh-per-step mask's noise, `rules.NOISE_CHANNELS`): the change rules under the channel's
    # own assumptions (`rules.noise_assumptions`), with the parameters frozen
    out += [("delta", c, s, pr) for c in (str(c) for c in rules.NOISE_CHANNELS) for s in (1, -1)
            for pr in _presence(m)]
    return out


def _deviation_variants(symbolic, op, direction, channel, a, p, present, sign):
    """The call's attributions off every copy flow and, for the deviations it asks for (until it asks no new one), with
    those inputs deviating and exact copies (along that axis, in the deviation channel)."""
    found = symbolic.run(op, direction, channel, a, p, present, sign)
    asked, seen = list(dict.fromkeys(symbolic.log.deviations)), set()
    yield found or []
    while set(asked) - seen:
        seen |= set(asked)
        for exact in (False, True):
            for axis in {axis for _, axis in asked} if channel == "deviation" else {None}:
                found = symbolic.run(op, direction, channel, a, p, present, sign, axis,
                                     {key: exact for key in asked})
                asked += [key for key in symbolic.log.deviations if key not in asked]
                yield found or []


def rule_keys(ops) -> dict:
    """Every (op kind, direction, source, term index, role) the rules return on these (op, graph) pairs, with an example op;
    the assumptions resolve on the op's graph (once per graph). A term through an unattained claim's unlisted key
    (upper_only: `attainment.Table`) needs only that factor's keys: its other factors decide nothing
    (`attainment.settled`)."""
    keys, resolved, symbolic, table = {}, {}, attainment.Symbolic(), attainment.attains_table()
    for op, graph in ops:
        if id(graph) not in resolved:
            with memoized({}):      # one provenance sweep per graph (kept alive for its id)
                resolved[id(graph)] = graph, [resolve_assumptions(graph, a) for a in SYM_ASSUMPTIONS]
        assumptions = list(resolved[id(graph)][1])
        if op.kind in ("linear", "mix"):
            assumptions.append(resolve_assumptions(graph, Assumptions(init_coherent=(op.output,))))
        calls = set()                                   # variants that collapse to one call run once
        for a in assumptions:
            for params in _param_variants(op):
                for direction, channel, sign, present in _calls(op):
                    p = params
                    if p is not None and direction == "delta" and channel not in ("shared", "deviation"):
                        # parameters are live in "shared" only, and per copy in "deviation" (`copies`)
                        p = rules.ParamScales(p.sigma, None, p.grown)
                    noisy = channel in rules.NOISE_CHANNELS
                    a_call = rules.noise_assumptions(a, rules.Channel(channel)) if noisy else a
                    call = (direction, channel, sign, present, a_call, p)
                    if call in calls:
                        continue
                    calls.add(call)
                    for found in _deviation_variants(symbolic, op, direction, channel, a_call, p, present, sign):
                        for f in found:
                            factors = [tuple(attainment.Key(op.kind, direction, source, index, f.role)
                                             for source, index in factor) for factor in f.factors]
                            factors = [factor for factor in factors if all(map(table.defaulted, factor))] or factors
                            for key in (key for factor in factors for key in factor):
                                keys.setdefault(tuple(key), op.output.name)
    return keys


def _structural() -> Graph:
    """Ops the reference models do not use: conv, sigmoid, tanh, identity, concat, expand, a zero-initialised matrix, a
    fixed multiplier, offset, a broadcast gain, sin."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    kv, grp, kernel = g.dim("kv", width=1), g.dim("grp"), g.dim("kernel")
    x = g.input("x", d_in)
    h1 = g.act(g.conv(x, n, kernel, "C1"), "tanh", "t1")
    h2 = g.act(g.linear(x, n, "W2"), "sigmoid", "s2")
    cat = g.concat([h1, h2], (g.dim("cat", width=1),), "cat")
    rep = g.expand(g.linear(cat, kv, "Wk"), (kv, grp), "rep", new=(1,))
    flat = g.reshape(rep, (g.dim("flat", width=1),), "flat")
    z = g.scale(g.linear(flat, n, "Wz", zero_init=True), Mono.of(width="-1/2"), "z")
    gate = g.offset(g.act(g.linear(cat, n, "Wg"), "silu", "sg"), "gate")
    y = g.act(g.gain(g.mul(z, gate, "zg"), "gain", (n,)), "sin", "sn")
    g.loss(g.linear(g.act(g.add(y, h1, "sum"), "identity", "id"), d_out, "Wout"))
    return g


def _tied_attnres() -> Graph:
    g = attnres_graph()
    g.tie_depth(*{op.param.name for op in roles.blocks(g)["stack"].ops if op.param is not None})
    return g


def _l2_gained() -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), d, "W"), "l2", kind="l2")
    g.loss(g.linear(h, g.dim("out"), "Wout"))
    return g


GRAPHS = [lambda: M.mlp(2), lambda: M.mlp(3, "tanh", biases=False), lambda: M.mlp(2, zero_bias=False),
          lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
          lambda: M.deep_transformer(), lambda: M.deep_transformer(stream="normalized", logit_scale=True),
          lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
          lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
          lambda: M.attention_block(), lambda: M.attention_block("scaled"), lambda: M.attention_block("norm", unit=True),
          lambda: _attention_graph(self_contract=True), M.hdit_graph, _structural, _l2_gained,
          # dropout: the noise source (per coordinate / per example) and its neighbours in a stack
          lambda: M.dropout_mlp(), lambda: M.dropout_mlp(per="example"), lambda: M.dropout_stack(1),
          lambda: M.dropout_attention(),
          # a depth-tied stack: its zero-query reads are coherent averages (`Assumptions.coherent_averages`)
          _tied_attnres,
          # positive-epsilon Sinkhorn mixing (the conformance cases use eps = 0)
          lambda: hyper_residual_graph(eps=1e-6)]
# every primitive's conformance graph (`Primitive.conformance_case`): a new primitive's terms are instrumented
GRAPHS.append(lambda: moe_block("sigmoid", normalize=False))     # unnormalised route weights
GRAPHS += [pretrained_mlp, pretrained_deep, pretrained_ngpt]                # frozen trained weights
GRAPHS.append(lambda: pretrained(score_bias_graph(), {"embed"}))          # a pretrained score bias
GRAPHS += [case.graph for case in primitives.conformance_cases().values()]


def _grouped_softmax() -> Graph:
    """Softmax over fixed groups of a fixed position axis (`FeatureSoftmax.group_softmax`, a graph's edge groups)."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0])
    h = g.linear(x, g.dim("hidden", width=1), "W")
    g.loss(g.linear(g.group_softmax(h, 1, (0, 2, 0, 1, 2, 2), "p"), g.dim("out"), "W_out"))
    return g


GRAPHS.append(_grouped_softmax)
# ----- the builders' configuration space -------------------------------------------------------------------------
#
# Every builder of every primitive (`Primitive.builders`), at its first call in the first graph that calls it (its
# conformance graph, then GRAPHS), as built and with each optional argument its signature declares varied: a bool
# flipped, a present `Tensor | None` slot left out, a tensor slot given an earlier slot's distinct same-shaped tensor
# (k is q). Its output is also read through a norm and a readout (a second loss): the norm divides by the op's forward
# scale, so derivation reads the attainment of every forward term (`solve.forward_attained`) and refuses an
# unclassified one. Beside them, what no signature spells: every registered activation (`fn`) and the delta rule's
# decay shapes (per head or per channel, a bounded gate or a plain linear map) with every slot and aliasing choice.

class _Alias(NamedTuple):
    slot: str          # the argument whose tensor this one takes


class _Derived(NamedTuple):
    make: Callable     # the argument's value from the call's bound arguments (the graph first)


def _fixed_positions(g: Graph) -> Tensor:
    """A linear map of an input whose position axis has a fixed extent (a table maps only such an axis)."""
    x = g.input("fixed_x", g.dim("fixed_in"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0])
    return g.linear(x, g.dim("fixed_hidden", width=1), "W_fixed")


# what a Literal value's companion arguments must be for the builder to accept it
COMPANIONS = {
    # a fixed table over a fixed position axis
    ("position_reduce", "operation", "table"): {"x": _Derived(lambda a: _fixed_positions(a["graph"])), "axes": (1,),
                                                "input_shape": None, "table": ((1.0, 1.0), (0.0, 1.0))},
    # reduce one dim of a two-dim map (the other is retained), so the output is not a scalar
    ("feature_reduce", "keepdim", False): {
        "x": _Derived(lambda a: a["graph"].linear(a["x"], (a["graph"].dim("kept"), a["over"]), "W_kept")),
        "out": _Derived(lambda a: (a["graph"].dims["kept"],)), "axes": (3,)},
    ("norm", "clamp", True): {"kind": "l2"},
    ("pool", "overlap", True): {"out": _Derived(lambda a: a["values"].dims)},
    ("concat", "along", "positions"): {"dims": _Derived(lambda a: a["xs"][0].dims)},
    ("keymask", "mode", "window"): {"selector": None, "block": None, "count": 4},
    ("keymask", "mode", "blocks"): {"selector": None, "count": None, "block": _Derived(lambda a: a["graph"].dim("variant_block"))},
    ("keymask", "mode", "topk"): {"selector": _Derived(lambda a: a["scores"]), "block": None, "count": 4},
}


def _annotation(builder: str, name: str) -> tuple:
    """The parts of a builder argument's annotation (the members of a union)."""
    hint = typing.get_type_hints(getattr(Graph, builder)).get(name, object)
    return typing.get_args(hint) if typing.get_origin(hint) in (typing.Union, types.UnionType) else (hint,)


@contextmanager
def _patched(builder: str, call):
    """``Graph.<builder>`` replaced by ``call(original, bound arguments)``."""
    original = getattr(Graph, builder)
    signature = inspect.signature(original)

    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return call(original, bound)
    with mock.patch.object(Graph, builder, wrapper):
        yield


def _first_call(make, builder: str) -> dict | None:
    """The bound arguments of ``make``'s first call of ``builder`` (None: it makes none)."""
    calls = []

    def call(original, bound):
        calls.append(dict(bound.arguments))
        return original(*bound.args, **bound.kwargs)
    with _patched(builder, call):
        make()
    return calls[0] if calls else None


def _variants(builder: str, args: dict) -> dict[str, dict]:
    """label -> argument overrides: as built, each bool flipped, each `Literal` argument over its declared values, each
    present optional tensor left out, each tensor slot given an earlier slot's distinct same-shaped tensor."""
    out, tensors = {"as built": {}}, []
    for name, value in args.items():
        parts = _annotation(builder, name)
        if bool in parts:
            out |= {f"{name}={flag}": {name: flag} | COMPANIONS.get((builder, name, flag), {})
                    for flag in (True, False) if flag is not value}
        for part in parts:
            if typing.get_origin(part) is typing.Literal:
                out |= {f"{name}={v}": {name: v} | COMPANIONS.get((builder, name, v), {})
                        for v in typing.get_args(part) if v != value}
        if Tensor in parts and isinstance(value, Tensor):
            if type(None) in parts:
                out[f"{name}=None"] = {name: None}
            tensors.append((name, value))
    for i, (a, x) in enumerate(tensors):
        out |= {f"{b} is {a}": {b: _Alias(a)} for b, y in tensors[i + 1:] if y is not x and y.dims == x.dims}
    return out


def _with_divisor(make, builder: str, overrides: dict) -> Graph:
    """``make()`` with ``builder``'s first call given ``overrides`` and its output also read through a norm and a
    readout; a tensor the overrides leave unread feeds a loss of its own (no dead branch)."""
    replaced = []

    def call(original, bound):
        if replaced:
            return original(*bound.args, **bound.kwargs)
        replaced.append([bound.arguments[name] for name in overrides if isinstance(bound.arguments[name], Tensor)])
        arguments = dict(bound.arguments)
        bound.arguments.update({name: arguments[v.slot] if isinstance(v, _Alias) else v.make(arguments)
                                if isinstance(v, _Derived) else v for name, v in overrides.items()})
        out = original(*bound.args, **bound.kwargs)
        g = next(iter(bound.arguments.values()))
        g.loss(g.linear(g.norm(out, "divisor"), g.dim("divisor_out"), "W_divisor"))
        return out

    with _patched(builder, call):
        graph = make()
    read = {id(t) for op in graph.ops for t in op.inputs} | {id(t) for t in graph.loss_inputs}
    for t in replaced[0]:
        if id(t) not in read:
            graph.loss(t)
    return graph


def _divided(build) -> Graph:
    """``build(g, h)``'s output, h a width-sized linear map of the input, read through a norm and a readout."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    y = build(g, h)
    g.loss(g.linear(g.norm(g.reshape(y, (g.dim("flat", width=1),), "flat"), "divisor"), g.dim("out"), "W_out"))
    return g


def _act(fn: str, before: str | None = None) -> Graph:
    """fn on a linear map's sub-Gaussian output, or on activation ``before``'s (an on-range one's bounded input, a
    floored one's floored input)."""
    return _divided(lambda g, h: g.act(h if before is None else g.act(h, before, "before"), fn, "act"))


def _act_inputs(fn: str) -> tuple:
    """The input laws ``fn``'s claims differ by: an on-range one reads a bounded and a sub-Gaussian input."""
    a = ACTIVATIONS[fn]
    return ("tanh", None) if a.on_range is not None else ("bounded_decay",) if a.floored else (None,)


def _delta_rule(beta: bool, decay: str, shared: bool, erase: bool) -> Graph:
    """beta present or not; the decay absent, per channel or per head, from a bounded gate or a plain linear map; q the
    same tensor as k or not; with or without erasure."""
    def build(g, h):
        heads, dk, dv = g.dim("heads"), g.dim("dk", width=1), g.dim("dv", width=1)
        k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
        q = k if shared else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
        b = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta") if beta else None
        gate = None if decay == "none" else g.linear(h, (heads, dk) if "channel" in decay else (heads,), "W_decay")
        if decay.startswith("bounded"):
            gate = g.act(gate, "bounded_decay", "decay")
        return g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), gate, b, "scan", erase=erase)
    return _divided(build)


def _signature_configurations() -> tuple[dict, frozenset]:
    """(name -> graph maker, the builders no graph calls)."""
    cases = primitives.conformance_cases()
    found, uncalled = {}, set()
    for kind in sorted(primitives.PRIMITIVES):
        makers = ([cases[kind].graph] if kind in cases else []) + GRAPHS
        for builder in primitives.PRIMITIVES[kind].builders:
            make, args = next(((m, a) for m in makers if (a := _first_call(m, builder)) is not None), (None, None))
            if make is None:
                uncalled.add(f"{kind}.{builder}")
                continue
            found |= {f"{kind}.{builder}[{label}]": partial(_with_divisor, make, builder, overrides)
                      for label, overrides in _variants(builder, args).items()}
    return found, frozenset(uncalled)


SIGNATURE_CONFIGURATIONS, UNCALLED_BUILDERS = _signature_configurations()
CONFIGURATIONS = (
    SIGNATURE_CONFIGURATIONS
    | {f"act-{fn}" + ("" if before is None else f"-after-{before}"): partial(_act, fn, before)
       for fn in ACTIVATIONS for before in _act_inputs(fn)}
    | {f"delta_rule-beta{beta}-{decay}-shared{shared}-erase{erase}": partial(_delta_rule, beta, decay, shared, erase)
       for beta in (True, False) for decay in ("none", "bounded_channel", "bounded_head", "linear_channel")
       for shared in (False, True) for erase in (True, False)})
# configurations refused for a reason their builder or the derivation gives (not an attainment-table gap)
REFUSED = {
    "zero.zero[as built]": "identically zero at every step",          # a norm of an exact zero: an exact saddle
}


def test_every_builder_is_called_by_some_graph():
    """A builder no graph calls has no configuration: grouped_conv (its grouped weights are covered by grouped)."""
    assert UNCALLED_BUILDERS == {"grouped.grouped_conv"}


def _literal_members() -> list[tuple[str, str]]:
    """(configuration prefix, variant label, whether it is the as-built value) for every `Literal` member each builder argument can take."""
    cases = primitives.conformance_cases()
    found = []
    for kind in sorted(primitives.PRIMITIVES):
        makers = ([cases[kind].graph] if kind in cases else []) + GRAPHS
        for builder in primitives.PRIMITIVES[kind].builders:
            args = next((a for m in makers if (a := _first_call(m, builder)) is not None), None)
            for name, value in (args or {}).items():
                for part in _annotation(builder, name):
                    if typing.get_origin(part) is typing.Literal:
                        found += [(f"{kind}.{builder}", f"{name}={v}", v == value) for v in typing.get_args(part)]
    return found


@pytest.mark.parametrize("prefix,label,as_built", _literal_members())
def test_every_literal_member_of_a_builder_argument_builds(prefix, label, as_built):
    """A new `Literal` value needing a companion argument (`COMPANIONS`) fails here instead of going untested."""
    if as_built:
        assert f"{prefix}[as built]" in CONFIGURATIONS
        return
    CONFIGURATIONS[f"{prefix}[{label}]"]()


@pytest.mark.parametrize("name", sorted(CONFIGURATIONS))
def test_every_configuration_with_a_downstream_divisor_derives(name):
    """No builder configuration is refused for an unclassified forward term (fuzz A4: hardswish / relu6 /
    hardsigmoid, a delta rule without beta or with q = k, a zero-init shortconv); the refused ones give their derived
    reason. A divisor whose terms the table attains is not stated as read attained (`attained divisors`)."""
    if name in REFUSED:
        with pytest.raises(DegenerateInit, match=REFUSED[name]):
            derive_for(CONFIGURATIONS[name](), ADAM)
        return
    d = derive_for(CONFIGURATIONS[name](), ADAM)
    stated = {s.name for s in d.stated}
    if name.startswith("act-"):
        # stated exactly where the activation's forward rows are upper bounds only
        fn = name[len("act-"):]
        rows = {how for key, (how, _) in attainment.attains_table().items()
                if key[:2] == ("act", "forward") and key[4].split(":")[0] == fn}
        assert ("attained divisors" in stated) == (rows == {"upper_only"}), (fn, rows)
    if name.startswith("delta_rule-"):
        assert "attained divisors" in stated           # the unrolled read is an upper bound (CONTRACTED, SCORES)
        uncertified = "linear_channel" in name
        assert any("(`EFFECTIVE_MEMORY`) is not certified" in i for i in d.issues) == uncertified, d.issues
        if uncertified:      # reported, not refused: the decay's own coefficients are still derived
            assert d.params["W_decay"].sigma is not None and d.params["W_decay"].mu is not None


def test_an_aliased_input_keeps_its_slots_symbol():
    """q is k: each slot has its own symbol (`attainment.input_names`), so the rule's terms carry distinct q and k's
    roles (ATTAINS has no aliased form); `symbols` names k's variable as q's."""
    from tensor_engine.exponents import Affine, Var
    def forward(shared):
        graph = _delta_rule(True, "none", shared, True)
        op = next(op for op in graph.ops if op.kind == "delta_rule")
        found = attainment.Symbolic().run(op, "forward", None, resolve_assumptions(graph, Assumptions()), None,
                                          (True,) * len(op.inputs))
        return op, {f.role for f in found}
    (shared, roles), (_, distinct) = forward(True), forward(False)
    assert roles == distinct and any("x_k" in role and "x_q" in role for role in roles)
    assert attainment.input_names(shared)[:2] == ("_q", "_k") and shared.inputs[0] is shared.inputs[1]
    term = sum((Affine.var(Var("F", t.name)) for t in shared.inputs), Affine(Mono()))      # q + k + v + beta: 2 q
    assert dict(attainment.symbols(term, shared)) == {"x_q": 2, "x_v": 1, "x_beta": 1}


@pytest.mark.parametrize("fn", sorted(ACTIVATIONS))
def test_symmetric_input_lower_bounds_state_their_reading(fn):
    """The activations whose attained forward row pairs phi(z) with phi(-z) (`positivity.READINGS`) state the symmetric
    input reading; the others do not."""
    from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT
    paired = {key[4].split(":")[0] for key, reading in positivity.READINGS.items() if reading is SYMMETRIC_ACT_INPUT}
    assert paired == {"gelu", "gelu_tanh", "silu", "relu6", "hardswish", "hardsigmoid"}
    assert all((SYMMETRIC_ACT_INPUT in derive_for(_act(fn, before), ADAM).stated) == (fn in paired)
               for before in _act_inputs(fn))


GRAPHS += [make for name, make in CONFIGURATIONS.items() if name not in REFUSED]


@pytest.mark.slow
def test_forward_attainment_classifies_supported_graphs_during_derivation():
    """Every supported primitive and representative shared parameter route is classified fail-closed."""
    from tensor_engine import ADAM, derive_for

    graphs = [case.graph() for case in primitives.conformance_cases().values()]
    graphs += [M.deep_transformer(tied=True), M.deep_transformer(modern=True, tied=True)]
    for graph in graphs:
        derive_for(graph, ADAM)


@pytest.mark.parametrize("optimizer", ["SGD", "ADAM", "MUON"])
@pytest.mark.parametrize("graph", [pretrained_deep, pretrained_ngpt])     # their norms divide by grown terms
def test_forward_attainment_classifies_pretrained_grown_terms(graph, optimizer, monkeypatch):
    """A frozen trained weight's grown part acts through its update rule, whose claims (also read by `Claim.coef`)
    classify the term as an upper bound (a training statement); derivation used to fail with an unclassified
    passthrough term."""
    import tensor_engine
    from tensor_engine import solve
    seen = []
    classify = solve.forward_attained

    def recorded(op, role, values, found, table, structure):
        attained = classify(op, role, values, found, table, structure)
        if any(var.kind == "grown" for var, _ in role.coeffs):
            seen.append((op.output.name, not attained))
        return attained
    monkeypatch.setattr(solve, "forward_attained", recorded)
    tensor_engine.derive_for(graph(), getattr(tensor_engine, optimizer))
    assert seen and all(upper for _, upper in seen), seen


def op_signature(op) -> tuple:
    """Everything the rules can see of an op but its names: kind, wiring (which inputs are the same tensor), parameter
    flags, sizes, attributes and the inputs' entry laws (`act.subgaussian_read`). Ops with equal signatures return the
    same keys (checked on the whole GRAPHS set: `rule_keys` of every op and of one op per signature give equal dicts),
    so the fixture runs one of each."""
    p = op.param
    return (op.kind, len(op.inputs), tuple(min(i for i, y in enumerate(op.inputs) if y is x) for x in op.inputs),
            None if p is None else (p.zero_init, p.trainable, repr(p.pretrained), p.is_matrix, bool(p.group_dims)),
            str(op.output.size), tuple(str(x.size) for x in op.inputs), repr(sorted(op.attrs.items())),
            tuple(None if (tail := entry_tail(x)) is None else tail.law for x in op.inputs))


def distinct_ops(ops) -> list:
    """The first (op, graph) pair of each op signature and what the graph's resolved assumptions hold for the op's
    tensors and parameter (`Assumptions.held_for`: e.g. a depth-tied read's `coherent_averages` changes its rule's
    terms), in order."""
    first, resolved = {}, {}
    for op, graph in ops:
        a = resolved.setdefault(id(graph), (graph, resolve_assumptions(graph, Assumptions())))[1]
        names = (op.output.name, *(t.name for t in op.inputs), *((op.param.name,) if op.param else ()))
        first.setdefault((op_signature(op), tuple(a.held_for(name) for name in names)), (op, graph))
    return list(first.values())


@pytest.fixture(scope="module")
def returned():
    return rule_keys(distinct_ops((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops))


def test_every_returned_term_is_attributed(returned):
    bad = sorted(k for k in returned if k[2] == "UNATTRIBUTED")
    assert not bad, f"terms the instrumentation cannot attribute (extend it): {bad}"


def test_attains_covers_every_returned_term(returned):
    table = attainment.attains_table()          # an unattained claim's keys read upper_only unlisted (`Table`)
    missing = sorted(k for k in returned if k not in table)
    assert not missing, f"terms the rules return without an ATTAINS entry: {missing}"


def test_an_unattained_claim_defaults_only_where_its_term_is_classified_upper_only():
    """coefficient_gradient lists term 0 upper_only and term 1 exact: a new role reads upper_only at term 0 only, so at
    term 1 `test_attains_covers_every_returned_term` still forces a decision."""
    table = attainment.attains_table()
    listed = {how for key, (how, _) in table.items() if key[2:4] == ("coefficient_gradient", 1)}
    assert listed == {"exact"}
    assert table[("mix", "backward", "coefficient_gradient", 0, "in0: new")][0] == "upper_only"
    assert ("mix", "backward", "coefficient_gradient", 1, "in0: new") not in table


def test_attains_has_no_stale_entries(returned):
    stale = sorted(k for k in ATTAINS if k not in returned)
    assert not stale, f"ATTAINS entries no rule returns: {stale}"


def test_concat_slice_terms_are_attributed_to_their_own_input(returned):
    """Input i's gradient is g or g + x_i - x_j: the recorded maxes of two inputs never lend each other their terms
    (`Mono.max` results are cached, shared objects: attribution must not go by their identity)."""
    own = {"in0: g", "in0: g+x0-x1", "in1: g", "in1: g-x0+x1"}      # roles list the symbols in name order
    bad = sorted(k for k in returned if k[:2] == ("concat", "backward") and k[4] not in own)
    assert not bad, bad


def test_roles_separate_the_uses_of_one_claim_term(returned):
    """The instrumentation records passthrough terms and tells apart the roles one claim term plays."""
    linear = {k[4] for k in returned if k[:4] == ("linear", "delta", "aligned_update_action", 0)}
    assert {"factor+gain+mu+x0", "dx0+factor+gain+grown"} <= linear
    residual = {k[4] for k in returned if k[:4] == ("residual", "delta", "equicorrelated_sum", 0)}
    assert "dx1+factor+gain" in residual and any("mu" in r for r in residual)
    for key in [("stream", "forward", "passthrough", 0, "x0"), ("norm", "delta", "passthrough", 0, "mu"),
                ("residual", "delta", "passthrough", 0, "dx0"), ("lerp", "backward", "passthrough", 0, "in0: g"),
                ("linear", "param_activation", "passthrough", 0, "factor+x0")]:
        assert key in returned, key
    # the residual depth requirement and its dropped term are not output terms
    assert not any(k[2] == "residual_depth_bound" or k[:4] == ("residual", "forward", "residual_forward", 1)
                   for k in returned)


def _rule_kinds(direction: str) -> set[str]:
    """Op kinds a rule function dispatches on: the registered primitives (`primitives.KINDS`). Only parameterised
    kinds have a param_activation rule (`primitives.PARAM_KINDS`)."""
    return set(primitives.PARAM_KINDS if direction == "param_activation" else primitives.KINDS)


@pytest.mark.parametrize("direction", ["forward", "delta", "backward", "param_activation"])
def test_attains_has_every_op_kind(direction, returned):
    kinds = _rule_kinds(direction)
    assert kinds, direction
    # a kind on the instrumented graphs whose rule returns no term in this direction (a stop-gradient's backward) has
    # nothing to classify
    kinds -= {k[0] for k in returned} - {k[0] for k in returned if k[1] == direction}
    classified = {k[0] for k in ATTAINS if k[1] == direction}
    assert kinds <= classified, f"{direction}: op kinds without an ATTAINS entry: {sorted(kinds - classified)}"


@pytest.fixture(scope="module")
def stated_by_kind():
    """Per op kind, the names of what its primitive states for its ops on the instrumented graphs."""
    found: dict[str, set[str]] = {}
    for graph in (make() for make in GRAPHS):
        for op in graph.ops:
            found.setdefault(op.kind, set()).update(s.name for s in primitives.of(op).stated(op))
    return found


@pytest.mark.parametrize("key", sorted(ATTAINS), ids=lambda k: "/".join(map(str, k)))
def test_attains_entry_is_well_formed(key, stated_by_kind):
    kind, direction, source, term, role = key
    assert direction in DIRECTIONS and role
    if source == "passthrough":
        assert term == 0
    else:
        assert source in CLAIMS, f"unknown source claim {source}"
        claim = CLAIMS[source]
        if claim.terms:
            assert 0 <= term < len(claim.terms), f"{source} has no term {term}"
        else:       # a constant read of a claim with no terms names the claim whole, at 0 (`Symbolic.value`)
            assert term == 0 and claim.constants, f"{source} has no terms and no constants"
    how, detail = attains(*key)
    assert how in ATTAIN_KINDS
    if how == "exact":       # exact, or exact given an assumption the entry's primitive states
        given = set(detail[len("given "):].split("; ")) if detail.startswith("given ") else None
        assert detail == "" or (given is not None and given <= stated_by_kind.get(kind, set())), detail
    elif how == "lower":
        assert detail in CLAIMS, f"lower bound by unknown claim {detail}"
        lower = CLAIMS[detail]
        # the lower-bound claim reads exactly this term: either it is a positivity claim sharing the term, or the
        # upper claim itself also states the lower bound (gain_forward, concat_forward, act_bounded_forward, ...)
        if source in CLAIMS and detail != source:
            assert term < len(CLAIMS[source].terms), f"a lower bound of {source}, which has no term {term}"
            assert CLAIMS[source].terms[term] in lower.terms or not lower.terms, (key, detail)
    else:
        assert len(detail) > 10, f"upper_only needs a reason: {key}"
        assert "part ii" not in detail


def test_attains_counts_add_up():
    counts = positivity.attains_counts()
    assert sum(counts.values()) == len(ATTAINS)
    assert counts["exact"] > 0 and counts["lower"] > 0 and counts["upper_only"] > 0


def test_known_cancellation_cases_are_upper_only():
    """The cancellation / degenerate cases of the plan are recorded honestly."""
    for key in [("add", "delta", "add_bound", 0, "dx0"), ("lerp", "forward", "lerp_forward", 2, "sigma+x0"),
                ("lerp", "delta", "lerp_delta", 0, "dx0"), ("lerp", "delta", "lerp_delta", 1, "dx1+sigma"),
                ("lerp", "backward", "lerp_backward", 0, "in0: g+sigma"),
                ("lerp", "backward", "lerp_backward", 0, "in1: g+sigma"), ("lerp", "backward", "passthrough", 0, "in0: g"),
                ("softmax", "backward", "softmax_derivative", 0, "in0: g"),
                ("residual", "delta", "equicorrelated_sum", 0, "dx1+factor+gain")]:
        assert attains(*key)[0] == "upper_only", key
    assert attains("act", "forward", "act_bounded_forward", 0, "tanh: x0") == ("lower", "act_tanh_lower")
    assert attains("act", "forward", "act_bounded_forward", 0, "silu: x0") == ("lower", "act_silu_lower")
    for fn in ("relu", "tanh", "sigmoid", "silu"):
        assert attains("act", "backward", "act_backward", 0, f"{fn}: in0: g") == ("lower", "act_backward_lower")
    # exact GELU (Lean computes erf; Proofs/Gelu): attained at every input scale, forward and backward
    assert attains("act", "forward", "act_bounded_forward", 0, "gelu: x0") == ("lower", "act_gelu_lower")
    assert attains("act", "backward", "act_backward", 0, "gelu: in0: g") == ("lower", "act_gelu_backward_lower")
    # norm backward: attained at init only; the at-init claim states it (training: radial cancellation)
    assert attains("norm", "backward", "rms_norm_backward", 0, "in0: g-x0") == ("lower", "rms_norm_backward_lower_init")


# ----- numeric spot checks of the lower bounds --------------------------------------------------------------------

def test_softmax_sum_sq_is_at_least_one_over_k():
    torch.manual_seed(0)
    for T in (1, 2, 5, 17):
        for scale in (0.0, 1.0, 30.0):
            s = torch.randn(T, T, dtype=torch.float64) * scale
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
            K = torch.arange(1, T + 1, dtype=torch.float64)
            assert torch.all((p ** 2).sum(-1) >= 1 / K - 1e-12)


def test_norm_backward_at_init_loses_only_the_radial_share():
    """E ms(rmsnorm vjp) for a fixed x and Gaussian u: exactly (1 - r (2 - r) / n) s^2 / (ms + eps)."""
    torch.manual_seed(1)
    n, eps, s = 8, 0.3, 1.5
    x = torch.randn(n, dtype=torch.float64)
    ms = (x ** 2).mean()
    u = torch.randn(200_000, n, dtype=torch.float64) * s
    xs = x.clone().requires_grad_(True)
    r_ = torch.sqrt(ms + eps)
    t = (u @ x)
    dx = u / r_ - x * t[:, None] / (n * r_ ** 3)
    got = (dx ** 2).mean()
    r = ms / (ms + eps)
    want = (1 - r * (2 - r) / n) * s ** 2 / (ms + eps)
    assert abs(got - want) / want < 0.01
    assert want >= (1 - 1 / n) * s ** 2 / (ms + eps)
    # the closed form is the autograd vjp of rmsnorm
    y = xs * torch.rsqrt((xs ** 2).mean() + eps)
    (g,) = torch.autograd.grad(y, xs, u[0])
    assert torch.allclose(g, dx[0])


def test_softmax_backward_at_init():
    """Constant scores, v with iid entries: E sum_k dS_k^2 = q s^2 / (q + 1)^2."""
    torch.manual_seed(2)
    K, s = 6, 2.0
    v = torch.randn(400_000, K, dtype=torch.float64) * s
    dS = (v - v.mean(-1, keepdim=True)) / K
    got = (dS ** 2).sum(-1).mean()
    want = (K - 1) * s ** 2 / K ** 2
    assert abs(got - want) / want < 0.01


def test_glu_fourth_moment_exceeds_product():
    """x = W1 u, y = W2 u with |u| random: E[(xy)^2] = E[|u|^4] >= E[x^2] E[y^2] (Jensen), strictly here."""
    torch.manual_seed(3)
    d, samples = 4, 400_000
    u = torch.randn(samples, d, dtype=torch.float64) * torch.rand(samples, 1, dtype=torch.float64) * 2
    w1, w2 = torch.randn(samples, d, dtype=torch.float64), torch.randn(samples, d, dtype=torch.float64)
    x, y = (w1 * u).sum(-1), (w2 * u).sum(-1)
    lhs, rhs = ((x * y) ** 2).mean(), (x ** 2).mean() * (y ** 2).mean()
    norm4 = ((u ** 2).sum(-1) ** 2).mean()
    assert abs(lhs - norm4) / norm4 < 0.03
    assert lhs > rhs


def test_gaussian_layer_kurtosis_is_three():
    torch.manual_seed(4)
    a = torch.randn(10, dtype=torch.float64)
    y = torch.randn(1_000_000, 10, dtype=torch.float64) @ a
    kappa = (y ** 4).mean() / (y ** 2).mean() ** 2
    assert abs(float(kappa) - float(positivity.GAUSSIAN_LAYER_KURTOSIS.value("kurtosis"))) < 0.05


def test_strict_dominance_constant():
    """4 ms(y) <= ms(x) gives ms(x + y) >= ms(x) / 4, attained at y = -x / 2 (the bound is tight)."""
    x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    y = -x / 2
    assert 4 * (y ** 2).mean() <= (x ** 2).mean()
    assert ((x + y) ** 2).mean() == pytest.approx((x ** 2).mean() / 4)


# ----- the normalised residual's structural side conditions ---------------------------------------------------------

NORMALIZED_KEY = ("residual", "forward", "normalized_residual_forward", 0, "1")
ALL_MET = frozenset({"orthogonal inputs", "constant step", "renormalised inputs"})


def _normalized_stream(*branches, start_norm=True, zero_embed=False):
    """nGPT blocks on a stream started by embed (normalised or not): one residual per ``branch(g, h, d, name)``."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed", zero_init=zero_embed)
    h = g.stream(g.norm(x, "n0", gain=False) if start_norm else x, "stream", depth=Mono.of(depth=1))
    for k, branch in enumerate(branches, 1):
        h = g.residual(h, branch(g, h, d, f"W{k}"), f"res{k}", normalized=f"step{k}")
    g.loss(g.linear(h, vocab, "unembed"))
    return g


def _normed(fn):
    """A branch norm(fn(W h)): odd in W exactly when fn is odd."""
    return lambda g, h, d, w: g.norm(g.act(g.linear(h, d, w), fn, name=w + "_act"), w + "_norm", gain=False)


def _residual_conditions(g, zero=()):
    init = attainment.InitStructure(g, *zero_at_init(g, zero))
    return {op.output.name: init.met(op) for op in g.ops if op.kind == "residual"}


def test_normalized_residual_lower_matches_the_rule():
    op = next(op for op in M.deep_transformer(stream="normalized").ops if op.kind == "residual")
    assert NORMALIZED_RESIDUAL_FORWARD_LOWER.exponent() == rules.forward(op, [X, X], rules.ParamScales(SIGMA, None),
                                                                         _Ctx())
    assert set(positivity.STRUCTURAL[NORMALIZED_KEY]) == ALL_MET


@pytest.mark.parametrize("bounded", [True, False])
def test_exp_terms_read_the_claims_of_its_input_law(bounded):
    """exp's terms read its range claims (e^-R lower bounds, |x| <= R) on a tanh's bounded output
    (`assumptions.bounded_input_range`), all attained; on a sub-Gaussian linear map (`assumptions.subgaussian_input`)
    its sub-Gaussian claims, all attained (Jensen, E x >= -v; the change by the MGF bound at -4)."""
    g = Graph()
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    h = g.linear(g.input("x", d_in), n, "W")
    e = g.act(g.act(h, "tanh", name="t") if bounded else h, "exp", name="e")
    g.loss(g.linear(e, d_in, "W_out"))
    keys = {key for key in rule_keys([(e.producer, g)])}
    claims = (("act_exp_forward", "act_exp_lipschitz", "act_exp_backward") if bounded else
              ("act_exp_subgaussian_forward", "act_exp_subgaussian_change", "act_exp_subgaussian_backward"))
    table = attainment.attains_table()
    assert {key[1:3] for key in keys} == set(zip(("forward", "delta", "backward"), claims))
    assert {key[1]: table[key][0] for key in keys} == {
        "forward": "lower", "delta": "lower", "backward": "lower"}


def test_normalized_residual_side_conditions_follow_the_graph():
    assert _residual_conditions(_normalized_stream(_normed("tanh"))) == {"res1": ALL_MET}
    # an unnormalised Gaussian branch or stream start has no per-draw lower bound by construction
    linear = lambda g, h, d, w: g.linear(h, d, w)       # noqa: E731
    assert _residual_conditions(_normalized_stream(linear)) == {"res1": ALL_MET - {"renormalised inputs"}}
    assert _residual_conditions(_normalized_stream(_normed("tanh"), start_norm=False)) == {
        "res1": ALL_MET - {"renormalised inputs"}}
    # relu is not odd, so W's flip does not negate the branch; the stream then holds an underived update
    assert _residual_conditions(_normalized_stream(_normed("relu"))) == {"res1": frozenset({"constant step"})}
    # a pretrained weight is no sign-symmetric source; a pretrained step is no constant (either fails the stream too)
    for frozen, kept in (("W1", "constant step"), ("step1", "orthogonal inputs")):
        g = _normalized_stream(_normed("tanh"))
        g.freeze(frozen, pretrained=True)
        assert _residual_conditions(g) == {"res1": frozenset({kept})}, frozen
    # an identically zero stream start (zero-init embedding, in the graph or by `derive(init=...)`): norm(0) = 0 has no
    # lower bound, and a zero tensor has every parity, so the flip witnesses nothing
    assert _residual_conditions(_normalized_stream(_normed("tanh"), zero_embed=True)) == {
        "res1": frozenset({"constant step"})}
    assert _residual_conditions(_normalized_stream(_normed("tanh")), zero={"embed"}) == {
        "res1": frozenset({"constant step"})}
    g = M.deep_transformer(stream="normalized", logit_scale=True)
    g.params["embed"].zero_init = True
    assert _residual_conditions(g) == {"res_attn": frozenset({"constant step"}), "res_mlp": frozenset({"constant step"})}
    # an identically zero branch tanh(W1 (Z h)), Z zero-init: W1 still flips its parity, but the branch is 0
    zero_fed = lambda g, h, d, w: _normed("tanh")(g, g.linear(h, d, w + "_z", zero_init=True), d, w)   # noqa: E731
    assert _residual_conditions(_normalized_stream(zero_fed)) == {"res1": frozenset({"constant step"})}


def test_an_underived_update_blocks_the_updates_after_it():
    """res1 (relu branch) is not derived, so res2's stream input (res1's output) has no derived lower bound."""
    g = _normalized_stream(_normed("relu"), _normed("tanh"))
    assert _residual_conditions(g) == {"res1": frozenset({"constant step"}),
                                       "res2": ALL_MET - {"renormalised inputs"}}
    value = attains(*NORMALIZED_KEY)
    init = attainment.InitStructure(g, *zero_at_init(g))
    res2 = next(op for op in g.ops if op.output.name == "res2")
    assert attainment.gated(NORMALIZED_KEY, value, lambda: init.met(res2))[0] == "upper_only"


def test_two_updates_in_one_block_use_their_own_flip_sources():
    """res_mlp's stream already holds this layer's W_o (mixed parity): only W_down witnesses its orthogonality, so
    sharing W_down across depth fails res_mlp, and with it the stream res_attn reads at the next layer."""
    assert _residual_conditions(M.deep_transformer(stream="normalized")) == {"res_attn": ALL_MET, "res_mlp": ALL_MET}
    g = M.deep_transformer(stream="normalized")
    g.tie_depth("W_down")
    assert _residual_conditions(g) == {"res_attn": ALL_MET - {"renormalised inputs"},
                                       "res_mlp": frozenset({"constant step"})}


def test_structural_lower_entry_needs_every_condition():
    value = attains(*NORMALIZED_KEY)
    assert value == ("lower", "normalized_residual_forward_lower")
    assert attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET) == value
    how, reason = attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET - {"renormalised inputs"})
    assert how == "upper_only" and "needs renormalised inputs" in reason
    # an entry without structural side conditions never asks for them
    plain = ("residual", "forward", "residual_forward", 0, "x0")
    assert attainment.gated(plain, attains(*plain), lambda: pytest.fail("not needed")) == ("exact", "")


# ----- the norm backward's structural side condition (P39: a consumer's backward built from its own output) -----------

NORM_BACKWARD_KEYS = [key for key in ATTAINS if key[:2] == ("norm", "backward")]


def _guarded(g: Graph, forward: dict | None = None) -> set[str]:
    """The reader's verdicts on the graph's (first) norm backward at the derivation's init scales."""
    init = attainment.InitStructure(g, *zero_at_init(g), forward=derive_for(g, SGD).forward if forward is None else forward)
    norm = next(op for op in g.ops if op.kind == "norm")
    return {attainment.gated(key, attains(*key), lambda: init.met(norm))[0] for key in NORM_BACKWARD_KEYS}


def _norm_feeding(readout: str, law: str | None = None) -> Graph:
    """y = RMSNorm(W_in x) (relu before the norm unless ``law``) read by square matrices: "own output" (P39's
    two-consumer witness, a loss on A y and on B y), "fresh" (W y -> tanh -> a fixed-size readout V), "zero-init" (the
    same with V zero), "residual" (y the pre-norm of a residual block, read by V through the stream) or "direct" (V
    reads y, traced with base law ``law``)."""
    g = Graph()
    d_in, n, classes = g.dim("in"), g.dim("hidden", width=1), g.dim("classes")
    if law is not None:
        g.init_laws["V"] = law
    h = g.linear(g.input("x", d_in), n, "W_in")
    if readout == "residual":
        s = g.stream(h, "s", depth=Mono.of(depth=1))
        y = g.norm(s, "n", gain=False)
        out = g.residual(s, g.linear(g.act(g.linear(y, n, "W1"), "relu", name="a"), n, "W2"), "r",
                         scale=Mono.of(depth=Fraction(-1, 2)))
        g.loss(g.linear(out, classes, "V"))
        return g
    y = g.norm(h if law == "const" else g.act(h, "relu", name="r"), "n", gain=False)
    if readout == "own output":
        g.loss(g.linear(y, n, "A"))
        g.loss(g.linear(y, n, "B"))
    elif readout == "direct":
        g.loss(g.linear(y, classes, "V"))
    else:
        g.loss(g.linear(g.act(g.linear(y, n, "W"), "tanh", name="t"), classes, "V", zero_init=readout == "zero-init"))
    return g


@pytest.mark.parametrize("readout, how", [("direct", "lower"), ("own output", "upper_only"), ("fresh", "upper_only"),
                                          ("zero-init", "upper_only"), ("residual", "upper_only")])
def test_the_norm_backward_lower_bound_is_read_only_where_gradient_times_input_is_odd(readout, how):
    """`rms_norm_backward_lower_init` is read where a fresh readout V reads y directly: u = V^T a reaches coordinate c
    only through V's column c (route "u odd, x even"). A loss on the consumers' own outputs (P39's witness, share 3/4
    in `test_transpose_bounds`) has no such flip; nor does a consumer W whose backward W^T reads its own forward W y,
    a contraction over the reduced dim (fresh: W then V; residual: W1 in a block), which the reader does not decide;
    a zero-init readout leaves u identically zero at init."""
    assert _guarded(_norm_feeding(readout)) == {how}


def test_an_even_gradient_against_an_odd_input_is_certified():
    """Route "u even, x odd": y = RMSNorm(W_in x) read by a const readout (no flip source): u is even, x odd in W_in.
    (This route was certified before; the test guards it.)"""
    assert _guarded(_norm_feeding("direct", law="const")) == {"lower"}


def test_a_readout_whose_output_does_not_vanish_at_init_gives_no_certificate():
    """A loss input whose init scale does not vanish in width (an SP readout, Theta(1) logits) has a loss derivative
    that is a random function of it, so its gradient is generic: no route, upper_only."""
    g = _norm_feeding("direct")
    forward = dict(derive_for(g, SGD).forward)
    assert forward["V"].get("width") < 0 and _guarded(g, forward) == {"lower"}
    forward["V"] = Mono()
    assert _guarded(g, forward) == {"upper_only"}


def _shared_scalar_witness() -> Graph:
    """x = r w with r = sum_i w_i, w (n x 1) applied to a scalar input, y = RMSNorm(x), loss z = w^T y (w reused)."""
    g = Graph()
    one, n = g.dim("one"), g.dim("hidden", width=1)
    w = g.linear(g.input("u", one), n, "w")
    r = g.expand(g.feature_reduce(w, (n,), (), "r", "sum", (2,), False), (n,), "rb", new=(0,))
    g.loss(g.linear(g.norm(g.mul(r, w, name="x"), "n", gain=False), one, "z", shared="w"))
    return g


def test_a_flip_carried_by_a_shared_scalar_gives_no_certificate():
    """u = w / n^2 is odd under w's flip and x = r w even, but the oddness of x's mean reaches every coordinate through
    one random scalar r: no law of large numbers, u is parallel to x. The reduction over the norm's dim mixes w's
    slices. Executed: share exactly 1, and at eps = 0 the norm's input gradient is exactly 0."""
    assert _guarded(_shared_scalar_witness()) == {"upper_only"}
    width, generator = 512, torch.Generator().manual_seed(7)
    for _ in range(4):
        w = torch.randn(width, generator=generator, dtype=torch.float64).requires_grad_()
        x = (w.sum() * width ** -0.5) * w
        y = torch_ops.norm(x, (-1,), eps=0.0)
        u, dx = torch.autograd.grad(torch.dot(w, y) / width ** 2, (y, x))
        assert math.isclose(torch.dot(u, y).item() ** 2, u.pow(2).sum().item() * y.pow(2).sum().item(), rel_tol=1e-12)
        assert dx.abs().max().item() <= 1e-12 * u.abs().max().item() * width ** 0.5


def test_no_derived_scales_give_no_certificate():
    """Without a derivation's init scales no loss input counts as vanishing: the direct readout reads upper_only."""
    g = _norm_feeding("direct")
    init = attainment.InitStructure(g, *zero_at_init(g))
    norm = next(op for op in g.ops if op.kind == "norm")
    assert {attainment.gated(key, attains(*key), lambda: init.met(norm))[0] for key in NORM_BACKWARD_KEYS} == {
        "upper_only"}


def _re_expanded_mean() -> Graph:
    """P39 break-it survivor: w (n x 1) on a scalar input; mean(w) carried as a growing vector r (all entries mean(w)),
    re-expanded and averaged over the second dim: s_i = mean(w); x = s w, RMSNorm, readout w^T y (w reused)."""
    g = Graph()
    one, n, m = g.dim("one"), g.dim("hidden", width=1), g.dim("hidden2", width=1)
    w = g.linear(g.input("u", one), n, "w")
    r = g.feature_reduce(g.expand(w, (n, m), "M", new=(1,)), (n,), (m,), "r", "mean", (2,), False)
    s = g.feature_reduce(g.expand(r, (n, m), "R", new=(0,)), (m,), (n,), "s", "mean", (3,), False)
    g.loss(g.linear(g.norm(g.mul(s, w, name="x"), "n", gain=False), one, "z", shared="w"))
    return g


def test_a_mean_through_growing_reductions_gives_no_certificate():
    """No tensor of the survivor lacks a growing dim, yet s = mean(w) is one random scalar at every coordinate: the
    reductions over the norm's dim mix w's slices, so upper_only. Executed through `GraphModel`: share 1 (u, y both
    along w) at every width."""
    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = _re_expanded_mean()
    assert _guarded(g) == {"upper_only"}
    d = derive_for(g, SGD)
    norm = next(op for op in g.ops if op.kind == "norm")
    for width in (64, 1024):
        for seed in range(3):
            torch.manual_seed(seed)
            model = GraphModel(g, d, parameterize(d, SGD), Shape({"one": 1, "hidden": 64, "hidden2": 64},
                                                                {"width": width / 64}, {})).double()
            outs, record = model(torch.zeros(1, 1, dtype=torch.long), record=True, retain_grad=True)
            sum((o * torch.randn_like(o)).sum() for o in outs).backward()
            (y,) = record[norm.output.name]
            u, y = y.grad.reshape(-1, width), y.detach().reshape(-1, width)
            share = ((u * y).sum(-1) ** 2 / (u.pow(2).sum(-1) * y.pow(2).sum(-1))).min().item()
            assert share > 1 - 1e-9, (width, seed, share)


class _SelfMixed(torch.nn.Module):
    """P39 break-it survivors: h = w(c), x = h * A(h), rms_norm, readout F.linear(y, w^T) (w reused); A filled 1/n
    (traced "const": A(h) = mean(h)) or ~ U(0, 2/n) (traced "rescaled": mean(h) plus noise of its order)."""

    def __init__(self, width: int, law: str = "const"):
        super().__init__()
        self.w, self.A = torch.nn.Linear(1, width, bias=False), torch.nn.Linear(width, width, bias=False)
        with torch.no_grad():
            torch.nn.init.normal_(self.w.weight)
            self.A.weight.fill_(1 / width) if law == "const" else self.A.weight.uniform_(0, 2 / width)

    def forward(self, c):
        h = self.w(c)
        self.y = torch.nn.functional.rms_norm(h * self.A(h), (h.shape[-1],), eps=1e-12)
        return torch.nn.functional.linear(self.y, self.w.weight.t())


def _self_mixed_shares(law: str, width: int, draws: int) -> list[float]:
    """Per draw, the radial share at the norm through the module and autograd (every row has the same share)."""
    shares = []
    for seed in range(draws):
        torch.manual_seed(seed)
        model = _SelfMixed(width, law).double()
        out = model(torch.randn(4, 3, 1, dtype=torch.float64))
        model.y.retain_grad()
        out.sum().backward()
        u, y = model.y.grad.reshape(-1, width), model.y.detach().reshape(-1, width)
        shares.append(((u * y).sum(-1) ** 2 / (u.pow(2).sum(-1) * y.pow(2).sum(-1))).mean().item())
    return shares


def test_a_traced_constant_mixing_gives_no_certificate():
    """A(h) contracts the draw w over the norm's dim: upper_only. Executed: share 1 (x = mean(w) w, u = w)."""
    from tensor_engine.frontend import trace
    graph = trace(_SelfMixed, lambda m: (torch.randn(2, 3, 1),), (32, 64), {"c": "BTF"}).graph
    assert graph.params["A.weight"].init_law == "const" and _guarded(graph) == {"upper_only"}
    assert min(_self_mixed_shares("const", 1024, 3)) > 1 - 1e-9


def test_a_traced_positive_mixing_keeps_a_theta1_share():
    """A ~ U(0, 2/n): x_c = w_c (s + eta_c), s = mean(w) ~ S / sqrt(n), eta_c ~ N(0, 1 / 3n) independent across c,
    u = w: the share tends to S^2 / (S^2 + 1/3), mean 0.518 (Gauss-Hermite). upper_only; executed, the Hoeffding lower bound
    of the mean share over draws stays above half that limit, not ~1/n."""
    from tensor_engine.frontend import trace
    graph = trace(partial(_SelfMixed, law="rescaled"), lambda m: (torch.randn(2, 3, 1),), (32, 64), {"c": "BTF"}).graph
    assert graph.params["A.weight"].init_law == "rescaled" and _guarded(graph) == {"upper_only"}
    draws = 256
    shares = _self_mixed_shares("rescaled", 512, draws)
    assert sum(shares) / draws - math.sqrt(TAIL / (2 * draws)) > 0.518 / 2, sum(shares) / draws


class _GainReread(torch.nn.Module):
    """P39 break-it survivors: y = rms_norm(x, weight=g), x = relu(W x_in), g ~ N(0, 1) (traced "normal"), out =
    C (y * g), C a constant 1/n readout; ``relu`` False: the control without relu; ``pre``: x = relu(W x_in) * g and
    out = C y."""

    def __init__(self, width: int, relu: bool = True, pre: bool = False):
        super().__init__()
        self.inp, self.out = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, 4, bias=False)
        self.g, self.relu, self.pre = torch.nn.Parameter(torch.randn(width)), relu, pre
        with torch.no_grad():
            torch.nn.init.normal_(self.inp.weight, std=8 ** -0.5)
            self.out.weight.fill_(1 / width)

    def forward(self, x):
        h = self.inp(x)
        self.x = torch.relu(h) if self.relu else h
        if self.pre:
            self.x = self.x * self.g
        self.y = torch.nn.functional.rms_norm(self.x, (self.x.shape[-1],), self.g, eps=1e-12)
        return self.out(self.y if self.pre else self.y * self.g)


def _gain_share(width: int, draws: int, **case) -> tuple[float, float]:
    """Mean over ``draws`` seeds of share(g u, x) (u the norm output's gradient) through the module and autograd, and
    its Chebyshev half-width from the sample variance."""
    shares = []
    for seed in range(draws):
        torch.manual_seed(seed)
        model = _GainReread(width, **case).double()
        out = model(torch.randn(4, 3, 8, dtype=torch.float64))
        model.y.retain_grad()
        (out * torch.randn_like(out)).sum().backward()
        v, x = (model.y.grad * model.g).reshape(-1, width), model.x.detach().reshape(-1, width)
        shares.append(((v * x).sum(-1) ** 2 / (v.pow(2).sum(-1) * x.pow(2).sum(-1))).mean().item())
    mean = sum(shares) / draws
    return mean, math.sqrt(sum((s - mean) ** 2 for s in shares) / (draws - 1) / (draws * CHEBYSHEV))


@pytest.mark.parametrize("relu, how", [(True, "upper_only"), (False, "lower")])
def test_a_gain_read_again_is_tested_through_the_gain(relu, how):
    """u = g C^T e is odd in g and x even, but the statistic's backward reads g u = g^2 C^T e, even in g: against
    relu's nonzero mean its share tends to (E[g^2] E[r])^2 / (E[g^4] E[r^2]) = 1/(3 pi), so upper_only; without relu
    x is odd in W, g u even: lower, share ~1/n. Executed through the module (64 draws, width 1024, Chebyshev band from
    the sample variance) on either side of 1/(6 pi)."""
    from tensor_engine.frontend import trace
    graph = trace(partial(_GainReread, relu=relu), lambda m: (torch.randn(2, 3, 8),), (32, 64), {"x": "BTF"}).graph
    assert graph.params["g"].init_law == "normal" and _guarded(graph) == {how}
    mean, half = _gain_share(1024, 64, relu=relu)
    assert (mean - half > 1 / (6 * math.pi)) if relu else (mean + half < 1 / (6 * math.pi)), (mean, half)


def test_a_gain_before_the_norm_keeps_its_parity():
    """x = relu(W x_in) g is odd in g (a gain's forward parity includes its draw), as is g u (u = C^T e, constant per
    row): their product is even, so no flip certifies. The share tends to (E[g^2] E[r])^2 / (E[g^2] E[g^2 r^2]) =
    E[r]^2 / E[r^2] = 1/pi: upper_only. Executed (64 draws, width 1024, Chebyshev band) above 1/(2 pi)."""
    from tensor_engine.frontend import trace
    graph = trace(partial(_GainReread, pre=True), lambda m: (torch.randn(2, 3, 8),), (32, 64), {"x": "BTF"}).graph
    assert graph.params["g"].init_law == "normal" and _guarded(graph) == {"upper_only"}
    mean, half = _gain_share(1024, 64, pre=True)
    assert mean - half > 1 / (2 * math.pi), (mean, half)


def _broadcast_bias(readout: str) -> Graph:
    """P39 break-it survivor: x[i, j] = (W_in h)[i, j] + b[j], b a drawn bias read once and constant along hidden i,
    RMSNorm over i alone (one statistic per j), readout C ("const": traced const; "fresh": a draw)."""
    g = Graph()
    d_in, n, k, classes = g.dim("in"), g.dim("hidden", width=1), g.dim("k"), g.dim("classes")
    if readout == "const":
        g.init_laws["C"] = "const"
    x = g.bias(g.linear(g.input("x", d_in), (n, k), "W_in"), "b", dims=(k,), zero_init=False)
    g.loss(g.linear(g.norm(g.reshape(x, (k, n), "T", order=(0, 1, 3, 2)), "n", gain=False, over=(n,)), classes, "C"))
    return g


@pytest.mark.parametrize("readout, how", [("const", "upper_only"), ("fresh", "lower")])
def test_a_bias_flips_with_a_slice_only_along_its_axes(readout, how):
    """Flipping row i of W_in negates (W_in h)[i, :] but cannot carry b[j], shared by every i: no slice flip along the
    norm's dim negates x there, so a const readout (u constant along i) is upper_only; a fresh C certifies through its
    own draw. Executed through `GraphModel` (C filled with its RMS where traced const, the law GraphModel does not draw):
    per statistic share = mean(x)^2 / ms(x) -> L = b^2 / (b^2 + ms(W_in h)) for the const readout, 1/n for the fresh
    one; 64 draws at width 256 of 32 x 512 statistics, Chebyshev band from the sample variance, on either side of
    mean(L) / 2."""
    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = _broadcast_bias(readout)
    assert _guarded(g) == {how}
    d = derive_for(g, SGD)
    width, draws, shares, limits = 256, 64, [], []
    for seed in range(draws):
        torch.manual_seed(seed)
        model = GraphModel(g, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 64, "k": 512, "classes": 4},
                                                             {"width": width / 64}, {})).double()
        params = dict(model.named_parameters())
        if readout == "const":
            with torch.no_grad():
                params["params.C__0"].fill_(params["params.C__0"].pow(2).mean().sqrt().item())
        outs, record = model(torch.zeros(1, 1, dtype=torch.long), record=True, retain_grad=True,
                             inputs={"x": torch.randn(32, 1, 8, dtype=torch.float64)})
        sum((o * torch.randn_like(o)).sum() for o in outs).backward()
        (y,) = record["n"]
        u, y = y.grad.reshape(-1, width), y.detach().reshape(-1, width)
        shares.append(((u * y).sum(-1) ** 2 / (u.pow(2).sum(-1) * y.pow(2).sum(-1))).mean().item())
        b2, a2 = params["params.b__0"].detach().pow(2), record["W_in"][0].detach().pow(2).mean(-2)
        limits.append((b2 / (b2 + a2)).mean().item())
    mean, threshold = sum(shares) / draws, sum(limits) / draws / 2
    half = math.sqrt(sum((s - mean) ** 2 for s in shares) / (draws - 1) / (draws * CHEBYSHEV))
    assert (mean - half > threshold) if readout == "const" else (mean + half < threshold), (mean, half, threshold)


def test_a_rescaled_readout_is_no_flip_source():
    """relu(W_in x) -> RMSNorm -> V traced with a kept "rescaled" base (U(0, 2/n)): no zero-mean draw flips u x."""
    assert _guarded(_norm_feeding("direct", law="rescaled")) == {"upper_only"}


def test_a_const_readout_on_a_relu_input_keeps_a_theta1_share():
    """relu(W_in x) -> RMSNorm -> V traced "const" (1/n): no flip source (x is mixed in W_in, V does not flip), so
    upper_only. Executed: u = V^T r is parallel to 1, so share = mean(y)^2 / ms(y) = A^2 / B, A, B the mean and mean
    square of relu(g), g ~ N(0, I_n), Theta(1) (limit 1/pi). The contrast Z = A^2 - B / 4 has exact mean and variance
    from relu's moments (mu_k = E relu(g)^k: 1/sqrt(2 pi), 1/2, 2/sqrt(2 pi), 3/2): Chebyshev band, mean beyond it."""
    g = Graph()
    d_in, n, classes = g.dim("in"), g.dim("hidden", width=1), g.dim("classes")
    g.init_laws["V"] = "const"
    g.loss(g.linear(g.norm(g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="r"), "n", gain=False),
                    classes, "V"))
    assert _guarded(g) == {"upper_only"}
    width, inputs, outputs, draws = 512, 8, 4, 128
    generator, contrasts = torch.Generator().manual_seed(4), []
    for _ in range(draws):
        x = torch.randn(inputs, generator=generator, dtype=torch.float64)
        h = torch_ops.linear(x, torch.randn(width, inputs, generator=generator, dtype=torch.float64), 1, 1,
                             inputs ** -0.5)
        y = torch_ops.norm(torch.relu(h), (-1,), eps=1e-12).requires_grad_()
        out = torch_ops.linear(y, torch.full((outputs, width), 1 / width, dtype=torch.float64), 1, 1)
        (u,) = torch.autograd.grad(((out - torch.randn(outputs, generator=generator, dtype=torch.float64)) ** 2).sum()
                                   / 2, y)
        ones = torch.ones(width, dtype=torch.float64)
        assert math.isclose(torch.dot(u, ones).item() ** 2, u.pow(2).sum().item() * width, rel_tol=1e-9)
        r = torch.relu(h / (x.norm() / inputs ** 0.5))
        a, b = r.mean().item(), r.pow(2).mean().item()
        share = torch.dot(u, y).item() ** 2 / (u.pow(2).sum().item() * y.pow(2).sum().item())
        assert math.isclose(share, a * a / b, rel_tol=1e-9)
        contrasts.append(a * a - b / 4)
    m1, m2, m3, m4 = (2 * math.pi) ** -0.5, 0.5, 2 * (2 * math.pi) ** -0.5, 1.5
    k = width
    p1p1 = k * m2 + k * (k - 1) * m1 ** 2
    p1p1p1p1 = (k * m4 + 4 * k * (k - 1) * m1 * m3 + 3 * k * (k - 1) * m2 ** 2
                + 6 * k * (k - 1) * (k - 2) * m1 ** 2 * m2 + k * (k - 1) * (k - 2) * (k - 3) * m1 ** 4)
    p1p1p2 = k * m4 + k * (k - 1) * (m2 ** 2 + 2 * m1 * m3) + k * (k - 1) * (k - 2) * m1 ** 2 * m2
    p2p2 = k * m4 + k * (k - 1) * m2 ** 2
    mean = p1p1 / k ** 2 - m2 / 4
    variance = p1p1p1p1 / k ** 4 - p1p1p2 / (2 * k ** 3) + p2p2 / (16 * k ** 2) - mean ** 2
    half = math.sqrt(variance / (draws * CHEBYSHEV))
    assert abs(sum(contrasts) / draws - mean) <= half and mean > half, (sum(contrasts) / draws, mean, half)


class _MeanReadout(torch.nn.Module):
    """relu(W_in x) -> RMSNorm -> a readout of the module's own init N(k sigma, sigma^2), a mean the two-seed test
    misses (P39 break-it survivor)."""

    def __init__(self, width: int, k: float = 0.8):
        super().__init__()
        self.inp, self.out = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, 4, bias=False)
        with torch.no_grad():
            torch.nn.init.normal_(self.inp.weight, std=8 ** -0.5)
            self.out.weight.normal_(k * width ** -0.5, width ** -0.5)

    def forward(self, x):
        return self.out(torch.nn.functional.rms_norm(torch.relu(self.inp(x)), (self.inp.out_features,), eps=1e-12))


@pytest.mark.parametrize("k", [1.0, 0.0])
def test_a_traced_mean_readout_states_zero_mean_draws_and_its_own_mean_keeps_the_share(k):
    """The survivor is certified with `zero-mean init draws` stated; executed, u = (k 1 + z) / sqrt(n): the contrast
    <u, e>^2 - s |u|^2 has, given y, mean (a^2 + 1) / n - s (k^2 + 1) (a = k <1, e>) and Gaussian-quadratic variance:
    Chebyshev band. Own mean k = 1 keeps share above s = 1/20; the engine's zero-mean k = 0 does not."""
    from tensor_engine.frontend import trace
    graph = trace(_MeanReadout, lambda m: (torch.randn(2, 3, 8),), (32, 64), {"x": "BTF"}).graph
    assert graph.params["out.weight"].init_law == "normal"
    assert "zero-mean init draws" in {s.name for s in derive_for(graph, SGD).stated}
    width, inputs, draws, s = 512, 8, 256, 0.05
    generator, contrasts, means, variances = torch.Generator().manual_seed(6), [], [], []
    for _ in range(draws):
        x = torch.randn(inputs, generator=generator, dtype=torch.float64)
        h = torch_ops.linear(x, torch.randn(width, inputs, generator=generator, dtype=torch.float64), 1, 1,
                             inputs ** -0.5)
        y = torch_ops.norm(torch.relu(h), (-1,), eps=1e-12).requires_grad_()
        v = (k + torch.randn(width, generator=generator, dtype=torch.float64)) * width ** -0.5
        (u,) = torch.autograd.grad(torch_ops.linear(y, v[None], 1, 1).sum(), y)
        e = y.detach() / y.detach().norm()
        a = k * e.sum().item()
        contrasts.append(torch.dot(u, e).item() ** 2 - s * u.pow(2).sum().item())     # u = (k 1 + z) / sqrt(n)
        means.append((a * a + 1) / width - s * (k * k + 1))
        variances.append(2 * (1 - 2 * s + s * s * width) / width ** 2
                         + 4 * (a * a - 2 * s * a * a + s * s * k * k * width) / width ** 2)
    mean, half = sum(means) / draws, math.sqrt(sum(variances) / draws ** 2 / CHEBYSHEV)
    assert abs(sum(contrasts) / draws - mean) <= half, (sum(contrasts) / draws, mean, half)
    assert (mean > half) if k else (mean < -half), (mean, half)


def test_a_norm_over_a_fixed_head_dim_keeps_a_theta1_share_and_states_the_radial_assumption():
    """y = RMSNorm over a fixed hd = 2 per growing head, read by a fresh readout: u x is odd under V, yet per head the
    share is cos^2 of two independent isotropic 2-vectors, Beta(1/2, 1/2) (mean 1/2): no width-limit average. The
    reader needs a growing statistic, and the derivation keeps the norm's `bounded radial share` stated (not the
    certified reading's `zero-mean init draws`). Executed: Bernstein band over heads x draws."""
    g = Graph()
    d_in, heads, hd, classes = g.dim("in"), g.dim("heads", width=1), g.dim("hd"), g.dim("classes")
    y = g.norm(g.linear(g.input("x", d_in), (heads, hd), "W_in"), "n", gain=False, over=(hd,))
    g.loss(g.linear(y, classes, "V"))
    assert _guarded(g) == {"upper_only"}
    stated = {s.name for s in derive_for(g, ADAM).stated}
    assert "bounded radial share" in stated and "zero-mean init draws" not in stated
    count, inputs, outputs, draws = 256, 8, 4, 32
    generator, shares = torch.Generator().manual_seed(5), []
    for _ in range(draws):
        x = torch.randn(inputs, generator=generator, dtype=torch.float64)
        h = torch_ops.linear(x, torch.randn(2 * count, inputs, generator=generator, dtype=torch.float64), 1, 1,
                             inputs ** -0.5).reshape(count, 2)
        y = torch_ops.norm(h, (-1,), eps=1e-12).requires_grad_()
        v = torch.randn(outputs, 2 * count, generator=generator, dtype=torch.float64)
        out = torch_ops.linear(y.reshape(-1), v, 1, 1, (2 * count) ** -0.5)
        (u,) = torch.autograd.grad((out * torch.randn(outputs, generator=generator, dtype=torch.float64)).sum(), y)
        shares += ((u * y).sum(-1) ** 2 / (u.pow(2).sum(-1) * y.pow(2).sum(-1))).tolist()
    linear = 2 * TAIL / 3
    half = (linear + math.sqrt(linear ** 2 + 8 * len(shares) * TAIL / 8)) / (2 * len(shares))
    assert abs(sum(shares) / len(shares) - 0.5) <= half < 0.25, (sum(shares) / len(shares), half)


def test_normalized_residual_stack_keeps_its_lower_bound_over_depth():
    """The executed op over 32 layers from Gaussian init (per-layer branch norm(W h), W fresh): every cross-moment
    hypothesis holds at width 1024 and ms stays >= a = 1/2, the claim's depth-uniform bound."""
    torch.manual_seed(0)
    n, eps, a, c = 1024, torch_ops.NORMALIZED_EPS, 0.5, 0.5
    x = torch_ops.normalized_residual(torch.randn(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
                                      torch.zeros(n, dtype=torch.float64))
    for _ in range(32):
        z = torch.randn(n, n, dtype=torch.float64) @ x / n ** 0.5
        b = z / z.pow(2).mean().add(eps).sqrt()
        assert (b ** 2).mean() >= a and 2 * abs(c * (1 - c)) * abs(float((x * b).mean())) <= a / 4
        x = torch_ops.normalized_residual(x, b, torch.full_like(x, c), eps=eps)
        assert float((x ** 2).mean()) >= a


def test_solver_reads_the_normalized_residual_as_attained_only_where_derived():
    """W_down's forward scale is a divisor resting on the stream's unit RMS: attained, with the width-limit reading
    stated, where the residual ops derive their side conditions; "attained divisors" is stated where depth-tied
    weights leave no per-layer source."""
    def stated(**kw):
        graph = M.deep_transformer(stream="normalized", logit_scale=True, **kw)
        return {s.name: s.statement for s in derive_for(graph, ADAM, init_independent_of=("depth",)).stated}
    derived, tied = stated(), stated(tied_depth=True)
    assert "attained divisors" not in derived and "init stream/branch orthogonality" in derived
    assert "forward scales of W_down," in tied["attained divisors"]
    assert "init stream/branch orthogonality" not in tied
