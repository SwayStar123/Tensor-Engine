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
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from typing import Callable, NamedTuple
from unittest import mock

import pytest
import torch

from tensor_engine.objectives import CROSS_ENTROPY
from tests import bands
from tensor_engine import (ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive_for, parameterize, primitives,
                           roles, rules, torch_ops)
from tensor_engine.claims import (ADD_FORWARD, ATTEND_MEAN_PLUS_NOISE, CLAIMS, CONTRACT_SELF_DIAGONAL, L2_NORM_BACKWARD,
                                  L2_NORM_OUTPUT, GAIN_FORWARD, LERP_FORWARD, MUL_FORWARD, NORMALIZED_RESIDUAL_FORWARD,
                                  RMS_NORM_BACKWARD, RMS_NORM_OUTPUT, SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT,
                                  positivity)
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.assumptions import (ATTAINED_ACCUMULATED_UPDATE, ATTAINED_ALIGNMENT,
                                       ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, ATTAINED_STEP_ACTION,
                                       ATTAINED_TRAINING_GRADIENT_SUM, BOUNDED_CENTRED_SHARE, BOUNDED_RADIAL_SHARE,
                                       Beta, Structure)
from tensor_engine.claims import attainment
from tensor_engine.claims.core import Bounds
from tensor_engine.nondegeneracy import witnesses
from tensor_engine.onset import zero_at_init
from tensor_engine.parameterization import Status
from tensor_engine.provenance import grows, memoized
from tensor_engine.claims.positivity import (ATTAIN_KINDS, ATTAINS, ATTEND_NOISE_LOWER, CONTRACT_SELF_LOWER,
                                             L2_NORM_BACKWARD_LOWER_INIT, L2_NORM_OUTPUT_LOWER, LERP_LOWER,
                                             MUL_LOWER_GLU, NONCANCEL_CORRELATED, NORMALIZED_RESIDUAL_FORWARD_LOWER,
                                             OFFSET_LOWER,
                                             RMS_NORM_BACKWARD_LOWER_INIT, RMS_NORM_OUTPUT_LOWER,
                                             SOFTMAX_BACKWARD_LOWER_INIT, SOFTMAX_SPREAD_LOWER, attains)
from tensor_engine.claims.streammix import ATTAINS_ENTRIES as STREAMMIX_ATTAINS
from tensor_engine.defn.term import placement
from tensor_engine.graph import AVERAGED, Tensor, total_size
from tensor_engine import solve
from tensor_engine.solve import derive, resolve_assumptions
from tensor_engine.primitives.base import entry_ceiling, entry_tail
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_residual_graph
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.route import moe_block
from tests.cached import cache
from tests.test_transpose_bounds import TAIL
from tests.models_pretrained import pretrained, pretrained_deep, pretrained_mlp, pretrained_ngpt
from tests.models_coverage import self_masked_attention
from tests.test_soundness import _nonpositive as nonpositive_graph
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph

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
    g.loss(g.linear(o, vocab, "unembed"), CROSS_ENTROPY)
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
    # The skip reads the sum bound and the weighted end now uses GAIN_FORWARD's argument x.
    assert LERP_LOWER.terms == LERP_FORWARD.terms[:1] + GAIN_FORWARD.terms
    assert all(ATTAINS[key] == "lower: lerp_lower" for key in LERP_KEYS)
    assert LERP_LOWER.exponent(a=A, x=B, sigma=SIGMA) == rule[:2]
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


def _default_assumptions(graph, defaults):
    if graph not in defaults:
        defaults[graph] = resolve_assumptions(graph, SYM_ASSUMPTIONS[0])
    return defaults[graph]


def rule_keys(ops, defaults=None, copy: bool = False) -> dict:
    """Every (op kind, direction, source, term index, role) the rules return on these (op, graph) pairs, with an example op;
    the assumptions resolve on the op's graph (once per graph). A term through an unattained claim's unlisted key
    (upper_only: `attainment.Table`) needs only that factor's keys: its other factors decide nothing
    (`attainment.settled`). ``copy``: the backward calls under the ops' copy rules (`Symbolic.run`'s ``copy``) alone."""
    defaults = {} if defaults is None else defaults
    keys, resolved, symbolic, table = {}, {}, attainment.Symbolic(), attainment.attains_table()
    for op, graph in ops:
        if graph not in resolved:
            with memoized({}):
                resolved[graph] = [_default_assumptions(graph, defaults),
                                   *(resolve_assumptions(graph, a) for a in SYM_ASSUMPTIONS[1:])]
        assumptions = list(resolved[graph])
        if op.kind in ("linear", "mix"):
            over = rules.coherence_dims(op)
            every = Assumptions(init_coherent=((op.output, tuple(d.name for d in over)),) if over else ())
            assumptions.append(resolve_assumptions(graph, every))
            for d in (d for d in over if grows((d,))) if len(over) > 1 else ():   # coherent along all but a growing d
                part = Assumptions(init_coherent=((op.output, tuple(e.name for e in over if e is not d)),))
                assumptions.append(resolve_assumptions(graph, part))
        if op.kind == "delta_rule":     # the memory sum read coherent where scores and values meet
            assumptions.append(resolve_assumptions(graph, Assumptions(init_coherent=((op.output, (AVERAGED,)),))))
        calls = set()                                   # variants that collapse to one call run once
        variants, op_calls = _param_variants(op), _calls(op)
        for a in assumptions:
            for params in variants:
                for direction, channel, sign, present in op_calls:
                    p = params
                    if p is not None and direction == "delta" and channel not in ("shared", "deviation"):
                        # parameters are live in "shared" only, and per copy in "deviation" (`copies`)
                        p = rules.ParamScales(p.sigma, None, p.grown)
                    noisy = channel in rules.NOISE_CHANNELS
                    a_call = rules.noise_assumptions(a, rules.Channel(channel)) if noisy else a
                    call = (direction, channel, sign, present, a_call, p)
                    if call in calls or (copy and direction != "backward"):
                        continue
                    calls.add(call)
                    runs = ([symbolic.run(op, direction, channel, a_call, p, present, sign, copy=True) or []] if copy
                            else _deviation_variants(symbolic, op, direction, channel, a_call, p, present, sign))
                    for found in runs:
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


def _norm_readout(kind: str, gain: bool = True) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in")), d, "W"), kind, gain=gain, kind=kind)
    g.loss(g.linear(h, g.dim("out"), "Wout"))
    return g


GRAPHS = [lambda: M.mlp(2), lambda: M.mlp(3, "tanh", biases=False), lambda: M.mlp(2, zero_bias=False),
          lambda: M.transformer(scale_heads=True, qk_norm=True, glu=True),
          lambda: M.deep_transformer(), lambda: M.deep_transformer(stream="normalized", logit_scale=True),
          lambda: M.deep_transformer(biases=True, pos_embed=True, qk_norm=False, scale_heads=False),
          lambda: M.deep_transformer(modern=True, tied=True, positions=Mono.of(positions=1)),
          lambda: M.attention_block(), lambda: M.attention_block("scaled"), lambda: M.attention_block("norm", unit=True),
          lambda: _attention_graph(self_contract=True), M.hdit_graph, _structural,
          lambda: _norm_readout("l2"), lambda: _norm_readout("layer"), lambda: _norm_readout("layer", gain=False),
          # dropout: the noise source (per coordinate / per example) and its neighbours in a stack
          lambda: M.dropout_mlp(), lambda: M.dropout_mlp(per="example"), lambda: M.dropout_stack(1),
          lambda: M.dropout_attention(),
          # a depth-tied stack: its push reads the entries coherently (`Assumptions.depth_tied`)
          _tied_attnres,
          # positive-epsilon Sinkhorn mixing (the conformance cases use eps = 0)
          lambda: hyper_residual_graph(eps=1e-6)]


def _floor_bound_norm(kind: str, gain: bool = True) -> Graph:
    """A norm whose input enters through a fixed multiplier of base value 1e-4: its moment sits below its eps at the
    base build, so its rules read the floor-bound branch (`primitives.base.floor_bound`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", width=1, base_size=32), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono(), "small", base_factor=1e-4)
    g.loss(g.linear(g.norm(h, "norm", kind=kind, gain=gain, eps=1e-4), d_out, "W_out"))
    return g


GRAPHS += [partial(_floor_bound_norm, kind, gain) for kind in ("rms", "l2", "layer") for gain in (True, False)]
# every primitive's conformance graph (`Primitive.conformance_case`): a new primitive's terms are instrumented
GRAPHS.append(lambda: moe_block("sigmoid", normalize=False))     # unnormalised route weights
GRAPHS += [pretrained_mlp, pretrained_deep, pretrained_ngpt]                # frozen trained weights
GRAPHS.append(lambda: pretrained(score_bias_graph(), {"embed"}))          # a pretrained score bias
GRAPHS.append(nonpositive_graph)                                          # exp read on a nonpositive input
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


def _grouped_lookup() -> Graph:
    """A stack of lookup tables, one per member, read by a token input (`linear_lookup_rows`: a row's gradient share)."""
    g = Graph()
    experts = g.dim("experts", base_size=8)
    values = g.grouped(g.input("x", g.dim("vocab")), experts, g.dim("width", width=1), "W")
    g.loss(g.route(g.input("scores", experts, encoding="dense"), values, experts, g.dim("top", base_size=2), "routed"),
           CROSS_ENTROPY)
    return g


GRAPHS.append(_grouped_lookup)
def _three_part_concat() -> Graph:
    """A concat of three parts of different sizes: its inputs' roles are those of two (`RuleSet.exchangeable`)."""
    g = Graph()
    x = g.input("x", g.dim("in"))
    parts = [g.linear(x, g.dim(f"part{k}", width=min(k, 1)), f"W{k}") for k in range(3)]
    g.loss(g.linear(g.concat(parts, (g.dim("joined", width=1),), "cat"), g.dim("out"), "W_out"))
    return g


GRAPHS.append(_three_part_concat)
GRAPHS.append(self_masked_attention)            # a mask hiding a self-contraction's diagonal (keymask_hidden_diagonal)


def _coherent_sums() -> Graph:
    """Sums read coherent at init (`rulelang.coherent_split`): a feature sum of entries sharing a drawn scalar gain, and
    a contraction of two maps' outputs copied along the contracted dim."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    h = g.act(g.linear(x, n, "W"), "relu", name="h")
    g.loss(g.feature_reduce(g.gain(h, "a", ()), (n,), (), "s", "sum", (2,), False))
    q, k = (g.expand(g.linear(x, n, f"W_{m}"), (n, n), m, new=(1,)) for m in "qk")
    g.loss(g.contract(q, k, over=(n,), name="scores"), CROSS_ENTROPY)
    return g


GRAPHS.append(_coherent_sums)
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
    # parts placed alike (a positions concat binds every part with one placement)
    ("concat", "along", "positions"): {"dims": _Derived(lambda a: a["xs"][0].dims), "xs": _Derived(
        lambda a: [a["xs"][0], *(a["graph"].act(a["xs"][0], "sigmoid", f"part{i}") for i in range(1, len(a["xs"])))])},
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


def _as_tokens(g: Graph, x: Tensor) -> Tensor:
    """``x``, where it has a placement, as a (batch, 1, *dims) tensor: a graph-API norm reduces the trailing axes of the
    executed tensor, which a channel-first or multi-run layout does not keep as its feature dims."""
    if placement(x) is None:
        return x
    tokens = g.reshape(x, x.dims, x.name + "_divisor_tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 1, *x.dims), source_batch_axis=0)
    return tokens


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
        g.loss(g.linear(g.norm(_as_tokens(g, out), "divisor"), g.dim("divisor_out"), "W_divisor"), CROSS_ENTROPY)
        return out

    with _patched(builder, call):
        graph = make()
    read = {id(t) for op in graph.ops for t in op.inputs} | {id(t) for t in graph.loss_inputs}
    for t in replaced[0]:
        if id(t) not in read:
            graph.loss(t, CROSS_ENTROPY)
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


def _literal_members(prefix, builder, args) -> list[tuple[str, str, bool]]:
    """(configuration prefix, variant label, whether it is the as-built value) for each `Literal` member."""
    return [(prefix, f"{name}={v}", v == value) for name, value in args.items()
            for part in _annotation(builder, name) if typing.get_origin(part) is typing.Literal
            for v in typing.get_args(part)]


def _signature_configurations() -> tuple[dict, frozenset, list[tuple[str, str, bool]]]:
    """Graph makers by configuration name, builders no graph calls, and allowed literal members."""
    cases = primitives.conformance_cases()
    found, uncalled, literals = {}, set(), []
    for kind in sorted(primitives.PRIMITIVES):
        makers = ([cases[kind].graph] if kind in cases else []) + GRAPHS
        for builder in primitives.PRIMITIVES[kind].builders:
            prefix = f"{kind}.{builder}"
            make, args = next(((m, a) for m in makers if (a := _first_call(m, builder)) is not None), (None, None))
            if make is None:
                uncalled.add(prefix)
                continue
            found |= {f"{prefix}[{label}]": partial(_with_divisor, make, builder, overrides)
                      for label, overrides in _variants(builder, args).items()}
            literals.extend(_literal_members(prefix, builder, args))
    return found, frozenset(uncalled), literals


def _act_name(fn, before):
    return f"act-{fn}" + ("" if before is None else f"-after-{before}")


SIGNATURE_CONFIGURATIONS, UNCALLED_BUILDERS, LITERAL_MEMBERS = _signature_configurations()
CONFIGURATIONS = (
    SIGNATURE_CONFIGURATIONS
    | {_act_name(fn, before): partial(_act, fn, before) for fn in ACTIVATIONS for before in _act_inputs(fn)}
    | {f"delta_rule-beta{beta}-{decay}-shared{shared}-erase{erase}": partial(_delta_rule, beta, decay, shared, erase)
       for beta in (True, False) for decay in ("none", "bounded_channel", "bounded_head", "linear_channel")
       for shared in (False, True) for erase in (True, False)})
# configurations refused for a reason their builder or the derivation gives (not an attainment-table gap)
REFUSED = {
    "zero.zero[as built]": "identically zero at every step",          # a norm of an exact zero: an exact saddle
}
# a push of the stack onto itself doubles the stack's state every block: no init keeps it within its start
INFEASIBLE = {"depth_push.depth_push[entry is stack]": "summed over depth stay within the stream's scale at init"}


def test_every_builder_is_called_by_some_graph():
    """A builder no graph calls has no configuration: grouped_conv (its grouped weights are covered by grouped)."""
    assert UNCALLED_BUILDERS == {"grouped.grouped_conv"}


@pytest.mark.parametrize("prefix,label,as_built", LITERAL_MEMBERS)
def test_every_literal_member_of_a_builder_argument_has_a_configuration(prefix, label, as_built):
    """Each declared literal has a configuration, and each new variant builds with its companion arguments."""
    if as_built:
        assert f"{prefix}[as built]" in CONFIGURATIONS
    else:
        CONFIGURATIONS[f"{prefix}[{label}]"]()


@cache
def _activation_statements(name):
    return tuple(derive_for(CONFIGURATIONS[name](), ADAM).stated)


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
    """The activations whose attained forward or backward row pairs phi(z) with phi(-z) (`positivity.READINGS`) state
    the symmetric input reading on a shifted input (an offset breaks every sign flip); on a fresh random map's output,
    odd under its flip, only those proved for a Gaussian alone stay stated (`positivity.SYMMETRIC_READS`): relu6's (a
    Gaussian's fourth moment) and the backward pairings (relu's P(z > 0) = 1/2 needs no atom at 0)."""
    from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT
    readings = {key for key, premises in positivity.READINGS.items() if SYMMETRIC_ACT_INPUT in premises}
    paired = {key[4].split(":")[0] for key in readings}
    assert paired == {"gelu", "gelu_tanh", "silu", "relu6", "hardswish", "hardsigmoid", "relu"}
    backward = {key[4].split(":")[0] for key in readings if key[1] == "backward"}
    assert backward == {"relu", "silu", "gelu"}
    assert positivity.SYMMETRIC_READS == {key for key in readings if key[1] == "forward" and key[4].split(":")[0]
                                          != "relu6"}
    assert all((SYMMETRIC_ACT_INPUT in _activation_statements(_act_name(fn, before))) == (fn in {"relu6", *backward})
               for before in _act_inputs(fn))
    if fn in paired:
        shifted = _divided(lambda g, h: g.act(g.offset(h, "shift", value=1.0), fn, "act"))
        assert SYMMETRIC_ACT_INPUT in derive_for(shifted, ADAM).stated


def test_the_core_reads_every_premise_of_an_attained_entry(monkeypatch):
    """`attainment.readings_lean` gives the verified core an entry resting on several premises (`positivity.READINGS`)
    as one row listing them all, so `Cert.lean`'s `attainedAt` needs every premise stated."""
    from tensor_engine.assumptions import GAUSSIAN_ACT_INPUT, SYMMETRIC_ACT_INPUT
    monkeypatch.setitem(positivity.READINGS, ("act", "forward", "act_bounded_forward", 0, "gelu: x0"),
                        (SYMMETRIC_ACT_INPUT, GAUSSIAN_ACT_INPUT))
    head = '⟨"act", "forward", "act_bounded_forward", "gelu", 0, "x0", "", ["0"], true, '
    lines = attainment.readings_lean().split("\n")
    rows = [line.strip()[len(head):] for line in lines if line.strip().startswith(head)]
    assert rows == [f'[], ["{SYMMETRIC_ACT_INPUT.name}", "{GAUSSIAN_ACT_INPUT.name}"]⟩,']   # no structural gate, then premises


BASE_GRAPHS = list(GRAPHS)     # without the configurations (`test_generality_audit_lean` derives each once)
GRAPHS += [make for name, make in CONFIGURATIONS.items() if name not in {*REFUSED, *INFEASIBLE}]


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
    flags, sizes, attributes and the inputs' entry laws and ceilings (`act.input_regime`). Ops with equal signatures return the
    same keys (checked on the whole GRAPHS set: `rule_keys` of every op and of one op per signature give equal dicts),
    so the fixture runs one of each."""
    p = op.param
    return (op.kind, len(op.inputs), tuple(min(i for i, y in enumerate(op.inputs) if y is x) for x in op.inputs),
            None if p is None else (p.zero_init, p.trainable, repr(p.pretrained), p.is_matrix, bool(p.group_dims)),
            str(op.output.size), tuple(str(x.size) for x in op.inputs), repr(sorted(op.attrs.items())),
            tuple(None if (tail := entry_tail(x)) is None else tail.law for x in op.inputs),
            tuple(map(entry_ceiling, op.inputs)))


def op_key(op, graph, defaults) -> tuple:
    """What decides an op's rule keys: its signature and what the graph's resolved assumptions hold for the op's
    tensors and parameter (`Assumptions.held_for`: e.g. a depth-tied read's `init_coherent` changes its rule's terms)."""
    a = _default_assumptions(graph, defaults)
    names = (op.output.name, *(t.name for t in op.inputs), *((op.param.name,) if op.param else ()))
    return op_signature(op), tuple(a.held_for(name) for name in names)


def distinct_ops(ops, defaults) -> list:
    """The first (op, graph) pair of each `op_key`, in order."""
    first = {}
    for op, graph in ops:
        first.setdefault(op_key(op, graph, defaults), (op, graph))
    return list(first.values())


@pytest.fixture(scope="module")
def returned():
    defaults = {}
    ops = ((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops)
    return rule_keys(distinct_ops(ops, defaults), defaults)


@pytest.fixture(scope="module")
def copy_returned():
    defaults = {}
    ops = ((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops)
    return rule_keys(distinct_ops(ops, defaults), defaults, copy=True)


def test_every_upper_claim_term_a_copy_rule_reads_has_an_entry(copy_returned):
    """A copy rule (`Primitive.copy_backward`) reading an UPPER claim's term has an ATTAINS entry for it at its op kind
    (`Unattained.upper` raises without one); its roles may be the copy rule's own (centered parts)."""
    table = attainment.attains_table()
    listed = {key[:4] for key in table}
    missing = sorted({k[:4] for k in copy_returned if k[2] != "passthrough"
                      and CLAIMS[k[2]].bounds is Bounds.UPPER and k[:4] not in listed})
    assert not missing, f"UPPER claim terms a copy rule reads without an ATTAINS entry: {missing}"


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


def test_attains_has_no_stale_entries(returned, copy_returned):
    stale = sorted(k for k in ATTAINS if k not in returned and k not in copy_returned)
    assert not stale, f"ATTAINS entries no rule returns: {stale}"


def test_concat_slice_terms_are_attributed_to_their_own_input(returned):
    """Input i's gradient is g or g + x_i - x_j, its role numbering i as 0 (concat's inputs are exchangeable): the
    recorded maxes of two inputs never lend each other their terms (`Mono.max` results are cached, shared objects:
    attribution must not go by their identity)."""
    own = {"in0: g", "in0: g+x0-x1"}      # roles list the symbols in name order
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
                ("shortconv", "param_activation", "passthrough", 0, "x0")]:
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


@pytest.mark.parametrize("key", sorted(ATTAINS.keys() | STREAMMIX_ATTAINS.keys()), ids=lambda k: "/".join(map(str, k)))
def test_attains_entry_is_well_formed(key, stated_by_kind):
    kind, direction, source, term, role = key
    assert direction in DIRECTIONS and role
    if key in STREAMMIX_ATTAINS:     # merged into the registry, a `positivity.Typed` row resolved there
        value = STREAMMIX_ATTAINS[key]
        typed = isinstance(value, positivity.Typed)
        assert ATTAINS[key] == (f"conditional: {source} given {value.premise.name}" if typed else value)
    if source == "passthrough":
        assert term == 0
    else:
        assert source in CLAIMS, f"unknown source claim {source}"
        claim = CLAIMS[source]
        if claim.terms or key in STREAMMIX_ATTAINS:
            assert 0 <= term < len(claim.terms), f"{source} has no term {term}"
        else:       # a constant read of a claim with no terms names the claim whole, at 0 (`Symbolic.value`)
            assert term == 0 and claim.constants, f"{source} has no terms and no constants"
    how, detail = attains(*key)
    assert how in ATTAIN_KINDS
    if how == "exact":       # exact, or exact given an assumption the entry's primitive states
        given = set(detail[len("given "):].split("; ")) if detail.startswith("given ") else None
        assert detail == "" or (given is not None and given <= stated_by_kind.get(kind, set())), detail
    elif how in ("lower", "conditional"):   # conditional: "<claim> given <premises the entry's primitive states>"
        detail, _, given = detail.partition(" given ")
        assert (how == "conditional") == bool(given), detail
        premises = stated_by_kind.get(kind, set()) | {reading.name for reading in positivity.READINGS.get(key, ())}
        assert set(filter(None, given.split("; "))) <= premises, given
        assert detail in CLAIMS, f"lower bound by unknown claim {detail}"
        lower = CLAIMS[detail]
        # the lower-bound claim reads exactly this term: either it is a positivity claim sharing the term, or the
        # upper claim itself also states the lower bound (gain_forward, concat_forward, act_bounded_forward, ...)
        if source in CLAIMS and detail != source:
            assert term < len(CLAIMS[source].terms), f"a lower bound of {source}, which has no term {term}"
            if lower.terms:
                program = primitives.PRIMITIVES[kind].rule_set
                _check_lower_term(program, direction, source, term, lower)
    else:
        assert len(detail) > 10, f"upper_only needs a reason: {key}"
        assert "part ii" not in detail


def _check_lower_term(program, direction, source, term, lower):
    """Compare coefficients in the lower claim's coordinates, substituting nested claim arguments."""
    from tensor_engine import claims, rulelang as r

    def substitute(reading, args):
        from itertools import product
        parts = []
        for name, coefficient in reading:
            nested = args.get(name)
            if isinstance(nested, r.Claim):
                paths = [path for t in getattr(claims, nested.name).terms
                         for path in substitute(t, dict(nested.args))]
                parts.append([tuple((k, coefficient * v) for k, v in path) for path in paths])
            else:
                parts.append([((name, coefficient),)])
        return [sum(choice, ()) for choice in product(*parts)]

    reading = CLAIMS[source].terms[term]
    if reading in lower.terms:
        return
    roots = dict(program.roots())[direction]
    calls = [node for root in roots for node in r.walk(root) if isinstance(node, r.Claim)
             and getattr(claims, node.name) is CLAIMS[source] and set(dict(reading)) <= dict(node.args).keys()]
    assert calls and all(set(substitute(reading, dict(node.args))) <= set(lower.terms) for node in calls), source


def test_nested_lower_reading_checks_the_substituted_coefficient():
    from dataclasses import replace
    from tensor_engine import rulelang as r
    from tensor_engine.claims import ADD_BOUND
    program = primitives.PRIMITIVES["lerp"].rule_set
    _check_lower_term(program, "forward", ADD_BOUND.name, 1, LERP_LOWER)
    wrong = replace(program, forward=r.present("ADD_BOUND", b=r.Input(1)))
    with pytest.raises(AssertionError):
        _check_lower_term(wrong, "forward", ADD_BOUND.name, 1, LERP_LOWER)


def test_attains_counts_match_the_named_statuses():
    expected = Counter(value.partition(":")[0].strip() for value in ATTAINS.values())
    assert set(expected) == set(ATTAIN_KINDS)
    assert positivity.attains_counts() == expected


def test_known_cancellation_cases_are_upper_only():
    """The cancellation / degenerate cases of the plan are recorded honestly."""
    for key in [("lerp", "forward", "gain_forward", 0, "sigma+x0"),
                ("lerp", "delta", "passthrough", 0, "dx0"), ("lerp", "delta", "gain_delta", 0, "dx1+sigma"),
                ("lerp", "backward", "gain_backward", 0, "in0: g+sigma"),
                ("lerp", "backward", "gain_backward", 0, "in1: g+sigma"), ("lerp", "backward", "passthrough", 0, "in0: g"),
                ("softmax", "delta", "softmax_derivative", 0, "dx0"),
                ("residual", "delta", "equicorrelated_sum", 0, "dx1+factor+gain")]:
        assert attains(*key)[0] == "upper_only", key
    tie = ("add", "delta", "add_bound", 0, "dx0")
    # Separation permits negative correlation bounded away from -1; noncancel_sum needs nonnegative pairs.
    assert attains(*tie) == ("conditional", f"noncancel_correlated given {positivity.SUM_SEPARATION.name}")
    assert attains("act", "forward", "act_bounded_forward", 0, "tanh: x0") == ("lower", "act_tanh_lower")
    assert attains("act", "forward", "act_bounded_forward", 0, "silu: x0") == ("lower", "act_silu_lower")
    for fn in ("relu", "tanh", "sigmoid", "silu"):
        assert attains("act", "backward", "act_backward", 0, f"{fn}: in0: g") == ("lower", "act_backward_lower")
    # exact GELU (Lean computes erf; Proofs/Gelu): attained at every input scale, forward and backward
    assert attains("act", "forward", "act_bounded_forward", 0, "gelu: x0") == ("lower", "act_gelu_lower")
    assert attains("act", "backward", "act_backward", 0, "gelu: in0: g") == ("lower", "act_gelu_backward_lower")
    # softmax backward: the e^(-4M) bound needs the spread and a noncancelling cotangent, which trained attention need
    # not keep (P49): attained only under the stated premise
    assert attains("softmax", "backward", "softmax_derivative", 0, "in0: g") == (
        "conditional", "softmax_derivative given spread attention beyond the sample")
    # norm backward: the at-init lower claims need an uncorrelated cotangent, which no graph check establishes (a
    # gradient built from the norm's own output keeps a Theta(1) radial share): attained only under the stated share
    assert attains("norm", "backward", "rms_norm_backward", 0, "in0: g-x0") == (
        "conditional", "rms_norm_backward given bounded radial share")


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
    draws = 1_000_000
    y = torch.randn(draws, 10, dtype=torch.float64) @ a
    kappa = (y ** 4).mean() / (y ** 2).mean() ** 2
    # y is Gaussian: the sample kurtosis of n draws has asymptotic variance 96 / n
    assert abs(float(kappa) - float(positivity.GAUSSIAN_LAYER_KURTOSIS.value("kurtosis"))) < bands.gaussian_mean(
        draws, math.sqrt(96))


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
    init = attainment.InitStructure(g, *zero_at_init(g, zero), Assumptions())
    return {op.output.name: init.met(op) for op in g.ops if op.kind == "residual"}


TYPED_ROWS = {      # an upper_only row of an EXACT or LOWER claim: the premise its attainment rests on
    ("linear", "delta", "independent_update_action", 0, "factor+gain+mu+x0"): "attained step action",
    ("linear", "forward", "linear_zero_init_grown", 0, "factor+gain+grown+x0"): "attained accumulated update",
    ("linear", "backward", "sign_update_coherence", 1, "in0: factor+g+gain+grown"):
        "attained grown action on a new vector",
    ("attend", "delta", "equicorrelated_sum", 0, "dx0+dx1+gain"): "attained alignment",
    ("bias", "param_activation", "broadcast_backward_sum", 0, "1"): "attained training-scale gradient sum",
    # a depth read's query roles as their linear analogues: the step on the state, the grown query, either on a change
    ("depth_read", "delta", "independent_update_action", 0, "gain+mu+x0"): "attained step action",
    ("depth_read", "delta", "independent_update_action", 0, "gain+grown+x0"): "attained accumulated update",
    ("depth_read", "delta", "independent_update_action", 0, "dx0+gain+mu"): "attained grown action on a new vector",
    ("delta_rule", "backward", "delta_rule_backward_query", 0, "in_q: g+gain+x_beta+x_k+x_v"): "attained memory sum",
}


@pytest.mark.parametrize("key", TYPED_ROWS, ids=lambda k: "/".join(map(str, k)))
def test_an_exact_claims_upper_only_row_is_conditional_on_its_premise(key):
    """The engine reads these rows attained although their reading is an upper bound: each rests on a named premise
    READINGS charges, not on an untyped read."""
    how, detail = attains(*key)
    assert how == "conditional" and detail == f"{key[2]} given {TYPED_ROWS[key]}"
    assert {reading.name for reading in positivity.READINGS[key]} == {TYPED_ROWS[key]}
    assert positivity.TYPED[key][0].name == TYPED_ROWS[key]


# rows whose reason adds a clause no premise covers: a flat update's rank, a depth read query's step whose linear
# analogue is conditional, a hyper mixing's change bounded by the stream's beside its ties
FURTHER_CLAUSE = {
    ("linear", "delta", "flat_update_action", 0, "emit prop_grown: dx0+factor+gain+grown"): "rank(G)",
    ("depth_read", "delta", "flat_update_action", 0, "gain+mu+x0"):
        "its linear analogue is conditional: flat_update_action given",
    ("depth_read", "delta", "sign_update_coherence", 0, "gain+mu+x0"):
        "its linear analogue is conditional: sign_update_coherence given",
    ("hyper_residual", "delta", "fixed_sum_annihilation", 0, "dx1+gain+gain+x0"): "bounded by the stream",
}


@pytest.mark.parametrize("key", FURTHER_CLAUSE, ids=lambda k: "/".join(map(str, k)))
def test_a_row_with_a_further_clause_stays_upper_only(key):
    """A premise covers its own clause only: a row whose reason adds another (a flat update's rank, a bound by the
    stream beside a tie) is not typed, though its siblings without that clause are."""
    how, detail = attains(*key)
    assert how == "upper_only" and FURTHER_CLAUSE[key] in detail, detail
    assert key not in positivity.TYPED and key not in positivity.READINGS


def test_a_term_has_one_status_on_every_channel():
    """A term routed to another change channel (``emit <channel>: <role>``) is the term of ``<role>``: its rows
    share one status and one premise."""
    status: dict[tuple, set] = {}
    for key, value in ATTAINS.items():
        base = (*key[:4], key[4].split(": ", 1)[1] if key[4].startswith("emit ") else key[4])
        status.setdefault(base, set()).add(value.partition(":")[0] + str(positivity.READINGS.get(key, ())))
    assert not {base: found for base, found in status.items() if len(found) > 1}


def _given(premise) -> set:
    """The claims rows conditional on ``premise`` make conditional (a tie row's is `noncancel_sum`)."""
    return {value.split()[1] for value in ATTAINS.values() if value.startswith("conditional: ")
            and premise.name in value.partition(" given ")[2].split("; ")}


TYPED_PREMISES = sorted({premise for premise, _ in positivity.TYPED.values()}, key=lambda p: p.name)


@pytest.mark.parametrize("premise", TYPED_PREMISES, ids=lambda p: p.name)
def test_a_typed_premise_links_exactly_the_claims_it_conditions(premise):
    """A typed premise makes the claims of its rows conditional (`Claim.rests`, which `tools/formalization_map.py`
    credits): exactly those claims rest on it, at exactly its rows' op kinds (`Stated.kinds`)."""
    assert {name for name, claim in CLAIMS.items() if premise in claim.rests} == _given(premise)
    assert set(premise.kinds) == {key[0] for key, (typed, _) in positivity.TYPED.items() if typed == premise}


def test_every_typed_row_is_resolved_and_charges_its_own_premise():
    """`type_upper_only` resolves every `positivity.Typed` row: none is left, and each typed row's READINGS holds the
    premise its definition names."""
    assert not [key for key, value in ATTAINS.items() if isinstance(value, positivity.Typed)]
    for key, (premise, _) in positivity.TYPED.items():
        assert premise in positivity.READINGS[key], key


def _charged(graph, assumptions=Assumptions()) -> set[str]:
    init = attainment.InitStructure(graph, *zero_at_init(graph, set()), assumptions)
    return {reading.name for reading in init.charged()}


def test_graphs_charge_the_typed_premises_of_their_ops():
    """A typed premise is stated where an op of its rows' kind is: every dense layer's grown-part premises; the MLP's
    bias broadcast its training-scale gradient sum, attention's changed sums their alignment (and neither the other)."""
    mlp, transformer = _charged(M.mlp()), _charged(M.transformer())
    grown = {ATTAINED_ACCUMULATED_UPDATE.name, ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR.name}
    assert grown <= mlp and grown <= transformer
    assert ATTAINED_TRAINING_GRADIENT_SUM.name in mlp - transformer
    assert ATTAINED_ALIGNMENT.name in transformer - mlp


@pytest.mark.parametrize("structure", [*Structure, Beta("1/2")], ids=str)
def test_the_step_action_is_charged_where_the_change_rule_reads_it(structure):
    """`ATTAINED_STEP_ACTION` is stated exactly where a dense layer's change rule reads a claim it types
    (`InitStructure.delta_claims`): `independent_update_action`, or a fractional update's `equicorrelated_sum`."""
    graph = M.mlp()
    init = attainment.InitStructure(graph, *zero_at_init(graph, set()), Assumptions(update_alignment=structure))
    typed = {key[2] for key, (premise, _) in positivity.TYPED.items() if premise is ATTAINED_STEP_ACTION}
    read = typed & {claim for o in graph.ops if o.kind == "linear" for claim in init.delta_claims(o) or ()}
    assert bool(read) == (structure in (Structure.INDEPENDENT, Beta("1/2"))), read
    assert (ATTAINED_STEP_ACTION.name in {reading.name for reading in init.charged()}) == bool(read)


LERP_KEYS = (("lerp", "forward", "add_bound", 0, "x0"), ("lerp", "forward", "add_bound", 1, "sigma+x1"),
             ("lerp", "forward", "gain_forward", 0, "sigma+x1"))


def _lerp_reads(ends, frozen=None):
    """How each lerp_lower row reads at the lerp of ``ends(g, x, n)`` (a builder of the two end tensors from the graph,
    x and the dim), the parameter ``frozen`` pretrained."""
    g = Graph()
    n = g.dim("hidden", width=1)
    a, b = ends(g, g.input("x", n), n)
    g.lerp(a, b, "y", "w")
    if frozen:
        g.freeze(frozen, pretrained=True)
    op = next(o for o in g.ops if o.kind == "lerp")
    init = attainment.InitStructure(g, *zero_at_init(g, set()), Assumptions())
    return {key: attainment.gated(key, attains(*key), lambda: init.met(op))[0] for key in LERP_KEYS}


def test_lerp_lower_needs_orthogonal_ends():
    """`lerp_lower` reads orthogonal ends (E[XY] = 0): lerp(x, x) has equal ends, lerp(x, x + W x) a shared x, and
    neither is attained; lerp(x, W x) is odd in the fresh W, so its ends are orthogonal (also outside a repeated
    block), but not for a pretrained W (its flip is no symmetry of its law); the HDiT skip's two paths stay attained."""
    assert set(positivity.STRUCTURAL[LERP_KEYS[0]]) == {"orthogonal ends"}
    equal = _lerp_reads(lambda g, x, n: (x, x))
    shared = _lerp_reads(lambda g, x, n: (x, g.add(x, g.linear(x, n, "W"), "xw")))
    odd = _lerp_reads(lambda g, x, n: (x, g.linear(x, n, "W")))
    pretrained = _lerp_reads(lambda g, x, n: (x, g.linear(x, n, "W")), frozen="W")
    assert set(equal.values()) == set(shared.values()) == set(pretrained.values()) == {"upper_only"}
    assert set(odd.values()) == {"lower"}
    hourglass = M.hdit_graph()
    init = attainment.InitStructure(hourglass, *zero_at_init(hourglass, set()), Assumptions())
    skip = next(op for op in hourglass.ops if op.kind == "lerp")
    assert {attainment.gated(key, attains(*key), lambda: init.met(skip))[0] for key in LERP_KEYS} == {"lower"}


@pytest.mark.parametrize("tied", [False, True])
def test_a_depth_tied_weight_gives_a_repeated_lerp_no_orthogonal_ends(tied):
    """lerp(h, W h) in a repeated block is odd in this layer's W, so its ends are orthogonal at every layer; tied
    across depth, W also built the stream h, so its flip witnesses nothing (as for `_orthogonal_inputs`)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    y = g.lerp(h, g.linear(h, d, "W"), "y", "w")
    g.loss(g.linear(g.residual(h, y, "res1"), vocab, "unembed"))
    if tied:
        g.tie_depth("W")
    op = y.producer
    init = attainment.InitStructure(g, *zero_at_init(g, set()), Assumptions())
    assert ("W" in init.flip_sources(op)) is not tied
    reads = {attainment.gated(key, attains(*key), lambda: init.met(op))[0] for key in LERP_KEYS}
    assert reads == {"upper_only" if tied else "lower"}


def test_normalized_residual_lower_matches_the_rule():
    op = next(op for op in M.deep_transformer(stream="normalized").ops if op.kind == "residual")
    assert NORMALIZED_RESIDUAL_FORWARD_LOWER.exponent() == rules.forward(op, [X, X], rules.ParamScales(SIGMA, None),
                                                                         _Ctx())
    assert set(positivity.STRUCTURAL[NORMALIZED_KEY]) == ALL_MET


@pytest.mark.parametrize("case", ["members", "fixed members", "grouped", "one member", "untraced", "shrinking",
                                  "mixed"])
def test_a_feature_softmax_derivative_is_conditional_only_where_its_op_states_its_spread(case):
    """The block softmax's derivative rows rest on `SPREAD_MEMBERS_DERIVATIVE` where the op states its spread over
    members known to be several (growing, or a fixed count above one) and read upper only, charging nothing, where it
    does not state it (a grouped softmax over a position axis) or has one member (weight 1, J = 0), an untraced fixed
    count, or members shrinking along some axis (toward one member there)."""
    g = Graph()
    if case == "grouped":
        x = g.input("x", g.dim("feature"), encoding="dense")
        x.layout = ("batch", Mono(), x.dims[0])
        p = g.group_softmax(x, 1, (0, 2, 0, 1, 2, 2), "p")
    else:
        members = g.dim("members", **{"members": {"experts": 1}, "fixed members": {"base_size": 4},
                                      "one member": {"base_size": 1}, "untraced": {},
                                      "shrinking": {"experts": -1, "base_size": 8},
                                      "mixed": {"width": 1, "experts": -1}}[case])
        p = g.feature_softmax(g.input("x", members, encoding="dense"), members, "p")
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
    spread = case in ("members", "fixed members")
    for key in positivity.SPREAD_FEATURE_READINGS:
        how, detail = positivity.ATTAINS[key].split(": ", 1)
        read = attainment.gated(key, (how, detail), lambda: init.met(p.producer))[0]
        assert read == ("conditional" if spread else "upper_only"), (key, read)
    assert (positivity.SPREAD_MEMBERS_DERIVATIVE in init.charged()) is spread


@pytest.mark.parametrize("members, spread", [({"experts": 1}, True), ({"base_size": 1}, False)])
def test_the_spread_premises_are_exported_on_the_rules_reading_the_softmax_rows(members, spread):
    """The weight bound (`SPREAD_MEMBERS`, on every row of the softmax) is in `Rule.assumes` of every rule reading
    them, the router readout W_out's included (its gradient reads the weights' forward); the derivative premise, charged
    over several members, in those reading its change or backward rows: W_logits's, the embedding's, and W_out's (its
    training-scale gradient reads the weights' change). Over one member the rows are flat (the core's singleton cut,
    `rows.flat_at`; exactly zero as torch executes it too): what is upstream is unstepped on no premise, and W_out
    reads the weight bound alone."""
    g = Graph()
    n = g.dim("members", **members)
    x = g.norm(g.linear(g.input("tokens", g.dim("vocab")), g.dim("source", width=1), "embed"), "ln")
    g.loss(g.linear(g.feature_softmax(g.linear(x, n, "W_logits"), n, "p"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    found = parameterize(derive_for(g, ADAM), ADAM)
    for name in ("W_logits", "embed"):
        assert (positivity.SPREAD_MEMBERS in found[name].assumes) is spread, name
        assert (positivity.SPREAD_MEMBERS_DERIVATIVE in found[name].assumes) is spread, name
        assert (found[name].status is Status.UNSTEPPED) is not spread, name
        assert (not found[name].assumes) is not spread, name
    assert positivity.SPREAD_MEMBERS in found["W_out"].assumes
    assert (positivity.SPREAD_MEMBERS_DERIVATIVE in found["W_out"].assumes) is spread


ZERO_BRANCHES = {"W_a": "zero", "W_b": "zero"}
ENTRY_POINTS = {"derive_for": lambda g, init: derive_for(g, ADAM, init=init),
                "derive": lambda g, init: derive(g, init=init)}


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_the_readout_of_summed_zero_init_branches_rests_on_their_noncancellation(entry):
    """Two zero-init branches summed: the sum's change charges `SUM_SEPARATION`, and the readout W_out's
    rows read that change (its input's), so its rule carries the premise as the branches' do, through either entry
    point."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "ln")
    g.loss(g.linear(g.add(g.linear(h, d, "W_a"), g.linear(h, d, "W_b"), "sum"), g.dim("classes"), "W_out"),
           CROSS_ENTROPY)
    found = parameterize(ENTRY_POINTS[entry](g, ZERO_BRANCHES), ADAM)
    for name in ("W_a", "W_b", "W_out"):
        assert positivity.SUM_SEPARATION in found[name].assumes, name  # signed changes may anticorrelate


@pytest.mark.parametrize("reused", [False, True])
def test_an_ops_readings_are_exported_upstream_unless_discharged_at_the_use(reused):
    """A linear's `VANISHING_Z_DOT` / `RANDOM_FORWARD_INDEPENDENCE` are discharged at a use whose weight is an
    independent draw (`measurable.independent_of_weight`): no rule carries them. Reusing that weight on its own output
    leaves them stated, on every rule reading the second use's rows, the embedding upstream of it included."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE, VANISHING_Z_DOT
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.norm(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "ln"), d, "W")
    h = g.linear(h, d, "W2", **({"shared": "W"} if reused else {}))
    g.loss(g.linear(h, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    found = parameterize(derive_for(g, ADAM), ADAM)
    for name in ("embed", "W", "W_out"):
        for premise in (VANISHING_Z_DOT, RANDOM_FORWARD_INDEPENDENCE):
            assert (premise in found[name].assumes) is reused, (name, premise.name)


def test_a_parameterless_ops_premise_reaches_every_rule_reading_its_rows():
    """A gated product W_a(h) * W_b(h): the mul has no parameter, yet its change-moment premise
    (`PRODUCT_CHANGE_MOMENTS`) is on both factors' rules, the readout's and the embedding's; not on an independent
    loss branch's."""
    from tensor_engine.assumptions import PRODUCT_CHANGE_MOMENTS
    g = Graph()
    d, vocab, classes = g.dim("d", width=1), g.dim("vocab"), g.dim("classes")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    g.loss(g.linear(g.mul(g.linear(h, d, "W_a"), g.linear(h, d, "W_b"), "gated"), classes, "W_out"), CROSS_ENTROPY)
    g.loss(g.linear(g.input("side", vocab), classes, "independent"), CROSS_ENTROPY)
    found = parameterize(derive_for(g, ADAM), ADAM)
    for name in ("embed", "W_a", "W_b", "W_out"):
        assert PRODUCT_CHANGE_MOMENTS in found[name].assumes, name
    assert PRODUCT_CHANGE_MOMENTS not in found["independent"].assumes


@pytest.mark.parametrize("optimizer", ["sgd", "muon"])
def test_a_grouped_update_rests_on_its_linear_twins_own_update_premises(optimizer):
    """A grouped (expert) map's own update reads its linear twin's conditional row (`positivity.OWN_UPDATE_READINGS`),
    so a graph of grouped maps only states that row's premises: SGD's alignment, Muon's row-space share, and the
    change terms' noncancellation."""
    from tensor_engine import MUON
    from tensor_engine.assumptions import NONCANCELLING_CHANGE_TERMS, ROW_SPACE_SHARE, UPDATE_INPUT_ALIGNMENT
    from tensor_engine.objectives import MSE
    optimizer, premise = {"sgd": (SGD, UPDATE_INPUT_ALIGNMENT), "muon": (MUON, ROW_SPACE_SHARE)}[optimizer]
    g = Graph()
    d, experts, ff = g.dim("d", width=1), g.dim("experts", base_size=4), g.dim("ff", width=1)
    h = g.act(g.grouped(g.input("x", d, encoding="dense"), experts, ff, "up"), "relu", "h")
    g.loss(g.grouped(h, experts, g.dim("out", base_size=8), "down"), MSE)
    assert {premise, NONCANCELLING_CHANGE_TERMS} <= set(derive_for(g, optimizer).stated)


def test_a_parameters_own_gradient_reading_reaches_the_rules_upstream_of_it():
    """On the grid's deep transformer under Adam, each gradient-sized parameter's own gradient reading's regimes
    (`provenance.own_reading`) are on every stepped rule upstream of it: those rules read its change row, which reads
    its gradient (`rests_on`)."""
    from tensor_engine import provenance
    from tensor_engine.solve import upstream_params
    from tests.derivation_grid import GRAPHS
    g = GRAPHS["deep"]()
    d = derive_for(g, ADAM)
    found = parameterize(d, ADAM)
    checked = 0
    for op in g.ops:
        if op.param is None or op.param.name not in d.gradient_sized:
            continue
        for name in upstream_params(list(op.inputs)) & found.keys():
            if g.params[name].trainable and (regimes := provenance.own_reading(op, d.assumptions)[1]):
                assert set(regimes) <= set(found[name].assumes), (op.param.name, name)
                checked += 1
    assert checked, "no gradient-sized parameter with an own reading upstream of a stepped rule"


@pytest.mark.parametrize("entry", ["derive_for", "derive"])      # derive given the optimizer: its eps sized
def test_a_premise_under_an_upstream_gradient_reaches_the_rules_its_step_feeds(entry):
    """On the grid's plain attention under Adam, the scores' contraction charges `CONTRACT_GRADIENT_INDEPENDENCE` on
    its backward rows only; W_v's rule reads it through the steps upstream of the scores, sized from their gradients
    (eps, the `gradient_sized` edge of `rests_on`): without those edges it does not."""
    from tensor_engine.assumptions import CONTRACT_GRADIENT_INDEPENDENCE
    from tests.derivation_grid import GRAPHS
    g = GRAPHS["attn_plain"]()
    d = derive_for(g, ADAM) if entry == "derive_for" else derive(g, optimizer=ADAM)
    assert CONTRACT_GRADIENT_INDEPENDENCE in parameterize(d, ADAM)["W_v"].assumes
    (scores,) = [op for op in d.graph.ops if op.kind == "contract"]
    gradient_sized = set(d.graph.params) - solve.upstream_params(list(scores.inputs))
    structure = solve._init_structure(d.graph, {name for name, s in d.scales.items() if s.sigma is None},
                                           d.assumptions)
    assert CONTRACT_GRADIENT_INDEPENDENCE not in solve._premises_by_rule(d, structure, gradient_sized)["W_v"]


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_summed_zero_init_branches_read_by_the_loss_rest_on_their_noncancellation(entry):
    """The sum read by the loss itself (no op consumes it): the branches' rules read its change row, so carry the
    premise its change charges."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "ln")
    g.loss(g.add(g.linear(h, d, "W_a"), g.linear(h, d, "W_b"), "sum"), CROSS_ENTROPY)
    found = parameterize(ENTRY_POINTS[entry](g, ZERO_BRANCHES), ADAM)
    for name in ("W_a", "W_b"):
        assert positivity.SUM_SEPARATION in found[name].assumes, name  # signed changes may anticorrelate


def test_a_nested_pretraining_solve_exports_under_its_own_zero_set():
    """A tied W(h + W(h)) feeding a pretrained head, W zero-init outside: the head's pretraining solve draws W at
    random (the outer init is not its), so its export states W's `RANDOM_FORWARD_INDEPENDENCE` (the reused weight
    leaves it undischarged) and decides its records as the same graph derived on its own does."""
    from tensor_engine.assumptions import RANDOM_FORWARD_INDEPENDENCE

    def graph(pretrained):
        g = Graph()
        d = g.dim("d", width=1)
        h = g.norm(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "ln")
        z = g.add(h, g.linear(h, d, "W"), "z")
        g.loss(g.linear(g.linear(z, d, "W2", shared="W"), g.dim("classes"), "head"), CROSS_ENTROPY)
        if pretrained:
            g.freeze("head", pretrained=True)
        return g
    exported = []
    export = solve._export_premises
    with mock.patch.object(solve, "_export_premises", lambda d, sized: (export(d, sized), exported.append(d))):
        derive(graph(True), init={"W": "zero"})
    nested = [d for d in exported if d.graph.params["head"].trainable]
    alone = derive(graph(False))
    assert len(nested) == 1 and RANDOM_FORWARD_INDEPENDENCE in alone.param_stated["W"]
    assert nested[0].param_stated["W"] == alone.param_stated["W"] and nested[0].decided == alone.decided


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


@pytest.mark.parametrize("base_factor, renormalised", [(1.0, True), (1e-4, False)])
def test_a_floor_bound_branch_norm_gives_no_renormalised_input(base_factor, renormalised):
    """A branch norm(s W tokens) at eps 1e-6: at s = 1e-4 its input moment 1e-8 sits below eps (`floor_bound`), so its
    output ms is m / eps with no lower bound by construction; at s = 1 the condition holds."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    tokens = g.input("tokens", vocab)
    h = g.stream(g.norm(g.linear(tokens, d, "embed"), "n0", gain=False), "stream", depth=Mono.of(depth=1))
    scaled = g.scale(g.linear(tokens, d, "W1"), Mono.of(), "scaled", base_factor=base_factor)
    h = g.residual(h, g.norm(scaled, "W1_norm", gain=False, eps=1e-6), "res1", normalized="step1")
    g.loss(g.linear(h, vocab, "unembed"))
    expected = ALL_MET if renormalised else ALL_MET - {"renormalised inputs"}
    assert _residual_conditions(g) == {"res1": expected}


def test_an_underived_update_blocks_the_updates_after_it():
    """res1 (relu branch) is not derived, so res2's stream input (res1's output) has no derived lower bound."""
    g = _normalized_stream(_normed("relu"), _normed("tanh"))
    assert _residual_conditions(g) == {"res1": frozenset({"constant step"}),
                                       "res2": ALL_MET - {"renormalised inputs"}}
    value = attains(*NORMALIZED_KEY)
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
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


def test_a_shared_shortconv_gain_draw_cannot_certify_a_normalized_residual():
    """A sign-symmetric law does not supply Gain's missing parameter-flip rule. The branch is even in a:
    -r a^2 h / sqrt(r^2 a^4 + eps), so its cross moment tends to -1 and the half-step residual collapses."""
    from types import SimpleNamespace

    from tensor_engine.exponents import Affine

    g = Graph()
    n, k = g.dim("n", width=1), g.dim("k", base_size=1)
    g.init_laws["a"] = "normal"
    h = g.stream(g.norm(g.input("x", (n, k), encoding="dense"), "N0", gain=False, eps=0),
                 "stream", depth=Mono.of(depth=1))
    a = g.shortconv(g.input("unit", (), encoding="dense"), k, "a")
    a = g.expand(g.scale(a, Mono.of(width=1), "large_a"), (n, k), "broadcast_a", new=(0, 1))
    b = g.gain(g.mul(h, a, "product"), "again", (k,), param_name="a")
    b = g.norm(b, "Nb", gain=False, constant_gain=-1, eps=1.0)
    y = g.residual(h, b, "res", scale=Mono(), normalized="step")
    g.loss(g.linear(y, g.dim("out", base_size=1), "head"))
    op = y.producer
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
    assert "a" not in init.flip_sources(op)
    how, reason = attainment.gated(NORMALIZED_KEY, attains(*NORMALIZED_KEY), lambda: init.met(op))
    assert how == "upper_only" and "orthogonal inputs" in reason
    found = attainment.Symbolic().run(op, "forward", None, resolve_assumptions(g, Assumptions()),
                                      rules.ParamScales(attainment.sym("sigma"), None), (True, True))
    assert not attainment.forward_attained(op, Affine(Mono()), {}, found, attainment.attains_table(), init)

    # Fixed input of unit RMS, a single N(0,1) draw shared by both uses, and its exact sign flip; no ensemble estimate.
    draw = torch.randn(1, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    previous = 1.0
    for width in (64, 512, 4096):
        ctx = SimpleNamespace(size=lambda d: width if d is n else 1,
                              factor=lambda o: width ** float(o.factor.get("width")))

        def execute(weight):
            values = {"x": torch.ones(1, 1, width, 1, dtype=torch.float64),
                      "unit": torch.ones(1, 1, dtype=torch.float64)}
            weights = {"a": weight, "step": torch.full((width, 1), 0.5, dtype=torch.float64)}
            for use in g.ops:
                w = None if use.param is None else weights[use.param.name]
                values[use.output.name] = primitives.of(use).run(use, [values[t.name] for t in use.inputs], w, ctx)
                if use is op:
                    return values
            raise AssertionError("residual was not executed")

        positive, negative = execute(draw), execute(-draw)
        assert torch.equal(positive[b.name], negative[b.name])
        assert torch.equal(positive[y.name], negative[y.name])
        cross = float((positive[h.name] * positive[b.name]).mean())
        q = float((width * draw.square()).square())
        assert cross == pytest.approx(-math.sqrt(q / (q + 1)), abs=1e-12, rel=0)
        assert cross < -0.99
        # Stable form of (1 - sqrt(q/(q+eps)))/2; the residual RMS is at most this / sqrt(residual eps).
        root = math.sqrt(1 + 1 / q)
        gap = 1 / (2 * q * root * (root + 1))
        rms = float(positive[y.name].square().mean().sqrt())
        roundoff = 8 * torch.finfo(torch.float64).eps
        assert rms <= (gap + roundoff) / math.sqrt(torch_ops.NORMALIZED_EPS)
        assert rms < previous
        previous = rms
    assert previous < 0.01


def test_structural_lower_entry_needs_every_condition():
    value = attains(*NORMALIZED_KEY)
    assert value == ("lower", "normalized_residual_forward_lower")
    assert attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET) == value
    how, reason = attainment.gated(NORMALIZED_KEY, value, lambda: ALL_MET - {"renormalised inputs"})
    assert how == "upper_only" and "needs renormalised inputs" in reason
    # an entry without structural side conditions never asks for them
    plain = ("residual", "forward", "residual_forward", 0, "x0")
    assert attainment.gated(plain, attains(*plain), lambda: pytest.fail("not needed")) == ("exact", "")


def _contracted_scale_witness(kind: str, eps: float) -> Graph:
    """P39 re-review witness: x = c w, c = |a|^2 / n a contraction of a over m (its limit Theta(1)) carried along n,
    a norm of x, read by n^-2 w (z shares w): u = n^-2 w is parallel to x."""
    g = Graph()
    one = g.dim("one", base_size=1)
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    w, a = g.linear(g.input("cw", one), n, "w"), g.linear(g.input("ca", one), m, "a")
    wa = g.mul(g.expand(w, (n, m), "wm", new=(1,)), g.expand(a, (n, m), "am", new=(0,)), name="wa")
    raw = g.linear(wa, one, "contract", shared="a", over=(m,), scale=Mono.of(width=-1))
    y = g.norm(g.reshape(raw, (n,), "x"), "N", gain=False, kind=kind, eps=eps)
    g.loss(g.linear(y, one, "z", shared="w", scale=Mono.of(width=-2)))
    return g


def _chi_square_band(dof: int) -> tuple[float, float]:
    """chi^2_dof lies in [dof - 2 (dof t)^1/2, dof + 2 (dof t)^1/2 + 2 t] but with probability 2 e^-t (Laurent-Massart,
    t = TAIL)."""
    return dof - 2 * math.sqrt(dof * TAIL), dof + 2 * math.sqrt(dof * TAIL) + 2 * TAIL


@pytest.mark.parametrize("kind, eps", [("l2", 1.0), ("rms", 1e-5), ("layer", 1e-5)])
def test_the_norm_backward_is_conditional_where_the_gradient_is_parallel_to_the_input(kind, eps):
    """The witness rows' reading of the norm (`nondegeneracy.witnesses`) keeps every norm backward term conditional on
    its stated share (no flip certificate is sound: the provenance parity of x drops the contraction's dependence on
    a), and the witness violates that premise. Executed (shipped norm, autograd): u = n^-2 w = x / (c n^2) lies in the
    directions the backward removes (radial; centred: also the constant), so the kept fraction |dx|^2 R^2 / |u|^2 is
    (eps / R^2)^2 exactly, R^2 = S + eps (l2: S = |x|^2), ms(x) + eps (rms), ms(centre x) + eps (layer, times the
    centred share |centre x|^2 / |x|^2 of u). With |w|^2, |a|^2 ~ chi^2_n (centre w: chi^2_{n-1}) in their bands: l2's
    falls like n^-2, rms / layer sit at the eps scale, all far below the uncorrelated reading's 1 - 2/n."""
    g = _contracted_scale_witness(kind, eps)
    d, sets = witnesses(lambda: derive_for(g, SGD))
    stated = {s.name for s in d.stated}
    rows = [row for found in sets for row in found.rows if row.op == "N"]
    keys = [key for key in ATTAINS if key[:3] == ("norm", "backward", f"{kind}_norm_backward")]
    read = {attainment.gated(key, attains(*key), lambda: row.holds) for row in rows for key in keys}
    premise = BOUNDED_CENTRED_SHARE if kind == "layer" else BOUNDED_RADIAL_SHARE
    assert premise.name in stated
    assert rows and read == {("conditional", f"{kind}_norm_backward given {premise.name}")}
    generator = torch.Generator().manual_seed(7)
    for width in (256, 4096):
        (a_low, a_high), (w_low, w_high) = _chi_square_band(width), _chi_square_band(width - (kind == "layer"))
        # R^2 - eps over its band: l2 c^2 |w|^2, rms / layer c^2 |w|^2 / n (c = |a|^2 / n)
        per = width if kind == "l2" else 1
        band = [(eps / ((a / width) ** 2 * w * per / width + eps)) ** 2 for a, w in ((a_high, w_high), (a_low, w_low))]
        for _ in range(4):
            w, a = (torch.randn(width, generator=generator, dtype=torch.float64) for _ in range(2))
            x = (a.pow(2).sum() / width * w).requires_grad_()
            y = torch_ops.norm(x, (-1,), eps=eps, kind=kind)
            y.retain_grad()
            (y * w).sum().div(width ** 2).backward()
            h = x.detach()
            z = h - h.mean() if kind == "layer" else h
            u = y.grad
            energy = u.pow(2).sum()
            share = (u * z).sum().pow(2) / (energy * z.pow(2).sum())
            if kind == "layer":
                share += u.sum().pow(2) / (width * energy)
            # u is parallel to x: its radial (layer: constant plus centred-radial) share is 1, violating c < 1.
            assert share.item() == pytest.approx(1.0, abs=1e-12, rel=0), (kind, width, share.item())
            radius = z.pow(2).sum() + eps if kind == "l2" else z.pow(2).mean() + eps
            kept = (x.grad.pow(2).sum() * radius / energy).item()
            exact = ((eps / radius) ** 2 * z.pow(2).sum() / h.pow(2).sum()).item()
            assert kept == pytest.approx(exact, rel=1e-6), (width, kept, exact)
            assert (kind == "layer" or band[0] <= kept) and kept <= band[1] < 1 - 2 / width, (width, kept, band)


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
        return {s.name: s.at for s in derive_for(graph, ADAM, init_independent_of=("depth",)).stated}
    derived, tied = stated(), stated(tied_depth=True)
    assert not any(k.startswith("attained divisors at ") for k in derived)
    assert "init stream/branch orthogonality" in derived
    assert tied["attained divisors at W_down"] == ("W_down",)
    assert "init stream/branch orthogonality" not in tied


def test_a_backward_rule_lists_only_its_uncut_inputs_gradients(monkeypatch):
    """`Symbolic.run` reads a backward rule's gradients for the leading inputs; the inputs past them must be ones the
    primitive declares cut (`backward_cuts`): stop_gradient's none, else a rule that drops a live input's is a bug."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d)
    y = g.stop_gradient(x)
    g.loss(g.linear(y, d, "w"))
    a = resolve_assumptions(g, Assumptions())
    assert attainment.Symbolic().run(y.producer, "backward", None, a, None, (True,)) == []
    monkeypatch.setattr(attainment, "backward_cuts", lambda op: ([False], None))
    with pytest.raises(ValueError, match="lists 0 of 1 gradients"):
        attainment.Symbolic().run(y.producer, "backward", None, a, None, (True,))


@pytest.mark.parametrize("claim", ["act_bounded_forward", "act_backward"])
def test_an_act_bound_credited_as_a_bound_has_no_upper_only_activation(claim):
    """A "bound" credit reads the claim's terms as attained wherever its premises hold: every activation's entry is a
    lower bound (premises stated through READINGS), exact, or conditional on a stated premise."""
    assert CLAIMS[claim].terms_kind == "bound"
    entries = {key[4]: how for key, (how, _) in attainment.attains_table().items() if key[2] == claim}
    assert entries and set(entries.values()) <= {"lower", "exact", "conditional"}, entries


def test_change_claims_retire_the_lipschitz_upper_only_reading():
    """relu's, tanh's and sigmoid's changes read their change claims, attained in the table (relu under its stated
    unmasked premise, tanh and sigmoid under their range premise), so their act output's change is attained and each
    states its premise; relu6's change still reads act_lipschitz upper-only, so its act output's is not."""
    def derived(act):
        return derive_for(M.mlp(act=act), ADAM)
    relu, tanh, sigmoid, relu6 = (derived(a) for a in ("relu", "tanh", "sigmoid", "relu6"))
    def attained(d):
        return next(s.at for s in d.stated if s.name == "attained change not cancelled")
    assert all("h1" in attained(d) for d in (relu, tanh, sigmoid)) and "h1" not in attained(relu6)
    assert attainment.attains_table()[("act", "delta", "act_lipschitz", 0, "relu6: dx0")][0] == "upper_only"
    assert any(op.kind == "act" for op in relu6.graph.ops)
    names = lambda d: {s.name for s in d.stated}
    assert "relu change unmasked" in names(relu) and "relu change unmasked" not in names(relu6)
    assert all("activation change in range" in names(d) for d in (tanh, sigmoid))


@pytest.mark.parametrize("source", ["projection", "layer_norm_gain", "layer_norm"])
def test_a_feature_mean_rests_on_its_terms_not_anticorrelated(source):
    """`equicorrelated_sum`'s CLT term is attained only on `NONCANCELLING_SUM_TERMS`: discharged over a projection's
    coordinates (W's row flips make them uncorrelated), stated over a layer norm's with a gain (they sum to 0 at init),
    and decided failed over a gainless one's (`Primitive.fixed_sums`: they always sum to 0): the rows read unattained."""
    from tensor_engine import derive
    from tensor_engine.assumptions import NONCANCELLING_SUM_TERMS
    from tensor_engine.graph import DENSE
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), width, "W_in")
    if source != "projection":
        h = g.norm(h, "ln", gain=source == "layer_norm_gain", kind="layer")
    mean = g.feature_reduce(h, width, g.dim("one", base_size=1), "mean", "mean", (2,), True)
    g.loss(g.linear(mean, g.dim("out"), "W_out"), CROSS_ENTROPY)
    d = derive(g)
    assert (NONCANCELLING_SUM_TERMS in d.stated) is (source == "layer_norm_gain")
    failed = [x for x in d.decided if x.name == NONCANCELLING_SUM_TERMS.name and x.outcome == "failed"]
    assert bool(failed) is (source == "layer_norm")


def _read_stated(build):
    from tensor_engine import derive
    from tensor_engine.assumptions import NONCANCELLING_SUM_TERMS
    g = Graph()
    g.loss(build(g), CROSS_ENTROPY)
    return NONCANCELLING_SUM_TERMS in derive(g).stated


def test_a_two_axis_reduction_over_a_multi_dim_layer_norm_is_not_decided_held():
    """A gainless layer norm over two dims sums to 0 in total, though not along either alone (`Primitive.fixed_sums` is
    empty): the pairs differing in both reduced axes are not certified uncorrelated, so the premise stays stated."""
    from tensor_engine.graph import DENSE

    def build(g):
        a, b = g.dim("a", width=1), g.dim("b", width=1)
        h = g.norm(g.linear(g.input("x", g.dim("in"), encoding=DENSE), (a, b), "W_in"), "ln", gain=False, over=(a, b),
                   kind="layer")
        return g.linear(g.feature_reduce(h, (a, b), (g.dim("one", base_size=1), g.dim("two", base_size=1)), "mean", "mean",
                                         (2, 3), True),
                        g.dim("out"), "W_out")
    assert _read_stated(build)


def test_a_mix_states_the_sum_premise_for_its_delta_and_backward_rows():
    """Only the forward rows are decided from the values' init coordinates: the delta rows sum w dv and dw v, and the
    backward row w g, which init-uncorrelated values say nothing of."""
    from tensor_engine.graph import DENSE

    def build(g):
        n, d = g.dim("n", base_size=4), g.dim("d", width=1)
        x = g.linear(g.input("x", g.dim("in"), encoding=DENSE), (n, d), "W_x")
        w = g.sinkhorn(g.linear(g.input("y", g.dim("in2"), encoding=DENSE), (n, n), "W_w"), n, n, "M")
        return g.linear(g.mix(w, x, n, "mixed"), g.dim("out"), "W_out")
    assert _read_stated(build)


def test_orthogonality_does_not_protect_a_cancelled_direct_path():
    # Orthogonal endpoints and w=1: execution and its VJP both lose the start.
    a = torch.tensor([1., 0.], requires_grad=True)
    b = torch.tensor([0., 1.])
    assert a @ b == 0
    mixed = torch.lerp(a, b, 1.)
    torch.testing.assert_close(mixed, b)
    torch.testing.assert_close(torch.autograd.grad(mixed.sum(), a)[0], torch.zeros_like(a))
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.input("x", d)
    op = g.lerp(x, g.linear(x, d, "W"), "mixed", "w").producer
    init = attainment.InitStructure(g, *zero_at_init(g, set()), Assumptions())
    key = (op.kind, "forward", "add_bound", 0, "x0")
    assert attainment.gated(key, attains(*key), lambda: init.met(op))[0] == "upper_only"
