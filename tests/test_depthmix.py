"""Depth mixing (Block Attention Residuals) and tensors read by every block of a stream.


* the depth_stack / depth_push / depth_read primitives: rules on small graphs (the stack's state, the sum of its
  entries, is a residual stream; a zero-query read is that state over n), the executor against closed forms, the
  derivation of a Block AttnRes decoder (a pre-norm transformer's rules under either depth coherence), the frontend
  tracing a plain nn.Module that calls the torch-level functions;
* a tensor computed outside a stream's block and read by every block (a global KV read by every decoder block):
  its gradient sums over the blocks (`solve._repeated_reads`), measured along depth;
* `roles.blocks`: per-layer ops inside a block that do not read the stream are repeated with the block.
"""
import math
import re
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, MUON, Assumptions, Graph, Mono, derive, derive_for, parameterize, primitives, roles, rules,
                           rulelang)
from tensor_engine.exponents import mono_max
from tensor_engine.validate import off
from tensor_engine.assumptions import NORM_EPS_NEGLIGIBLE, TESTED_USE_NONCANCELLATION
from tensor_engine.errors import DerivationError
from tensor_engine.claims.depthmix import DEPTHMIX_UNIFORM_WEIGHTS
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives import depth_read as depth_read_module
from tensor_engine.primitives.depth_read import ATTNRES_BASE, ATTNRES_SIZES, attnres_graph, depth_read
from tensor_engine.primitives.depth_stack import depth_stack, stack_depth

from . import bands
from .cached import copied
from .patching import patch_depth_coherence
from .slope_null import Mean

L = lambda p: Mono.of(depth=p)  # noqa: E731
n = lambda p: Mono.of(width=p)  # noqa: E731
READ_SEEDS = 64     # independent models behind a read's band: the bootstrap's least


class _Ctx:
    """Minimal evaluation context for calling a rule directly."""
    assumptions = rules.Assumptions()
    channel = "shared"

    def __init__(self):
        self.required = []

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, expr, bound, why):
        self.required.append((expr, why))

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _small_stack(partial: bool = True, zero_init: bool = True, depth: Mono = L(1)):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    s = g.depth_stack(x, "stack", depth=depth)
    b = g.linear(x, d, "W")
    h = g.depth_read(s, "read", partial=b if partial else None, zero_init=zero_init)
    return g, s, b, h


@pytest.mark.parametrize("source", ["input", "stream", "residual", "read"])
@pytest.mark.parametrize("builder", ["depth_read", "depth_push"])
def test_depth_builders_reject_sources_without_a_depth_stack(source, builder):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    if source == "stream":
        x = g.stream(x, "stream", depth=L(1))
    elif source == "residual":
        x = g.residual(g.stream(x, "stream", depth=L(1)), x, "residual")
    elif source == "read":
        x = g.depth_read(g.depth_stack(x, "stack"), "valid_read")
    ops, params = list(g.ops), dict(g.params)
    with pytest.raises(ValueError, match=rf"invalid_op: {builder} needs a depth stack"):
        if builder == "depth_read":
            g.depth_read(x, "invalid_op")
        else:
            g.depth_push(x, x, "invalid_op")
    assert g.ops == ops
    assert g.params == params


# ----- rules ----------------------------------------------------------------------------------------------------------

def _weight(stack) -> Mono:
    """One source's weight at a zero query over ``stack``'s sources (claims.DEPTHMIX_UNIFORM_WEIGHTS)."""
    (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=stack.producer.attrs["depth"])
    return weight


def test_a_read_is_the_stacks_state_over_n():
    """Zero query: exactly uniform weights, so a read is the stack's state (the sum of its entries) over n and the
    partial's share 1/n. A random query whose logits are required O(1) keeps every weight within a constant of 1/n
    (claims.DEPTHMIX_SPREAD_WEIGHTS (1)): the same read."""
    g, s, b, h = _small_stack()
    op = h.producer
    ctx = _Ctx()
    state, partial = n(1), n(-1)
    mean = [state + _weight(s), partial + _weight(s)]
    assert rules.forward(op, [state, partial], rules.ParamScales(None, n(-1)), ctx) == mean
    assert ctx.required == []
    assert rules.forward(op, [state, partial], rules.ParamScales(n(-0.5), n(-1)), ctx) == mean
    assert [why for _, why in ctx.required] == ["read: the mixture's logits are O(1) at init"]


def test_read_change_is_its_sources_change_over_n_whatever_the_depth_coherence(monkeypatch):
    """A frozen zero query: the read's change is the state's change and the partial's, each times its weight 1/n; the
    blocks' depth coherence is the push's (the state's change), not the read's."""
    g, s, b, h = _small_stack()
    op = h.producer
    ctx = _Ctx()
    frozen = rules.ParamScales(None, None)
    state, partial = n(1), n(-1)
    assert rules.delta(op, [Mono(), Mono()], [state, partial], frozen, ctx) == [state + _weight(s),
                                                                                 partial + _weight(s)]
    for alignment in ("aligned", "independent"):
        patch_depth_coherence(monkeypatch, shared=alignment)
        assert rules.delta(op, [Mono(), Mono()], [state, None], frozen, ctx) == [state + _weight(s)]


def test_depth_push_structural_tie_selects_the_stated_prop_policy():
    """The graph-derived selector makes the stated PROP policy aligned for tied blocks and independent otherwise. The
    push sums the blocks' PROP changes over depth with the selected coherence, and its entries at init: a CLT sum
    untied, coherent tied (`depth_push.depth_share`)."""
    def tied_graph(random_queries):
        g = attnres_graph(zero_init=not random_queries)
        g.tie_depth(*{op.param.name for op in roles.blocks(g)["stack"].ops if op.param is not None})
        return g
    untied, tied = derive_for(attnres_graph(zero_init=False), ADAM), derive_for(tied_graph(True), ADAM)
    assert untied.assumptions.depth_tied == ()
    assert tied.assumptions.depth_tied == ("push",)

    for derivation, coherence, summed in ((untied, rules.Coherence.INDEPENDENT, L("1/2")),
                                          (tied, rules.Coherence.ALIGNED, L(1))):
        push = next(op for op in derivation.graph.ops if op.kind == "depth_push")
        assert rules.depth_coherence(rules.Channel.PROP, push, derivation.assumptions) == coherence
        ctx = _Ctx()
        ctx.channel = rules.Channel.PROP
        ctx.assumptions = derivation.assumptions
        assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [summed]
        # a solver-visible consequence: the entries' sum at init within the stack's start
        entry = derivation.forward[push.inputs[1].name]
        assert primitives.of(push).depth_share(push, derivation).init == entry + summed


def _tied_attnres():
    g = attnres_graph()
    g.tie_depth(*{op.param.name for op in roles.blocks(g)["stack"].ops if op.param is not None})
    return g


def test_zero_query_reads_of_a_tied_stack_read_its_state_over_n():
    """A depth-tied stack's entries are one vector in every block, which the push reads (a coherent sum within the
    start, `depth_push`); a zero-query read is the state over n whether the entries are tied or not."""
    tied, untied = (derive_for(g, ADAM) for g in (_tied_attnres(), attnres_graph()))
    assert (untied.assumptions.depth_tied, tied.assumptions.depth_tied) == ((), ("push",))
    for name in ("read_attn0", "read_mlp1", "read_out"):
        state = tied.forward["stack"] + _weight(tied.graph.tensors["stack"])
        assert untied.forward[name] == tied.forward[name] == state


def state_slopes(graph, sets: int) -> dict[str, Mean]:
    """Over ``sets`` seeds at init along depth 2 .. 16 (``graph`` at its own Adam parameterization): the slopes of the
    state's RMS (the final stack's entries summed) over the embedding's, and of the block entries' Gram ratio
    ||sum_s v_s||^2 / sum_s ||v_s||^2."""
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.slope_null import log_slope
    depths = (2, 4, 8, 16)
    d = derive_for(graph, ADAM)
    rules_ = parameterize(d, ADAM)
    slopes: dict[str, list[float]] = {"state": [], "gram": []}
    for k in range(sets):
        state, gram = [], []
        for blocks in depths:
            torch.manual_seed(k)
            model = GraphModel(graph, d, rules_, Shape(dict(ATTNRES_BASE), {"width": 1, "depth": blocks / 2},
                                                       {"stack": 2}))
            with torch.no_grad():
                _, rec = model(torch.randint(0, 64, (4, 16)), record=True)
            entries = rec["push"][-1].double()
            writes = entries[:, :, 1:]
            state.append((entries.sum(2).pow(2).mean() / entries[:, :, 0].pow(2).mean()).sqrt().item())
            gram.append((writes.sum(2).pow(2).sum() / writes.pow(2).sum()).item())
        slopes["state"].append(log_slope(depths, state))
        slopes["gram"].append(log_slope(depths, gram))
    return {name: Mean.of(values) for name, values in slopes.items()}


def _state_exponents(graph) -> tuple[dict[str, float], bool]:
    """The engine's exponents for `state_slopes`: the stack's scale over the embedding's, and the writes' Gram ratio
    from the push's init sum of its entries (2 b - 1 for a sum L^b); and whether that sum reaches the start's scale
    (else the state is the start plus a vanishing part: its ratio falls toward the exponent from above)."""
    d = derive_for(graph, ADAM)
    push = d.graph.tensors["push"].producer
    entries = primitives.of(push).depth_share(push, d).init
    summed = entries - d.forward[push.inputs[1].name]
    exponents = {"state": float((d.forward["stack"] - d.forward["embed"]).get("depth")),
                 "gram": float(2 * summed.get("depth") - 1)}
    return exponents, entries == d.forward[push.inputs[0].name]


@pytest.mark.slow
def test_measured_tied_entries_add_coherently_within_the_start():
    """Executor at init, each graph at its own derivation: the tied stack's entries are one vector in every block, so
    their Gram ratio grows at the exponent of the push's coherent sum, the untied one's at the CLT sum's (each rejecting
    the other's), and the push's requirement keeps either state at the start's scale (`state_slopes`): attained where
    the entries' sum reaches it, approached from above where it vanishes beside it."""
    from tests.slope_null import SETS
    graphs = {"tied": _tied_attnres(), "untied": attnres_graph()}
    found = {label: _state_exponents(graph) for label, graph in graphs.items()}
    engine = {label: exponents for label, (exponents, _) in found.items()}
    assert engine["tied"]["gram"] != engine["untied"]["gram"] and found["tied"][1] and not found["untied"][1]
    for label, graph in graphs.items():
        other = "untied" if label == "tied" else "tied"
        measured = state_slopes(graph, SETS)
        state = measured["state"].narrow()
        if found[label][1]:
            assert state.within(engine[label]["state"]), (label, measured)
        else:
            assert state.value <= engine[label]["state"] + state.band, (label, measured)
        assert measured["gram"].narrow().within(engine[label]["gram"]), (label, measured)
        assert measured["gram"].rejects(engine[other]["gram"], at=engine[label]["gram"]), (label, measured)


def test_query_update_moves_the_weights_like_a_readout():
    """The query's update on the unit keys (Adam: gain d) changes the logits by mu + d; each weight by that / n, which
    re-weights the stack's state (`depth_read.QUERY_UPDATE`): the read by dl / n times the state, whatever the
    activation alignment."""
    g, s, b, h = _small_stack(partial=False)
    op = h.producer
    ctx = _Ctx()
    ctx.assumptions = Assumptions(update_alignment="sign")
    mu = n(-1)
    terms = rules.delta(op, [Mono()], [None], rules.ParamScales(None, mu, mu), ctx)
    assert terms == [Mono() + _weight(s)]                       # dl = mu + n = 1, times the state over n
    assert any("logits change by O(1)" in why for _, why in ctx.required)
    ctx.assumptions = Assumptions(update_alignment="sign", activation_alignment="independent")
    assert rules.delta(op, [Mono()], [None], rules.ParamScales(None, mu, mu), ctx) == terms


def _unit_logit_read(op, xs) -> Mono:
    """The op's own change rule at a unit logit change (`depth_read.logit_read`): a sign update of the query, whose
    gain over the features cancels its mu."""
    ctx = _Ctx()
    ctx.assumptions = Assumptions(update_alignment="sign")
    mu = Mono() - op.output.size
    return mono_max(rules.delta(op, xs, [None] * len(xs), rules.ParamScales(None, mu, mu), ctx))


def _query_reads() -> list:
    """Reads with and without a partial sum, at a zero and a random query, after which a norm follows (AttnRes) or
    none (`_plain_stack`'s first read)."""
    graphs = [_small_stack(partial, zero_init)[0] for partial in (False, True) for zero_init in (True, False)]
    graphs += [attnres_graph(), _plain_stack(norm=False)]
    return [op for g in graphs for op in g.ops if op.kind == "depth_read"]


HOW = {"init": rules.Coherence.INDEPENDENT, "training": rules.Coherence.ALIGNED}       # the features' sum, per scale


def _keys(op, scale: str) -> Mono:
    """The keys' matrix acting on its own transpose's product, over the sources' CLT sum (`depth_read.KEYS`): at init
    the propagation gain of sources onto features built whole through the transpose; coherent sources carry none."""
    if scale == "training":
        return Mono()
    sources = stack_depth(op.inputs[0])
    return rules.propagation_gain(sources, op.output.size, Mono()) - rules.init_gain(sources)


def _adjoint_gap(op, xs, scale: str) -> Mono:
    """The query's gradient (`rules.param_activation`) over the adjoint of the op's own logit read: that read's gain at
    a unit logit change (the weight times the sources summed as the state), the entries times the keys' term
    (`_keys`), times the features' gain on g . v_s (`HOW`)."""
    gradient = rules.param_activation(op, xs, Assumptions(gradient_scale=scale))
    seen = [xs[0] + _keys(op, scale), *xs[1:]]
    return gradient - _unit_logit_read(op, seen) - rules.aligned_gain(op.output.size, HOW[scale])


def _adjoint_gaps() -> list:
    """`_adjoint_gap` per read, input scales and gradient scale."""
    return [(op, scale, _adjoint_gap(op, xs[:len(op.inputs)], scale)) for op in _query_reads()
            for xs in ([n(Fraction(-1, 3)) + L(Fraction(1, 5)), L(Fraction(-1, 2))], [L(-1), n(Fraction(1, 4))])
            for scale in HOW]


def test_the_query_gradient_is_the_adjoint_of_its_logit_read():
    """sum_s alpha_s (g . (v_s - h)) u_s is J^T g for the J of the weights' change, sum_s dalpha_s v_s
    (`depth_read.QUERY_UPDATE`): the same weight and the sources summed as the state, no count over them; at init
    the keys act on their own transpose's product (`_keys`). The static regression of #350's rule, which kept the
    independent count over the sources: an init gap of +1/2 of the stack's depth."""
    assert [(op.output.name, scale, gap) for op, scale, gap in _adjoint_gaps() if gap != Mono()] == []


@pytest.mark.parametrize("scale", ["init", "training"])
@pytest.mark.parametrize("partial", [False, True])
def test_the_query_gradient_moves_with_the_stack_depth_only_through_its_weight_and_keys(scale, partial):
    """At a fixed read gradient and fixed sources' scales, a stack of more entries moves the query's gradient by its
    weight 1/n and, at init, the keys' term: the sum over the sources is the state's own depth sum, whose scale the
    inputs carry."""
    xs = [n(Fraction(-1, 3)), L(Fraction(-1, 2))][:1 + partial]
    for depth in (Mono(), L(1), L(2), L(1) + n(Fraction(1, 2))):
        assert _adjoint_gap(_small_stack(partial, depth=depth)[-1].producer, xs, scale) == Mono(), depth


def test_a_count_over_the_sources_in_the_query_gradient_is_caught(monkeypatch):
    """The mutation the derivation corrected, the query's gradient summing the sources again as copies, moves every
    read's gradient off its adjoint by exactly that count's gain."""
    from tensor_engine.primitives import depth_read as module
    rule = module.GRADIENT
    counted = replace(rule, then=rulelang.Sum(rule.then, rulelang.aligned_gain(module.SOURCES, "aligned")),
                      orelse=rulelang.Sum(rule.orelse, rulelang.aligned_gain(module.SOURCES, "independent")))
    monkeypatch.setattr(module.DepthRead, "rule_set", replace(module.DepthRead.rule_set, param_activation=counted))
    for op, scale, gap in _adjoint_gaps():
        assert gap == rules.aligned_gain(stack_depth(op.inputs[0]), HOW[scale]) != Mono(), (op.output.name, scale)


def test_sign_query_reports_tested_use_noncancellation():
    op = _small_stack(partial=False)[-1].producer
    primitive = primitives.of(op)
    assert TESTED_USE_NONCANCELLATION in primitive.stated(op, Assumptions(update_alignment="sign"))
    assert TESTED_USE_NONCANCELLATION not in primitive.stated(op, Assumptions(update_alignment="independent"))


def test_backward_sends_each_source_its_weight_and_the_stack_passes_it_on():
    g, s, b, h = _small_stack()
    op = h.producer
    a = Assumptions()
    assert rules.backward(op, [Mono(), Mono()], n(-1), rules.ParamScales(None, n(-1)), None, a) == [
        n(-1) + _weight(s)] * 2
    push = g.depth_push(s, b, "push").producer
    assert rules.backward(push, [Mono(), Mono()], n(-1), None, None, a) == [n(-1), n(-1)]
    assert rules.backward(s.producer, [Mono()], n(-1), None, None, a) == [n(-1)]


def test_push_sums_the_blocks_changes_by_channel_into_the_stacks_state(monkeypatch):
    """The stack's change is its state's, as a residual stream's: the L blocks' changes summed with each channel's
    depth coherence (`rules.depth_coherence`: a block's own update coherently, a change inherited from the stack
    acted on by independent init maps as a random sum), beside the stack's own change; the start passes its change on
    whole."""
    g, s, b, h = _small_stack()
    push = g.depth_push(s, b, "push").producer
    depth = s.producer.attrs["depth"]
    ctx = _Ctx()
    for channel in (rules.Channel.SHARED, rules.Channel.LOCAL, rules.Channel.PROP):
        ctx.channel = channel
        summed = rules.aligned_gain(depth, rules.depth_coherence(channel, push, ctx.assumptions))
        assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [summed], channel
        assert rules.delta(push, [Mono(), Mono()], [Mono(), Mono()], None, ctx) == [Mono(), summed], channel
    ctx.channel = rules.Channel.SHARED
    patch_depth_coherence(monkeypatch, shared="independent")   # counterfactual change to the stated policy
    assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [
        rules.aligned_gain(depth, rules.Coherence.INDEPENDENT)]
    assert rules.delta(s.producer, [Mono()], [Mono()], None, ctx) == [Mono()]


@pytest.mark.parametrize("tied", [False, True])
def test_push_requires_the_entries_summed_over_depth_within_the_start(tied):
    """At init the entries are a residual's branches (`residual.summed_forward`): a CLT sum (uncorrelated entries,
    `depth_push.UNCORRELATED`), or coherent where the writes are depth-tied, within the stack's start. A read's
    re-weighting of them is its own change rule's (`depth_read.DELTA`), not a bound here. The stack keeps the start's
    scale."""
    g, s, b, h = _small_stack()
    push = g.depth_push(s, b, "push").producer
    depth = s.producer.attrs["depth"]
    ctx = _Ctx()
    ctx.assumptions = Assumptions(depth_tied=("push",) if tied else ())
    start, entry = Mono(), n(-1)
    assert rules.forward(push, [start, entry], None, ctx) == [start]
    summed = rules.aligned_gain(depth, rules.Coherence.ALIGNED if tied else rules.Coherence.INDEPENDENT)
    assert [e for e, _ in ctx.required] == [entry + summed - start]


def test_the_reads_gradient_sums_over_its_copies_in_later_blocks():
    """Every entry of the stack is read by every later copy of a read. A read is the state over n, so the norm after it
    multiplies its gradient by n: the final read sends every entry the output norm's input gradient (the 1/n and the n
    cancel), and each of the L in-block reads its block's gradient through the branch's output map, summed over the L
    reads at most the same. So the block sums, the pushed sum and the embedding get the final read's share at init
    and in training; a weight inside a block, before its branch's output map, one block's: that map's init depth factor
    below it."""
    for scale in ("training", "init"):
        d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale=scale))
        final = d.grad["ln_f"] + d.forward["ln_f"] - d.forward["stack"]
        for name in ("sum_mlp1", "W_down0", "push", "embed"):
            assert d.grad[name] == final, (scale, name)
        branch = parameterize(d, ADAM)["W_o1"].init_std.get("depth")
        assert d.grad["W_q1"].get("depth") == final.get("depth") + branch < final.get("depth"), scale


def _plain_stack(norm: bool) -> Graph:
    """A depth stack whose block reads it once (zero query), with a norm after the read or none, then an MLP."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=L(1))
    h = g.depth_read(stack, "read")
    h = g.norm(h, "ln") if norm else h
    stack = g.depth_push(stack, g.linear(g.act(g.linear(h, d, "W_up"), "gelu", name="act"), d, "W_down"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


EARLIEST_ISSUE = "at the earliest layer of stack: violated"


@pytest.mark.parametrize("scale", ["init", "training"])
def test_a_read_whose_scale_the_loss_sees_breaks_the_earliest_layer(scale):
    """`solve.earliest_layer`: a read at block l is the state over l. Without a norm after it the maps after the read
    are sized against the representative's 1/L, so block 1's read, at weight O(1), drives them past O(1): the earliest
    layer's evaluation reports it, and its block parameters' gradients are their earliest layer's, above the
    representative's. With a norm after it the 1/l cancels: no issue, every gradient the representative's."""
    for norm in (False, True):
        d = derive_for(_plain_stack(norm), ADAM, Assumptions(gradient_scale=scale))
        broken = any(issue.startswith(EARLIEST_ISSUE) for issue in d.issues)
        raised = {name for name, r in d.params.items() if r.layer_grads and not r.layer_grads[1].le(r.layer_grads[0])}
        assert broken == (not norm) and (raised == set()) == norm, (norm, d.issues, raised)
        assert all(d.params[name].grad == d.params[name].layer_grads[1] for name in raised), norm


def test_normed_reads_need_no_earliest_entry_reading():
    """Block AttnRes reads its stack only through norms: no gradient is its earliest layer's above the
    representative's on either axis (`validate.earliest_on` is empty, so the conformance case measures its layers'
    average), and only the queries, whose earliest layer reads one block's writes, read differently there. Under the
    norms' eps the reads' scale reaches the loss by its share: stated (`NORM_EPS_NEGLIGIBLE`), not at eps 0."""
    from tensor_engine.validate import earliest_on
    d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale="init"))
    assert not any(earliest_on(d, axis, (1, 2, 4)) for axis in ("width", "depth"))
    assert not any(i.startswith(EARLIEST_ISSUE) for i in d.issues)
    queries = {op.param.name for block in roles.blocks(d.graph).values() for op in block.ops if op.kind == "depth_read"}
    assert {name for name, r in d.params.items() if r.layer_grads} == queries
    assert NORM_EPS_NEGLIGIBLE in d.stated
    exact = attnres_graph()
    for op in exact.ops:
        if op.kind == "norm":
            op.attrs["eps"] = 0.0
    assert NORM_EPS_NEGLIGIBLE not in derive_for(exact, ADAM, Assumptions(gradient_scale="init")).stated


def earliest_slopes(sets: int) -> dict[str, Mean]:
    """Over ``sets`` seeds at init, along depth 2 .. 16 (`attnres_graph` at its Adam parameterization, cross-entropy
    against uniform random classes): the slope of the embedding's gradient and of block 1's W_down0 and W_down1
    parameter gradients."""
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.slope_null import log_slope
    depths, names = (2, 4, 8, 16), ("W_down0", "W_down1")
    g, d = attnres_adam()
    rules_ = parameterize(d, ADAM)
    slopes: dict[str, list[float]] = {}
    for k in range(sets):
        sizes: dict[str, list[float]] = {}
        for blocks in depths:
            torch.manual_seed(k)
            model = GraphModel(g, d, rules_, Shape(dict(ATTNRES_BASE), {"width": 1, "depth": blocks / 2}, {"stack": 2}))
            (logits,), rec = model(torch.randint(0, 64, (4, 16)), record=True, retain_grad=True)
            F.cross_entropy(logits.flatten(0, 1), torch.randint(0, 64, (64,))).backward()
            (embed,) = rec["embed"]
            grads = {"embed": embed.grad, **{name: model.params[f"{name}__0"].grad for name in names}}   # block 1's
            for name, grad in grads.items():
                sizes.setdefault(name, []).append(grad.pow(2).mean().sqrt().item())
        for name, values in sizes.items():
            slopes.setdefault(name, []).append(log_slope(depths, values))
    return {name: Mean.of(values) for name, values in slopes.items()}


@pytest.mark.slow
def test_measured_earliest_gradients_are_the_representatives():
    """Executor at init: the embedding's gradient and block 1's parameter gradients are at the representative exponent
    the state reading derives (normed reads: no earliest-entry excess), with power against the old mixture-unit
    reading's typical entry, an independent sum's gain over the blocks below (findings_log 2026-11-06 'A wrong rule of a
    primitive's own'). At these depths the in-block reads' share, L^-1/2 of the final read's, still bends the slope
    down: gated at the conformance case's finite-size allowance (`ATTNRES_SIZES`)."""
    from tests.slope_null import SETS
    d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale="init"))
    derived = {"embed": d.grad["embed"].get("depth"),
               **{name: d.params[name].grad.get("depth") for name in ("W_down0", "W_down1")}}
    gain = rules.aligned_gain(d.graph.tensors["stack"].producer.attrs["depth"], rules.Coherence.INDEPENDENT)
    for name, mean in earliest_slopes(SETS).items():
        exponent = float(derived[name])
        old = exponent - float(gain.get("depth"))
        assert abs(mean.narrow().value - exponent) <= ATTNRES_SIZES + mean.band, (name, mean)
        assert mean.rejects(old, at=exponent), (name, mean)


def _joint_slope(m, ratios) -> float:
    """``m``'s slope along the ray growing width and depth together over ``ratios``."""
    return float(np.polyfit(np.log(ratios), [math.log(m.value({"width": r, "depth": r})) for r in ratios], 1)[0])


@pytest.mark.slow
@pytest.mark.parametrize("coherence", ["aligned", "1/2"])
def test_block_one_queries_follow_their_earliest_layer_on_the_joint_ray(coherence):
    """`solve.earliest_layer`: block 1's queries read one block's writes over O(1) sources, where the keys' mean term
    (`ORTHOGONAL_KEYS`, the representative's n sources against the width) is absent. Executor at init along width and
    depth together (4 .. 32 blocks): their gradient's slope is the earliest layer's reading, with power against the
    representative's reading shifted by the stack's depth (the former `layer_spread`), which keeps that term. On
    either axis alone the two agree. At both depth coherences the derivation grid reads (the parameterization moves).
    Twice `SETS`: the attention read's spread needs them to narrow its band."""
    from tensor_engine.torch_model import GraphModel, Shape
    from tests.slope_null import SETS, log_slope
    ratios, names = (2, 4, 8, 16), ("read_mlp0", "read_attn1", "read_mlp1")
    g = attnres_graph()
    d = derive_for(g, ADAM, Assumptions(gradient_scale="init", depth_coherence=coherence), init_independent_of=())
    rules_ = parameterize(d, ADAM)
    slopes: dict[str, list[float]] = {name: [] for name in names}
    for k in range(2 * SETS):
        sizes: dict[str, list[float]] = {name: [] for name in names}
        for r in ratios:
            torch.manual_seed(k)
            model = GraphModel(g, d, rules_, Shape(dict(ATTNRES_BASE), {"width": r, "depth": r}, {"stack": 2}))
            (logits,), _ = model(torch.randint(0, 64, (4, 16)), record=True, retain_grad=True)
            F.cross_entropy(logits.flatten(0, 1), torch.randint(0, 64, (64,))).backward()
            for name in names:          # block 1's copy
                sizes[name].append(model.params[f"{name}__0"].grad.pow(2).mean().sqrt().item())
        for name in names:
            slopes[name].append(log_slope(ratios, sizes[name]))
    shift = -stack_depth(g.tensors["stack"])
    for name in names:
        representative, earliest = d.params[name].layer_grads
        exponent, old = _joint_slope(earliest, ratios), _joint_slope(representative + shift, ratios)
        mean = Mean.of(slopes[name])
        assert abs(mean.narrow().value - exponent) <= ATTNRES_SIZES + mean.band, (name, mean, exponent)
        assert mean.rejects(old, at=exponent), (name, mean, old)


def _query_gradient_gap(d, read: str, sources: Mono) -> Mono:
    """The derived gradient of ``read``'s query at its representative layer over its rule's at the stack read at
    ``sources``."""
    op, r = d.graph.tensors[read].producer, d.params[read]
    return (r.layer_grads[0] if r.layer_grads else r.grad) - d.grad[read] - rules.param_activation(
        op, [sources], d.assumptions)


def _writes_and_state(d, scale: str) -> tuple[Mono, Mono]:
    """The push's own depth sum of its writes (`Primitive.depth_share`: at init; in training its change's too) and the
    stack's state, at the gradient scale ``scale``."""
    push = d.graph.tensors["push"].producer
    share = primitives.of(push).depth_share(push, d)
    if scale == "init":
        return share.init, d.forward["stack"]
    return mono_max([share.init, share.change]), d.trained("stack")


@pytest.mark.parametrize("scale", ["training", "init"])
@pytest.mark.parametrize("norm", [True, False])
def test_a_query_sees_the_writes_where_the_loss_ignores_its_reads_scale(scale, norm):
    """`depth_read.STATE_DIRECTION`: under a norm the read's gradient is orthogonal to the state, so its query's
    gradient reads the stack at its writes' depth sum; a read whose scale the loss sees, at the state. At init the two
    differ along depth; in training the writes' changes reach the start. Stated on exactly the queries it moved."""
    from tensor_engine.primitives.depth_read import STATE_DIRECTION
    d = derive_for(_plain_stack(norm), ADAM, Assumptions(gradient_scale=scale))
    writes, state = _writes_and_state(d, scale)
    assert (writes != state) == (scale == "init")
    assert _query_gradient_gap(d, "read", writes if norm else state) == Mono()
    assert _query_gradient_gap(d, "read_out", writes) == Mono()          # the final read is under a norm in both
    moved = {name for name, stated in d.param_stated.items() if STATE_DIRECTION in stated}
    assert moved == ({"read", "read_out"} if norm else {"read_out"})


def _read_stack(read, norm: bool = True, frozen: tuple[str, ...] = ()) -> Graph:
    """A depth stack whose block reads it through ``read(g, stack, name)``, under a norm or not, as its output."""
    g = Graph()
    vocab, d_model = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d_model, "embed"), "stack", depth=L(1))

    def normed(x, name):
        return g.norm(x, name) if norm else x
    stack = g.depth_push(stack, g.linear(normed(read(g, stack, "read"), "ln"), d_model, "W_down"), "push")
    g.loss(g.linear(normed(read(g, stack, "read_out"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    g.freeze(*frozen)
    return g


@pytest.mark.parametrize("read, norm, frozen", [
    (lambda g, stack, name: g.linear(stack, g.dims["d_model"], name), True, ()),     # not the state's direction
    (lambda g, stack, name: g.depth_read(stack, name), False, ()),                  # every read's scale seen
    (lambda g, stack, name: g.depth_read(stack, name, zero_init=False), True, ("read", "read_out")),   # none trained
], ids=["linear reader", "profiled reads", "frozen queries"])
def test_only_a_trained_state_direction_read_the_loss_ignores_sees_the_writes(read, norm, frozen):
    """`solve.state_reads` moves only a trained parameter of an op declaring its output the state's direction
    (`Primitive.state_projection`) whose scale the loss ignores: a linear map of the stack under a norm (its gradient
    is orthogonal to W . state, not to the state), a read the loss sees and a frozen query keep the state, and
    `STATE_DIRECTION` is not stated."""
    from tensor_engine.primitives.depth_read import STATE_DIRECTION
    d = derive_for(_read_stack(read, norm, frozen), ADAM, Assumptions(gradient_scale="init"))
    writes, state = _writes_and_state(d, "init")
    assert writes != state and STATE_DIRECTION not in d.stated
    for name in {"read", "read_out"} - set(frozen):
        assert _query_gradient_gap(d, name, state) == Mono(), name


def test_reading_the_state_behind_a_norm_is_caught(monkeypatch):
    """The mutation `solve.read_states` corrects: the solver passing every query the stack's state moves the normed
    reads' init gradients up by exactly the state over the writes' sum."""
    from tensor_engine import solve
    monkeypatch.setattr(solve, "read_states", lambda *args: {})
    d = derive_for(_plain_stack(norm=True), ADAM, Assumptions(gradient_scale="init"))
    writes, state = _writes_and_state(d, "init")
    for read in ("read", "read_out"):
        assert _query_gradient_gap(d, read, writes) == state - writes != Mono(), read


def test_a_stack_whose_update_keeps_no_depth_sum_is_read_at_its_state():
    """A renormalised residual writing a depth stack bounds no sum of its writes (`Residual.depth_share`: not
    derived), so its reads' queries keep the state, stated as not derived (`solve.state_reads`)."""
    from tensor_engine.assumptions import UNDERIVED_DEPTH_SUM
    from tensor_engine.primitives.depth_read import STATE_DIRECTION
    g = Graph()
    vocab, d_model = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d_model, "embed"), "stack", depth=L(1))
    stack = g.residual(stack, g.linear(g.norm(g.depth_read(stack, "read"), "ln"), d_model, "W"), "res",
                       normalized="step")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    assert STATE_DIRECTION not in d.stated
    for read in ("read", "read_out"):
        assert _query_gradient_gap(d, read, d.forward["stack"]) == Mono(), read
        assert UNDERIVED_DEPTH_SUM in d.param_stated[read], read


def test_the_init_query_gradient_records_its_keys_crossover():
    """`depth_read.ORTHOGONAL_KEYS`: each query's init gradient carries claims.PROPAGATION_SPLIT's crossover on its
    "param" row, along depth (the keys' mean term leads; the CLT one holds below) where the sources, the base blocks
    and the start, reach the features, along width its mirror. Adam's eps is sized at the earliest layer, whose O(1)
    sources have no such term (`solve.earliest_layer`); SGD's rule, the training gradient's alone, reads no keys'
    term."""
    from tensor_engine import validate
    from tensor_engine.calculus import SGD
    from tensor_engine.exponents import mono_min
    from tensor_engine.solve import executed_eps_readings
    from tensor_engine.claims import PROPAGATION_SPLIT
    blocks, features = 2, dict(ATTNRES_BASE)["d_model"]
    g = validate.at_measurement(attnres_graph(), dict(ATTNRES_BASE), {"stack": blocks}, batch=4, seq=16)
    d = derive_for(g, ADAM, init_independent_of=())
    queries = [op.param.name for op in g.ops if op.kind == "depth_read"]
    readings, sizes = executed_eps_readings(d, ADAM, queries, frozenset())[:2]
    for name in queries:
        split = [c for c in d.crossovers["param", name] if c.claim == PROPAGATION_SPLIT.name]
        depth, width = sorted(split, key=lambda c: c.axis)
        assert (depth.axis, width.axis) == ("depth", "width")
        assert depth.holds == width.holds == "above"
        assert depth.crossover == pytest.approx(features / (blocks + 1)) == pytest.approx(1 / width.crossover)
        keys = rules.propagation_gain(stack_depth(g.tensors[name].producer.inputs[0]), n(1), Mono())
        for found in (depth, width):
            ray = {found.axis: Fraction(1)}
            assert (found.leading, found.dropped) == (keys.at(ray), min(t.at(ray) for t in keys.terms)), name
        earliest = [r.gradient for r in readings[name] if r.earliest]
        if earliest:        # a block's query: sized at its earliest layer, O(1) sources, no keys' crossover there
            assert sizes[name] == mono_min(earliest), name
        else:               # one layer: its two readings are the keys' two terms
            eps = d.params[name].eps_gradient
            assert {a - b for a in eps.terms for b in eps.terms} == {a - b for a in keys.terms for b in keys.terms}
    assert {name for name in queries if any(r.earliest for r in readings[name])} == {
        op.param.name for block in roles.blocks(g).values() for op in block.ops if op.kind == "depth_read"}
    sgd = derive_for(g, SGD, init_independent_of=()).crossovers
    assert not [c for key, found in sgd.items() if key[0] == "param" for c in found if c.claim == PROPAGATION_SPLIT.name]


def test_a_partial_sum_that_is_the_start_drops_to_the_writes_with_it():
    """`DepthRead.state_projection`: a partial sum that is the stack's start value has the start entry's key, so the
    projection off the state removes both and the query reads the writes; any other partial keeps its own scale."""
    d = derive_for(_read_stack(lambda g, stack, name: g.depth_read(stack, name, partial=g.tensors["embed"])), ADAM,
                   Assumptions(gradient_scale="init"))
    writes, state = _writes_and_state(d, "init")
    op = d.graph.tensors["read"].producer
    own = d.params["read"].grad - d.grad["read"]
    assert own == rules.param_activation(op, [writes, writes], d.assumptions)
    assert own != rules.param_activation(op, [writes, d.forward["embed"]], d.assumptions)
    assert primitives.of(op).state_projection(op, 0)[0] == (0, 1)
    other = _small_stack()[-1].producer
    assert primitives.of(other).state_projection(other, 0)[0] == (0,)


def _unwritten_read(frozen: bool = False, partial: bool = False) -> Graph:
    """A normed read of a depth stack nothing pushes to, with a partial sum of its own or not."""
    g = Graph()
    vocab, d_model = g.dim("vocab"), g.dim("d_model", width=1)
    tokens = g.input("tokens", vocab)
    stack = g.depth_stack(g.linear(tokens, d_model, "embed"), "stack", depth=L(1))
    other = g.scale(g.linear(tokens, d_model, "other"), n(Fraction(-1, 4)), "small") if partial else None
    read = g.depth_read(stack, "read", other, zero_init=not frozen)
    g.loss(g.linear(g.norm(read, "ln"), vocab, "unembed"), CROSS_ENTROPY)
    if frozen:
        g.freeze("read")
    return g


def test_a_trained_read_no_source_survives_the_projection_of_is_refused():
    """The read of a one-entry stack is that entry's direction: its query's gradient, orthogonal to it, sees no
    source (`solve.state_reads` refuses, not a silent state reading). A frozen query is derived."""
    with pytest.raises(DerivationError, match="no source survives the projection"):
        derive_for(_unwritten_read(), ADAM)
    assert "read" in derive_for(_unwritten_read(frozen=True), ADAM).params


def test_an_unwritten_stack_beside_its_own_partial_reads_the_partial():
    """g . (alpha_0 v_0 + alpha_1 v_1) = 0: with no writes the start's term is minus the partial's, so the query reads
    both inputs at the partial's scale, not the start's (a smaller partial: the two differ)."""
    d = derive_for(_unwritten_read(partial=True), ADAM, Assumptions(gradient_scale="init"))
    op = d.graph.tensors["read"].producer
    own = d.params["read"].grad - d.grad["read"]
    other, embed = d.forward["small"], d.forward["embed"]
    assert other != embed
    assert own == rules.param_activation(op, [other, other], d.assumptions)
    assert own != rules.param_activation(op, [embed, other], d.assumptions)


IDENTITY_SHAPE = ({"width": 2, "depth": 16}, {"stack": 2})       # d_model 64, 32 blocks


def query_gradient_ratios(sets: int, first: int = 0) -> dict[str, dict[str, Mean]]:
    """Over ``sets`` seeds from ``first`` at init (`attnres_graph` at its Adam parameterization and `IDENTITY_SHAPE`,
    the conformance case's loss): per query, the log of its executed gradient's RMS (the blocks' mean square, as
    `validate.measure`) over each reading's from the same pass's tensors, g isotropic in the read's complement over
    near-orthogonal keys: "writes", sum_pos |g|^2 sum_s |P v_s|^2 / (n^2 (N - 1)) with P off the state
    (`depth_read.STATE_DIRECTION`); "state", sum_pos |g|^2 |S|^2 / (n^2 N)."""
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import mean_loss
    g, d = attnres_adam()
    rules_ = parameterize(d, ADAM)
    reads = [op for op in g.ops if op.kind == "depth_read"]
    push = g.tensors["push"].producer
    logs: dict[str, dict[str, list[float]]] = {op.param.name: {"writes": [], "state": []} for op in reads}
    for k in range(first, first + sets):
        torch.manual_seed(k)
        model = GraphModel(g, d, rules_, Shape(dict(ATTNRES_BASE), AxisRatios(IDENTITY_SHAPE[0]), IDENTITY_SHAPE[1]))
        logits, rec = model(torch.randint(0, 64, (4, 16)), record=True, retain_grad=True)
        mean_loss(g, logits, torch.randint(0, 64, (4, 16)), 4).backward()
        start, entries = rec["embed"][0].detach().double(), [x.detach().double() for x in rec[push.inputs[1].name]]
        for op in reads:
            name = op.param.name
            grads = [p.grad for key, p in model.params.items() if key.rsplit("__", 1)[0] == name]
            sums = {"measured": 0.0, "writes": 0.0, "state": 0.0}
            for i, grad in enumerate(grads):
                layer = i if len(grads) > 1 else len(entries)          # the read after the blocks mixes them all
                partial = [rec[t.name][layer].detach().double() for t in op.inputs[1:]]
                v = torch.stack([start, *entries[:layer], *partial], 2)           # batch, positions, sources, features
                n, features = v.shape[2:]
                state = v.sum(2)
                along = (v * state.unsqueeze(2)).sum(-1) ** 2 / state.pow(2).sum(-1, keepdim=True)
                g2 = rec[op.output.name][i].grad.double().pow(2).sum(-1)
                sums["measured"] += grad.pow(2).mean().item()
                sums["writes"] += (g2 * (v.pow(2).sum(-1) - along).sum(2)).sum().item() / (n * n * (features - 1))
                sums["state"] += (g2 * state.pow(2).sum(-1)).sum().item() / (n * n * features)
            for reading in logs[name]:
                logs[name][reading].append(0.5 * math.log(sums["measured"] / sums[reading]))
    return {name: {reading: Mean.of(values) for reading, values in by.items()} for name, by in logs.items()}


def test_executed_query_gradients_are_their_sources_parts_orthogonal_to_the_state():
    """A mechanism check of `depth_read.STATE_DIRECTION` on the executed model, pooled over each query's blocks
    (`query_gradient_ratios`),
    tied to the shipped offsets' function (`depth_read.query_moments`, from the derivation's predicted RMS, pooled
    over the blocks by its consumers' gradients as the formulas pool by the executed ones): over the orthogonal-key
    "writes" formula each query's gradient is the keys' predicted term, over the "state" formula the predicted share,
    both within the conformance case's allowance and the seed sets' band (the attention reads sit above: their
    positions' gradients are not independent). The state reading fails the first, with power at its predicted value.
    The keys' 1 / N term is below this check's resolution: `tests/test_depth_read_moment.py` covers it.
    Null: seeds 0-7; the window was chosen on `query_gradient_ratios(16, first=100)`."""
    from tensor_engine.primitives.depth_read import query_moments
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tests.slope_null import SETS
    g, d = attnres_adam()
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(dict(ATTNRES_BASE), AxisRatios(IDENTITY_SHAPE[0]),
                                                          IDENTITY_SHAPE[1]))
    def pooled(name, cosines):
        moments = query_moments(model, g.tensors["stack"].producer, 16, cosines)[name]
        return 0.5 * math.log(sum(gradient * share for gradient, share in moments) / sum(m[0] for m in moments))

    for name, by in query_gradient_ratios(SETS).items():
        share = pooled(name, True)
        keys = share - pooled(name, False)
        writes, state = by["writes"].narrow(), by["state"].narrow()
        assert abs(writes.value - keys) <= ATTNRES_SIZES + writes.band, (name, writes, keys)
        assert abs(state.value - share) <= ATTNRES_SIZES + state.band, (name, state, share)
        assert state.rejects(keys - ATTNRES_SIZES, at=share), (name, state)


def _conditioned_stack(shared: bool) -> Graph:
    """A depth stack whose block multiplies its read by a projection of a conditioning input: computed once before the
    stream (``shared``, read by every block) or inside the block (one per layer)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)

    def projection():
        return g.linear(g.input("cond", vocab), d, "W_c")
    c = projection() if shared else None
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=L(1))
    h = g.mul(g.depth_read(stack, "read"), c if shared else projection(), "mix")
    stack = g.depth_push(stack, g.linear(h, d, "W_out"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("scale", ["init", "training"])
def test_a_shared_input_reads_one_earliest_copy_beside_the_later_copies_sum(scale):
    """`solve.earliest_layer`: a projection computed before the stream and read by every block has one gradient, the
    sum over the blocks' copies: the larger of the later copies' sum and the one earliest copy (the per-layer
    projection's earliest reading, which leads here), never the depth sum applied to that copy. It has no layer
    readings, so its eps is sized on that one gradient, not on the smaller sum of the later copies."""
    a = Assumptions(gradient_scale=scale)
    shared, own = (derive_for(_conditioned_stack(s), ADAM, a).params["W_c"] for s in (True, False))
    assert len(own.layer_grads) == 2 and own.eps_gradient == own.layer_grads[0], own    # one copy per layer
    assert shared.layer_grads == () and shared.grad == own.layer_grads[-1], (shared, own)
    assert shared.eps_gradient == shared.grad, shared


class _FusedUpBlock(nn.Module):
    """A block reading the stack with no norm after it into a fused projection split into two slices, summed (or
    multiplied: ``product``)."""

    def __init__(self, width: int, product: bool = False):
        super().__init__()
        self.width, self.product = width, product
        self.q = nn.Parameter(torch.zeros(width))
        self.up = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(width, width, bias=False)

    def forward(self, stack):
        a, b = self.up(depth_read(stack, self.q, None)).split(self.width, dim=2)
        return depth_push(stack, self.down(F.gelu(a) * b if self.product else F.gelu(a) + b))


class _FusedUpStack(nn.Module):
    def __init__(self, width: int, depth: int, product: bool = False):
        super().__init__()
        self.wte = nn.Embedding(64, width)
        self.blocks = nn.ModuleList([_FusedUpBlock(width, product) for _ in range(depth)])
        self.q_out = nn.Parameter(torch.zeros(width))
        self.ln_f = nn.RMSNorm(width)
        self.head = nn.Linear(width, 64, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.wte(idx))
        for block in self.blocks:
            stack = block(stack)
        return self.head(self.ln_f(depth_read(stack, self.q_out, None)))


def test_an_earliest_layer_that_gives_no_reading_is_reported_and_refuses_its_steps():
    """`solve.earliest_layer`: a block multiplying its own un-normed read has an earliest layer whose stream change
    diverges (its maps sized against the representative's 1/L). The derivation reports that the layer gives no reading
    (its representative readings stand), and an onset step there is refused (`solve.state`), not read at the
    representative alone."""
    from tensor_engine.frontend import trace
    from tensor_engine.onset import orders
    from tensor_engine.solve import DerivationError
    traced = trace(lambda width, depth: _FusedUpStack(width, depth, product=True),
                   lambda m: (torch.randint(0, 64, (2, 16)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    assert any("not settled, no reading taken" in issue for issue in d.issues), d.issues
    with pytest.raises(DerivationError, match="no reading taken"):
        orders(d, ADAM, damping=False)


def test_a_row_slice_keeps_each_layers_reading_for_its_eps():
    """`parts.slice_gradients`: a sliced block parameter whose layers read it differently keeps every layer's reading
    per slice, so a per-entry eps reads each slice's smallest (its largest alone would size eps above it)."""
    from tensor_engine.exponents import mono_min
    from tensor_engine.frontend import trace
    from tensor_engine.parts import sliced, slice_gradients
    from tensor_engine.solve import executed_eps_readings
    traced = trace(lambda width, depth: _FusedUpStack(width, depth), lambda m: (torch.randint(0, 64, (2, 16)),), None,
                   {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    (s,) = sliced(d.graph)
    slices = slice_gradients(d)[0][s.param]
    assert all(len(found) > 1 for found in slices), slices      # the layers read every slice differently
    readings = executed_eps_readings(d, ADAM, [s.param], frozenset({s.param}))[0][s.param]
    by_slice = [{r.gradient for r in readings if r.slice is not None and r.step is None and r.slice == reader}
                for reader in dict.fromkeys(r.slice for r in readings if r.slice is not None)]
    assert len(by_slice) == len(slices) and all(mono_min(found) in at for found, at in zip(slices, by_slice))


def test_both_executors_measure_the_layer_the_compared_reading_selects():
    """`validate.earliest_on`: an un-normed stack's block rows lead at their earliest layer along depth. The graph and
    module executors measure exactly the rows the compared reading selects at their earliest live copy (one copy, not
    a pool of the layers that would dilute it by L^1/2), the update rows at the same copy (`_update_checks` nets out
    that gradient), and `_checks` refuses a measurement made under another selection. The module steps under SGD: its head query's eps (Adam's) has max branches moving apart along depth,
    which `torch_bridge.param_groups` refuses to render."""
    from dataclasses import replace as replaced
    from tensor_engine import validate
    from tensor_engine.calculus import SGD
    from tensor_engine.frontend import trace
    ratios = (2, 4, 8)
    traced = trace(lambda width, depth: _FusedUpStack(width, depth), lambda m: (torch.randint(0, 64, (2, 16)),), None,
                   {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, SGD)
    earliest = validate.earliest_on(validate.gradient_reading(d, "init", True)[0], "depth", ratios)
    data, executed, *_ = validate._module_measure(
        lambda width, depth: _FusedUpStack(width, depth), lambda m: (torch.randint(0, 64, (2, 16)),), traced, d,
        parameterize(d, SGD), SGD, "depth", ratios, base_lr=1e-3, base_eps=validate.BASE_EPS,
        base_betas=validate.DEFAULT_BETAS, seeds=2, steps=1, device="cpu", stack_sizes={"depth": 2},
        gradient_scale="init")
    updated = {name for name in earliest if ("update", name) in data[ratios[0]]}
    assert executed.earliest == earliest and any(("param", name) in data[ratios[0]] for name in earliest), earliest
    assert updated, data[ratios[0]].keys()      # the update rows are read at the gradient rows' copy, one each
    assert not {(quantity, name) for name in earliest for quantity in ("param", "update")} & executed.varying
    graph = _plain_stack(norm=False)
    g, rules_, measured, graph_executed = validate.measure(graph, ADAM, "depth", ratios, dict(ATTNRES_BASE),
                                                           {"stack": 2}, batch=2, seq=4, seeds=2,
                                                           gradient_scale="init")
    selected = validate.earliest_on(validate.gradient_reading(g, "init", True)[0], "depth", ratios)
    assert graph_executed.earliest == selected != frozenset()
    assert not {(quantity, name) for name in selected for quantity in ("param", "update")} & graph_executed.varying
    with pytest.raises(ValueError, match="measured at the earliest layer"):
        validate._checks(g.graph, g, rules_, "depth", ratios, measured, "init",
                         replaced(graph_executed, earliest=frozenset()), step=1)


def test_each_onset_step_reads_every_layer():
    """`onset.Orders.layer_grad`: the AttnRes queries' step readings carry their earliest layer, so the damping gate
    sees the smallest live reading at the steps it executes: step 1's sizes their eps."""
    from tensor_engine.exponents import mono_min
    from tensor_engine.solve import executed_eps_readings
    d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale="init"), init_independent_of=())
    queries = [op.param.name for block in roles.blocks(d.graph).values() for op in block.ops if op.kind == "depth_read"]
    readings, sizes = executed_eps_readings(d, ADAM, queries, frozenset())[:2]
    for name in queries:
        first = [r.gradient for r in readings[name] if r.step == 1]
        assert any(r.earliest for r in readings[name] if r.step == 1) and mono_min(first) == sizes[name], name


def test_readings_not_derived_are_stated():
    """A random query is stated (`RANDOM_QUERY`); a multiplier on the pushed sums is derived. Negative control: the
    default graph and the plain stacks."""
    from tensor_engine.primitives.depth_read import RANDOM_QUERY
    cases = ((attnres_graph(), False), (_plain_stack(norm=True), False), (_plain_stack(norm=False), False),
             (attnres_graph(branch_scale=L("-1/2")), False), (attnres_graph(zero_init=False), True))
    for graph, expected in cases:
        assert (RANDOM_QUERY in derive_for(graph, ADAM).stated) == expected, graph


# ----- the executor against closed forms ------------------------------------------------------------------------------

def test_torch_functions_match_the_closed_forms():
    torch.manual_seed(0)
    x, y, z = (torch.randn(2, 3, 5, dtype=torch.float64) for _ in range(3))
    stack = depth_push(depth_push(depth_stack(x), y), z)
    assert stack.shape == (2, 3, 3, 5) and torch.equal(stack[:, :, 1], y)
    zero = torch.zeros(5, dtype=torch.float64)
    assert torch.allclose(depth_read(stack, zero), (x + y + z) / 3)                    # zero query: the mean
    p = torch.randn(2, 3, 5, dtype=torch.float64)
    assert torch.allclose(depth_read(stack, zero, p), (x + y + z + p) / 4)
    w = torch.randn(5, dtype=torch.float64)
    values = torch.stack([x, y, z], 2)
    keys = values / values.pow(2).mean(-1, keepdim=True).sqrt()
    alpha = torch.softmax((keys * w).sum(-1), dim=2)
    assert torch.allclose(depth_read(stack, w), (alpha.unsqueeze(-1) * values).sum(2))


@copied
def attnres_adam():
    """The block-AttnRes graph and its Adam derivation (for the tests that patch no engine rule)."""
    g = attnres_graph()
    return g, derive_for(g, ADAM)


def test_graph_model_runs_the_stack_once_per_block_and_predicts_the_read():
    """The executor grows the stack by one entry per block; at a zero query the read's mean square over `READ_SEEDS`
    models matches the prediction (the mean of uncorrelated entries: its RMS is sqrt(sum of the entries' squares) /
    entries). The block sums start at L^-1 of the embedding, so the state stays the embedding's and the read falls
    like 1/entries."""
    from tensor_engine.torch_model import GraphModel, Shape
    g, d = attnres_adam()
    rules_ = parameterize(d, ADAM)
    squares, predicted = {}, {}
    tests = 3       # each depth's read against its prediction, and the two depths' ratio
    for blocks in (2, 8):
        squares[blocks] = []
        for seed in range(READ_SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(g, d, rules_, Shape(dict(ATTNRES_BASE), {"width": 1, "depth": blocks / 2}, {"stack": 2}))
            _, rec = model(torch.randint(0, 64, (4, 16)), record=True)
            assert [t.shape[2] for t in rec["push"]] == list(range(2, blocks + 2))
            squares[blocks].append(rec["read_out"][0].detach().double().pow(2).mean().item())
        predicted[blocks] = model.predicted_rms(16)["read_out"][0] ** 2
        squares[blocks] = np.array(squares[blocks])
        # one model is one replicate (its width coordinates share the stack and are correlated); a seed's mean square
        # is skewed (~1 at 2 blocks), where the t band is liberal at this n: the bootstrap-t band
        low, high = bands.ratio_bootstrap(squares[blocks], np.ones(READ_SEEDS), predicted[blocks], tests)
        assert low <= squares[blocks].mean() <= high, (blocks, squares[blocks].mean(), predicted[blocks])
    low, high = bands.ratio_bootstrap(squares[8], squares[2], predicted[8] / predicted[2], tests)     # paired by seed
    assert low <= squares[8].mean() / squares[2].mean() <= high
    assert squares[8].mean() < 0.75 ** 2 * squares[2].mean()


# ----- the derivation -------------------------------------------------------------------------------------------------

DEGENERATE = re.compile(r"degenerate: norm (\S+) reads its input (\S+) below its own O\(1\) scale on the ray depth=1: ")


def eps_notes(d) -> set[str]:
    """The ops of d's eps crossovers, which must all be along depth: every norm reads the stack's state over n (L^-1 at
    init), every key of a partial or pushed sum a sum of branch outputs (L^-1), whose second moment a fixed eps
    outgrows. d's only issues are the norms reading a depth read reported degenerate on the depth ray (the read
    vanishes there: `desiderata.regimes`, a norm over a vanishing input)."""
    found = d.eps_crossovers()
    assert {axis for _, axis in found} <= {"depth"}, found
    reading = {(op.output.name, op.inputs[0].name) for op in d.graph.ops
               if op.kind == "norm" and op.inputs[0].producer.kind == "depth_read"}
    degenerate = [DEGENERATE.match(issue) for issue in d.issues]
    assert all(degenerate) and {m.groups() for m in degenerate} == reading and len(degenerate) == len(reading), d.issues
    return {tensor for tensor, _ in found}


def graph_eps(graph) -> set[str]:
    """The ops `eps_notes` expects: the norms reading a depth read and the reads whose keys normalise a sum of branch
    outputs (L^-1): an in-block partial sum or a pushed block's sum."""
    reads = {op.output.name for op in graph.ops if op.kind == "depth_read"}
    pushed = any(op.kind == "depth_push" for op in graph.ops)
    return ({op.output.name for op in graph.ops if op.kind == "norm" and op.inputs[0].name in reads}
            | {op.output.name for op in graph.ops if op.kind == "depth_read" and (pushed or len(op.inputs) == 2)})


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_block_attnres_gets_its_prenorm_twins_rules_under_either_depth_coherence(monkeypatch, opt):
    """At a zero query a read is exactly the stack's state over n and a norm follows every read, so Block AttnRes is a
    pre-norm residual net up to 1/n: every parameter gets the rule of the same module in its pre-norm twin
    (`AttnResGPT(attnres=False)`, no branch multiplier), whether the blocks' changes add coherently over depth or not;
    the zero-initialised queries the graph-built AttnRes's (`attnres_graph`); nothing is lazy."""
    twin = parameterize(derive_for(_traced_attnres(attnres=False).graph, opt), opt)
    built = parameterize(derive_for(attnres_graph(), opt), opt)["read_attn0"]
    tables = []
    for alignment in ("aligned", "independent"):
        patch_depth_coherence(monkeypatch, shared=alignment)
        d = derive_for(_traced_attnres().graph, opt)
        assert eps_notes(d) == graph_eps(d.graph) and d.lazy() == {}
        r = parameterize(d, opt)
        queries = {op.param.name for op in d.graph.ops if op.kind == "depth_read"}
        assert r.keys() - twin.keys() == queries
        for name in queries:
            assert (r[name].init_std, r[name].lr) == (None, built.lr), name
        assert {k: (r[k].init_std, r[k].lr) for k in twin} == {k: (v.init_std, v.lr) for k, v in twin.items()}
        tables.append({k: (v.init_std, v.lr) for k, v in r.items()})
    assert tables[0] == tables[1]


def test_block_attnres_with_a_derived_branch_multiplier():
    """A free multiplier on every sublayer's output, with inits independent of depth, takes the depth factor the
    branch outputs' init carries without one (L^-1, `test_block_attnres_gets_a_prenorm_transformers_rules_...`)."""
    fixed = parameterize(derive_for(attnres_graph(), ADAM), ADAM)
    free = derive_for(attnres_graph(branch_scale=None), ADAM, init_independent_of=("depth",))
    assert eps_notes(free) == graph_eps(free.graph)
    branches = {name: factor for name, factor in free.factors.items() if name.startswith("scale_")}
    assert branches and set(branches.values()) == {Mono.of(depth=fixed["W_o0"].init_std.get("depth"))}


def test_attnres_reports_its_stated_assumptions():
    from tensor_engine.primitives.depth_push import UNCORRELATED
    from tensor_engine.primitives.depth_read import QUERY_UPDATE
    stated = attnres_adam()[1].stated
    assert UNCORRELATED in stated and QUERY_UPDATE in stated


# ----- the frontend ---------------------------------------------------------------------------------------------------

class AttnResLayer(nn.Module):
    """One transformer layer whose two sublayers each read the depth stack and the block's partial sum (``attnres``),
    or the residual stream (its pre-norm twin, with the same module paths)."""

    def __init__(self, width: int, head_dim: int, attnres: bool = True):
        super().__init__()
        self.n_head, self.head_dim, self.width = width // head_dim, head_dim, width
        if attnres:
            self.q_attn = nn.Parameter(torch.zeros(width))
            self.q_mlp = nn.Parameter(torch.zeros(width))
        self.ln_attn = nn.RMSNorm(width)
        self.ln_mlp = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def attention(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.width, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, stack, partial):
        y = self.attention(self.ln_attn(depth_read(stack, self.q_attn, partial)))
        partial = y if partial is None else partial + y
        return partial + self.down(F.gelu(self.up(self.ln_mlp(depth_read(stack, self.q_mlp, partial)))))

    def residual(self, x):
        x = x + self.attention(self.ln_attn(x))
        return x + self.down(F.gelu(self.up(self.ln_mlp(x))))


class AttnResBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, layers: int, attnres: bool = True):
        super().__init__()
        self.attnres = attnres
        self.layers = nn.ModuleList([AttnResLayer(width, head_dim, attnres) for _ in range(layers)])

    def forward(self, stack):
        if not self.attnres:
            for layer in self.layers:
                stack = layer.residual(stack)
            return stack
        partial = None
        for layer in self.layers:
            partial = layer(stack, partial)
        return depth_push(stack, partial)


class AttnResGPT(nn.Module):
    """Block AttnRes: blocks of ``layers`` layers, one push per block, a final read before the output norm; or its
    pre-norm twin (``attnres`` False): the same modules on a residual stream."""

    def __init__(self, width: int, depth: int = 1, layers: int = 2, vocab: int = 64, head_dim: int = 16,
                 attnres: bool = True):
        super().__init__()
        self.attnres = attnres
        self.wte = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([AttnResBlock(width, head_dim, layers, attnres) for _ in range(depth)])
        self.q_out = nn.Parameter(torch.zeros(width)) if attnres else None
        self.ln_f = nn.RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.wte(idx)) if self.attnres else self.wte(idx)
        for block in self.blocks:
            stack = block(stack)
        return self.lm_head(self.ln_f(depth_read(stack, self.q_out, None) if self.attnres else stack))


def _traced_attnres(attnres: bool = True):
    from tensor_engine.frontend import trace
    return trace(lambda width, depth: AttnResGPT(width, depth, attnres=attnres),
                 lambda m: (torch.randint(0, 64, (2, 16)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


def test_frontend_traces_block_attnres_along_width_and_depth(monkeypatch):
    """The traced module derives the graph-built AttnRes's rules: its branch outputs (proj, down) init and lr L^-1.
    Its groups cover the base model. Its floored divisors and which are located match the graph-built model's at its
    measurement build: its norms' ends along depth are located (each reads a zero query's read of a stack pushed
    centred writes); its keys' are not (the blocks' sums have no base value), so a deeper build is refused, naming the
    keys alone and the check that admits them. `validate.own_floor_rows` executed at depth 3 (the shipped model of the
    traced graph there, its derived coefficients scaled to 3) holds every key: passed as confirmed at that build
    (`CheckReading.held_at`), the crossovers admit it alone (depth 4 stays refused). The full frontend call
    (`Traced.param_groups` on the whole model) still raises there, on q_out's eps (`OpenBranchConstants`: its envelope's
    branches move apart along depth and width alike, open constants refused at every build off the base, independent
    of the crossovers); the groups at depth 3 come from the low-level bridge (`torch_bridge.param_groups`) with q_out
    dropped. They and the init carry the Stated each admitted key rests on (the base build's none), and their
    depth-moving inits, lrs and eps are the base values times 3 to the rule's exponents.
    A trainable zero query's keys set no read's output at init (its weights are 1/n), so the norms after the reads are
    placed though the keys are not; in training they do.
    Negative controls: with the key epsilon raised above the keys' executed rows, the earlier reading (whose build
    executed the old epsilon) admits nothing, and a reading taken now holds none; the build stays refused."""
    from tensor_engine.assumptions import own_floor_rows as own_floor_rows_stated
    from tensor_engine.errors import OpenBranchConstants
    from tensor_engine.parameterization import crossings
    from tensor_engine.setup_plan import setup_plan
    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.validate import ShippedModel, at_measurement, own_floor_rows
    t = _traced_attnres()
    assert t.stacks == {"blocks": "depth"}
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("depth_stack") == 1 and kinds.count("depth_push") == 1 and kinds.count("depth_read") == 5
    start = next(op for op in t.graph.ops if op.kind == "depth_stack")
    assert start.attrs["depth"] == L(1)
    block = roles.blocks(t.graph)[start.output.name]
    assert sum(op.kind == "depth_read" for op in block.ops) == 4
    for opt in (ADAM, MUON):
        d = derive_for(t.graph, opt)
        assert eps_notes(d) == graph_eps(d.graph) and d.lazy() == {}
        built = parameterize(derive_for(attnres_graph(), opt), opt)
        r = parameterize(d, opt)
        branch = {name for name, rule in r.items() if rule.lr.get("depth")}
        assert branch == {f"blocks.0.layers.{i}.{m}.weight" for i in (0, 1) for m in ("proj", "down")}
        for name in branch:
            assert (r[name].init_std, r[name].lr) == (built["W_down0"].init_std, built["W_down0"].lr), name
        hidden = r["blocks.0.layers.0.qkv.weight"].lr
        assert r["blocks.0.layers.1.up.weight"].lr == hidden == built["W_q0"].lr
        assert r["blocks.0.layers.0.q_attn"].init_std is None
    d = derive_for(t.graph, ADAM)
    rules = parameterize(d, ADAM)
    groups = t.param_groups(AttnResGPT(32, 1), rules, {"width": 32, "depth": 1}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                            reference=t.bases, stock=True)
    assert sum(len(g["params"]) for g in groups) == len(list(AttnResGPT(32, 1).parameters()))

    def divisors(derivation, rules):
        order = {op.output.name: (k, op.kind) for k, op in enumerate(derivation.graph.ops)}
        past = {p.tensor: p for rule in rules.values() for p in rule.past_crossover}
        return past, [(order[name][1], p.at is None) for name, p in sorted(past.items(), key=lambda x: order[x[0]])]
    measured = derive_for(at_measurement(attnres_graph(), dict(ATTNRES_BASE), {"stack": 2}, batch=2, seq=16), ADAM)
    past, found = divisors(d, rules)
    assert found == divisors(measured, parameterize(measured, ADAM))[1]
    keys = {name for name, p in past.items() if p.at is None}
    kind = {op.output.name: op.kind for op in t.graph.ops}
    assert {kind[name] for name in keys} == {"depth_read"} and {kind[name] for name in past.keys() - keys} == {"norm"}
    for name in keys:
        op = t.graph.tensors[name].producer
        assert op.param.zero_init and op.param.trainable and not primitives.of(op).divisor_sets_output(op)
        assert depth_read_module._weights_read_keys(op, trained=True)
    for p in past.values():
        if p.at is not None:
            assert not crossings([p], {"width": 1, "depth": 3})[0], p
            assert crossings([p], {"width": 1, "depth": 2 * p.at})[0], p

    def refused(width, confirmed=None, depth=3):
        with pytest.raises(DerivationError, match="undetermined past crossover at depth an underived ratio") as found:
            t.param_groups(AttnResGPT(width, depth), rules, {"width": width, "depth": depth}, 1e-3, 1e-8,
                           base_betas=(0.9, 0.99), reference=t.bases, stock=True, confirmed=confirmed)
        assert set(re.findall(r"branch of (\S+) \(", str(found.value))) == keys, str(found.value)
        assert set(re.findall(r"; (\S+) is admitted where `validate.own_floor_rows`", str(found.value))) == keys
    refused(64)
    refused(32)
    shipped = ShippedModel(d, ADAM, batch=2, seq=16, inputs_are_data=True, ratios={"depth": 3})
    held = own_floor_rows(shipped).held_at
    assert keys <= held.held
    refused(32, held, depth=4)      # a reading at depth 3 admits no other build
    with pytest.raises(OpenBranchConstants, match="q_out.eps"):
        t.param_groups(AttnResGPT(32, 3), rules, {"width": 32, "depth": 3}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                       reference=t.bases, stock=True, confirmed=held)
    model = AttnResGPT(32, 3)
    _, at = t._check_built_at(model, {"width": 32, "depth": 3}, frozenset())
    every = dict(model.named_parameters())
    params = {name: p for name, p in every.items() if name != "q_out"}

    def bridged(params):
        return {g["name"]: g for g in param_groups(
            params, rules, at, 1e-3, 1e-8, base_betas=(0.9, 0.99), graph=t.graph, engine_name=t.engine_name,
            transposed=t.transposed, confirmed=held, build=t._build(model, at), branch_ratios=at, stock=True)}
    with pytest.raises(OpenBranchConstants, match="q_out.eps"):      # with q_out the bridge refuses as the frontend
        bridged(every)
    groups = bridged(params)
    assert groups.keys() == params.keys()
    admitted = {own_floor_rows_stated(name) for name in keys}
    assert all(set(g["stated"]) == {f"{s.name}: {s.statement}" for s in admitted} for g in groups.values())
    assert not any("stated" in g for g in t.param_groups(
        AttnResGPT(32, 1), rules, {"width": 32, "depth": 1}, 1e-3, 1e-8, base_betas=(0.9, 0.99), reference=t.bases,
        stock=True))
    assert admitted <= set(t.init_(AttnResGPT(32, 3), rules, {"width": 32, "depth": 3}, confirmed=held))
    assert not admitted & set(t.init_(AttnResGPT(32, 1), rules, {"width": 32, "depth": 1}))
    base = {name: value for name, _, value in t.init_plan(AttnResGPT(32, 1), rules, {"width": 32, "depth": 1})}
    deep_plan = setup_plan(t, model, rules, {"width": 32, "depth": 3}, confirmed=held, init=True)
    assert admitted <= set(deep_plan.stated)
    deep = {name: value for name, _, value in deep_plan.init}
    for layer in range(3):
        for name in branch:
            rule, key = rules[name], name.replace("blocks.0.", f"blocks.{layer}.")
            assert groups[key]["lr"] == pytest.approx(1e-3 * 3 ** rule.lr.get("depth"))
            assert groups[key]["eps"] == pytest.approx(1e-8 * 3 ** rule.eps.get("depth"))
            assert deep[key] == pytest.approx(base[name] * 3 ** rule.init_std.get("depth"), rel=1e-6)
    monkeypatch.setattr(depth_read_module, "KEY_EPS", 10.0)
    refused(32, held)       # the reading's build executed another key epsilon: it admits none now
    dominated = own_floor_rows(shipped)
    assert not keys & dominated.held and all(min(dominated.margins[name]) < 1 for name in keys)
    refused(32, dominated.held_at)


# ----- tensors read by every block of a stream (cross-layer reuse) ----------------------------------------------------

def cross_kv_graph(branch_scale=None):
    """An encoder (computed once) projected to ONE key/value pair that every decoder block's cross-attention reads
    (DeepSeek-V4.1-Flash's global KV; also any conditioning read by every block). Decoder residual multipliers derived
    unless given."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim, d_ff = g.dim("heads", width=1), g.dim("head_dim"), g.dim("d_ff", width=1)
    tokens = g.input("tokens", vocab)
    e = g.linear(tokens, d, "enc_embed")
    up = g.act(g.linear(g.norm(e, "enc_ln"), d_ff, "enc_up"), "gelu", name="enc_act")
    e = g.add(e, g.linear(up, d, "enc_down"), "enc_res")
    kv = g.norm(e, "kv_ln")
    k = g.norm(g.linear(kv, (heads, head_dim), "W_k"), "k_norm", over=(head_dim,), gain_dims=(head_dim,))
    v = g.linear(kv, (heads, head_dim), "W_v")
    h = g.stream(g.linear(tokens, d, "dec_embed"), "dec", depth=L(1))
    q = g.norm(g.linear(g.norm(h, "ln_x"), (heads, head_dim), "W_q"), "q_norm", over=(head_dim,), gain_dims=(head_dim,))
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs", mask="none"), v, "cross")
    h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_x", scale=branch_scale)
    m = g.act(g.linear(g.norm(h, "ln_mlp"), d_ff, "W_up"), "gelu", name="act")
    h = g.residual(h, g.linear(m, d, "W_down"), "res_mlp", scale=branch_scale)
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


OUTSIDE = ("W_k", "W_v", "k_norm", "kv_ln", "enc_res", "enc_down")


def test_a_tensor_read_by_every_block_sums_their_gradients():
    """The KV's gradient sums the L decoder blocks' contributions: alpha = 1 blocks (1/L each) give L^0 in training
    (coherent) and L^-1/2 at init (independent), not one block's 1/L."""
    d = derive(cross_kv_graph(), init_independent_of=("depth",))
    assert d.factors["res_x"] == L(-1)
    assert d.grad["W_q"].get("depth") == -1                       # inside the block: one block's gradient
    for name in OUTSIDE:
        assert d.grad[name].get("depth") == 0, name
    init = derive(cross_kv_graph(), Assumptions(gradient_scale="init"), init_independent_of=("depth",))
    for name in OUTSIDE:
        assert init.grad[name].get("depth") == Mono.of(depth="-1/2").get("depth"), name


# Finite-size allowance (`validate.off`): 2-16 blocks of a decoder, the sum over blocks' subleading terms; and the seeds
# giving every check k se within it (`validate.off`'s power rule)
OUTSIDE_SIZES, OUTSIDE_SEEDS = 0.2, 12


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_measured_gradients_of_a_tensor_read_by_every_block(opt):
    """Measured at init along depth (alpha = 1 decoder): the outside tensors' gradients fall as L^-1/2 (independent
    sum of L contributions of 1/L), as the engine now says; one block's contribution would be L^-1."""
    from tensor_engine.validate import conformance, expected_quantities, measured
    checks = {(c.quantity, c.name): c for c in conformance(
        cross_kv_graph(), opt, "depth", ratios=(1, 2, 4, 8),
        base={"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}, base_depth={"dec": 2}, batch=2,
        seq=8, seeds=OUTSIDE_SEEDS, gradient_scale="init")}
    assert measured(list(checks.values())) == expected_quantities(cross_kv_graph(), first_step=True)
    for name in ("W_k", "W_v", "k_norm", "kv_ln"):
        c = checks[("grad", name)]
        assert c.engine == pytest.approx(-0.5)
    outside = [checks[("grad", name)] for name in ("W_k", "W_v", "k_norm", "kv_ln")]
    assert off(outside + [checks[("param", name)] for name in ("W_k", "W_v")], OUTSIDE_SIZES) == []


def test_per_layer_ops_that_do_not_read_the_stream_are_in_the_block():
    """HDiT's AdaRMSNorm projections read the conditioning vector, not the stream: written inside the block, they
    are per-layer (own parameters per block) and the conditioning vector, computed before, is read by every block."""
    from tensor_engine.model_zoo.models import hdit_graph
    g = hdit_graph()
    enc = roles.blocks(g)["enc"]
    names = {op.output.name for op in enc.ops}
    assert {"enc.attn_norm.linear", "enc.ff_norm.one_plus"} <= names
    assert "map_out" not in names
    d = derive(g, init_independent_of=("depth_outer", "depth_mid"))
    assert d.grad["enc.attn_norm.linear"].get("depth_outer") == -1     # its own block's gradient
    assert d.grad["map_out"].get("depth_outer") == 0                    # L blocks x 1/L each (coherent)


def test_the_shared_attnres_derivation_equals_a_fresh_one():
    g, d = attnres_adam()
    fresh = derive_for(attnres_graph(), ADAM)
    assert attnres_adam()[0] is not g
    assert repr((d.issues, d.forward, d.delta, d.grad, d.stated, d.params, d.scales)) == repr(
        (fresh.issues, fresh.forward, fresh.delta, fresh.grad, fresh.stated, fresh.params, fresh.scales))
