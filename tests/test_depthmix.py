"""Depth mixing (Block Attention Residuals) and tensors read by every block of a stream.


* the depth_stack / depth_push / depth_read primitives: rules on small graphs (the stack's state, the sum of its
  entries, is a residual stream; a zero-query read is that state over n), the executor against closed forms, the
  derivation of a Block AttnRes decoder (a pre-norm transformer's rules under either depth coherence), the frontend
  tracing a plain nn.Module that calls the torch-level functions;
* a tensor computed outside a stream's block and read by every block (a global KV read by every decoder block):
  its gradient sums over the blocks (`solve._repeated_reads`), measured along depth;
* `roles.blocks`: per-layer ops inside a block that do not read the stream are repeated with the block.
"""
import re
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, MUON, Assumptions, Graph, Mono, derive, derive_for, parameterize, primitives, roles, rules,
                           rulelang)
from tensor_engine.exponents import mono_max
from tensor_engine.assumptions import NORM_EPS_NEGLIGIBLE, TESTED_USE_NONCANCELLATION
from tensor_engine.errors import DerivationError
from tensor_engine.claims.depthmix import DEPTHMIX_UNIFORM_WEIGHTS
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph, depth_read
from tensor_engine.primitives.depth_stack import depth_stack, stack_depth

from .cached import copied
from .patching import patch_depth_coherence

L = lambda p: Mono.of(depth=p)  # noqa: E731
n = lambda p: Mono.of(width=p)  # noqa: E731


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


@pytest.mark.parametrize("shared", [True, False])
def test_a_partial_sharing_the_stacks_source_is_no_independent_source(shared):
    """The init moment adds the partial's second moment to the stack's: a partial that is the stack's own entry (the
    executed zero-query read of (x, x) is x, RMS 1) refuses that sum; an independent one is predicted at 1/sqrt(2)."""
    from .lipschitz_harness import build
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    partial = x if shared else g.input("y", d, encoding="dense")
    read = g.depth_read(g.depth_stack(x, "stack"), "read", partial=partial)
    g.loss(g.linear(read, g.dim("out"), "W_out"))
    torch.manual_seed(0)
    v = torch.randn(4096, dtype=torch.float64)
    p = v if shared else torch.randn(4096, dtype=torch.float64)
    executed = depth_read(v.view(1, 1, 1, -1), torch.zeros(4096, dtype=torch.float64), p.view(1, 1, -1))
    model = build(g)
    if shared:
        assert executed.pow(2).mean().sqrt() == pytest.approx(v.pow(2).mean().sqrt())
        assert model.correlated["read"][0].sources == ("x",)
        with pytest.raises(DerivationError, match="correlated operands"):
            model.predicted_rms(2)
    else:
        assert "read" not in model.correlated
        assert model.predicted_rms(2)["read"] == pytest.approx([2 ** -0.5])
        assert executed.pow(2).mean().sqrt() == pytest.approx(2 ** -0.5, rel=0.05)


@pytest.mark.parametrize("zero_init", [True, False])
def test_a_partial_odd_against_the_stack_needs_the_zero_querys_fixed_weights(zero_init):
    """x (x . W y) is odd in W: a zero cross moment, enough for the init moment's sum only where the weights are fixed."""
    from .lipschitz_harness import build
    g = Graph()
    d = g.dim("d", width=1)
    x, y = (g.input(name, d, encoding="dense") for name in ("x", "y"))
    partial = g.mul(x, g.linear(y, d, "W"), "xy")
    g.loss(g.linear(g.depth_read(g.depth_stack(x, "stack"), "read", partial=partial, zero_init=zero_init),
                    g.dim("out"), "W_out"))
    model = build(g)
    assert [(c.sources, c.uncorrelated) for c in model.correlated["read"]] == [(("x",), True)]
    if zero_init:
        assert model.predicted_rms(2)["read"] == pytest.approx([2 ** -0.5])
    else:
        with pytest.raises(DerivationError, match="correlated operands"):
            model.predicted_rms(2)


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


def test_a_read_of_an_unwritten_stack_holds_its_query():
    """A softmax over the one entry of an unwritten stack weighs it 1 whatever the query: its gradient is exactly zero
    and the output does not depend on it (`DepthRead.flat_at`), so a zero-init query is held at zero, never stepped,
    as a frozen one is."""
    for frozen in (False, True):
        d = derive_for(_unwritten_read(frozen=frozen), ADAM)
        assert d.params["read"].mu is None and not d.graph.params["read"].trainable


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


# ----- the derivation -------------------------------------------------------------------------------------------------

DEGENERATE = re.compile(r"degenerate: norm (\S+) reads its input (\S+) below its own O\(1\) scale on the ray depth=1: ")


def eps_notes(d) -> set[str]:
    """The ops of d's eps crossovers, which must all be along depth: every norm reads the stack's state over n (L^-1 at
    init), every partial sum's key a sum of branch outputs (L^-1), whose second moment a fixed eps outgrows. d's only
    issues are the norms reading a depth read reported degenerate on the depth ray (the read vanishes there:
    `desiderata.regimes`, a norm over a vanishing input)."""
    found = d.eps_crossovers()
    assert {axis for _, axis in found} <= {"depth"}, found
    reading = {(op.output.name, op.inputs[0].name) for op in d.graph.ops
               if op.kind == "norm" and op.inputs[0].producer.kind == "depth_read"}
    degenerate = [DEGENERATE.match(issue) for issue in d.issues]
    assert all(degenerate) and {m.groups() for m in degenerate} == reading and len(degenerate) == len(reading), d.issues
    return {tensor for tensor, _ in found}


def graph_eps(graph) -> set[str]:
    """The ops `eps_notes` expects: the norms reading a depth read and the reads whose keys normalise an in-block
    partial sum (a sum of branch outputs at L^-1)."""
    reads = {op.output.name for op in graph.ops if op.kind == "depth_read"}
    return ({op.output.name for op in graph.ops if op.kind == "norm" and op.inputs[0].name in reads}
            | {op.output.name for op in graph.ops if op.kind == "depth_read" and len(op.inputs) == 2})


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


def test_frontend_traces_block_attnres_along_width_and_depth():
    """The traced module derives the graph-built AttnRes's rules: its branch outputs (proj, down) init and lr L^-1.
    Its groups cover the base model; a deeper one is refused, past its floored divisors' underived crossovers."""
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
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    groups = t.param_groups(AttnResGPT(32, 1), rules, {"width": 32, "depth": 1}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                            reference=t.bases, stock=True)
    assert sum(len(g["params"]) for g in groups) == len(list(AttnResGPT(32, 1).parameters()))
    with pytest.raises(DerivationError, match="undetermined past crossover at depth an underived ratio"):
        t.param_groups(AttnResGPT(64, 3), rules, {"width": 64, "depth": 3}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                       reference=t.bases, stock=True)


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


def test_a_tied_block_sums_a_tensor_read_by_every_block_coherently_at_init():
    """#309: decoder blocks sharing their matrices across depth (their gains' ones are the same in every block) have
    one init map, so the KV's init gradient adds the L blocks' 1/L coherently (L^0), not as independent draws (L^-1/2;
    a tied torch MLP stack reading one vector per block executes 0.68 -> 0.70 over L = 4 -> 64, untied 0.37 -> 0.09)."""
    g = cross_kv_graph()
    g.tie_depth("W_q", "W_o", "W_up", "W_down")
    init = derive(g, Assumptions(gradient_scale="init"), init_independent_of=("depth",))
    assert init.factors["res_x"] == L(-1)
    for name in OUTSIDE:
        assert init.grad[name].get("depth") == 0, name


def test_an_identical_write_leaves_a_sibling_branchs_reads_independent_at_init():
    """A decoder block writing a tied projection of a second outside tensor (one vector in every block,
    `roles.identical_writes`) beside its untied cross-attention: only the reads that write into the identical write
    sum coherently at init; the KV's stays the independent sum (L^-1/2), as without that write."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    tokens = g.input("tokens", vocab)
    kv = g.norm(g.linear(tokens, d, "enc_embed"), "kv_ln")
    k, v = g.linear(kv, (heads, head_dim), "W_k"), g.linear(kv, (heads, head_dim), "W_v")
    c = g.norm(g.linear(tokens, d, "cond_embed"), "c_ln")
    h = g.stream(g.linear(tokens, d, "dec_embed"), "dec", depth=L(1))
    q = g.linear(g.norm(h, "ln_x"), (heads, head_dim), "W_q")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.attend(g.softmax(scores, "probs", mask="none"), v, "cross")
    h = g.residual(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_x")
    h = g.residual(h, g.linear(c, d, "W_c"), "res_c")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    g.tie_depth("W_c")
    assert roles.depth_tied_residuals(g) == ["res_c"]
    init = derive(g, Assumptions(gradient_scale="init"), init_independent_of=("depth",))
    assert {name: init.grad[name].get("depth") for name in ("W_k", "W_v", "kv_ln", "c_ln")} == {
        "W_k": Fraction(-1, 2), "W_v": Fraction(-1, 2), "kv_ln": Fraction(-1, 2), "c_ln": 0}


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
