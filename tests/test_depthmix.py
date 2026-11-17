"""Depth mixing (Block Attention Residuals) and tensors read by every block of a stream.


* the depth_stack / depth_push / depth_read primitives: rules on small graphs, the executor against closed forms,
  the derivation of a Block AttnRes decoder (no depth factor under either depth coherence), the frontend tracing a
  plain nn.Module that calls the torch-level functions;
* a tensor computed outside a stream's block and read by every block (a global KV read by every decoder block):
  its gradient sums over the blocks (`solve._repeated_reads`), measured along depth;
* `roles.blocks`: per-layer ops inside a block that do not read the stream are repeated with the block.
"""
import math
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, Assumptions, Graph, Mono, derive, derive_for, parameterize, primitives, roles, rules
from tensor_engine.validate import off
from tensor_engine.assumptions import TESTED_USE_NONCANCELLATION
from tensor_engine.claims.depthmix import DEPTHMIX_UNIFORM_WEIGHTS
from tensor_engine.exponents import ONE
from tensor_engine.graph import AVERAGED
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph, depth_read
from tensor_engine.primitives.depth_stack import EARLY_READS, DepthStack, depth_stack

from .cached import copied
from .patching import patch_depth_coherence
from .slope_null import Mean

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


def _small_stack(partial: bool = True):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    s = g.depth_stack(x, "stack", depth=L(1))
    b = g.linear(x, d, "W")
    h = g.depth_read(s, "read", partial=b if partial else None)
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

def test_zero_query_read_is_the_mean_of_its_sources():
    """Zero query: exactly uniform weights; the mean of n uncorrelated entries is n^-1/2 of them, the partial's share
    1/n."""
    g, s, b, h = _small_stack()
    op = h.producer
    ctx = _Ctx()
    assert rules.forward(op, [Mono(), Mono()], rules.ParamScales(None, n(-1)), ctx) == [L("-1/2"), L(-1)]
    random = rules.ParamScales(n(-0.5), n(-1))      # a random query: the weights depend on the sources (convex bound)
    assert rules.forward(op, [Mono(), Mono()], random, ctx) == [Mono(), Mono()]
    assert ctx.required and "logits are O(1) at init" in ctx.required[-1][1]


def test_read_change_is_bounded_by_its_sources_change_whatever_the_depth_coherence(monkeypatch):
    g, s, b, h = _small_stack()
    op = h.producer
    ctx = _Ctx()
    frozen = rules.ParamScales(None, None)
    # the stack's change passes as is (a convex combination), the partial's with its weight 1/n
    assert rules.delta(op, [Mono(), Mono()], [Mono(), Mono()], frozen, ctx) == [Mono(), L(-1)]
    for alignment in ("aligned", "independent"):
        patch_depth_coherence(monkeypatch, shared=alignment)
        assert rules.delta(op, [Mono(), Mono()], [Mono(), None], frozen, ctx) == [Mono()]


def test_depth_push_structural_tie_selects_the_stated_prop_policy(monkeypatch):
    """The graph-derived selector makes the stated PROP policy aligned for tied blocks and independent otherwise. Tied
    blocks' uniform reads average stack entries every layer writes through the tied weights: read as coherent averages
    (stated); with random queries the reads are convex bounds and the tied graph derives."""
    def tied_graph(random_queries):
        g = attnres_graph(zero_init=not random_queries)
        g.tie_depth(*{op.param.name for op in roles.blocks(g)["stack"].ops if op.param is not None})
        return g
    uniform = derive_for(tied_graph(False), ADAM)
    assert rules.coherent_average_names(uniform.assumptions) == ("read_attn0", "read_mlp0", "read_attn1", "read_mlp1",
                                                                  "read_out")
    assert "coherent averages" in {s.name for s in uniform.stated}
    untied, tied = derive_for(attnres_graph(zero_init=False), ADAM), derive_for(tied_graph(True), ADAM)
    assert untied.assumptions.depth_tied == ()
    assert tied.assumptions.depth_tied == ("push",)

    cases = (
        (untied, rules.Coherence.INDEPENDENT, L("-1/2")),
        (tied, rules.Coherence.ALIGNED, Mono()),
    )
    for derivation, coherence, expected in cases:
        push = next(op for op in derivation.graph.ops if op.kind == "depth_push")
        is_tied = rules.stream_depth_tied(push, derivation.assumptions)
        assert rules.depth_coherence(rules.Channel.PROP, is_tied) == coherence
        ctx = _Ctx()
        ctx.channel = rules.Channel.PROP
        ctx.assumptions = derivation.assumptions
        assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [expected]

    # A solver-visible consequence of the selected independent/aligned depth reading.
    # at the earliest entries: block 1's copy; the tied sum over the L copies reads each at it (over-stated, up to L)
    assert (untied.params["W_q0"].grad, tied.params["W_q0"].grad) == (n(-1), L(1) + n(-1))
    _representative(monkeypatch)
    assert derive_for(attnres_graph(zero_init=False), ADAM).params["W_q0"].grad == L(-1) + n(-1)
    assert derive_for(tied_graph(True), ADAM).params["W_q0"].grad == n(-1)


def _tied_attnres():
    g = attnres_graph()
    g.tie_depth(*{op.param.name for op in roles.blocks(g)["stack"].ops if op.param is not None})
    return g


def test_zero_query_reads_of_a_tied_stack_take_the_convex_bound():
    """A depth-tied stack's entries meet at init (`Assumptions.init_coherent`'s averaged count): a zero-query read is
    their scale (claims.DEPTHMIX_CONVEX_BOUND), not n^-1/2 of it (claims.DEPTHMIX_MEAN); the in-block partial still
    weighs 1/n."""
    tied, untied = (derive_for(g, ADAM) for g in (_tied_attnres(), attnres_graph()))
    for name in ("read_attn0", "read_mlp1", "read_out"):
        assert (untied.forward[name], tied.forward[name]) == (L("-1/2"), Mono())
    g, s, b, h = _small_stack(partial=True)
    ctx = _Ctx()
    ctx.assumptions = Assumptions(init_coherent=((h, (AVERAGED,)),))
    x, p = Mono.of(width=1), Mono.of(width=-1)
    weight = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=s.producer.attrs["depth"])
    assert rules.forward(h.producer, [x, p], rules.ParamScales(None, None), ctx) == [x, p + weight[0]]


def zero_query_reads(seeds) -> tuple[dict, dict]:
    """{(graph, read): Mean over ``seeds``} of the log-log slope of RMS(read) / RMS(embedding) along depth 2 .. 32 at
    init (`attnres_graph` and its tie, both at the untied parameterization; one seed per seed set), and the engine's
    exponents for each graph at that parameterization."""
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _inputs, _ratios
    from tests.slope_null import Mean, log_slope, predicted
    depths, names = (2, 4, 8, 16, 32), ("read_attn0", "read_out")
    d = derive_for(attnres_graph(), ADAM, init_independent_of=("depth",))
    rules_ = parameterize(d, ADAM)
    graphs = {"untied": attnres_graph(), "tied": _tied_attnres()}
    engine = {}
    for label, graph in graphs.items():
        forward = predicted(d, {}, "depth", graph=graph)
        engine.update({(label, name): forward["forward", name] - forward["forward", "embed"] for name in names})
    measured = {}
    for label, graph in graphs.items():
        runs = []
        for seed in seeds:
            sizes = {name: [] for name in names}
            for depth in depths:
                torch.manual_seed(seed)
                shape = Shape(dict(ATTNRES_BASE), _ratios("depth", depth / 2), {"stack": 2})
                with torch.no_grad():
                    _, rec = GraphModel(graph, d, rules_, shape)(None, record=True, inputs=_inputs(graph, shape, 2, 8))
                embed = rec["embed"][0].pow(2).mean().sqrt()
                for name in names:
                    sizes[name].append((rec[name][-1].pow(2).mean().sqrt() / embed).item())
            runs.append(sizes)
        measured.update({(label, name): Mean.of([log_slope(depths, run[name]) for run in runs]) for name in names})
    return measured, engine


# recorded offsets (regression tripwires, not tests of the exponent), measured on held-out seeds SETS .. 2 SETS - 1
ZERO_QUERY_OFFSETS = {("tied", "read_attn0"): Mean(0.179, 0.023, 7), ("tied", "read_out"): Mean(0.150, 0.023, 7),
                      ("untied", "read_attn0"): Mean(0.100, 0.0066, 7), ("untied", "read_out"): Mean(0.137, 0.0075, 7)}


@pytest.mark.slow
def test_measured_zero_query_reads_of_a_tied_stack_do_not_shrink():
    """Executor at init (`zero_query_reads`, SETS seed sets): each read's slope is at the exponent the engine derives
    for its graph (tied L^0, untied L^-1/2) and rejects the other graph's with power. Tied reads reach the entries'
    scale by L = 256; at L <= 32 every slope sits off its exponent beyond the band, gated around its recorded offset
    (`ZERO_QUERY_OFFSETS`, `slope_null.FINDING`)."""
    from tests.slope_null import SETS, misses
    measured, engine = zero_query_reads(range(SETS))
    for (label, name), mean in measured.items():
        other = "tied" if label == "untied" else "untied"
        assert mean.rejects(engine[other, name], at=engine[label, name]), (label, name, measured)
    assert not misses(measured, engine, ZERO_QUERY_OFFSETS)


def test_query_update_moves_the_weights_like_a_readout():
    """The query's update on the unit keys (Adam: gain d) changes the logits by mu + d; each weight by that / n, the
    read by that times the sources, coherent over them (activation alignment)."""
    g, s, b, h = _small_stack(partial=False)
    op = h.producer
    ctx = _Ctx()
    ctx.assumptions = Assumptions(update_alignment="sign")
    mu = n(-1)
    terms = rules.delta(op, [Mono()], [None], rules.ParamScales(None, mu, mu), ctx)
    assert terms == [Mono()]                                     # dl = mu + n = 1: dalpha * v summed coherently
    assert any("logits change by O(1)" in why for _, why in ctx.required)
    ctx.assumptions = Assumptions(update_alignment="sign", activation_alignment="independent")
    assert rules.delta(op, [Mono()], [None], rules.ParamScales(None, mu, mu), ctx) == [L("-1/2")]


def test_sign_query_reports_tested_use_noncancellation():
    op = _small_stack(partial=False)[-1].producer
    primitive = primitives.of(op)
    assert TESTED_USE_NONCANCELLATION in primitive.stated(op, Assumptions(update_alignment="sign"))
    assert TESTED_USE_NONCANCELLATION not in primitive.stated(op, Assumptions(update_alignment="independent"))


def test_backward_sends_each_source_its_weight_and_the_stack_passes_it_on():
    g, s, b, h = _small_stack()
    op = h.producer
    a = Assumptions()
    assert rules.backward(op, [Mono(), Mono()], n(-1), rules.ParamScales(None, n(-1)), None, a) == [n(-1) + L(-1)] * 2
    push = g.depth_push(s, b, "push").producer
    assert rules.backward(push, [Mono(), Mono()], n(-1), None, None, a) == [n(-1), n(-1)]
    assert rules.backward(s.producer, [Mono()], n(-1), None, None, a) == [n(-1)]


def test_push_sums_the_blocks_changes_by_channel_into_the_stacks_mixture(monkeypatch):
    """The stack's change is its uniform mixture's: a block's own update (shared) adds coherently over the n blocks,
    times 1/n (a block's change); a change inherited from the stack (prop) is a random sum (n^-1/2)."""
    g, s, b, h = _small_stack()
    push = g.depth_push(s, b, "push").producer
    ctx = _Ctx()
    for channel, expected in (("shared", Mono()), ("local", Mono()), ("prop", L("-1/2"))):
        ctx.channel = channel
        assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [expected], channel
    ctx.channel = "shared"
    patch_depth_coherence(monkeypatch, shared="independent")   # counterfactual change to the stated policy
    assert rules.delta(push, [Mono(), Mono()], [None, Mono()], None, ctx) == [L("-1/2")]
    assert rules.delta(s.producer, [Mono()], [Mono()], None, ctx) == [L(-1)]     # the first entry: 1/n of its change


def _representative(monkeypatch):
    """The engine without `DepthStack.earliest_gradient`: every gradient at the stack's typical entry's."""
    monkeypatch.setattr(DepthStack, "earliest_gradient", lambda self, op, g, reads: g)


WRITERS = ("embed", "sum_mlp1", "push", "W_down0", "W_q1")      # tensors and parameters writing into the stack


def test_the_reads_gradient_sums_over_its_copies_in_later_blocks(monkeypatch):
    """The typical entry (read at the representative block): every later copy of a read reads it, in training
    (coherent) n x (1/n) of a read's gradient, which the final read's 1/N share sets: 1/L per block; at init
    (independent) n^1/2 x (1/n), times the read's n^1/2 (its norm divides by its n^-1/2 scale): L^-1/2."""
    _representative(monkeypatch)
    for scale, expected in (("training", L(-1)), ("init", L("-1/2"))):
        d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale=scale), init_independent_of=("depth",))
        for name in WRITERS:
            assert d.grad[name] == n(-1) + expected, (scale, name)


def test_every_gradient_is_read_at_the_earliest_entries():
    """`depth_stack.EARLY_READS`: the early entries (the embedding, block 1's sum) are read by nearly every block, the
    read at block l weighing them 1/l. The per-copy gradient (L^-1 at init, L^-2 in training: the norm's gain 1) times
    the sum's gain squared (L, L^2) is O(1): L^1/2 above the typical entry at init (G_s ~ G_typ (L/s)^1/2,
    findings_log 2026-11-06), L in training (an upper bound: the coherent reading, `DEPTH_COHERENCE`). Every tensor
    writing into the stack is read there, block 1's parameters included."""
    for scale in ("init", "training"):
        d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale=scale), init_independent_of=("depth",))
        assert {name: d.grad[name] for name in WRITERS} == dict.fromkeys(WRITERS, n(-1)), scale
        assert EARLY_READS in d.stated, scale


def earliest_slopes(sets: int) -> dict[str, Mean]:
    """Over ``sets`` seeds at init, along depth 2 .. 16 (`attnres_graph` at its Adam parameterization, cross-entropy
    against uniform random classes): the slope of the embedding's gradient and of block 1's W_down0 and W_down1
    parameter gradients (`validate.measure` averages a block parameter over the layers)."""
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


def test_measured_earliest_gradients_are_flat_along_depth(monkeypatch):
    """Executor at init: the embedding's gradient and block 1's parameter gradients are at the derived exponent, and
    reject the typical entry's L^-1/2. Negative control: without `earliest_gradient` (`_representative`, the engine
    before `EARLY_READS`) the engine derives L^-1/2 for each, which the measurement rejects."""
    from tests.slope_null import SETS

    def exponents():
        d = derive_for(attnres_graph(), ADAM, Assumptions(gradient_scale="init"), init_independent_of=("depth",))
        return {"embed": d.grad["embed"].get("depth"),
                **{name: d.params[name].grad.get("depth") for name in ("W_down0", "W_down1")}}
    derived = exponents()
    measured = earliest_slopes(SETS)
    _representative(monkeypatch)
    old = exponents()
    assert set(derived.values()) == {0} and set(old.values()) == {Fraction(-1, 2)}
    for name, mean in measured.items():
        assert mean.narrow().within(derived[name]) and mean.rejects(old[name], at=derived[name]), (name, mean)


def test_readings_not_derived_are_stated():
    """Each configuration the earliest entries' reading does not derive states that its gradients may be under-stated:
    pushed entries below the first (a multiplier on the pushed sums; no norm after a read, `_plain_stack`) and random
    queries. Negative control: the default graph and the normed plain stack state neither."""
    from tensor_engine.primitives.depth_push import SMALLER_ENTRIES
    from tensor_engine.primitives.depth_read import RANDOM_QUERY
    cases = ((attnres_graph(), ()), (_plain_stack(norm=True), ()), (_plain_stack(norm=False), (SMALLER_ENTRIES,)),
             (attnres_graph(branch_scale=L("-1/2")), (SMALLER_ENTRIES,)), (attnres_graph(zero_init=False), (RANDOM_QUERY,)))
    for graph, expected in cases:
        stated = derive_for(graph, ADAM, init_independent_of=("depth",)).stated
        assert tuple(s for s in (SMALLER_ENTRIES, RANDOM_QUERY) if s in stated) == expected, graph


def test_smaller_entries_are_stated_with_the_upstream_frozen():
    """Every parameter but the reads' zero-init queries frozen: the frozen parameters upstream of the push still carry
    `SMALLER_ENTRIES` (a derivation's parameters include the frozen ones). Negative control: the normed stack."""
    from tensor_engine.primitives.depth_push import SMALLER_ENTRIES
    for norm, expected in ((False, True), (True, False)):
        graph = _plain_stack(norm)
        graph.freeze(*(name for name in graph.params if name not in ("read", "read_out")))
        assert (SMALLER_ENTRIES in derive_for(graph, ADAM, init_independent_of=("depth",)).stated) == expected, norm


def _plain_stack(norm: bool) -> Graph:
    """A depth stack whose block reads it once (zero query), with a norm after the read or none, then an MLP."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=L(1))
    h = g.depth_read(stack, "read")
    h = g.norm(h, "ln") if norm else h
    stack = g.depth_push(stack, g.linear(g.act(g.linear(h, d, "W_up"), "gelu", name="act"), d, "W_down"), "push")
    g.loss(g.linear(g.norm(g.depth_read(stack, "read_out"), "ln_f"), vocab, "unembed"))
    return g


def _query_reads() -> Graph:
    """A narrow depth stack: each block a norm of its read and a linear map, pushed; a final read into the head."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    stack = g.depth_stack(g.linear(g.input("tokens", vocab), d, "embed"), "stack", depth=L(1))
    stack = g.depth_push(stack, g.linear(g.norm(g.depth_read(stack, "read"), "ln"), d, "W"), "push")
    g.loss(g.linear(g.depth_read(stack, "read_out"), vocab, "unembed"))
    return g


# Finite-size allowance (`validate.off`) of the queries' gradients: d_model 8, 8-64 blocks, past the crossover at
# sources ~ features
QUERY_SIZES = 0.2


@pytest.mark.parametrize("axis", ["depth", "width"])
def test_a_querys_gradient_pairs_each_key_with_its_own_feature(axis):
    """A key is its source normalised, so g . v_s's own feature pairs with u_s's (g_i v_si^2 / rms): aligned over the n
    sources at init, it outgrows the independent sum (features x n)^1/2 / n once the sources outnumber the features.
    Along depth the final read's query gradient follows it (read independent, it was L^-1/2 short); along width the
    independent sum stays the larger (the negative control). A block's query is measured at block 2 (the first with a
    gradient) and read at the earliest gradient: along depth it is the over-statement `depth_stack.EARLY_READS` states,
    gated on its open side and seen."""
    from tensor_engine.bounds import UPPER
    from tensor_engine.primitives.depth_read import _EARLIEST_READ
    from tensor_engine.validate import Deviation, conformance, expect, stale
    checks = [c for c in conformance(_query_reads(), ADAM, axis, ratios=(1, 2, 4, 8), base={"vocab": 16, "d_model": 8},
                                     base_depth={"stack": 8}, seeds=48, gradient_scale="init")
              if (c.quantity, c.name) in (("param", "read"), ("param", "read_out"))]
    earliest = [Deviation("param", "read", UPPER, _EARLIEST_READ, axis="depth")]
    gated = expect(checks, earliest, axis)
    assert off(gated, QUERY_SIZES) == []
    if axis == "depth":
        assert stale([gated], earliest, QUERY_SIZES) == []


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
    return g, derive_for(g, ADAM, init_independent_of=("depth",))


def test_graph_model_runs_the_stack_once_per_block_and_predicts_the_read():
    """The executor grows the stack by one entry per block; at a zero query the measured read RMS matches the
    prediction (the mean of uncorrelated entries: sqrt(sum of the entries' squares) / entries, which falls like
    blocks^-1/2 once the block sums outnumber the embedding)."""
    from tensor_engine.torch_model import GraphModel, Shape
    g, d = attnres_adam()
    rules_ = parameterize(d, ADAM)
    reads = {}
    for blocks in (2, 8):
        torch.manual_seed(0)
        model = GraphModel(g, d, rules_, Shape(dict(ATTNRES_BASE), {"width": 1, "depth": blocks / 2}, {"stack": 2}))
        tokens = torch.randint(0, 64, (4, 16))
        _, rec = model(tokens, record=True)
        assert [t.shape[2] for t in rec["push"]] == list(range(2, blocks + 2))
        predicted = model.predicted_rms(16)
        measured = [t.pow(2).mean().sqrt().item() for t in rec["read_out"]]
        assert measured[0] == pytest.approx(predicted["read_out"][0], rel=0.15)
        reads[blocks] = (measured[0], predicted["read_out"][0])
    assert reads[8][0] / reads[2][0] == pytest.approx(reads[8][1] / reads[2][1], rel=0.1)
    assert reads[8][0] < 0.75 * reads[2][0]


# ----- the derivation -------------------------------------------------------------------------------------------------

GRAPH_NORMS = {"ln_attn0", "ln_attn1", "ln_mlp0", "ln_mlp1", "ln_f"}


def eps_notes(d) -> set[str]:
    """The ops of d's eps crossovers, which must all be along depth (and d has no issue): every norm reads a convex
    combination of the L blocks' outputs (L^-1/2 at init), whose second moment the norm's fixed eps outgrows."""
    found = d.eps_crossovers()
    assert d.issues == [] and {axis for _, axis in found} <= {"depth"}, (d.issues, found)
    return {tensor for tensor, _ in found}


def test_block_attnres_needs_no_depth_factor_under_either_depth_coherence(monkeypatch):
    """The reads are convex combinations: bounded by their sources at init and in their change, so no rule carries a
    depth factor, whether blocks' changes add coherently over depth or not (the convex bound is coherence-free).
    Hidden weights get muP's 1/n, the zero-initialised queries a readout's (lr 1/n), nothing is lazy."""
    tables = []
    for alignment in ("aligned", "independent"):
        patch_depth_coherence(monkeypatch, shared=alignment)
        d = derive_for(attnres_graph(), ADAM, init_independent_of=("depth",))
        assert eps_notes(d) == GRAPH_NORMS and d.lazy() == {}
        assert d.forward["read_attn0"] == L("-1/2") and d.delta["read_attn0"] == Mono()
        r = parameterize(d, ADAM)
        assert all(rule.lr.get("depth") == 0 for rule in r.values())
        assert (r["W_q0"].lr, r["W_down1"].lr) == (n(-1), n(-1))
        assert (r["read_attn0"].init_std, r["read_attn0"].lr, r["read_out"].lr) == (None, n(-1), n(-1))
        tables.append({k: (v.init_std, v.lr) for k, v in r.items()})
    assert tables[0] == tables[1]


def test_block_attnres_with_muon_and_a_derived_branch_multiplier():
    """Muon: the same picture. A free multiplier on every sublayer's output is a near gauge (the reads are scale
    invariant up to the embedding's share): the engine keeps it at 1, as K3."""
    d = derive_for(attnres_graph(), MUON, init_independent_of=("depth",))
    assert eps_notes(d) == GRAPH_NORMS and d.lazy() == {}
    assert all(rule.lr.get("depth") == 0 for rule in parameterize(d, MUON).values())
    free = derive_for(attnres_graph(branch_scale=None), ADAM, init_independent_of=("depth",))
    assert eps_notes(free) == GRAPH_NORMS
    assert set(free.factors.values()) == {Mono()}


def test_attnres_reports_its_stated_assumptions():
    from tensor_engine.primitives.depth_read import QUERY_UPDATE, UNCORRELATED
    stated = attnres_adam()[1].stated
    assert UNCORRELATED in stated and QUERY_UPDATE in stated


# ----- the frontend ---------------------------------------------------------------------------------------------------

class AttnResLayer(nn.Module):
    """One transformer layer whose two sublayers each read the depth stack and the block's partial sum."""

    def __init__(self, width: int, head_dim: int):
        super().__init__()
        self.n_head, self.head_dim, self.width = width // head_dim, head_dim, width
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


class AttnResBlock(nn.Module):
    def __init__(self, width: int, head_dim: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList([AttnResLayer(width, head_dim) for _ in range(layers)])

    def forward(self, stack):
        partial = None
        for layer in self.layers:
            partial = layer(stack, partial)
        return depth_push(stack, partial)


class AttnResGPT(nn.Module):
    """Block AttnRes: blocks of ``layers`` layers, one push per block, a final read before the output norm."""

    def __init__(self, width: int, depth: int = 1, layers: int = 2, vocab: int = 64, head_dim: int = 16):
        super().__init__()
        self.wte = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([AttnResBlock(width, head_dim, layers) for _ in range(depth)])
        self.q_out = nn.Parameter(torch.zeros(width))
        self.ln_f = nn.RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.wte(idx))
        for block in self.blocks:
            stack = block(stack)
        return self.lm_head(self.ln_f(depth_read(stack, self.q_out, None)))


def _traced_attnres():
    from tensor_engine.frontend import trace
    return trace(lambda width, depth: AttnResGPT(width, depth), lambda m: (torch.randint(0, 64, (2, 16)),), None,
                 {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})


def test_frontend_traces_block_attnres_along_width_and_depth():
    t = _traced_attnres()
    assert t.stacks == {"blocks": "depth"}
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("depth_stack") == 1 and kinds.count("depth_push") == 1 and kinds.count("depth_read") == 5
    start = next(op for op in t.graph.ops if op.kind == "depth_stack")
    assert start.attrs["depth"] == L(1)
    block = roles.blocks(t.graph)[start.output.name]
    assert sum(op.kind == "depth_read" for op in block.ops) == 4
    for opt in (ADAM, MUON):
        d = derive_for(t.graph, opt, init_independent_of=("depth",))
        assert eps_notes(d) == {"blocks.0.layers.0.ln_attn.weight", "blocks.0.layers.0.ln_mlp.weight",
                                "blocks.0.layers.1.ln_attn.weight", "blocks.0.layers.1.ln_mlp.weight",
                                "ln_f.weight"} and d.lazy() == {}
        r = parameterize(d, opt)
        assert all(rule.lr.get("depth") == 0 for rule in r.values())
        hidden = r["blocks.0.layers.0.qkv.weight"].lr
        assert r["blocks.0.layers.1.down.weight"].lr == hidden == (n(-1) if opt is ADAM else Mono())
        assert r["blocks.0.layers.0.q_attn"].init_std is None
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    groups = t.param_groups(AttnResGPT(64, 3), rules, {"width": 64, "depth": 3}, 1e-3, 1e-8, base_betas=(0.9, 0.99))
    assert sum(len(g["params"]) for g in groups) == len(list(AttnResGPT(64, 3).parameters()))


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
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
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
    from tensor_engine.validate import conformance, expected_quantities
    checks = {(c.quantity, c.name): c for c in conformance(
        cross_kv_graph(), opt, "depth", ratios=(1, 2, 4, 8),
        base={"vocab": 64, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}, base_depth={"dec": 2}, batch=2,
        seq=8, seeds=OUTSIDE_SEEDS, gradient_scale="init")}
    assert set(checks) == expected_quantities(cross_kv_graph())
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
    fresh = derive_for(attnres_graph(), ADAM, init_independent_of=("depth",))
    assert attnres_adam()[0] is not g
    assert repr((d.issues, d.forward, d.delta, d.grad, d.stated, d.params, d.scales)) == repr(
        (fresh.issues, fresh.forward, fresh.delta, fresh.grad, fresh.stated, fresh.params, fresh.scales))
