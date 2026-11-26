"""Which streams carry their start's change to every view (`roles.identity_streams`), and the non-lazy rows reading it
(`solve._carry`): archfuzz seed 430's gainless pre-norm stacks."""
import itertools
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, roles, solve, trace
from tensor_engine.primitives import of
from tests.test_frontend_postnorm import PostNorm, example as post_norm_example
from tests.test_hyper_depth_tied import input_written_graph
from tests.test_module_conformance import pre_norm_stack

UNCANCELLED = "attained change not cancelled"


def stream_graph(kind):
    """tokens -> embedding -> one block -> readout: a gainless pre-norm residual ("plain"), nGPT's normalised residual
    ("ngpt"), or a residual then a post-norm add the stream map continues ("mixed")."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.norm(h, "pre", gain=False), d, "W_pre"), "res",
                   normalized="step" if kind == "ngpt" else None)
    if kind == "mixed":
        h = g.residual(h, g.linear(h, d, "W_post"), "res2")
        h = g.stream_map(h, g.norm(h, "post"), "map")
    g.loss(g.linear(h, vocab, "unembed"))
    return g


def updates(graph):
    return [op for op in graph.ops if of(op).stream_role == "update"]


@pytest.mark.parametrize("kind, keeps", [("plain", [True]), ("ngpt", [False]), ("mixed", [True, True, False])])
def test_an_identity_stream_is_one_every_update_keeps(kind, keeps):
    graph = stream_graph(kind)
    assert [roles.keeps_stream(op) for op in updates(graph)] == keeps
    assert [t.name for t in roles.identity_streams(graph)] == (["stream"] if all(keeps) else [])


def test_a_hyper_residual_stream_is_no_identity_stream():
    graph = input_written_graph(Mono.of(depth=-1), False)
    assert [roles.keeps_stream(op) for op in updates(graph)] == [False]
    assert roles.identity_streams(graph) == frozenset()


def post_norm():
    return trace(PostNorm, post_norm_example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)}).graph


def summary(d):
    return {name: (p.sigma, p.mu) for name, p in d.params.items()}, sorted(s.name for s in d.stated)


@pytest.mark.parametrize("make", [lambda: stream_graph("ngpt"), lambda: stream_graph("mixed"), post_norm,
                                  lambda: input_written_graph(Mono.of(depth=-1), False)],
                         ids=["ngpt", "mixed", "post_norm", "hyper_residual"])
def test_a_mapped_stream_carries_nothing(make, monkeypatch):
    """Behind a map a change passes once only as a bound: no row reads a start's change, and the derivation is the one
    with no identity stream at all."""
    graph = make()
    derived = derive_for(graph, ADAM)
    monkeypatch.setattr(roles, "identity_streams", lambda graph: frozenset())
    assert derived.carried_reads == {}
    assert summary(derived) == summary(derive_for(graph, ADAM))


def _norm_row_and_premise(d) -> tuple[int, list[str]]:
    """The gainless norm's non-lazy row's alternatives, and the uncancelled readings stated of it."""
    built = d.desiderata_built if d.desiderata_built is not None else d.desiderata_builder()
    (row,) = [r for r in built if r.family == "non_lazy" and r.why.startswith("pre'")]
    uses = [use for s in d.stated if s.name == UNCANCELLED for use in s.statement.partition(":")[0].split("; ")]
    return len(row.alternatives), [use for use in uses if use.startswith("pre ")]


def test_an_identity_stream_carries_its_start_change(monkeypatch):
    """The control: the plain stack's norm reads its start's change, an extra alternative of its non-lazy row resting on
    the blocks' writes not cancelling it (stated); without it the row reads the stream's own channels only. (The rules
    agree: the row is slack at the derived point.)"""
    derived = derive_for(stream_graph("plain"), ADAM)
    monkeypatch.setattr(roles, "identity_streams", lambda graph: frozenset())
    plain = derive_for(stream_graph("plain"), ADAM)
    assert derived.carried_reads == {"pre": "stream"} and plain.carried_reads == {}
    (with_start, carried), (without, none) = _norm_row_and_premise(derived), _norm_row_and_premise(plain)
    assert with_start == without + 1
    assert carried == ["pre (non-lazy, its stream stream's start change)"] and none == []


def archfuzz_stack(bias, gain, second, pooled):
    """`pre_norm_stack`'s derivation, its head biased."""
    traced = trace(pre_norm_stack(bias, pooled, gain, second, head_bias=True),
                   lambda model: (torch.randint(0, 32, (2, 6)),), None, {"ids": "BT"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    return derive_for(traced.graph, ADAM)


@pytest.mark.parametrize("bias, gain, second, pooled", list(itertools.product((False, True), repeat=4)))
def test_the_embeddings_init_has_no_depth_factor(bias, gain, second, pooled):
    """It was L^-1/2 for every gainless stack and every biased pooled one: the norms' changes grew like L^1/2."""
    assert archfuzz_stack(bias, gain, second, pooled).params["embed.weight"].sigma.get("depth") == 0


@pytest.mark.parametrize("gain", [False, True])
def test_only_a_gainless_norm_reads_its_start_change(gain):
    """A gained norm's own change is its gain's update; a gainless one's non-lazy row reads the start's change, which
    rests on the blocks' writes not cancelling it (stated)."""
    derived = archfuzz_stack(False, gain, False, False)
    norms = {name for name in derived.forward if name.endswith("_norm")}
    uses = [s.statement for s in derived.stated if s.name == UNCANCELLED]
    if gain:      # (head.bias's attained change may charge the statement for its own unattained part)
        assert derived.carried_reads == {} and not any("its stream" in use for use in uses)
    else:
        assert set(derived.carried_reads) == norms and norms
        assert len(uses) == 1 and all(f"{name} (non-lazy, its stream" in uses[0] for name in norms)


def roll(x):
    return torch.roll(x, 1, -2)


# the parameter-free nonlinearity passing a change on: leaky_relu (its change has a lower bound,
# `act_leaky_relu_change_lower`); relu's drops the inactive half's and is only an upper bound, so it ends a chain
act = torch.nn.functional.leaky_relu
BEFORE = {    # between the embedding and the stream
    "none": lambda stack, e, ids: e,
    "scale": lambda stack, e, ids: e * stack.factor,
    "roll": lambda stack, e, ids: roll(e),
    "difference": lambda stack, e, ids: e - roll(e),
    "relu_difference": lambda stack, e, ids: act(e) - e,
    "linear": lambda stack, e, ids: stack.pre(act(e)),
    "tied": lambda stack, e, ids: e - stack.embed(torch.roll(ids, 1, -1)),     # one table read twice
}
BODIES = {    # between the stream and the block's write `proj`
    "norm": lambda block, x: block.norm(x),
    "chain": lambda block, x: roll(act(x)),
    "relu_chain": lambda block, x: roll(torch.relu(x)),
    "parameterised": lambda block, x: act(block.inner(act(x))),
    "masked": lambda block, x: x * block.mask,
    "concat": lambda block, x: block.wide(torch.cat([x, x], -1)),
    "difference": lambda block, x: x - roll(x),
    "relu_difference": lambda block, x: act(x) - x,
    "again": lambda block, x: (x - roll(x)) + roll(x),
    "square": lambda block, x: x * x,
}
HEADS = {"last": lambda x, x0: x, "skip": lambda x, x0: x - x0}    # what the head reads: the stream, or x_L - x_0


def stack(before="none", body="norm", head="last"):
    """embedding -> ``before`` -> blocks ``x + proj(body(x))`` (or "views": two writes, the second reading the first
    as the difference of two views) -> the head reading ``head``."""
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm = nn.LayerNorm(width, elementwise_affine=False)
            self.inner, self.proj = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.wide = nn.Linear(2 * width, width, bias=False)
            self.register_buffer("mask", torch.arange(6)[:, None] % 2 == 0)

        def forward(self, x):
            if body == "views":     # two views of the stream: x_k+1 - x_k is the first write
                y = x + self.proj(self.norm(x))
                return y + self.inner(y - x)
            return x + self.proj(BODIES[body](self, x))

    class Stack(nn.Module):
        def __init__(self, width=16, depth=1):
            super().__init__()
            self.embed, self.pre = nn.Embedding(32, width), nn.Linear(width, width, bias=False)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 8, bias=False)
            self.register_buffer("factor", torch.full((6, 1), 2.0))

        def forward(self, ids):
            x0 = x = BEFORE[before](self, self.embed(ids), ids)
            for block in self.blocks:
                x = block(x)
            return self.head(HEADS[head](x, x0))
    return trace(Stack, lambda model: (torch.randint(0, 32, (2, 6)),), None, {"ids": "BT"},
                 axes={"width": (16, 32), "depth": (1, 2)}).graph


def carried_kinds(body):
    graph = stack(body=body)
    reads = derive_for(graph, ADAM).carried_reads
    return sorted(op.kind for op in graph.ops if op.output.name in reads), sorted(set(reads.values()))


@pytest.mark.parametrize("body, kinds", [
    ("chain", ["act", "reshape", "spatial_transform"]),   # an act, then a roll (its layout and its shift)
    ("parameterised", ["act"]),                           # the act after `inner` reads no start change
    ("masked", ["scale"]),                                # a fixed mask: a scale of the start's change
    ("concat", ["concat"]),                               # both copies, in disjoint slots
    # two copies of one start's change meet at the difference (they can cancel: ``h - h``), which reads none
    ("difference", ["reshape", "scale", "spatial_transform"]),
    ("relu_difference", ["act", "scale"]),
])
def test_a_start_change_flows_through_parameter_free_ops_until_a_parameter_or_a_meeting(body, kinds):
    assert carried_kinds(body) == (kinds, ["blocks.stream"])


def test_an_upper_bounded_change_ends_the_chain():
    """relu's change is only bounded above (`act_lipschitz`): nothing after it reads the start's change."""
    assert carried_kinds("relu_chain") == ([], [])


def test_an_op_reading_an_unattained_claim_ends_the_chain(monkeypatch):
    """Its change is not known attained: neither it nor the ops after it read the start's change."""
    from tensor_engine.claims.attainment import Unattained
    inputs = Unattained.inputs
    monkeypatch.setattr(Unattained, "inputs", lambda self, op, used, direction: frozenset({0}) if op.kind == "act"
                        else inputs(self, op, used, direction))
    assert carried_kinds("chain") == ([], [])


def zeroed(product):
    """A gainless block whose write reads the norm plus a zero op of it (``product``: times it, beside another
    input's map)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    normed = g.norm(h, "pre", gain=False)
    zero = g.zero(normed, "z")
    written = (g.add(g.mul(normed, zero, "m"), g.linear(g.input("aux", g.dim("aux")), d, "side"), "w") if product
               else g.add(normed, zero, "w"))
    g.loss(g.linear(g.residual(h, g.linear(written, d, "W"), "res"), vocab, "unembed"))
    return derive_for(g, ADAM)


def test_an_op_that_never_changes_carries_no_copy():
    """The zero op's output never changes: adding it to the norm meets no second copy of the start's change."""
    derivation = zeroed(False)
    assert derivation.carried_reads == {"pre": "stream", "w": "stream"} and derivation.met == {}


def test_a_product_with_an_exact_zero_carries_nothing():
    """norm * 0 never changes: its change read at the zero's scale would be an upper bound, so none is carried."""
    derivation = zeroed(True)
    assert derivation.carried_reads == {"pre": "stream"} and derivation.met == {}


def test_a_zero_init_writer_before_the_stream_leaves_its_reader_non_whole():
    """``pre(W0 e)``, W0 zero-initialised: ``pre`` rests on W0's growth (not whole), so nothing is seeded."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    embedded = g.linear(g.input("tokens", vocab), d, "embed")
    fed = g.add(g.linear(g.linear(embedded, d, "W0", zero_init=True), d, "pre"),
                g.linear(g.input("aux", g.dim("aux")), d, "side"), "x0")
    h = g.stream(fed, "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.residual(h, g.linear(g.norm(h, "n", gain=False), d, "W"), "res"), vocab, "unembed"))
    derivation = derive_for(g, ADAM)
    assert derivation.carried_reads == {} and derivation.met == {}


EMBED, STREAM = "parameter embed.weight", "stream blocks.stream"
# (before, body, head) -> where copies of one source's change meet, at the op and every row below it: op -> sources
MEETINGS = {
    ("none", "difference", "last"): {"sub": (STREAM, EMBED)},
    ("none", "again", "last"): {"sub": (STREAM, EMBED), "add": (STREAM, EMBED)},
    ("none", "square", "last"): {"mul": (STREAM, EMBED)},
    ("none", "views", "last"): {},      # the sub reads the partial writes (`propagation_split`'s bound): no carry
    ("difference", "norm", "last"): {"sub": (EMBED,), "blocks_0_norm": (EMBED,)},
    ("relu_difference", "norm", "last"): {"sub": (EMBED,), "blocks_0_norm": (EMBED,)},
    ("tied", "norm", "last"): {"sub": (EMBED,), "blocks_0_norm": (EMBED,)},
    ("none", "norm", "skip"): {},       # likewise: x_L is partial
    ("none", "concat", "last"): {},
    ("none", "norm", "last"): {},
}


@pytest.mark.parametrize("case", MEETINGS)
def test_where_copies_of_one_change_meet_every_rule_is_left_unresolved(case):
    """Copies can cancel where they meet (a sum or a product; before the stream, in a block, a tied table, two views
    of the stream, x_L - x_0; a met output meets again): those rows read no lower bound, so the non_lazy-bound rules
    upstream rest on it and, through the LP, every rule; each carries the issue naming the premise."""
    derivation = derive_for(stack(*case), ADAM)
    assert derivation.met == MEETINGS[case]
    rules = parameterize(derivation, ADAM)
    flagged = [any("change copies not cancelling" in issue for issue in rule.verification["init_std"].issues)
               for rule in rules.values() if "init_std" in rule.verification]
    assert flagged and all(flagged) if derivation.met else not any(flagged)


@pytest.mark.parametrize("before", ["scale", "roll", "linear"])
def test_a_transform_before_the_stream_passes_the_start_change_on(before):
    """A fixed per-position scale or a roll between the embedding and the stream is exact in its input's change: the
    start's change reaches the norm, init 1 (was L^-1/2). A linear map's change is partial (its input-change term is
    `propagation_split`'s upper bound), so it seeds none; the init is 1 all the same."""
    graph = stack(before)
    derivation = derive_for(graph, ADAM)
    assert derivation.params["embed.weight"].sigma.get("depth") == 0 and derivation.met == {}
    norms = {op.output.name for op in graph.ops if op.kind == "norm"}
    assert set(derivation.carried_reads) == (set() if before == "linear" else norms)


def test_a_meeting_is_unresolved_whether_or_not_its_row_binds():
    """A slack met row could bind where the copies do not cancel: every trained parameter upstream of it is named,
    with no non_lazy-bound parameter at all."""
    derivation = derive_for(stack("difference"), ADAM)
    slack = replace(derivation, bound={**derivation.bound, "non_lazy": ()})
    named = {p for issue in solve._unresolved_meetings(slack) for p in issue.params}
    assert named == {"embed.weight"} and derivation.met
