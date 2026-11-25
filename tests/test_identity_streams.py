"""Which streams carry their start's change to every view (`roles.identity_streams`), and the non-lazy rows reading it
(`solve._carry_start_change`): archfuzz seed 430's gainless pre-norm stacks."""
import itertools

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, roles, solve, trace
from tensor_engine.primitives import of
from tests.test_frontend_postnorm import PostNorm, example as post_norm_example
from tests.test_hyper_depth_tied import input_written_graph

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
    assert [of(op).keeps_stream(op) for op in updates(graph)] == keeps
    assert [t.name for t in roles.identity_streams(graph)] == (["stream"] if all(keeps) else [])


def test_a_hyper_residual_stream_is_no_identity_stream():
    graph = input_written_graph(Mono.of(depth=-1), False)
    assert [of(op).keeps_stream(op) for op in updates(graph)] == [False]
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


def test_an_identity_stream_carries_its_start_change(monkeypatch):
    """The control: the plain stack's norm reads its start's change, and without it the derivation moves."""
    derived = derive_for(stream_graph("plain"), ADAM)
    monkeypatch.setattr(roles, "identity_streams", lambda graph: frozenset())
    assert derived.carried_reads == {"pre": "stream"}
    assert summary(derived) != summary(derive_for(stream_graph("plain"), ADAM))


def archfuzz_stack(bias, gain, second, pooled):
    """Archfuzz seed 430's grid: ``x + Linear(LN(x))`` blocks (a branch bias, a LayerNorm gain, a second gained
    RMSNorm sublayer), the head reading every token or the last."""
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm, self.proj = nn.LayerNorm(width, elementwise_affine=gain), nn.Linear(width, width, bias=bias)
            if second:
                self.norm2, self.proj2 = nn.RMSNorm(width), nn.Linear(width, width, bias=False)

        def forward(self, x):
            x = x + self.proj(self.norm(x))
            return x + self.proj2(self.norm2(x)) if second else x

    class Stack(nn.Module):
        def __init__(self, width=16, depth=1):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 8)

        def forward(self, ids):
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x)
            return self.head(x[:, -1] if pooled else x)
    traced = trace(Stack, lambda model: (torch.randint(0, 32, (2, 6)),), None, {"ids": "BT"},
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
    if gain:
        assert derived.carried_reads == {} and uses == []
    else:
        assert set(derived.carried_reads) == norms and norms
        assert len(uses) == 1 and all(f"{name} (non-lazy, its stream" in uses[0] for name in norms)


BODIES = {
    "chain": lambda block, x: torch.roll(torch.relu(x), 1, -2),
    "parameterised": lambda block, x: torch.relu(block.inner(torch.relu(x))),
    "masked": lambda block, x: x * block.mask,
    "roll_difference": lambda block, x: x - torch.roll(x, 1, -2),
    "relu_difference": lambda block, x: torch.relu(x) - x,
}


def bodied_stack(body):
    """A stack of ``x + proj(body(x))`` blocks: ``body`` is what lies between the stream and ``proj``."""
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.inner, self.proj = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
            self.register_buffer("mask", torch.arange(6)[:, None] % 2 == 0)

        def forward(self, x):
            return x + self.proj(BODIES[body](self, x))

    class Stack(nn.Module):
        def __init__(self, width=16, depth=1):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
            self.head = nn.Linear(width, 8, bias=False)

        def forward(self, ids):
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x)
            return self.head(x)
    return trace(Stack, lambda model: (torch.randint(0, 32, (2, 6)),), None, {"ids": "BT"},
                 axes={"width": (16, 32), "depth": (1, 2)}).graph


def carried_kinds(body):
    graph = bodied_stack(body)
    reads = derive_for(graph, ADAM).carried_reads
    return sorted(op.kind for op in graph.ops if op.output.name in reads), sorted(set(reads.values()))


@pytest.mark.parametrize("body, kinds", [
    ("chain", ["act", "reshape", "spatial_transform"]),   # a relu, then a roll (its layout and its shift)
    ("parameterised", ["act"]),                           # the relu after `inner` reads no start change
    ("masked", ["scale"]),                                # a fixed mask: a scale of the start's change
    # two copies of one start's change meet at the difference (they can cancel: ``h - h``), which reads none
    ("roll_difference", ["reshape", "scale", "spatial_transform"]),
    ("relu_difference", ["act", "scale"]),
])
def test_a_start_change_flows_through_parameter_free_ops_until_a_parameter_or_a_meeting(body, kinds):
    assert carried_kinds(body) == (kinds, ["blocks.stream"])


def test_an_op_reading_an_unattained_claim_ends_the_chain(monkeypatch):
    """Its change is not known attained: neither it nor the ops after it read the start's change."""
    unattained = solve._unattained_inputs
    monkeypatch.setattr(solve, "_unattained_inputs", lambda graph, op, used: frozenset({0}) if op.kind == "act"
                        else unattained(graph, op, used))
    assert carried_kinds("chain") == ([], [])


@pytest.mark.parametrize("body", ["roll_difference", "relu_difference", "chain"])
def test_where_copies_of_one_start_meet_the_rules_are_left_unresolved(body):
    """At the difference the row has no lower bound (the copies can cancel): the issue names the premise and every
    rule's coefficients carry it, never a silent number."""
    derivation = derive_for(bodied_stack(body), ADAM)
    issues = [issue for issue in derivation.unresolved if "start-change copies not cancelling" in str(issue)]
    init = parameterize(derivation, ADAM)["embed.weight"].verification["init_std"]
    if body == "chain":
        assert derivation.met == {} and issues == []
    else:
        assert derivation.met == {"sub": "blocks.stream"} and len(issues) == 1 and "sub's change" in issues[0]
        assert issues[0] in init.issues


class GainlessBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + self.proj(self.norm(x))


BEFORE = {"scale": lambda stack, x: x * stack.factor, "roll": lambda stack, x: torch.roll(x, 1, -2)}


@pytest.mark.parametrize("before", BEFORE)
def test_a_fixed_transform_before_the_stream_passes_the_start_change_on(before):
    """A fixed per-position scale or a roll between the embedding and the stream is exact in its input's change: the
    start's change survives it, so the gainless stack's embedding still gets init 1 (it fell back to L^-1/2)."""
    class Stack(nn.Module):
        def __init__(self, width=16, depth=1):
            super().__init__()
            self.embed = nn.Embedding(32, width)
            self.blocks = nn.ModuleList(GainlessBlock(width) for _ in range(depth))
            self.head = nn.Linear(width, 8, bias=False)
            self.register_buffer("factor", torch.full((6, 1), 2.0))

        def forward(self, ids):
            x = BEFORE[before](self, self.embed(ids))
            for block in self.blocks:
                x = block(x)
            return self.head(x)
    traced = trace(Stack, lambda model: (torch.randint(0, 32, (2, 6)),), None, {"ids": "BT"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    assert derivation.params["embed.weight"].sigma.get("depth") == 0
    assert set(derivation.carried_reads) == {op.output.name for op in traced.graph.ops if op.kind == "norm"}

