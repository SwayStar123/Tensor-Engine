"""A depth stack read at a zero query is its state (start + entries, a residual stream) over n: one-layer Block AttnRes
derives the coefficients of the pre-norm network it equals up to the reads' 1/n, whose norms then read fading inputs."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
from tensor_engine.claims.depthmix import DEPTHMIX_UNIFORM_WEIGHTS
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack, stack_depth

VOCAB, SEQ, BATCH = 64, 8, 2


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)))


class Block(nn.Module):
    def __init__(self, d, attnres):
        super().__init__()
        self.attnres, self.norm, self.mlp = attnres, nn.RMSNorm(d), MLP(d)
        self.query = nn.Parameter(torch.zeros(d)) if attnres else None

    def forward(self, x):
        if self.attnres:
            return depth_push(x, self.mlp(self.norm(depth_read(x, self.query))))
        return x + self.mlp(self.norm(x))


class Net(nn.Module):
    """Pre-norm MLP blocks on a residual stream, or the same blocks on a depth stack read at zero queries."""

    def __init__(self, width, depth, attnres):
        super().__init__()
        self.attnres = attnres
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width, attnres) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width)) if attnres else None
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        x = depth_stack(x) if self.attnres else x
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(depth_read(x, self.query) if self.attnres else x))


class PartialBlock(nn.Module):
    """Two sublayers on a depth stack, the second reading it with the block's partial sum (Kimi K3's `AttnResLayer`)."""

    def __init__(self, d):
        super().__init__()
        self.norm1, self.mlp1, self.norm2, self.mlp2 = nn.RMSNorm(d), MLP(d), nn.RMSNorm(d), MLP(d)
        self.q1, self.q2 = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))

    def forward(self, stack):
        partial = self.mlp1(self.norm1(depth_read(stack, self.q1)))
        partial = partial + self.mlp2(self.norm2(depth_read(stack, self.q2, partial)))
        return depth_push(stack, partial)


class PartialNet(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(PartialBlock(width) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.embed(idx))
        for block in self.blocks:
            stack = block(stack)
        return self.head(self.norm(depth_read(stack, self.query)))


def _derived(attnres, build=None):
    torch.manual_seed(0)
    traced = trace(build or (lambda width, depth: Net(width, depth, attnres)), lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    return derive_for(traced.graph, ADAM)


def test_attnres_derives_the_coefficients_of_its_prenorm_twin():
    """Every parameter the two networks share (all but the zero-init queries) gets the same init and lr, the branch
    outputs' depth factor included: what the reads' 1/n changes is removed by the norms after them."""
    stack, stream = (parameterize(_derived(a), ADAM, MultiplierFree()) for a in (True, False))
    shared = sorted(stream.keys() & stack.keys())
    assert len(shared) == len(stream), sorted(stream.keys() - stack.keys())
    for name in shared:
        assert (stack[name].init_std, stack[name].lr) == (stream[name].init_std, stream[name].lr), name


def test_the_reads_fade_along_depth_and_their_norms_report_it():
    """At a fixed embedding the reads are the state over n, L^-1: each norm after one reads a fading input, reported
    degenerate along depth (`regimes`: a norm's eps is its only O(1) scale), with its eps crossover stated; the
    pre-norm twin's stream does not fade."""
    stack, stream = _derived(True), _derived(False)
    reads = {op.output.name: op for op in stack.graph.ops if op.kind == "depth_read"}
    for name, op in reads.items():      # the state over n
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=stack_depth(op.inputs[0]))
        assert stack.forward[name] == stack.forward[op.inputs[0].name] + weight, name
    norms = {op.output.name for op in stack.graph.ops if op.kind == "norm" and op.inputs[0].name in reads}
    faded = {r.op for r, ray in stack.regimes().items() if ray == {"depth": 1}}
    assert faded == norms and norms <= {op for op, axis in stack.eps_crossovers() if axis == "depth"}
    assert stack.unresolved == stack.degenerate_issues() and len(stack.unresolved) == len(norms)
    assert not stream.unresolved


def _reads(d) -> list:
    return [op for op in d.graph.ops if op.kind == "depth_read" and op.param is not None]


def _singleton(op) -> bool:
    """A read of the stack's start alone: its first copy mixes one source (the embedding)."""
    return len(op.inputs) == 1 and op.inputs[0].producer.kind == "depth_stack"


def test_a_read_of_one_source_has_an_exactly_zero_query_gradient():
    """The first block's read mixes the embedding alone: its softmax over one source has a zero Jacobian, so its
    pseudo-query's gradient is exactly zero at init, while a read of two or more sources gets a nonzero one."""
    torch.manual_seed(0)
    net = Net(32, 2, True)
    F.cross_entropy(net(torch.randint(0, VOCAB, (BATCH, SEQ))).flatten(0, 1),
                    torch.randint(0, VOCAB, (BATCH * SEQ,))).backward()
    assert torch.equal(net.blocks[0].query.grad, torch.zeros_like(net.blocks[0].query))
    for query in (net.blocks[1].query, net.query):
        assert query.grad.abs().max() > 0


def test_a_pseudo_querys_p_eff_is_not_counted_so_its_meeting_is_left_undeclared():
    """A traced read records its query's uses per step (batch x positions, `Graph.base_uses`), but its sign read's
    P_eff is not derived (its cotangents are centred over the sources; a read of one source, the first block's, has
    an exactly zero query gradient): `finite_width.counted` declares none, and the declared derivation's step-one
    meeting stays unlocated (P_eff undeclared), never placed from the use count."""
    from tensor_engine import finite_width
    d = _derived(True)
    reads = _reads(d)
    assert reads and all(d.graph.base_uses[op.output.name] == BATCH * SEQ for op in reads)
    counted = finite_width.counted(d)
    assert not {op.output.name for op in reads} & counted.keys()
    declared = finite_width.declare(d, ADAM, counted, damping=0.0)
    for op in reads:
        steps = [c for c in declared.crossovers[("delta", op.output.name)] if c.tensor == op.output.name
                 and c.claim == "sign_update_coherence" and c.axis == "width" and c.regime == "step one"]
        assert steps and all(finite_width.unlocated(c, declared) for c in steps), op.output.name


@pytest.mark.parametrize("partial", [False, True])
def test_a_declared_p_eff_places_a_pseudo_querys_meeting_from_its_features(partial):
    """Under an explicit law (a user's declared P_eff) the query's update fan-in is its features
    (`DepthRead.update_fan_in`): in the sign limit its step-one meeting sits where the features reach pi P_eff / 2 - 1,
    at (pi P_eff / 2 - 1) / N_base along width, for a read of the stack and one adding the block's partial sum. Its
    past-step-one copy keeps the hard count, unknown here: the positions, not the fan-in, is what it lacks. A read of
    one source is left out: its query's gradient is zero."""
    import math
    from tensor_engine import finite_width
    from tensor_engine.effective_positions import declared
    d = _derived(True, PartialNet if partial else None)
    p_eff = 256.0
    reads = [op for op in _reads(d) if not _singleton(op)]
    assert any(len(op.inputs) == 1 for op in reads)
    assert any(len(op.inputs) == 2 for op in reads) == partial
    found = finite_width.declare(d, ADAM, {op.output.name: declared(p_eff, "a test's law") for op in reads},
                                 damping=0.0)
    for op in reads:
        features = d.graph.dims[op.output.dims[-1].name].base_size
        assert finite_width.fan_in(op, d.graph).base == features
        signs = {c.regime: c for c in found.crossovers[("delta", op.output.name)]
                 if c.tensor == op.output.name and c.claim == "sign_update_coherence" and c.axis == "width"}
        assert signs["step one"].crossover == pytest.approx((math.pi * p_eff / 2 - 1) / features, rel=1e-9)
        later = signs["past step one"]
        assert later.crossover is None and [(b.input, b.base) for b in later.base] == [("positions", None)]
