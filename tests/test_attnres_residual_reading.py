"""A depth stack read at a zero query is its state (start + entries, a residual stream) over n: one-layer Block AttnRes
derives the coefficients of the pre-norm network it equals up to the reads' 1/n, whose norms then read fading inputs."""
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


def _derived(attnres):
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, attnres), lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),),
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


def test_a_traced_pseudo_querys_sign_read_counts_its_terms_and_is_located_once_declared():
    """A traced read records its query's uses per step at the base build (batch x positions, `Graph.base_uses`); its
    sign read's P_eff is bounded by its gradient terms (a use per source mixed), so `finite_width.counted` declares it
    and the declared derivation locates its step-one sign-coherence meeting along width, where its fan-in is the
    features (`DepthRead.update_fan_in`; undeclared, no row read across it has an exponent)."""
    from tensor_engine import finite_width
    d = _derived(True)
    reads = [op for op in d.graph.ops if op.kind == "depth_read" and op.param is not None]
    assert reads and all(d.graph.base_uses[op.output.name] == BATCH * SEQ for op in reads)
    counted = finite_width.counted(d)
    (blocks,) = d.graph.base_depths.values()       # one stack, its base blocks
    declared = finite_width.declare(d, ADAM, counted, damping=0.0)
    for op in reads:
        sources = blocks + len(op.inputs)        # its entries (start and blocks), and the partial sum if any
        assert counted[op.output.name].inverse == 1 / (BATCH * SEQ * sources), op.output.name
        (step_one,) = [c for c in declared.crossovers[("delta", op.output.name)] if c.tensor == op.output.name
                       and c.claim == "sign_update_coherence" and c.axis == "width" and c.regime == "step one"]
        assert step_one.crossover is not None and finite_width.unlocated(step_one, declared) is None
        assert step_one.span[1] == step_one.crossover < float("inf")
