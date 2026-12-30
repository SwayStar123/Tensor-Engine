"""The Tensor Programs limits of the frontier primitives (`Primitive.limit`) against finite-width execution.


Each case trains a graph that uses the primitives in the width limit (`tp.program.LimitModel`) and at finite widths
(`tp.finite`), under the engine's rules, and compares every tensor's RMS at every step (`tests/tp_checks.py`: converged
series only, tolerance from the number of independent entries). The limit of an op is a composition of series
operations (bilinear moments, smooth maps, fixed linear maps, a selection), so this checks the composition, the tape's
backward pass through it and the update rules acting on its parameters at once. The widths are two ratios of a base of
16-32 (the finite side), the particle count of the limit 32 per base unit.
"""
from fractions import Fraction

import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.physical_layout import PhysicalLayout

from .cached import cache
from .tp_checks import data



def pairwise_scores(g, heads):
    """A (query, key, heads) score tensor, built as attention builds it."""
    channel = g.dim("channel")
    q, k = (g.input(name, (heads, channel), encoding="dense") for name in "qk")
    return g.contract(q, k, channel, "scores")


# ----- one primitive per case: the repo's own conformance graphs, at small sizes ---------------------------------------


MHC_VIRTUAL = 32       # particles per base unit of the mHC comparisons: none of its Gaussian bases saturates (at 4: below)


def mhc(fn: str, **options):
    """`hyper_residual.conformance_graph` with ``fn`` for its feed-forward relu. Behind the relu's mask-error floor
    (`series.Kink`) the gate gradients are undetermined; the gelu case keeps the checks that need them decided."""
    from tensor_engine.primitives.hyper_residual import conformance_graph

    graph = conformance_graph(**options)
    for op in graph.ops:
        if op.kind == "act" and op.attrs["fn"] == "relu":
            op.attrs["fn"] = fn
    return graph


@cache
def _mhc_compare(virtual: int = MHC_VIRTUAL, fn: str = "relu"):
    """(derivation, `compare` rows) of the eps = 0 mHC graph after two Adam steps, shared by the tests that only read
    them."""
    from tensor_engine.tp.compare import compare

    tokens, targets, _ = data(positions=4)
    graph = mhc(fn, eps=0.0)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rows = compare(
        graph, derivation, parameterize(derivation, ADAM), ADAM,
        {"vocab": 16, "d": 8, "n": 4, "d_ff": 16}, tokens, targets, 2,
        base_depth={"stream": 2}, ratios={"depth": 1.0}, base_lr=0.02,
        virtual=virtual, sample=64, seed=0, base_eps=None,
    )
    return derivation, rows


def _buffer_limit_model(kind, attrs, *, growing=False, buffers=None, virtual=4):
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    source = graph.input("x", graph.dim("in"), encoding="dense")
    base = {"in": 6, "classes": 3}
    if growing:
        source = graph.linear(source, graph.dim("width", width=1), "lift")
        base["width"] = 2
    if kind == "rope":
        output = graph.rope(source, "mapped", over=source.dims[-1], **attrs)
    elif kind == "scale":
        output = graph.scale(source, Mono.of(width=Fraction(-1, 4)), "mapped", base_factor=1.7)
        output.producer.attrs.update(attrs)
    else:
        output = graph.offset(source, "mapped", table="table")
        output.producer.attrs.update(attrs)
    graph.loss(graph.linear(output, graph.dim("classes"), "readout"))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, base,
                       buffers=buffers, virtual=virtual, sample=16)
    return model, model.graph.tensors["mapped"].producer


# ----- routing (stacks of matrices and routed experts: tests/test_tp_grouped.py) ----------------------------------------

# the squares are skewed (~1.6-2.3), so their band is the bootstrap-t's, which needs 64 rows


# ----- coverage: every registered primitive has a limit, and a value check against finite width ---------------------

# Executed value comparisons: kind -> test.
def _stored(layout, *dims):
    graph = Graph()
    x = graph.input("x", dims, encoding="dense")
    x.layout = layout
    return x


def _extents(**sizes):
    from types import SimpleNamespace

    return SimpleNamespace(layout=SimpleNamespace(vsize=lambda dim: sizes[dim.name]))


def _physical_layout_cases():
    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    grid = _stored(("batch", feature, 3, 5), feature)
    packed = _stored(("batch", ("mul", feature, taps), 6), feature, taps)
    bare = _stored(None, feature)
    model = _extents(feature=2, taps=3)
    zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64)       # noqa: E731
    return [
        ("malformed physical layout", lambda: PhysicalLayout(_stored(("batch", "batch", feature), feature), model)),
        ("malformed physical layout", lambda: PhysicalLayout(_stored(("batch", 3), feature), model)),
        ("disagrees with the executed shape",
         lambda: PhysicalLayout(grid, model, ("batch", feature, 5, 3))),
        ("disagrees with the executed shape",
         lambda: PhysicalLayout(grid, model, ("batch", 15, feature))),
        ("physical extent 4 disagrees with 5", lambda: PhysicalLayout(grid, model).pack(zeros(2, 2, 3, 4))),
        ("physical layout rank does not match TP coordinates",
         lambda: PhysicalLayout(grid, model).pack(zeros(2, 2, 3, 5, 1))),
        ("physical feature extent 3 disagrees with", lambda: PhysicalLayout(grid, model).unpack(zeros(2, 3, 3, 5))),
        ("packed feature extent 7 does not match", lambda: PhysicalLayout(packed, model).unpack(zeros(2, 7, 6))),
        ("physical rank does not match its layout", lambda: PhysicalLayout(grid, model).unpack(zeros(2, 2, 3))),
        ("physical position extents are unverified",
         lambda: PhysicalLayout(bare, model, ("batch", feature, 3, 5)).physical(zeros(2, 15, 2))),
        ("physical positions do not match TP position count",
         lambda: PhysicalLayout(bare, model, ("batch", feature, 3, 5), (2, 2, 3, 5)).physical(zeros(2, 14, 2))),
    ]


ALIBI_BASE = {"vocab": 16, "d": 16, "heads": 2, "head_dim": 8}


def _alibi_attention(family=None):
    """Causal attention whose scores add the ALiBi bias, declared as a buffer with its width family."""
    from tensor_engine.buffers import AlibiSlopes

    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(x, (heads, head_dim), f"W_{name}") for name in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    family = family or AlibiSlopes(("tokens", 1))
    scores = g.offset(scores, "scores_alibi", buffer="alibi", family=family, physical_rank=4)
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "readout"), CROSS_ENTROPY)
    return g
