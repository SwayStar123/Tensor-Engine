"""Init moments along fixed axes (todo O20): `Primitive.predict` carries `along.Along`, so a read of copied or mixed
streams (mHC) has its second moments along the stream axis and unit scaling's op constants derive on those stacks
(the AttnRes stack, which has no such read, is checked the same way).
Every expectation is the engine's prediction against the executed `GraphModel`, within the sampling band of the inits
(`tests.bands.mean_rel`, Bonferroni over the tensors compared)."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, UnitInit, derive_for, parameterize
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import INDEPENDENT, UNDERIVED_MEAN, Along
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import norm, of
from tensor_engine.primitives.act import GAUSSIAN_INPUT, JOINTLY_GAUSSIAN, Act
from tensor_engine.primitives.attend import ATTENDED_INDEPENDENT
from tensor_engine.primitives.base import Moments, mix
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import STREAM_MOMENTS, Mix
from tensor_engine.primitives.norm import EXCHANGEABLE_GROUP, FIXED_GROUP_AT_MEAN, SHARED_GROUP_AT_MEAN
from tensor_engine.primitives.reshape import Reshape, _function_of
from tensor_engine.primitives.residual import Residual
from tensor_engine.primitives.route import TYPICAL_ROUTE_WEIGHTS
from tensor_engine.primitives.scale import Scale
from tensor_engine.primitives.sinkhorn import SINKHORN_QUADRATURE, UNIFORM_SINKHORN
from tensor_engine.provenance import count_grows
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import Context
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests import bands
from tests.cached import cache

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}
INITS, BATCH, SEQ = 192, 8, 8
RESOLUTION = 0.1        # the widest sampling band a comparison may have, relative on the mean square (5 % of the RMS)
ZERO = 1e-24            # a predicted zero's executed mean square: rounding squared, of unit-scale terms that cancel
FIXED = 1e-11           # a normalised tensor is one number at every init: its eps (1e-12) times E[1 / m], and rounding
# the widest band of an entry's moment along fixed axes, per mean square (per RMS for a mean): a floor against a
# comparison that claims nothing (past it zero-mean entries repeated along an axis pass as independent), not a power
# claim: an entry one draw per init dominates has a band of 0.7, and near-constant entries' covariance is not resolved
ALONG_RESOLUTION = 1.0
SHARED_DRAW = 0.25      # the band of a mean square that one draw per init dominates (a bias every position shares)
SIGNS = (1.0, -1.0, 1.0, -1.0)      # the loaded table of `_read`'s ``signed`` copies, along n: they cancel in pairs


# the weights of a read from a fresh map's n outputs z (independent, zero mean)
GATES = {
    "linear": lambda g, z, n: z,
    "sigmoid": lambda g, z, n: g.act(z, "sigmoid", name="gate"),                        # a nonzero mean
    "centred": lambda g, z, n: g.norm(z, "gate", gain=False, kind="layer", over=(n,)),  # they sum to 0
    "flipped": lambda g, z, n: g.offset(g.scale(g.act(z, "sigmoid", name="open"), Mono(), "closed", base_factor=-1.0),
                                        "gate", value=1.0),                             # 1 - sigmoid
    # tanh(softmax - 1/2): no rule derives the softmax's moments along n (at n = 2 the weights sum to 0)
    "balanced": lambda g, z, n: g.act(g.offset(g.feature_softmax(z, n, "share"), "shifted", value=-0.5), "tanh",
                                      name="gate"),
    # an RMSNorm over the n relu gates: its statistic over a fixed group ties them, not derived
    "normed": lambda g, z, n: g.norm(g.act(z, "relu", name="open"), "gate", gain=False, over=(n,)),
    # a slice of a longer stored bias: each gate adds its own entry
    "sliced": lambda g, z, n: g.bias(z, "gate", param_dims=(g.dim("stored"),),
                                     param_slice=(Fraction(0), Fraction(1, 2)), zero_init=False),
    # a fixed-size square draw used twice in series: its second use reads its own entries
    "reused": lambda g, z, n: g.linear(g.linear(z, (n,), "W_square"), (n,), "gate", shared="W_square"),
    # gelu of a LayerNorm over the n: bounded entries read jointly Gaussian
    "bounded": lambda g, z, n: g.act(g.norm(z, "centred", gain=False, kind="layer", over=(n,)), "gelu", name="gate"),
}


def _read(weights: str, dropped: bool = False, normed: bool = True, signed: bool = False) -> Graph:
    """A weighted sum over n exact copies of the embedding, by ``weights`` (`GATES`) of a fresh map of it (``normed``:
    of its LayerNorm, so the weights' scale does not vary with the embedding's); ``dropped``: the copies pass through a
    dropout, ``signed``: they are scaled by a loaded table (the buffer `_model` fills with `SIGNS`); neither derives
    an along."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    copies = g.expand(e, (n, d), "copies", new=(0,))
    w = GATES[weights](g, g.linear(g.norm(e, "ln", gain=False) if normed else e, (n,), "W_gate"), n)
    values = g.dropout(copies, 0.25, "dropped") if dropped else copies
    if signed:
        values = g.scale(copies, Mono(), "signed")
        values.producer.attrs.update(buffer="signs", buffer_axis=2, physical_rank=4)
    read = g.mix(w, values, n, "read")
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    return g


def _sum(kind: str) -> Graph:
    """A sum of tensors with means, of fresh maps a and b of the normalised embedding: ``kind`` "gates" (two sigmoid
    gates), "shifted" (a gate plus 1/2), "negated" (a + 1 through an RMSNorm of gain -1, plus b + 1), "dropped" (a
    gate plus a dropped one, whose mean no rule derives), "floored" (a LayerNorm, eps 1e-4, of 0.01 a + 3: its
    centred mean square is its eps) or "unresolved" (of 0.01 a + 1e9: its spread is below the mean ratio's rounding)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    a, b = g.linear(e, d, "W_a"), g.linear(e, d, "W_b")
    if kind in ("floored", "unresolved"):
        small = g.scale(a, Mono(), "small", base_factor=0.01)
        lifted = g.offset(small, "lifted", value=3.0 if kind == "floored" else 1e9)
        y = g.norm(lifted, "sum", gain=False, kind="layer", eps=1e-4)
    elif kind == "shifted":
        y = g.offset(g.act(a, "sigmoid", name="gate"), "sum", value=0.5)
    elif kind == "negated":
        y = g.add(g.norm(g.offset(a, "lifted", value=1.0), "negated", gain=False, constant_gain=-1.0),
                  g.offset(b, "other", value=1.0), "sum")
    else:
        other = g.act(b, "sigmoid", name="other")
        y = g.add(g.act(a, "sigmoid", name="gate"), g.dropout(other, 0.25, "dropped") if kind == "dropped" else other,
                  "sum")
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


def _residual(kind: str) -> Graph:
    """A stream of sigmoid gates (a mean of 1/2) plus a branch of its own fresh map: ``kind`` "gates" (sigmoid gates
    again), "dropped" (dropped ones, whose mean no rule derives) or "map" (the map: a derived zero mean)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    h = g.stream(g.act(g.linear(e, d, "W_a"), "sigmoid", name="gate"), "stream", depth=Mono.of(depth=1))
    z = g.linear(h, d, "W_b")
    other = z if kind == "map" else g.act(z, "sigmoid", name="other")
    y = g.residual(h, g.dropout(other, 0.25, "dropped") if kind == "dropped" else other, "sum")
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


def _overlapping_sum() -> Graph:
    """Z[:2] + Z[1:] of a fresh map's three entries: both summands read Z1, at different coordinates."""
    g = Graph()
    vocab, d, three, two = g.dim("vocab"), g.dim("d", width=1), g.dim("three"), g.dim("two")
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (three,), "W")
    low = g.slice(z, (two,), "low", select={0: (Fraction(0), Fraction(2, 3))})
    high = g.slice(z, (two,), "high", select={0: (Fraction(1, 3), Fraction(1))})
    g.loss(g.linear(g.add(low, high, "sum"), vocab, "head"), CROSS_ENTROPY)
    return g


def _overlapping_copies() -> Graph:
    """`_overlapping_sum`'s summands, each copied along a fixed axis first: both carry a covariance (their copies')."""
    g = Graph()
    vocab, d, three, two, k = g.dim("vocab"), g.dim("d", width=1), g.dim("three"), g.dim("two"), g.dim("k")
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (three,), "W")
    low = g.slice(z, (two,), "low", select={0: (Fraction(0), Fraction(2, 3))})
    high = g.slice(z, (two,), "high", select={0: (Fraction(1, 3), Fraction(1))})
    copied = [g.expand(part, (two, k), f"{part.name}_copies", new=(1,)) for part in (low, high)]
    g.loss(g.linear(g.add(*copied, "sum"), vocab, "head"), CROSS_ENTROPY)
    return g


def _apart_blocks() -> Graph:
    """A fresh map's first two entries, copied along a fixed axis, plus its other four regrouped as a square: the two
    read one source in different frames, at disjoint entries."""
    g = Graph()
    vocab, d, six, four, two, k = (g.dim("vocab"), g.dim("d", width=1), g.dim("six"), g.dim("four"), g.dim("two"),
                                   g.dim("k"))
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (six,), "W")
    low = g.slice(z, (two,), "low", select={0: (Fraction(0), Fraction(1, 3))})
    high = g.slice(z, (four,), "high", select={0: (Fraction(1, 3), Fraction(1))})
    square = g.reshape(high, (two, k), "square")
    g.loss(g.linear(g.add(g.expand(low, (two, k), "copies", new=(1,)), square, "sum"), vocab, "head"), CROSS_ENTROPY)
    return g


def _tied_uses() -> Graph:
    """One map W read by two uses laid out differently: ``za`` over the two uncorrelated rows of its input (a prefix
    axis h) and ``zb`` over the first row alone, so ``b = zb[1]`` is the entry ``a[0, 1]`` of ``a = za[0]``; the
    same two with the selected axis dropped (``row``, ``entry``: their frames' blocks narrowed instead)."""
    g = Graph()
    vocab, d, h, d2 = g.dim("vocab"), g.dim("d", width=1), g.dim("h", base_size=2), g.dim("d2", base_size=4)
    three, one = g.dim("three", base_size=2), g.dim("one", base_size=1)
    xa = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (h, d2), "WX")
    za = g.linear(xa, (three,), "W", over=(d2,))
    first = g.slice(xa, (d2,), "first", select={0: (Fraction(0), Fraction(1, 2))})
    zb = g.linear(first, (three,), "zb", shared="W", over=(d2,))
    g.slice(za, (one, three), "a", select={0: (Fraction(0), Fraction(1, 2))})
    g.slice(zb, (one,), "b", select={0: (Fraction(1, 2), Fraction(1))})
    g.slice(za, (three,), "row", select={0: (Fraction(0), Fraction(1, 2))})
    g.slice(zb, (), "entry", select={0: (Fraction(1, 2), Fraction(1))})
    g.loss(g.linear(zb, vocab, "head"), CROSS_ENTROPY)
    return g


def _copied_norm() -> Graph:
    """An RMSNorm (eps 1e-6) over the d copies of each of n centred relus (X = relu(Z) - E relu(Z): zero mean, no
    symmetric law), plus 1: the norm is the sign of X, of mean P(X > 0) - P(X < 0) = -0.31."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (n,), "W")
    x = g.offset(g.act(z, "relu", name="relu"), "centred", value=-1 / math.sqrt(2 * math.pi))
    normed = g.norm(g.expand(x, (n, d), "copies", new=(1,)), "normed", gain=False, over=(d,), eps=1e-6)
    g.loss(g.linear(g.offset(normed, "lifted", value=1.0), vocab, "head"), CROSS_ENTROPY)
    return g


def _reread_bias() -> Graph:
    """One stored bias draw added twice to a fresh map: x + 2 b."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), d, "W")
    once = g.bias(z, "once", param_name="b", zero_init=False)
    g.loss(g.linear(g.bias(once, "twice", param_name="b", zero_init=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _paired() -> Graph:
    """A fresh map's one entry concatenated with itself along features."""
    g = Graph()
    vocab, d, one, two = g.dim("vocab"), g.dim("d", width=1), g.dim("one"), g.dim("two")
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), (one,), "W")
    g.loss(g.linear(g.concat([z, z], (two,), "pair"), vocab, "head"), CROSS_ENTROPY)
    return g


def _attended(rectified: bool) -> Graph:
    """Attention over a fixed head_dim: queries, keys and values of three fresh maps (``rectified``: relu values)."""
    g = Graph()
    vocab, d, heads, head_dim = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    probs = g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",)), "probs")
    attn = g.attend(probs, g.act(v, "relu", name="rectified") if rectified else v, "attn")
    g.loss(g.linear(g.reshape(attn, (d,), "merge"), vocab, "head"), CROSS_ENTROPY)
    return g


def _score_bias(constant: bool, twice: bool = False) -> Graph:
    """Attention scores plus 1 (a mean of 1) plus a (bucket, head) table read by relative position: a random draw
    (``twice``: read again at the same pairs), or ``constant`` (a norm gain's ones, which that norm initialises)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads, head_dim, buckets = g.dim("heads", width=1), g.dim("head_dim"), g.dim("buckets", base_size=4)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    if constant:
        tied = g.norm(g.linear(h, (buckets, heads), "W_t"), "tied", over=(buckets, heads),
                      gain_dims=(buckets, heads), param_name="rel")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.offset(g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",)), "shifted",
                      value=1.0)
    index = [[min(abs(query - key), 3) for key in range(SEQ)] for query in range(SEQ)]
    biased = g.score_bias(scores, "biased", buckets, index, (heads,), zero_init=False, param_name="rel")
    if twice:
        biased = g.score_bias(biased, "rebiased", buckets, index, (heads,), zero_init=False, param_name="rel")
    out = g.reshape(g.attend(g.softmax(biased, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.add(out, g.linear(tied, d, "W_u"), "joined") if constant else out, vocab, "head"), CROSS_ENTROPY)
    return g


def _centred_copies(noise: bool) -> Graph:
    """A LayerNorm over the n copies of the embedding, along their own axis: centred, exact copies vanish; with a fresh
    map's independent entries added (``noise``) only the map's part is left (eps 1e3: the output's mean square is its
    centred one / eps, so a fixed group's statistic enters at its mean)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.expand(e, (d, n), "copies", new=(1,))
    if noise:
        x = g.add(x, g.linear(g.norm(e, "ln", gain=False), (d, n), "W_noise"), "noisy")
    y = g.norm(x, "centred", gain=False, kind="layer", over=(n,), **({"eps": 1e3} if noise else {}))
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


def _odd_read(skewed: bool) -> Graph:
    """A read of n copies of the embedding weighted by tanh of a LayerNorm, over a growing m, of a fresh map z
    (``skewed``: of relu(z), whose centred entries are skewed): its input's zero mean is derived either way."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.linear(g.norm(e, "ln", gain=False), (n, m), "W_gate")
    centred = g.norm(g.act(z, "relu", name="open") if skewed else z, "centred", gain=False, kind="layer", over=(m,))
    read = g.mix(g.act(centred, "tanh", name="gate"), g.expand(e, (n, d), "copies", new=(0,)), n, "read")
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    return g


def _negated_read() -> Graph:
    """A read of a fresh map's n entries (independent along n) by another's, the constant -1 fused into it (as the
    frontend fuses a traced -mix)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    read = g.mix(g.linear(x, (n,), "W_gate"), g.linear(x, (n, d), "W_values"), n, "read")
    read.producer.attrs["base_factor"] = -1.0
    g.loss(g.linear(read, vocab, "head"), CROSS_ENTROPY)
    return g


def _projection(n: int = 6, dropped: bool = False) -> Graph:
    """relu(B * Z): an n x n Sinkhorn B of a fresh map's logits (``dropped``: through a dropout, which derives no
    along) times another fresh map's Z."""
    g = Graph()
    vocab, d, dim = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=n)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    logits = g.linear(x, (dim, dim), "W")
    B = g.sinkhorn(g.dropout(logits, 0.25, "dropped") if dropped else logits, dim, dim, "B", eps=0.0)
    g.loss(g.linear(g.act(g.mul(B, g.linear(x, (dim, dim), "V"), "scaled"), "relu", name="act"), vocab, "head"),
           CROSS_ENTROPY)
    return g


def _rectangular() -> Graph:
    """A Sinkhorn over (r, c) of different fixed sizes, which its builder cannot tell from a square one."""
    g = Graph()
    vocab, d, r, c = g.dim("vocab"), g.dim("d", width=1), g.dim("r"), g.dim("c")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.sinkhorn(g.linear(x, (r, c), "W"), r, c, "B", eps=0.0), vocab, "head"), CROSS_ENTROPY)
    return g


def _tied_gain() -> Graph:
    """Gates reading n copies of the embedding through an RMSNorm over (n, d) whose gain is a bias's parameter, drawn at
    random at the bias (its first use): the gain varies along n."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(e, "ln", gain=False)
    biased = g.bias(g.linear(x, (n, d), "W_b"), "b", dims=(n, d), zero_init=False)
    normed = g.norm(g.expand(e, (n, d), "copies", new=(0,)), "normed", over=(n, d), gain_dims=(n, d), param_name="b")
    read = g.mix(g.act(g.linear(x, (n,), "W_gate"), "sigmoid", name="gate"), normed, n, "read")
    g.loss(g.linear(g.add(read, g.linear(biased, d, "W_x"), "sum"), vocab, "head"), CROSS_ENTROPY)
    return g


def _constant_bias(gate: bool) -> Graph:
    """A bias whose parameter a norm's gain initialises (ones: a known constant, no draw), added to sigmoid gates (a
    mean of 1/2) or to a fresh map's zero-mean entries."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=True, param_name="b")
    z = g.linear(x, d, "W")
    biased = g.bias(g.act(z, "sigmoid", name="gate") if gate else z, "biased", param_name="b", zero_init=False)
    g.loss(g.linear(biased, vocab, "head"), CROSS_ENTROPY)
    return g


def _masked() -> Graph:
    """A fresh map's entries offset by -inf (a mask)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.offset(g.linear(x, d, "W"), "masked", value=-math.inf), vocab, "head"), CROSS_ENTROPY)
    return g


def _fixed_features() -> Graph:
    """A hyper-residual over streams whose features have a fixed size: copies of a fixed-size embedding."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d"), g.dim("n"), g.dim("m", width=1)
    tokens = g.input("tokens", vocab)
    x = g.norm(g.linear(tokens, m, "wide"), "ln", gain=False)
    X = g.stream(g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    B = g.sinkhorn(g.linear(x, (n, n), "W_res"), n, n, "B", eps=0.0)
    C = g.act(g.linear(x, (n,), "W_post"), "sigmoid", name="C")
    X = g.hyper_residual(X, B, C, g.linear(x, d, "W_branch"), "res")
    g.loss(g.linear(X, vocab, "head"), CROSS_ENTROPY)
    return g


def _square(kind: str) -> Graph:
    """mHC's (n, n) maps, a dim twice in one tensor (its axes told apart by position): ``kind`` "normed" (a LayerNorm
    over the last n of a fresh map, each row centred apart) or "biased" (a fresh map plus a bias over the last n, one
    draw along the first), either the weights of a read of n copies of the embedding with targets; "sinkhorn" (a
    Sinkhorn of the biased logits, invariant to the bias's shift per column) or "rows" (a LayerNorm over the last n of
    n copies of a fresh vector along the first, eps 1e3 as noisy_copies': each row centred is the vector's)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(e, "ln", gain=False)
    if kind == "rows":
        rows = g.expand(g.linear(x, (n,), "W_v"), (n, n), "rows", new=(0,))
        g.loss(g.linear(g.norm(rows, "centred", gain=False, kind="layer", over=(n,), eps=1e3), vocab, "head"),
               CROSS_ENTROPY)
        return g
    W = g.linear(x, (n, n), "W_M")
    M = (g.norm(W, "M", gain=False, kind="layer", over=(n,)) if kind == "normed"
         else g.bias(W, "M", dims=(n,), zero_init=False))
    if kind == "sinkhorn":
        B = g.sinkhorn(M, n, n, "B", eps=0.0)
        y = g.act(g.mul(B, g.linear(x, (n, n), "V"), "scaled"), "relu", name="act")
    else:
        y = g.mix(M, g.expand(e, (n, d), "copies", new=(0,)), n, "read")
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


def _carved(consumer: str) -> Graph:
    """A fresh map's k entries copied along a growing axis c, regrouped so that fixed axes n are carved out of c:
    entries along them repeat, as many fixed entries as the input's. ``consumer``: "layernorm" (over the n of (d, c2,
    n): exact copies centre to 0) or "sinkhorn" (of the (n, n) of (c2, n, n), each matrix one constant: uniform)."""
    g = Graph()
    vocab, d, k, n = g.dim("vocab"), g.dim("d", width=1), g.dim("k"), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    if consumer == "layernorm":
        c, c2 = g.dim("c", width=1), g.dim("c2", width=1)
        y = g.reshape(g.expand(g.linear(x, (d, k), "W_k"), (d, k, c), "xc", new=(2,)), (d, c2, n), "regroup")
        out = g.norm(y, "centred", gain=False, kind="layer", over=(n,))
    else:
        c, c2 = g.dim("c", width=1), g.dim("c2", width=1)
        y = g.reshape(g.expand(g.linear(x, (k,), "W_k"), (k, c), "xc", new=(1,)), (c2, n, n), "regroup")
        out = g.sinkhorn(y, n, n, "B", eps=0.0)
    g.loss(g.linear(out, vocab, "head"), CROSS_ENTROPY)
    return g


def _routed(values: str, top: int = 2) -> Graph:
    """Normalised top-``top`` of 4 sigmoid scores over fixed members: ``values`` "copies" (the embedding's: the output
    is the embedding) or "fresh" (a fresh map's)."""
    g = Graph()
    vocab, d, n, k = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4), g.dim("k", base_size=top)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(e, "ln", gain=False)
    scores = g.act(g.linear(x, (n,), "W_router"), "sigmoid", name="scores")
    members = g.expand(e, (n, d), "copies", new=(0,)) if values == "copies" else g.linear(x, (n, d), "fresh")
    g.loss(g.linear(g.route(scores, members, n, k, "routed"), vocab, "head"), CROSS_ENTROPY)
    return g


def _centred_unread(kind: str) -> Graph:
    """A LayerNorm (eps 1e3: a fixed group's statistic enters at its mean) over n entries whose moments along n no rule
    derives: ``kind`` "dropped" (dropped copies of the embedding), "paired" (the embedding concatenated with itself)
    or "shares" (a softmax over n of a fresh map)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    if kind == "dropped":
        x = g.dropout(g.expand(e, (d, n), "copies", new=(1,)), 0.25, "dropped")
    elif kind == "paired":
        col = g.reshape(e, (d, g.dim("one")), "col")
        x = g.concat([col, col], (d, n), "pair")
    else:
        x = g.feature_softmax(g.linear(g.norm(e, "ln", gain=False), (d, n), "W_s"), n, "shares")
    g.loss(g.linear(g.norm(x, "centred", gain=False, kind="layer", over=(n,), eps=1e3), vocab, "head"), CROSS_ENTROPY)
    return g


def _folded() -> Graph:
    """Gates reading a fresh map's d outputs sliced into (n, d) without a selection: positions folded into a fixed n
    (the frontend's traced `x.view(B, T // 4, 4, C)`), which `GraphModel` does not execute."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    folded = g.slice(g.linear(x, d, "W"), (n, d), "fold")
    g.loss(g.linear(g.mix(g.act(g.linear(x, (n,), "W_gate"), "sigmoid", name="gate"), folded, n, "read"), vocab,
                    "head"), CROSS_ENTROPY)
    return g


def _uncentred_act() -> Graph:
    """gelu of the sigmoid of a fresh map's entries."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    twice = g.act(g.act(g.linear(x, d, "W"), "sigmoid", name="once"), "gelu", name="twice")
    g.loss(g.linear(twice, vocab, "head"), CROSS_ENTROPY)
    return g


def _attended_probabilities() -> Graph:
    """An attend whose probabilities and values are softmaxes of fresh maps."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    attended = g.attend(g.softmax(g.linear(x, d, "W_p"), "p"), g.softmax(g.linear(x, d, "W_q"), "q"), "attended")
    g.loss(g.linear(attended, vocab, "head"), CROSS_ENTROPY)
    return g


def _fixed_norm(kind: str, eps: float) -> Graph:
    """A norm of ``kind`` ("clamp": a clamped l2 one) with ``eps`` over the fixed n of a fresh map's entries."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    y = g.norm(g.linear(x, (d, n), "W"), "normed", gain=False, kind="l2" if kind == "clamp" else kind, over=(n,),
               eps=eps, clamp=kind == "clamp")
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


# name: (graph, base sizes, ratios, blocks per stream)
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {"width": 1.0}, {}),
    "hyper_residual": (lambda: conformance_graph(streams=4), BASE, {"width": 1.0, "depth": 1.0}, {"stream": 2}),
    "attnres": (attnres_graph, dict(ATTNRES_BASE), {"width": 1.0, "depth": 1.0}, {"stack": 2}),
    "gated_read": (lambda: _read("sigmoid"), BASE, {"width": 1.0}, {}),
    "linear_read": (lambda: _read("linear"), BASE, {"width": 1.0}, {}),
    "centred_read": (lambda: _read("centred"), BASE, {"width": 1.0}, {}),
    "dropped_linear_read": (lambda: _read("linear", dropped=True), BASE, {"width": 1.0}, {}),
    "flipped_read": (lambda: _read("flipped"), BASE, {"width": 1.0}, {}),
    "signed_read": (lambda: _read("sigmoid", signed=True), BASE, {"width": 1.0}, {}),
    "tied_gain_read": (_tied_gain, BASE, {"width": 1.0}, {}),
    "rectangular": (_rectangular, BASE | {"r": 3, "c": 5}, {"width": 1.0}, {}),
    "masked": (_masked, BASE, {"width": 1.0}, {}),
    **{f"constant_bias_{kind}": (lambda gate=gate: _constant_bias(gate), BASE, {"width": 1.0}, {})
       for kind, gate in (("gate", True), ("map", False))},
    "balanced_read": (lambda: _read("balanced"), BASE | {"n": 2}, {"width": 1.0}, {}),
    "normed_read": (lambda: _read("normed"), BASE | {"n": 2}, {"width": 1.0}, {}),
    "projection": (_projection, BASE | {"n": 6}, {"width": 1.0}, {}),
    "dropped_projection": (lambda: _projection(dropped=True), BASE | {"n": 6}, {"width": 1.0}, {}),
    "fixed_features": (_fixed_features, {"vocab": 64, "d": 2, "n": 2, "m": 32}, {"width": 1.0, "depth": 1.0},
                       {"stream": 1}),
    **{f"plain_linear_read_{d}": (lambda: _read("linear", dropped=True, normed=False), BASE | {"d": d},
                                  {"width": 1.0}, {}) for d in (2, 512)},
    "sliced_read": (lambda: _read("sliced"), BASE | {"stored": 8}, {"width": 1.0}, {}),
    "reused_read": (lambda: _read("reused"), BASE, {"width": 1.0}, {}),
    "bounded_read": (lambda: _read("bounded"), BASE | {"n": 2}, {"width": 1.0}, {}),
    **{f"{kind}_sum": (lambda kind=kind: _sum(kind), BASE, {"width": 1.0}, {})
       for kind in ("gates", "shifted", "negated", "dropped", "unresolved")},
    **{f"{kind}_odd_read": (lambda skewed=skewed: _odd_read(skewed), BASE | {"m": 32}, {"width": 1.0}, {})
       for kind, skewed in (("skewed", True), ("symmetric", False))},
    **{f"{kind}_residual": (lambda kind=kind: _residual(kind), BASE, {"width": 1.0, "depth": 1.0}, {"stream": 2})
       for kind in ("gates", "dropped", "map")},
    **{f"{kind}_score_bias": (lambda constant=constant: _score_bias(constant),
                              BASE | {"heads": 4, "head_dim": 8, "buckets": 4}, {"width": 1.0}, {})
       for kind, constant in (("constant", True), ("drawn", False))},
    "reread_score_bias": (lambda: _score_bias(False, twice=True), BASE | {"heads": 4, "head_dim": 8, "buckets": 4},
                          {"width": 1.0}, {}),
    "overlapping_sum": (_overlapping_sum, BASE | {"three": 3, "two": 2}, {"width": 1.0}, {}),
    "overlapping_copies": (_overlapping_copies, BASE | {"three": 3, "two": 2, "k": 2}, {"width": 1.0}, {}),
    "apart_blocks": (_apart_blocks, BASE | {"six": 6, "four": 4, "two": 2, "k": 2}, {"width": 1.0}, {}),
    "tied_uses": (_tied_uses, BASE | {"h": 2, "d2": 4, "three": 2, "one": 1}, {"width": 1.0}, {}),
    "copied_norm": (_copied_norm, BASE, {"width": 1.0}, {}),
    "reread_bias": (_reread_bias, BASE, {"width": 1.0}, {}),
    "paired": (_paired, BASE | {"one": 1, "two": 2}, {"width": 1.0}, {}),
    **{name: (lambda rectified=rectified: _attended(rectified), BASE | {"heads": 4, "head_dim": 8}, {"width": 1.0}, {})
       for name, rectified in (("attended", False), ("rectified_attended", True))},
    "negated_read": (_negated_read, BASE, {"width": 1.0}, {}),
    "centred_copies": (lambda: _centred_copies(False), BASE, {"width": 1.0}, {}),
    "noisy_copies": (lambda: _centred_copies(True), BASE | {"n": 16}, {"width": 1.0}, {}),
    "floored_sum": (lambda: _sum("floored"), BASE | {"d": 512}, {"width": 1.0}, {}),   # wide: its rows' spread is small
    **{f"square_{kind}": (lambda kind=kind: _square(kind), BASE, {"width": 1.0}, {})
       for kind in ("normed", "biased", "sinkhorn", "rows")},
    "carved_layernorm": (lambda: _carved("layernorm"), BASE | {"d": 16, "k": 4, "c": 8, "c2": 8}, {"width": 1.0}, {}),
    "carved_sinkhorn": (lambda: _carved("sinkhorn"), BASE | {"k": 16, "c": 16, "c2": 16}, {"width": 1.0}, {}),
    "folded_read": (_folded, BASE, {"width": 1.0}, {}),
    **{f"fixed_{kind}_{eps:g}": (lambda kind=kind, eps=eps: _fixed_norm(kind, eps), BASE, {"width": 1.0}, {})
       for kind in ("rms", "layer", "l2", "clamp") for eps in (0.0, 1.0)},
    **{f"routed_{values}": (lambda values=values: _routed(values), BASE | {"k": 2}, {"width": 1.0}, {})
       for values in ("copies", "fresh")},
    "routed_single": (lambda: _routed("fresh", 1), BASE | {"k": 1}, {"width": 1.0}, {}),
    "uncentred_act": (_uncentred_act, BASE, {"width": 1.0}, {}),
    "attended_probabilities": (_attended_probabilities, BASE, {"width": 1.0}, {}),
    **{f"unread_{kind}": (lambda kind=kind: _centred_unread(kind), BASE | {"n": 2 if kind == "paired" else 4, "one": 1},
                          {"width": 1.0}, {}) for kind in ("dropped", "paired", "shares")},
}
STREAMS = ("multi_stream", "hyper_residual")
STACKS = (*STREAMS, "attnres")
# no stack: mup gauge only
EXACT = ("gated_read", "linear_read", "centred_read", "flipped_read", "projection", "gates_sum", "shifted_sum",
         "negated_sum", "floored_sum", "gates_residual", "map_residual", "centred_copies", "noisy_copies",
         "square_normed", "square_rows", "carved_sinkhorn")


def nonlinear(graph: Graph) -> bool:
    """Whether ``graph`` has an activation that does not return its input unchanged (`GAUSSIAN_INPUT`)."""
    return any(op.kind == "act" and not ACTIVATIONS[op.attrs["fn"]].preserves_values for op in graph.ops)


def read_gaussian(graph: Graph) -> set:
    """The nonlinear activations whose input is not a map's output (plus a bias), the input the width limit makes
    Gaussian: there `GAUSSIAN_INPUT` is a reading at every width."""
    def source(tensor):
        op = tensor.producer
        return source(op.inputs[0]) if op is not None and op.kind == "bias" else op
    return {op.output.name for op in graph.ops if op.kind == "act" and not ACTIVATIONS[op.attrs["fn"]].preserves_values
            and getattr(source(op.inputs[0]), "kind", None) != "linear"}


def floored_fixed_group(graph: Graph, predicted: dict) -> bool:
    """Whether a norm with eps over a fixed-size group reads an input of nonzero ``predicted`` RMS
    (`FIXED_GROUP_AT_MEAN`)."""
    return any(op.kind == "norm" and of(op).floored(op) and not count_grows(op.attrs["over"].size)
               and any(predicted[op.inputs[0].name]) for op in graph.ops)


@cache
def _derived(case: str):
    graph = CASES[case][0]()
    d = derive_for(graph, ADAM)
    return graph, d, {False: parameterize(d, ADAM), True: parameterize(d, ADAM, UnitInit())}


def _model(case: str, unit: bool) -> GraphModel:
    graph, d, rules = _derived(case)
    _, base, ratios, blocks = CASES[case]
    model = GraphModel(graph, d, rules[unit], Shape(base, ratios, blocks), unit=unit, seq_len=SEQ if unit else None)
    for storage in model._fixed_buffer_names.values():
        setattr(model, storage, torch.tensor(SIGNS))
    return model


def _stated_at(case: str, name: str) -> tuple:
    """What ``name``'s rule states at its input moments in ``case``'s pass (its first layer's)."""
    model = _model(case, False)
    predicted = model.predicted_rms(SEQ, with_rho=True)
    op = model.graph.tensors[name].producer
    ctx = replace(model.ctx, seq_len=SEQ, stated={})
    of(op).moments(op, [predicted[x.name][0] for x in op.inputs], ctx)
    return tuple(ctx.stated)


def _fixed_rows(value: torch.Tensor, dims) -> torch.Tensor:
    """``value``'s entries over its fixed-size feature axes (flattened in ``dims`` order), a row per batch entry,
    position and coordinate of its other feature axes."""
    lead = value.dim() - len(dims)
    fixed = [lead + k for k, d in enumerate(dims) if not d.size.powers]
    rest = [k for k in range(value.dim()) if k not in fixed]
    return value.permute(*rest, *fixed).reshape(-1, math.prod(value.shape[k] for k in fixed))


@cache
def _recorded(case: str, unit: bool) -> tuple[dict, dict]:
    """Each init's executed moments by (tensor, layer): its mean square over the batch, the positions and the entries;
    and (E[y_a y_b], E y_a) over its fixed entries (`_fixed_rows`), means over the rows."""
    tensors = _derived(case)[0].tensors
    squares: dict = {}
    entries: dict = {}
    for seed in range(INITS):
        torch.manual_seed(seed)
        model = _model(case, unit).double()
        with torch.no_grad():
            _, recorded = model(torch.randint(0, CASES[case][1]["vocab"], (BATCH, SEQ)), record=True)
        for name, layers in recorded.items():
            for layer, value in enumerate(layers):
                squares.setdefault((name, layer), []).append(value.pow(2).mean().item())
                rows = _fixed_rows(value, tensors[name].dims)
                entries.setdefault((name, layer), []).append(((rows.T @ rows / len(rows)).numpy(),
                                                              rows.mean(0).numpy()))
    return squares, entries


def _executed(case: str, unit: bool) -> dict:
    """(tensor, layer) -> each init's mean square over the batch, the positions and the entries."""
    return _recorded(case, unit)[0]


def _misses(case: str, unit: bool) -> dict:
    """The tensors whose predicted init mean square the executed inits' mean misses beyond its band: (tensor, layer) ->
    (predicted, executed mean, band); every comparison resolves `RESOLUTION`."""
    predicted = {(name, layer): rms ** 2 for name, layers in _model(case, unit).predicted_rms(SEQ).items()
                 for layer, rms in enumerate(layers)}
    executed = _executed(case, unit)
    assert predicted.keys() == executed.keys()
    out = {}
    for key, ms in predicted.items():
        draws = np.array(executed[key])
        if ms == 0 or draws.max() <= ZERO:
            if ms != 0 or draws.max() > ZERO:
                out[key] = (ms, draws.mean(), 0.0)
            continue
        assert bands.mean_rel(draws, draws.mean(), tests=len(predicted)) < RESOLUTION, key
        band = bands.mean_rel(draws, ms, tests=len(predicted))
        if abs(draws.mean() / ms - 1) > band + FIXED:
            out[key] = (ms, draws.mean(), band)
    return out


MEAN, SQUARE, COVARIANCE = "mean", "square", "covariance"     # the moments an along claims (`_along_contrasts`)


def _along_contrasts(case: str, unit: bool, claims: dict | None = None) -> dict:
    """(tensor, layer, moment) of a derived along (`Moments.along`; ``claims``: of these `Moments` by (tensor, layer)
    instead of the pass's) -> its claim on the executed entries (every init's entries, their derived expectation, the
    scale a miss is relative to). Of a derived mean: `MEAN`, E y_a (per RMS), and `SQUARE`, E y_a^2 (per mean square).
    `COVARIANCE`: E[y_a y_b] - E y_a E y_b of distinct entries (per mean square), the means' product from two inits, so
    a missed mean leaves it unbiased; of a mean not derived, against the 0 of independent entries."""
    if claims is None:
        claims = {(name, layer): y for name, layers in _model(case, unit).predicted_rms(SEQ, with_rho=True).items()
                  for layer, y in enumerate(layers)}
    derived = {key: y for key, y in claims.items() if y.along is not None and y[0] > 0}
    executed = _recorded(case, unit)[1]
    contrasts = {}
    for key, y in derived.items():
        seconds, means = (np.array(part) for part in zip(*executed[key]))
        size, ms = seconds.shape[1], y[0] ** 2
        apart = ~np.eye(size, dtype=bool)
        a, b = means[0::2], means[1::2]
        products = (a[:, :, None] * b[:, None, :] + b[:, :, None] * a[:, None, :]) / 2
        covariance = ((seconds[0::2] + seconds[1::2]) / 2 - products)[:, apart]
        if y.along.mean is None:
            assert y.along.cov is None, key
            contrasts[(*key, COVARIANCE)] = (covariance, 0.0, ms)
            continue
        second = y.along.second(size)
        contrasts[(*key, MEAN)] = (means, y[0] * y.along.mean, y[0])
        contrasts[(*key, SQUARE)] = (seconds[:, ~apart], ms * second[~apart], ms)
        contrasts[(*key, COVARIANCE)] = (covariance, ms * (second - y.along.mean ** 2)[apart], ms)
    return contrasts


def _along_misses(case: str, unit: bool, claims: dict | None = None) -> dict:
    """The moments of a derived along the executed entries miss, entry by entry (`_along_contrasts`): (tensor, layer,
    moment) -> the largest miss beyond its band over the inits (Student's t, Bonferroni over every entry compared).
    Every band resolves `ALONG_RESOLUTION`; the faults the check fires on are the planted ones' (a loaded table, a
    tied gain, a covariance added to an activation's, a waived certificate)."""
    contrasts = _along_contrasts(case, unit, claims)
    compared = sum(draws.shape[1] for draws, _, _ in contrasts.values())
    assert compared, case
    out = {}
    for key, (draws, expected, scale) in contrasts.items():
        band = bands.t(len(draws) - 1, tests=compared) * draws.std(0, ddof=1) / math.sqrt(len(draws))
        assert band.max(initial=0.0) < ALONG_RESOLUTION * scale, key
        miss = (np.abs(draws.mean(0) - expected) - band).max(initial=-math.inf) / scale
        if miss > FIXED:
            out[key] = miss
    return out


MODELS = [(case, unit) for case in (*EXACT, *STACKS) for unit in (False, True)
          if not unit or case in (*STACKS, "projection")]


@pytest.mark.parametrize("case, unit", MODELS)
def test_predicted_init_moments_match_the_executed_model(case, unit):
    """Under the mup gauge, and on the mHC and AttnRes stacks and the Sinkhorn product under unit scaling's op
    constants too."""
    assert not _misses(case, unit)


# the moment of an activation's along each reading stated at it leaves a reading at every width (`read_gaussian`)
READ_MOMENT = {GAUSSIAN_INPUT: MEAN, JOINTLY_GAUSSIAN: COVARIANCE}


def _read_moments(case: str) -> set:
    """(tensor, moment) of the along moments ``case``'s rules state a reading of at every width: `READ_MOMENT`'s, by
    the statements the rule of each of `read_gaussian`'s activations emits (`_stated_at`)."""
    return {(name, READ_MOMENT[reading]) for name in read_gaussian(_derived(case)[0])
            for reading in _stated_at(case, name) if reading in READ_MOMENT}


@pytest.mark.parametrize("case, unit", MODELS)
def test_every_derived_along_matches_the_executed_entries(case, unit):
    """Each tensor's derived mean, mean square and covariance along its fixed axes, entry by entry (`_along_misses`):
    what a rule keeps or computes along them is what the model executes, moment by moment, but the ones its own rule
    states a reading of at every width (`_read_moments`)."""
    assert {(name, moment) for name, _, moment in _along_misses(case, unit)} <= _read_moments(case)


def test_the_gaussian_readings_of_a_product_miss_its_executed_mean_and_covariance():
    """The relu of `projection`'s Sinkhorn-scaled product, no Gaussian: the mean of the one-entry reading and the
    covariance of the joint one, each stated at it, are what the entries miss; its mean squares are met."""
    assert _read_moments("projection") == {("act", MEAN), ("act", COVARIANCE)}
    assert _along_misses("projection", False).keys() == {("act", 0, MEAN), ("act", 0, COVARIANCE)}


def test_a_covariance_added_to_an_activation_s_along_misses_the_executed_entries(monkeypatch):
    """The planted fault: `gated_read`'s independent gates given a covariance beside their derived mean and mean
    squares, which no reading stated at them covers: their covariance alone misses."""
    predict = Act.predict

    def correlated(self, op, xs, ctx):
        y = predict(self, op, xs, ctx)
        spread = (1 - y.along.mean ** 2) / 2
        return Moments(*y, Along(y.along.mean, spread * (np.eye(BASE["n"]) + 1)))
    assert not _read_moments("gated_read")
    monkeypatch.setattr(Act, "predict", correlated)
    assert {moment for name, _, moment in _along_misses("gated_read", False) if name == "gate"} == {COVARIANCE}


def _readings(case: str) -> set:
    """The readings ``case``'s mup pass must state, each where the graph has its op at the predicted moments: the
    Gaussian input of a nonlinear activation, jointly Gaussian where its input's entries are correlated; a read's
    stream moments; a fixed group's nonzero statistic at its mean under eps, exchangeable where a LayerNorm centres
    independent entries."""
    model = _model(case, False)
    predicted, graph = model.predicted_rms(SEQ, with_rho=True), model.graph

    def correlated(tensor):
        along = predicted[tensor.name][0].along
        return along is not None and along.cov is not None
    acts = [op for op in graph.ops if op.kind == "act" and not ACTIVATIONS[op.attrs["fn"]].preserves_values]
    centred = [op for op in graph.ops if op.kind == "norm" and op.attrs["norm_kind"] == "layer"
               and not count_grows(op.attrs["over"].size) and not correlated(op.inputs[0])]
    floored = [op for op in graph.ops if op.kind == "norm" and of(op).floored(op)
               and not count_grows(op.attrs["over"].size) and predicted[op.output.name][0][0] > 0]
    return ({GAUSSIAN_INPUT} if acts else set()) | {JOINTLY_GAUSSIAN for op in acts if correlated(op.inputs[0])} \
        | {STREAM_MOMENTS for op in graph.ops if op.kind == "mix"} | {EXCHANGEABLE_GROUP for _ in centred} \
        | {FIXED_GROUP_AT_MEAN for _ in floored}


@pytest.mark.parametrize("case", EXACT)
def test_an_exact_case_states_its_readings_and_nothing_underived(case):
    """Beside `_readings` only a Sinkhorn's reading (its quadrature, or uniform entries): no mean read zero, no
    statistic of shared draws at its mean."""
    model = _model(case, False)
    model.predicted_rms(SEQ)
    sinkhorn = {SINKHORN_QUADRATURE, UNIFORM_SINKHORN} & set(model.init_stated)
    assert len(sinkhorn) == any(op.kind == "sinkhorn" for op in model.graph.ops)
    assert set(model.init_stated) - sinkhorn == _readings(case)


def test_an_along_kept_through_a_loaded_table_misses_the_executed_entries(monkeypatch):
    """The planted fault: a scale by a loaded table keeps its input's along, the copies' all-ones covariance against
    the executed entries' alternating one (`SIGNS`)."""
    monkeypatch.setattr(Scale, "predict", lambda self, op, xs, ctx: xs[0].scaled(ctx.factor(op)))
    assert ("signed", 0, COVARIANCE) in _along_misses("signed_read", False)


@pytest.mark.parametrize("case", STACKS)
def test_a_stack_s_unit_gauge_pass_states_what_its_op_constants_read(case):
    """The statements of the passes that emit the constants (`GraphModel.unit_op_scales`, run by the unit model's
    construction): the stream moments, the Sinkhorn quadrature and the Gaussian input reading exactly where the graph
    has their ops (the constants' executed scale is `test_predicted_init_moments_match_the_executed_model`'s)."""
    model = _model(case, True)
    emitted, stated = dict(model.op_scale), model.init_stated
    assert emitted and model.unit_op_scales(SEQ) == emitted and model.init_stated == stated
    kinds = {op.kind for op in model.graph.ops}
    assert (STREAM_MOMENTS in stated) == ("mix" in kinds)
    assert (SINKHORN_QUADRATURE in stated) == ("sinkhorn" in kinds)
    assert (GAUSSIAN_INPUT in stated) == nonlinear(model.graph)


def _reads(case: str) -> set:
    """The executed (tensor, layer) keys of ``case``'s weighted sums."""
    tensors = _derived(case)[0].tensors
    return {key for key in _executed(case, False) if tensors[key[0]].producer.kind == "mix"}


@pytest.mark.parametrize("case", STREAMS + ("gated_read",))
def test_dropping_the_covariance_along_the_streams_misses_the_executed_reads(case, monkeypatch):
    """The planted fault: the streams' entries read as independent along their axis (their means kept). The same
    comparison then fails at the reads of the streams."""
    def independent(self, size):
        return self.mean ** 2 + (1.0 - self.mean ** 2) * np.eye(size)
    monkeypatch.setattr(Along, "second", independent)
    missed = _misses(case, False)
    reads = _reads(case)
    assert reads and missed.keys() & reads, missed


def test_a_read_of_copies_is_refused_where_their_moments_along_the_axis_are_not_derived():
    """Gates of nonzero mean over dropped copies, whose second moments along the axis no rule derives."""
    graph = _read("sigmoid", dropped=True)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, {"width": 1.0}, {}))
    with pytest.raises(DerivationError, match="read: mix reads the entries of dropped along n as uncorrelated"):
        model.predicted_rms(SEQ)


@pytest.mark.parametrize("case", ["balanced_read", "normed_read", "reused_read"])
def test_a_read_is_refused_where_its_weights_moments_along_the_axis_are_not_derived(case):
    """Weights through a softmax or an RMSNorm over the summed axis, or from a fixed-size draw's second use: no later
    op (an offset, an odd activation) derives what those leave underived."""
    with pytest.raises(DerivationError, match="read: mix reads the entries of copies along n as uncorrelated"):
        _model(case, False).predicted_rms(SEQ)


@pytest.mark.parametrize("case", ["balanced_read", "normed_read"])
def test_a_refused_read_s_orthogonal_reading_misses_the_executed_model(case, monkeypatch):
    """With the refusal waived (the balanced weights' read is identically zero)."""
    monkeypatch.setattr(GraphModel, "_along_refusal", lambda self, op, xs: None)
    assert ("read", 0) in _misses(case, False)


def test_copies_scaled_by_a_loaded_table_derive_no_along(monkeypatch):
    """A loaded table's entries vary along the copies' axis (`SIGNS`: the copies cancel in pairs), so the scaled
    copies' moments along it are not the copies': the read is refused; waived, its orthogonal reading misses the
    executed read. One multiplier for every entry keeps them (`flipped_read` in `EXACT`)."""
    with pytest.raises(DerivationError, match="read: mix reads the entries of signed along n as uncorrelated"):
        _model("signed_read", False).predicted_rms(SEQ)
    monkeypatch.setattr(GraphModel, "_along_refusal", lambda self, op, xs: None)
    assert ("read", 0) in _misses("signed_read", False)


def test_a_gain_tied_to_a_random_draw_derives_no_along(monkeypatch):
    """A norm's gain is known (ones) only where the norm initialises it: tied to a bias's parameter it is that bias's
    random draw, which varies along the copies' axis, so the normed copies' along is not derived and their read is
    refused. Read as known, the kept along (exact copies) misses the executed entries, independent along n."""
    with pytest.raises(DerivationError, match="read: mix reads the entries of normed along n as uncorrelated"):
        _model("tied_gain_read", False).predicted_rms(SEQ)
    monkeypatch.setattr(norm, "unknown_value", lambda op: None)
    assert ("normed", 0, COVARIANCE) in _along_misses("tied_gain_read", False)


def test_a_rectangular_sinkhorn_is_refused():
    """Neither the quadrature (of n x n matrices) nor the uniform 1 / n reads it."""
    with pytest.raises(DerivationError, match="sinkhorn B: a 3 x 5 matrix"):
        _model("rectangular", False).predicted_rms(SEQ)


def test_an_offset_by_a_mask_s_infinity_derives_no_along():
    """Its RMS is infinite, as before the along: no finite moments along the entries are summed."""
    model = _model("masked", False)
    op = model.graph.tensors["masked"].producer
    assert math.isinf(model.predicted_rms(SEQ)["masked"][0])
    assert of(op).moments(op, [Moments(1.0, 0.0, Along(0.0))], model.ctx).along is None


def test_a_constant_bias_states_the_cross_term_of_its_mean_exactly_where_it_is_read_zero():
    """A bias that is a known constant (a norm gain's ones) adds 2 E x E b to x's mean square: zero beside a fresh
    map's derived zero mean (nothing stated, the prediction exact), read zero beside sigmoid gates' mean, which is
    stated and is what the prediction misses."""
    for kind, read in (("gate", True), ("map", False)):
        assert (UNDERIVED_MEAN in _stated_at(f"constant_bias_{kind}", "biased")) == read, kind
        assert (("biased", 0) in _misses(f"constant_bias_{kind}", False)) == read, kind


def test_a_score_bias_table_that_is_no_draw_states_the_cross_term_of_its_mean():
    """A table of ones on scores of mean 1 adds 2 to their mean square, read zero and stated: what the prediction
    misses (the shifted scores themselves are met). A drawn table has a zero mean: nothing is stated."""
    assert UNDERIVED_MEAN in _stated_at("constant_score_bias", "biased")
    assert UNDERIVED_MEAN not in _stated_at("drawn_score_bias", "biased")
    missed = _misses("constant_score_bias", False)
    assert ("biased", 0) in missed and ("shifted", 0) not in missed


def test_a_residual_read_as_orthogonal_misses_the_executed_sum(monkeypatch):
    """The planted fault: the stream and its branch summed without the cross term of their derived means
    (`gates_residual` in `EXACT` meets the executed sum, as `map_residual` does beside a derived zero mean)."""
    assert not {UNDERIVED_MEAN} & {*_stated_at("gates_residual", "sum"), *_stated_at("map_residual", "sum")}
    monkeypatch.setattr(Residual, "predict", lambda self, op, xs, ctx: mix(xs[0], xs[1].scaled(ctx.factor(op))))
    assert ("sum", 0) in _misses("gates_residual", False)


def _waive(monkeypatch, certificate: str) -> None:
    """The planted fault: a `Context` certificate granted unasked (the reading before it)."""
    monkeypatch.setattr(Context, certificate, lambda self, *args: True)


def test_a_sum_of_overlapping_slices_derives_no_along(monkeypatch):
    """Z[:2] + Z[1:]: the summands read Z1 at different coordinates, so the sum's two entries are not independent (a
    covariance of half its mean square) and it derives no along; its mean square, of independent entries at each
    coordinate, is met. Certified unasked, its independent entries miss the executed covariance."""
    assert _model("overlapping_sum", False).predicted_rms(SEQ, with_rho=True)["sum"][0].along is None
    assert not _misses("overlapping_sum", False) and not _along_misses("overlapping_sum", False)
    _waive(monkeypatch, "distinct")
    assert _along_misses("overlapping_sum", False).keys() == {("sum", 0, COVARIANCE)}


def test_a_sum_of_copies_of_overlapping_slices_derives_no_covariance(monkeypatch):
    """`_overlapping_copies`: each summand's covariance is its copies', and their sum's would be the two added; they
    read Z1 at different coordinates, so none is derived. `_apart_blocks`' summands read disjoint entries of one map
    in different frames (`lineage.read_span`): past the pass's refusal of operands it does not compare across frames,
    their sum's covariance is derived and met. Certified disjoint unasked, the overlapping slices' added covariances
    miss the executed one between the sum's two rows."""
    copies = _model("overlapping_copies", False).predicted_rms(SEQ, with_rho=True)
    assert copies["low_copies"][0].along.cov is not None and copies["sum"][0].along is None
    assert not _misses("overlapping_copies", False) and not _along_misses("overlapping_copies", False)
    apart = _model("apart_blocks", False)
    assert "at the same coordinates" in apart.unpredicted.pop("sum")
    claims = {(name, 0): y for name, (y,) in apart.predicted_rms(SEQ, with_rho=True).items()}
    assert claims["sum", 0].along.cov is not None
    assert not _along_misses("apart_blocks", False, claims)
    _waive(monkeypatch, "disjoint")
    assert _along_misses("overlapping_copies", False).keys() == {("sum", 0, COVARIANCE)}


def test_two_uses_of_one_map_laid_out_differently_are_not_certified_disjoint():
    """`_tied_uses`: ``a`` reads the first half of its use's leading axis (the input's rows) and ``b`` the second half
    of its own (the map's rows), yet ``b`` is an entry of ``a``: blocks of frames of different layouts are no one
    coordinate (`lineage.shares`), where `_apart_blocks`' two frames, one regrouped from the other's, are."""
    tied, apart = _model("tied_uses", False), _model("apart_blocks", False)
    for a, b in (("a", "b"), ("row", "entry")):
        assert not tied.ctx.disjoint(tied.graph.tensors[a], tied.graph.tensors[b])
    assert apart.ctx.disjoint(apart.graph.tensors["copies"], apart.graph.tensors["square"])


def test_a_norm_over_copies_along_its_growing_axis_is_its_fixed_group_s(monkeypatch):
    """`_copied_norm`'s group is one entry's copies, so its statistic does not concentrate: it is the fixed group's,
    read at its mean (`FIXED_GROUP_AT_MEAN`), which derives no along, so the 1 added states the cross term of its mean
    (`UNDERIVED_MEAN`): what the prediction misses (2 against the executed 1.38). Certified distinct unasked, the kept
    zero mean states neither."""
    model = _model("copied_norm", False)
    assert model.predicted_rms(SEQ, with_rho=True)["normed"][0].along is None
    assert FIXED_GROUP_AT_MEAN in _stated_at("copied_norm", "normed")
    assert UNDERIVED_MEAN in _stated_at("copied_norm", "lifted") and ("lifted", 0) in _misses("copied_norm", False)
    _waive(monkeypatch, "distinct")
    model.predicted_rms(SEQ)
    assert not {FIXED_GROUP_AT_MEAN, UNDERIVED_MEAN} & set(model.init_stated)
    assert ("lifted", 0) in _misses("copied_norm", False)


@pytest.mark.parametrize("case, name", [("reread_bias", "twice"), ("reread_score_bias", "rebiased")])
def test_a_draw_added_to_an_input_that_reads_it_is_refused(case, name, monkeypatch):
    """x + b + b = x + 2 b (a stored bias; a score table read at the same pairs): the second sum's cross term 2 E[(x +
    b) b] is b's mean square twice, so it is refused. Certified fresh unasked, the orthogonal sum misses the executed
    one."""
    with pytest.raises(DerivationError, match=f"{name}: its input may already read its own draw"):
        _model(case, False).predicted_rms(SEQ)
    _waive(monkeypatch, "fresh")
    assert (name, 0) in _misses(case, False)


def test_a_first_step_reads_no_independent_entries_where_a_draw_repeats(monkeypatch):
    """One entry concatenated with itself: no rule derives the pair's along, and the first step gives it none where its
    two entries read one draw. Certified distinct unasked, its independent entries miss the executed covariance (the
    pair's mean square)."""
    def pair():
        return step_constants(_model("paired", False), ADAM, batch=BATCH, seq_len=SEQ,
                              betas=DEFAULT_BETAS).forward["pair"][0]
    assert pair().along is None
    _waive(monkeypatch, "distinct")
    stat = pair()
    claims = {("pair", 0): Moments(stat.rms, stat.rho, stat.along)}
    assert _along_misses("paired", False, claims).keys() == {("pair", 0, COVARIANCE)}


def test_a_first_step_states_attended_entries_independent_where_its_certificates_hold(monkeypatch):
    """An attend's output along a fixed head_dim reads the queries' and keys' maps at every coordinate: nothing
    certifies its entries distinct draws. From values independent and zero-mean along it and probabilities reading none
    of their draws they are zero-mean and uncorrelated, as executed, and the first step reads them independent,
    stated. Rectified values (a shared mean), or probabilities not certified apart: none derived, nothing stated."""
    def attended(case):
        constants = step_constants(_model(case, False), ADAM, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
        return constants.forward["attn"][0], ATTENDED_INDEPENDENT in constants.rules_stated
    model = _model("attended", False)
    assert not model.ctx.distinct(model.graph.tensors["attn"], [1])
    stat, stated = attended("attended")
    assert stated and stat.along == INDEPENDENT and stat.along.cov is None
    assert not _along_misses("attended", False, {("attn", 0): Moments(stat.rms, stat.rho, stat.along)})
    stat, stated = attended("rectified_attended")
    assert stat.along is None and not stated
    monkeypatch.setattr(Context, "disjoint", lambda self, a, b: False)
    stat, stated = attended("attended")
    assert stat.along is None and not stated


def test_a_norm_over_a_growing_group_of_shared_draws_states_its_reading():
    """`multi_stream`'s norms over (n, d) of streams mixed by weights shared along d: their statistic, no sum of
    distinct draws along d, is read at its mean, stated; `hyper_residual`'s first, over exact copies along n only,
    concentrates along d and states nothing."""
    assert SHARED_GROUP_AT_MEAN in _stated_at("multi_stream", "xh1")
    assert SHARED_GROUP_AT_MEAN not in _stated_at("hyper_residual", "xh")


def test_a_sliced_bias_gives_each_entry_its_own_draw():
    """Gates plus a slice of a longer stored bias read four copies: the bias's entries are independent along the gates
    (read as one shared draw the read's mean square would be 2.5 times as large)."""
    predicted = _model("sliced_read", False).predicted_rms(SEQ)["read"][0] ** 2
    draws = np.array(_executed("sliced_read", False)[("read", 0)])
    band = bands.mean_rel(draws, predicted)
    assert band < SHARED_DRAW and abs(draws.mean() / predicted - 1) <= band


def test_a_layer_norm_whose_input_s_spread_the_mean_ratio_does_not_resolve_is_refused():
    """0.01 a + 1e9: 1 - mean^2 rounds to 0, so the centred mean square (1e-4, its eps) is not derived from it."""
    with pytest.raises(DerivationError, match="sum: its input's spread about its mean"):
        _model("unresolved_sum", False).predicted_rms(SEQ)


def _across(case: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Each init's mean product of ``name``'s entries at two positions of a sequence, and their mean square."""
    products, squares = [], []
    for seed in range(INITS):
        torch.manual_seed(seed)
        with torch.no_grad():
            _, recorded = _model(case, False).double()(torch.randint(0, CASES[case][1]["vocab"], (BATCH, SEQ)),
                                                       record=True)
        value = recorded[name][0]
        products.append(((value.sum(1).pow(2) - value.pow(2).sum(1)).mean() / (SEQ * (SEQ - 1))).item())
        squares.append(value.pow(2).mean().item())
    return np.array(products), np.array(squares)


@pytest.mark.parametrize("case", ["gates_sum", "shifted_sum"])
def test_a_sum_s_correlation_across_positions_carries_its_summands_means(case):
    """The means' cross term is shared by every position: predicted rho against the executed ratio of moments."""
    rho = _model(case, False).predicted_rms(SEQ, with_rho=True)["sum"][0][1]
    products, squares = _across(case, "sum")
    assert abs(products.mean() / squares.mean() - rho) <= bands.ratio(products, squares, rho)


@pytest.mark.parametrize("kind", ["sum", "residual"])
def test_a_sum_with_a_summand_of_underived_mean_states_its_orthogonal_reading(kind):
    """A dropped gate's mean is not derived: an `add` or a `residual` drops the means' cross term, stated
    (`UNDERIVED_MEAN`), and misses the executed sum; with both means derived nothing is stated."""
    assert UNDERIVED_MEAN in _stated_at(f"dropped_{kind}", "sum")
    assert UNDERIVED_MEAN not in _stated_at(f"gates_{kind}", "sum")
    assert ("sum", 0) in _misses(f"dropped_{kind}", False)


def test_an_activation_of_correlated_entries_states_its_joint_gaussian_reading():
    """gelu of a LayerNorm over two entries (bounded, summing to 0) reads them jointly Gaussian, stated
    (`JOINTLY_GAUSSIAN`): the read of copies it weights misses the executed model. A sigmoid of a fresh map's
    independent entries states only its marginal reading (`GAUSSIAN_INPUT`)."""
    model = _model("bounded_read", False)
    model.predicted_rms(SEQ)
    assert JOINTLY_GAUSSIAN in model.init_stated
    assert ("read", 0) in _misses("bounded_read", False)
    independent = _model("gated_read", False)
    independent.predicted_rms(SEQ)
    assert GAUSSIAN_INPUT in independent.init_stated and JOINTLY_GAUSSIAN not in independent.init_stated


def test_an_activation_of_entries_with_a_derived_nonzero_mean_reads_them_centred():
    """gelu of a sigmoid's outputs, whose nonzero mean is derived: the stated reading (`GAUSSIAN_INPUT`, centred at
    the RMS) does not read that mean and falls below the executed model (gelu is larger on the positive side)."""
    model = _model("uncentred_act", False)
    model.predicted_rms(SEQ)
    assert GAUSSIAN_INPUT in model.init_stated
    predicted, executed, _ = _misses("uncentred_act", False)[("twice", 0)]
    assert predicted < executed


@pytest.mark.parametrize("case", ["gated_read", "flipped_read", "linear_read", "centred_read"])
def test_a_pass_states_the_gaussian_input_reading_exactly_where_a_nonlinear_activation_is(case):
    model = _model(case, False)
    model.predicted_rms(SEQ)
    assert (GAUSSIAN_INPUT in model.init_stated) == nonlinear(model.graph)


def test_an_odd_activation_of_skewed_centred_entries_derives_no_mean(monkeypatch):
    """tanh of a LayerNorm of relu gates: the LayerNorm's zero mean is derived, but its law is not sign-symmetric, so
    tanh's mean is not derived and the read of copies it weights is refused; waived, the read's orthogonal reading
    drops the means' cross term and misses the executed read. Of a fresh map's LayerNorm (odd in the map's draw) the
    mean is a derived zero and the read derives."""
    with pytest.raises(DerivationError, match="read: mix reads the entries of copies along n as uncorrelated"):
        _model("skewed_odd_read", False).predicted_rms(SEQ)
    # the gate reads its LayerNorm's entries (on a sphere of fixed radius, not Gaussian) as Gaussian (`GAUSSIAN_INPUT`)
    assert _misses("symmetric_odd_read", False).keys() == {("gate", 0)}
    monkeypatch.setattr(GraphModel, "_along_refusal", lambda self, op, xs: None)
    assert ("read", 0) in _misses("skewed_odd_read", False)


def test_a_negated_read_s_rms_is_positive():
    predicted = _model("negated_read", False).predicted_rms(SEQ)["read"][0]
    assert predicted > 0 and not _misses("negated_read", False)


def test_an_orthogonal_read_of_operands_with_derived_means_is_refused():
    """Their cross term, over (over - 1) (E w E x)^2, is not dropped; with zero-mean weights there is none. A pass
    reaches this branch only past the refusal of values that may share a mean (`GraphModel._along_refusal`), so the
    rule is called on such moments directly."""
    model = _model("negated_read", False)
    op = model.graph.tensors["read"].producer
    values = Moments(1.0, 0.0, Along(0.5))
    with pytest.raises(DerivationError, match="read: its operands' derived nonzero means give its terms a cross term"):
        Mix().predict(op, [Moments(0.5, 0.0, Along(0.9)), values], model.ctx)
    assert Mix().predict(op, [Moments(0.5, 0.0, Along(0.0)), values], model.ctx)[0] > 0


def test_independent_zero_mean_weights_carry_any_values():
    """Fresh linear weights are independent and zero-mean along the summed axis: E y^2 = sum_o E w_o^2 x_o^2 whatever
    the values' covariance, derived or not. Factoring each term is stated (`STREAM_MOMENTS`), exact for weights of a
    normalised input."""
    model = _model("dropped_linear_read", False)
    assert model.correlated["read"][0].along == (1, "n")
    assert not _misses("dropped_linear_read", False)
    model.predicted_rms(SEQ)
    assert STREAM_MOMENTS in model.init_stated


def test_the_stated_factoring_of_a_read_is_what_a_small_width_misses():
    """Weights reading the unnormalised embedding the copies carry: E w_o^2 x_o^2 exceeds E w_o^2 E x_o^2 by the
    embedding's fourth moment, a width-2 miss at the read that the stated `STREAM_MOMENTS` names and width removes."""
    narrow = _model("plain_linear_read_2", False)
    predicted = narrow.predicted_rms(SEQ)["read"][0] ** 2
    assert STREAM_MOMENTS in narrow.init_stated
    draws = np.array(_executed("plain_linear_read_2", False)[("read", 0)])
    assert draws.mean() / predicted - 1 > bands.mean_rel(draws, predicted)
    assert not _misses("plain_linear_read_512", False)


def test_a_hyper_residual_over_fixed_size_features_is_refused():
    """The streams' second moments along the stream axis are not composed with those along fixed feature axes."""
    with pytest.raises(DerivationError, match="res: its streams' features have fixed-size dims"):
        _model("fixed_features", False).predicted_rms(SEQ)


def test_a_sinkhorn_whose_logits_the_quadrature_does_not_read_is_stated_uniform():
    """Dropped logits derive no along: the 1 / n reading is stated (`UNIFORM_SINKHORN`), and it misses the executed
    projection, whose entries spread."""
    model = _model("dropped_projection", False)
    model.predicted_rms(SEQ)
    assert UNIFORM_SINKHORN in model.init_stated and SINKHORN_QUADRATURE not in model.init_stated
    predicted, executed, _ = _misses("dropped_projection", False)[("B", 0)]
    assert executed > predicted
    read = _model("projection", False)
    read.predicted_rms(SEQ)
    assert SINKHORN_QUADRATURE in read.init_stated and UNIFORM_SINKHORN not in read.init_stated


def test_a_square_map_s_repeated_axis_is_told_apart_by_position():
    """A LayerNorm over the last n of an (n, n) map centres each row apart (`square_normed`, `square_rows` in `EXACT`)
    and a bias over the last n is one draw along the first (`square_biased`, the next test); here the LayerNorm over
    the last n of row copies is one row's centring, not exact copies' zero."""
    assert _model("square_rows", False).predicted_rms(SEQ)["centred"][0] > 0


def test_a_bias_over_a_square_map_s_last_axis_is_one_draw_along_the_first():
    """Read as independent draws along both n the read's mean square would be 2.5 times smaller."""
    predicted = _model("square_biased", False).predicted_rms(SEQ)["read"][0] ** 2
    draws = np.array(_executed("square_biased", False)[("read", 0)])
    band = bands.mean_rel(draws, predicted)
    assert band < SHARED_DRAW and abs(draws.mean() / predicted - 1) <= band


def test_a_route_s_typical_weights_are_stated_where_they_are_a_reading():
    """Over fresh members (independent along them, nothing refused) normalised top-2 weights read 1 / k each, stated
    (`TYPICAL_ROUTE_WEIGHTS`): a lower bound (E sum w^2 >= 1 / k) the executed route exceeds. One normalised weight is
    1: nothing stated, and the route matches."""
    model = _model("routed_fresh", False)
    model.predicted_rms(SEQ)
    assert TYPICAL_ROUTE_WEIGHTS in model.init_stated
    predicted, executed, _ = _misses("routed_fresh", False)[("routed", 0)]
    assert executed > predicted
    single = _model("routed_single", False)
    single.predicted_rms(SEQ)
    assert TYPICAL_ROUTE_WEIGHTS not in single.init_stated and not _misses("routed_single", False)


def test_a_sinkhorn_of_logits_with_a_bias_shared_along_rows_is_stated_uniform():
    """The bias over the last n is one draw along the first: the logits are not i.i.d., so the quadrature does not read
    them and the 1 / n reading is stated (`UNIFORM_SINKHORN`)."""
    model = _model("square_sinkhorn", False)
    model.predicted_rms(SEQ)
    assert UNIFORM_SINKHORN in model.init_stated and SINKHORN_QUADRATURE not in model.init_stated


@pytest.mark.parametrize("case, read", [("carved_layernorm", "centred: norm reads the entries of regroup along n"),
                                        ("routed_copies", "routed: route reads the entries of copies along n"),
                                        ("unread_dropped", "centred: norm reads the entries of dropped along n"),
                                        ("unread_paired", "centred: norm reads the entries of pair along n"),
                                        ("unread_shares", "centred: norm reads the entries of shares along n")])
def test_a_centring_or_route_over_entries_repeating_a_source_along_a_fixed_axis_is_refused(case, read):
    """A LayerNorm's centred mean square and a route's sum over fixed members read the entries along that axis: copies
    (carved out of a growing axis by a regroup, dropped, concatenated) or shares of nonzero mean are refused."""
    with pytest.raises(DerivationError, match=read):
        _model(case, False).predicted_rms(SEQ)


@pytest.mark.parametrize("case, tensor", [("carved_layernorm", "centred"), ("routed_copies", "routed"),
                                          ("unread_dropped", "centred"), ("unread_paired", "centred"),
                                          ("unread_shares", "centred")])
def test_a_refused_centring_or_route_s_independent_reading_misses_the_executed_model(case, tensor, monkeypatch):
    """With the refusals waived (and the regroup's along passed, the centring's group read as of independent
    entries)."""
    monkeypatch.setattr(GraphModel, "_along_refusal", lambda self, op, xs: None)
    monkeypatch.setattr(Reshape, "_regroups_fixed", lambda self, op, ctx: True)
    monkeypatch.setattr(norm, "_fixed_group_entries", lambda op, ctx: 1)
    assert (tensor, 0) in _misses(case, False)


def test_a_layer_norm_over_entries_whose_moments_along_its_group_no_rule_derives_is_refused():
    """A LayerNorm over n of an RMSNorm over n (whose statistic ties its group: no along derived), no provenance record:
    its centred mean square needs the entries' moments along n."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    tied = g.norm(g.linear(x, (d, n), "W"), "tied", gain=False, over=(n,))
    g.loss(g.linear(g.norm(tied, "centred", gain=False, kind="layer", over=(n,)), vocab, "head"), CROSS_ENTROPY)
    d_ = derive_for(g, ADAM)
    model = GraphModel(g, d_, parameterize(d_, ADAM), Shape(BASE, {"width": 1.0}, {}))
    with pytest.raises(DerivationError, match="centred: its centred mean square sums its input's entries along fixed"):
        model.predicted_rms(SEQ)


def test_a_layer_norm_over_a_growing_group_of_underived_mean_states_its_zero_reading():
    """Dropped entries' mean is not derived: a LayerNorm over the growing d reads it zero, stated (`UNDERIVED_MEAN`)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    x = g.dropout(g.act(g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False), d, "W"),
                        "sigmoid", name="gate"), 0.25, "dropped")
    g.loss(g.linear(g.norm(x, "centred", gain=False, kind="layer"), vocab, "head"), CROSS_ENTROPY)
    d_ = derive_for(g, ADAM)
    model = GraphModel(g, d_, parameterize(d_, ADAM), Shape(BASE, {"width": 1.0}, {}))
    model.predicted_rms(SEQ)
    assert UNDERIVED_MEAN in model.init_stated


def test_positions_folded_into_a_fixed_axis_derive_no_along_along_it():
    """The fold regroups no flat index of its input's features: its entries along n are positions (correlated by rho),
    so no along is derived and the read is refused."""
    with pytest.raises(DerivationError, match="read: mix reads the entries of fold along n as uncorrelated"):
        _model("folded_read", False).predicted_rms(SEQ)


def test_a_regroup_s_coordinate_is_a_function_of_given_axes_exactly_where_it_is():
    """`reshape._function_of` against brute force over every pair of shapes of at most 3 axes of sizes at most 4 with
    equal totals, every target axis and every set of given source axes."""
    shapes = [s for k in (1, 2, 3) for s in itertools.product(range(1, 5), repeat=k)]
    for sources, targets in itertools.product(shapes, shapes):
        if math.prod(sources) != math.prod(targets):
            continue
        flat = np.arange(math.prod(sources))
        source, target = np.unravel_index(flat, sources), np.unravel_index(flat, targets)
        for given in itertools.product((False, True), repeat=len(sources)):
            picked = [k for k, g in enumerate(given) if g]
            shape = [sources[k] for k in picked]
            key = np.ravel_multi_index([source[k] for k in picked], shape) if picked else 0 * flat
            for k in range(len(targets)):
                function = len(np.unique(key * targets[k] + target[k])) == len(np.unique(key))
                chosen = [j == k for j in range(len(targets))]
                assert _function_of(targets, chosen, sources, given) == function, (targets, k, sources, given)


@pytest.mark.parametrize("kind", ["rms", "layer", "l2", "clamp"])
def test_a_fixed_group_s_statistic_read_at_its_mean_is_stated_where_eps_enters(kind):
    """With eps (1, the entries' mean square) the output's mean square reads m / (m + eps) at E m
    (`FIXED_GROUP_AT_MEAN`) and overestimates the executed norm (Jensen); at eps 0 (h is 1) nothing is stated and it
    matches; over the growing d (the floored LayerNorm, eps its centred mean square) nothing is stated either."""
    for eps in (1.0, 0.0):
        case = f"fixed_{kind}_{eps:g}"
        model = _model(case, False)
        floored = floored_fixed_group(model.graph, model.predicted_rms(SEQ))
        assert floored == (eps > 0)
        assert (FIXED_GROUP_AT_MEAN in model.init_stated) == floored
        missed = _misses(case, False).get(("normed", 0))
        assert (missed is not None) == floored
        assert not floored or missed[0] > missed[1]
    growing = _model("floored_sum", False)
    growing.predicted_rms(SEQ)
    assert FIXED_GROUP_AT_MEAN not in growing.init_stated


def test_a_unit_constant_of_a_nan_prediction_is_refused():
    """An attend whose values are probabilities (no unit-scale RMS: NaN) has no unit constant: refused, not left at 1.
    The mup gauge, which has no op constants, builds."""
    with pytest.raises(DerivationError, match="attended: its unit constant needs a unit-scale RMS"):
        _model("attended_probabilities", True)
    assert math.isnan(_model("attended_probabilities", False).predicted_rms(SEQ)["attended"][0])
