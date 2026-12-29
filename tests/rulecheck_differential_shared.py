"""Differential test: the Lean model of the engine's exponent rules (formal/TensorEngine/Rules/Model.lean, evaluated by
the `rulecheck` executable) against `tensor_engine/rules.py`, on every rule call of real derivations.

For each graph (the behaviour-dump set, plus a structural graph covering expand, concat, sigmoid, conv and a
zero-initialised matrix) under its cells of assumptions and optimizer (`_cells`), the parameterization is solved (the
fixed point of `solve.derive`, without the multi-axis coupling pass), and its exact evaluation (`solve._evaluated`) is
re-run with `rules.forward`, `rules.delta` (every channel), `rules.backward` and `rules.param_activation` wrapped: each
call's op, inputs, parameter scales, context (channel, resolved multiplier, exact input scale, assumptions) becomes a
query, and its result, the `ctx.require_le` checks and the `ctx.emit` terms it made are the expected answer. A call
is also made with one scale at a time moved by ±1/2 and ±1 along each axis it involves (`_moved`) wherever it reaches a
scale and axis not yet moved for its op kind, so every scale of each kind is moved along each axis a call reads it on.
The helpers `sum_gains`, `init_gain`, `update_gains`, `propagation_gain`, `_effective_count`, `value_change_gains` and
`_prune` are also queried directly on a grid.

Equality is exact, in every channel (shared, local, prop, prop_grown and the noise and deviation channels): the same
list of monomials in the same order (rational exponents), the same checks, the same emitted terms. Each corpus shard's
queries go through one executable call. Protocol: formal/TensorEngine/Rules/Query.lean.

The whole propagation is compared too (`sweep`, formal/TensorEngine/Rules/Sweep.lean): for every derivation, the
Lean model of `solve._propagate` iterated to the residual streams' fixed point (`evaluate`'s loop) must give every
tensor's forward scale and change per channel, the streams' accumulated changes (prop and prop_grown), the convergence
and the number of sweeps that solve's own run gave (its last `_propagate` call).
The Lean model's scales are single power laws; the engine's are piecewise (`exponents.Envelope`). Calls and sweeps with
piecewise inputs or results are regression-tested on the finite sample returned by `_rays`, after rebuilding them with
`Graph.along(ray)`. This does not certify agreement on the whole nonnegative cone. A Lean-defined sweep whose scales are
piecewise is checked as a bound: its componentwise values are at least the engine's on every ray.
Every recorded call is also made with its parameter absent (``p=None``): the rules must still agree, by the same result
or by both raising.

Pretrained frozen weights (a random part, a grown part, no update: `Param.pretrained`) are in the graph set
(`tests/models_pretrained.py`): `rules.forward` adds their grown part's change terms, which the Lean model must too.
The rules' own branches are counted while the expected answers are computed (`tests/branch_coverage.py`, `collected`),
so `tests/test_rulecheck.py` can require that every branch of every modelled rule is reached by some query.

What this test cannot see: the model reads the claims' coefficients from a file generated from tensor_engine/claims
(tests/gen_rulecheck_claims.py), so a wrong coefficient inside a claim's own terms is copied into the model and both
sides agree; only the claim's `<claim>_scaling_holds` proof (tests/test_claims.py) catches that. The test checks the
wiring of claims to op inputs, branches, effects and helpers.
"""
# Imported by topic modules so xdist can distribute the suite by file.
from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import functools
import gc
import importlib
import io
import itertools
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote
from dataclasses import dataclass, replace
from fractions import Fraction

import pytest

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.claims import core as claims_core
from tensor_engine import (Assumptions, Graph, Mono, Propagation, claims, primitives, provenance, roles, rule_memo,
                           rulecheck_fields, rules, solve)
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.steps import STEPS as STEP_LEAVES
from tensor_engine.defn import memo as term_memo, pointwise
from tensor_engine.defn.term import BATCH, POSITION, FeaturePlacementError
from tensor_engine.exponents import Affine, Envelope, Var, exact_key, sweeping
from tensor_engine.claims.core import shifted, unlogged
from tensor_engine.assumptions import BroadcastMean, ExactRank
from tensor_engine.calculus import ADAM, MUON, Chain, Orthogonal
from tensor_engine.update_norms import Balanced, UnitRMS
from tensor_engine.graph import AVERAGED, SUMMED, Dim, Op, Param, Reduction, Tensor, _TensorSource, along_scale, total_size
from tensor_engine.model_zoo import models as M
from tests import cached, disk_cache, rulecheck_projections as projections
from tests import rulecheck_operands as operands
from tests.rulecheck_dag import Index, index_sources as _index_sources
from tests.branch_coverage import HAVE_MONITORING, BranchRecorder, compared, outside, unreviewed, window
from tests.derivation_grid import ASSUMPTIONS as SHARED_ASSUMPTIONS
from tests.derivation_grid import (ASSUMPTION_GRAPHS, FULL_ASSUMPTIONS, GRAPHS as SHARED_GRAPHS,
                                   OPTIMIZERS as SHARED_OPTIMIZERS)
from tests.models_coverage import (dropout_both_kinds, kept_axis_self_attention, rope_on_fixed_input,
                                  self_masked_attention, shared_qk_attention)
from tensor_engine.primitives.keymask import conformance_graph as keymask_graph
from tensor_engine.primitives.pool import conformance_graph as pool_graph
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tensor_engine.primitives.stop_gradient import conformance_graph as stop_gradient_graph
from tensor_engine.primitives.stream_map import conformance_graph as stream_map_graph
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.depth_stack import stack_start
from tensor_engine.primitives.mix import _conformance_graph as mix_graph
from tensor_engine.primitives.grouped import grouped_block
from tensor_engine.primitives.base import refresh_use_attrs
from tensor_engine.primitives.shortconv import conformance_graph as shortconv_graph
from tensor_engine.primitives.sink_softmax import conformance_graph as sink_softmax_graph
from tensor_engine.primitives.sinkhorn import _conformance_graph as sinkhorn_graph
from tensor_engine.primitives.delta_rule import conformance_graph as delta_rule_graph
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_residual_graph
from tensor_engine.primitives.spatial_transform import conformance_graph as spatial_transform_graph, inserts_constant
from tensor_engine.primitives.spatial_pool import conformance_graph as spatial_pool_graph
from tensor_engine.primitives.feature_reduce import conformance_graph as feature_reduce_graph
from tensor_engine.primitives.unfold import conformance_graph as unfold_graph
from tensor_engine.primitives.zero import conformance_graph as zero_graph
from tensor_engine.primitives.scan import conformance_graph as scan_graph
from tensor_engine import rulecheck_fields as rf
from tensor_engine import rulelang
from tensor_engine.rulelang import NOTHING, Acting, Input, Regime, RuleSet, Str, semantics, vocabulary, walk
from tensor_engine.rulelang import lean as rulelang_lean
from tensor_engine.rulelang.lean import camel
from tests import child_process
from tests.lean_runner import build_exe, requires_lean, run_exe
from tests.patching import holders_of, patch_everywhere

READS = pytest.mark.usefixtures("rulecheck_corpus")     # a test reading the corpus or the witnesses


def depth_stack_graph() -> Graph:
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.linear(g.input("x", d), d, "W")
    g.loss(g.depth_stack(x, "stack", depth=Mono.of(depth=1)), CROSS_ENTROPY)
    return g


def layer_norm_graph() -> Graph:
    """A trained map into a centred norm with a gain (the norm rules' `layer` arms)."""
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W")
    g.loss(g.linear(g.norm(h, "ln", kind="layer"), g.dim("out"), "head"))
    return g


def zero_gain_norm_graph() -> Graph:
    """head(h + norm(h) * 0): a trained h into a norm with a fixed zero gain (the `zero_gain` arms)."""
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W")
    g.loss(g.linear(g.add(h, g.norm(h, "dead", gain=False, constant_gain=0.0), "sum"), g.dim("out"), "head"))
    return g


def floor_bound_graph() -> Graph:
    """Each norm kind fed below its eps at the base build (a fixed multiplier of base value 1e-8): its rules read the
    floor-bound branch (`primitives.base.floor_bound`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1, base_size=32), g.dim("out")
    s = h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono(), "small", base_factor=1e-8)
    for kind, gain in (("rms", True), ("l2", False), ("layer", True)):
        s = g.add(s, g.norm(h, f"{kind}_norm", kind=kind, gain=gain), f"with_{kind}")
    g.loss(g.linear(s, d_out, "W_out"))
    return g


def random_bias_pool_graph() -> Graph:
    """Pool whose positional bias has a random initial part, complementing the zero-init conformance graph."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("hidden", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    pooled = g.pool(h, g.linear(h, d, "W_logits", zero_init=True), block, "pooled", zero_init=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def shared_score_bias_graph() -> Graph:
    """A score bias whose table is shared by the heads, which grow with width: its gradient sums over them (the
    conformance graph's table has a row per head)."""
    g = Graph()
    d, classes = g.dim("d_model", width=1), g.dim("classes")
    heads, head_dim, buckets = g.dim("heads", width=1), g.dim("head_dim"), g.dim("buckets", base_size=2)
    h = g.linear(g.input("x", g.dim("feats"), encoding="dense"), d, "embed")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    index = [[min(query - key, 1) if key <= query else -1 for key in range(3)] for query in range(3)]
    biased = g.score_bias(scores, "biased", buckets, index, zero_init=False)
    g.loss(g.linear(g.reshape(g.attend(g.softmax(biased, "probs"), v, "attn"), (d,), "merge"), classes, "W_o"))
    return g


def random_query_depth_read_graph() -> Graph:
    """A depth read with a random query, complementing AttnRes's zero-initialised queries."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("x", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", zero_init=False), CROSS_ENTROPY)
    return g


def keyed_mix_graph() -> Graph:
    """A mix whose coefficient gradient also sums over broadcast key positions."""
    g = Graph()
    n, keys, d = g.dim("n"), g.dim("keys", positions=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix", keys=keys.size), CROSS_ENTROPY)
    return g


def targets_mix_graph() -> Graph:
    """A mix into a growing number of targets: its values' gradient sums over them (`Mix.backward`)."""
    g = Graph()
    n, targets, d = g.dim("n"), g.dim("targets", width=1), g.dim("hidden", width=1)
    weights = g.input("weights", (n, targets), encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix"), CROSS_ENTROPY)
    return g


def growing_mix_graph() -> Graph:
    """A mix whose summation dimension has a nonzero exponent."""
    g = Graph()
    n, d = g.dim("terms", heads=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix"), CROSS_ENTROPY)
    return g


def fixed_sum_mix_graph(eps: float = 0.0) -> Graph:
    """`hyper_residual.conformance_graph` whose streams are also mixed by a Sinkhorn projection of their own (exact column
    sums at ``eps`` = 0) before the read: the mixing's change acts on the streams' copy deviation only
    (claims.FIXED_SUM_ANNIHILATION)."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        return g.bias(g.linear(xh, dims, "W_" + name), "S_" + name, zero_init=True)

    A = g.act(gate((n,), "pre"), "sigmoid", name="A")
    C = g.act(gate((n,), "post"), "sigmoid", name="C")
    B = g.sinkhorn(gate((n, n), "res"), n, n, "B", eps=0.0)
    R = g.sinkhorn(gate((n, n), "mix"), n, n, "R", eps=eps)
    h = g.norm(g.mix(A, g.mix(R, X, n, "mixed"), n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res")
    xf = g.norm(X, "xf", gain=False)
    pre = g.act(g.bias(g.linear(xf, (n,), "W_head_pre"), "S_head_pre", zero_init=True), "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"))
    return g


def same_qk_delta_rule_graph() -> Graph:
    """A delta rule whose identical q/k tensor contracts over a growing key dimension."""
    g = Graph()
    positions = g.dim("positions")
    key = g.dim("key", width=1)
    value = g.dim("value")
    qk = g.input("qk", (positions, key), encoding="dense")
    v = g.input("v", (positions, value), encoding="dense")
    g.loss(g.delta_rule(qk, qk, v, None, None, "delta"))
    return g


def depth_push_graph() -> Graph:
    """A depth push onto a stack growing along depth."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("stack_input", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_push(stack, g.input("entry", d), "push"), CROSS_ENTROPY)
    return g


def partial_depth_read_graph() -> Graph:
    """A two-input depth read, used to isolate its stack and partial contributions."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("stack_input", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", partial=g.input("partial", d), zero_init=False,
                        positions=Mono.of(positions=Fraction(2, 3))), CROSS_ENTROPY)
    return g


def structural() -> Graph:
    """Ops the reference models do not use: conv, sigmoid, concat, expand (grouped-query style), a zero-initialised
    matrix, a fixed multiplier, offset and a broadcast gain, all feeding the loss."""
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
    y = g.gain(g.mul(z, gate, "zg"), "gain", (n,))
    g.loss(g.linear(g.add(y, h1, "sum"), d_out, "Wout"))
    return g


def range_graph() -> Graph:
    """Every on-range activation on a tanh's bounded output (its range claims), on a linear map of it, sub-Gaussian
    (its sub-Gaussian claims: `act.subgaussian_read`), and, where it has claims there, on a negated softplus of that map,
    nonpositive (`act.nonpositive_read`)."""
    g = Graph()
    n = g.dim("hidden", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, n, "W_in")
    for fn in (fn for fn, a in ACTIVATIONS.items() if a.on_range is not None):
        t = g.act(h, "tanh", f"t_{fn}")
        z = g.linear(t, n, f"W_{fn}")
        h = g.add(g.act(t, fn, f"bounded_{fn}"), g.act(z, fn, fn), f"sum_{fn}")
        if ACTIVATIONS[fn].nonpositive is not None:
            negated = g.scale(g.act(z, "softplus", f"soft_{fn}"), Mono(), f"negated_{fn}", base_factor=-1.0)
            h = g.add(h, g.act(negated, fn, f"nonpositive_{fn}"), f"with_nonpositive_{fn}")
    g.loss(g.linear(h, g.dim("classes"), "W_out"))
    return g


def zero_init_tied_graph() -> Graph:
    """A zero-initialised weight also used transposed, on parallel paths (in sequence the two zeros would be an exact
    saddle): the transposed use's forward reads the transposed fans for the grown size."""
    g = Graph()
    d_in, h = g.dim("in", width=1), g.dim("hidden", width=2)
    x = g.input("x", d_in, encoding="dense")
    hidden = g.linear(x, h, "V")
    down = g.linear(g.linear(hidden, d_in, "W", zero_init=True), h, "U")
    up = g.linear(x, h, "W_t", shared="W")
    g.loss(g.linear(g.add(g.add(down, up, "both"), hidden, "sum"), g.dim("classes"), "W_out"))
    return g


def l2_norm_gain_graph() -> Graph:
    """A unit-L2 norm with a gain: its gain's gradient reads the L2 shift."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W_in")
    g.loss(g.linear(g.norm(h, "n", kind="l2"), g.dim("classes"), "W_out"))
    return g


def grouped_routed_graph(*, zero_init: bool = False) -> Graph:
    """A routed broadcast group with independently growing member and support sizes."""
    g = Graph()
    inp, members = g.dim("in", width=1), g.dim("members", groups=1)
    active, out = g.dim("active", experts=1), g.dim("out", width=1)
    y = g.grouped(g.input("x", inp, encoding="dense"), members, out, "W_group", zero_init=zero_init)
    y.producer.attrs.update(support_over=members, support=active.size)
    g.loss(g.linear(g.reshape(y, (g.dim("flat", width=1, groups=1),), "flat"), g.dim("classes"), "W_out"))
    return g


def asymmetric_grouped_graph() -> Graph:
    g = Graph()
    inp, out = g.dim("in", width=1), g.dim("out", width=2)
    g.loss(g.grouped(g.input("x", inp, encoding="dense"), g.dim("members", groups=1), out, "W"), CROSS_ENTROPY)
    return g


def growing_shortconv_graph(*, zero_init: bool = False) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    y = g.shortconv(g.input("x", d), g.dim("kernel", kernel=1), "conv", zero_init=zero_init)
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def growing_sink_softmax_graph(*, zero_init: bool = False) -> Graph:
    g = Graph()
    heads = g.dim("heads", width=1)
    probs = g.sink_softmax(g.input("scores", heads), "probs", keys=Mono.of(keys=1), zero_init=zero_init)
    g.loss(g.linear(probs, g.dim("out"), "W_out"))
    return g


def route_graph(*, normalize: bool = True, softmax: bool = False, values_act: bool = False,
                every: bool = False, members_base: int = 4, top_base: int = 2) -> Graph:
    """``values_act``: the values an activation of the members' matrix use (not member-private values); ``every``: k = N
    (`selects_all`); ``members_base`` / ``top_base``: N / k at the reference (k = 1 there leaves a normalised router no
    gradient, `solve._check_gradient_free_rays`)."""
    g = Graph()
    members = g.dim("members", base_size=members_base, experts=1)
    top = members.size if every else Mono.of(experts=Fraction(1, 2))
    hidden = g.dim("hidden", width=1)
    source = g.input("source", g.dim("in", width=1), encoding="dense")
    scores = g.linear(source, members, "W_scores")
    if softmax:         # router probabilities over the members
        scores = g.feature_softmax(scores, members, "probs")
    values = g.linear(source, (members, hidden), "W_values")
    if values_act:
        values = g.act(values, "silu", "values")
    routed = g.route(scores, values, members, top, "routed", normalize=normalize,
                     top_base_size=members_base if every else top_base,
                     scale=Mono.of(experts=Fraction(-1, 3)))
    g.loss(g.linear(routed, g.dim("classes"), "W_out"))
    return g


def private_route_graph() -> Graph:
    """A route over a member-private input: grouped up -> act -> grouped down (``private_input`` on the down use), at
    reference k = 2 of N = 4 (as `route_graph`)."""
    g = Graph()
    members = g.dim("members", base_size=4, experts=1)
    hidden, out = g.dim("hidden", width=1), g.dim("out", width=1)
    source = g.input("source", g.dim("in", width=1), encoding="dense")
    scores = g.linear(source, members, "W_scores")
    up = g.act(g.grouped(source, members, hidden, "W_up"), "silu", "up")
    routed = g.route(scores, g.grouped(up, members, out, "W_down"), members, Mono.of(experts=Fraction(1, 2)), "routed",
                     top_base_size=2)
    g.loss(g.linear(routed, g.dim("classes"), "W_out"))
    return g


def routed_linear_graph(*, transpose: bool = False) -> Graph:
    """A linear map routed over one of its growing output blocks."""
    g = Graph()
    block = g.dim("blocks", width=1)
    inp, out = g.dim("in"), g.dim("out")
    if transpose:
        g.linear(g.input("declaration", (block, inp), encoding="dense"), out, "W")
        op = g.linear(g.input("x", out, encoding="dense"), (block, inp), "WT", shared="W").producer
    else:
        op = g.linear(g.input("x", inp, encoding="dense"), (block, out), "W").producer
    op.attrs.update(support_over=block, support=Mono())
    g.loss(op.output, CROSS_ENTROPY)
    return g


def delta_rule_variant(*, decay: str = "channel", erase: bool = True, same_qk: bool = False,
                       gap: bool = False, transform: str | None = None, beta: bool = True) -> Graph:
    """A small scan graph for structural branches the end-to-end conformance case does not select."""
    unbounded = decay == "absent" and not erase       # no decay, no erasure: the memory is the sequence (derived)
    g = Graph(seq=Mono.of(seq=1) if unbounded else Mono.of(width=1))     # memory <= seq
    heads, key, value = g.dim("heads"), g.dim("key", width=1), g.dim("value", width=1)
    q = g.input("q", (heads, key), encoding="dense")
    k = q if same_qk else g.input("k", (heads, key), encoding="dense")
    v = g.input("v", (heads, value), encoding="dense")
    beta = g.input("beta", heads, encoding="dense") if beta else None
    gate = None
    if decay != "absent":
        dims = heads if decay == "scalar" else (heads, key)
        raw = g.input("decay_raw", dims, encoding="dense")
        gate = g.act(raw, "bounded_decay", "decay") if gap else raw
        if transform is not None:
            gate = g.act(gate, transform, "decay_transform")
    # memory n next to a decay (its decay -> 1 regime); an erasing scan's growing memory is refused: its default
    out = g.delta_rule(q, k, v, gate, beta, "scan", memory=None if unbounded or erase else Mono.of(width=1),
                      erase=erase)
    g.loss(out, CROSS_ENTROPY)
    return g


def sqrt_of_floored_graph() -> Graph:
    """A square root of a floored input (a sigmoid of a tanh), the one input the sqrt activation's rules read."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="cap"), "sigmoid", name="floor")
    g.loss(g.linear(g.act(h, "sqrt", name="root"), d_out, "W_out"))
    return g


def upstream_tails_graph() -> Graph:
    """The upstream of a bounded-range activation (exp) holds each kind of op its entry tail reads: an uncapped
    activation, an exp of a sub-Gaussian input and of a bounded one, a tied weight used transposed (no tail, capped
    before any exp), and a pretrained weight (no tail) with a linear map after it."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    rect = g.act(g.linear(x, n, "W_a"), "relu", name="rect")
    wild = g.act(rect, "exp", name="wild")
    tied = g.linear(g.act(g.linear(x, n, "W_t"), "tanh", name="cap0"), d_in, "W_t_t", shared="W_t")
    back = g.add(tied, g.linear(g.act(wild, "tanh", name="cap"), d_in, "W_f"), "back")
    down = g.act(back, "tanh", name="cap2")
    kept = g.linear(g.linear(down, n, "W_c"), n, "W_e")
    g.freeze("W_c", pretrained=True)
    tame = g.act(g.act(kept, "tanh", name="cap3"), "exp", name="tame")
    g.loss(g.linear(g.act(g.act(tame, "tanh", name="cap4"), "exp", name="bounded"), d_out, "W_out"))
    return g


def chart_graph() -> Graph:
    """A two-degree profile and a unit-only profile exercise both arms of the chart rules."""
    from tensor_engine.defn import term as t
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    skip = t.co("add", x, t.co("pow", x, t.Const((), 3)))
    out = g.dim("out")
    for i, expr in enumerate((skip, t.co("exp", t.co("neg", x)))):
        y = g.define(t.Defn(expr), [h], f"region{i}")
        g.loss(g.linear(y, out, f"head{i}"), CROSS_ENTROPY)
    return g


def selections_graph() -> Graph:
    """Selections of every index-map kind `defn.structure.repeats_positions` decides: an integer, a range, distinct
    and repeated indices, and no table (a mask enters as its table, `frontend._mask_positions`); each is a `reshape` op
    with `slice`, read through `select_forward`."""
    g = Graph()
    width, out = g.dim("width", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), "tanh", "act")
    index = {"one": (1, 0), "range": (1, slice(0, 2)), "distinct": (1, [0, 2]), "repeated": (1, [0, 0, 2]),
             "unrecorded": None}
    parts = [g.slice(h, (width,), name, position_index=selector) for name, selector in index.items()]
    for k, part in enumerate(parts):
        g.loss(g.linear(part, out, f"W_{k}"))
    return g


def _tie_blocks(g: Graph) -> Graph:
    """``g`` with every block parameter shared across depth (`Graph.tie_depth`)."""
    g.tie_depth(*{op.param.name for block in roles.blocks(g).values() for op in block.ops if op.param is not None})
    return g


GRAPHS = {
    "frontier_depth_stack": depth_stack_graph,
    "frontier_stop_gradient": stop_gradient_graph,
    "frontier_keymask": keymask_graph,
    "frontier_keymask_hidden_diagonal": self_masked_attention,
    # a self-contraction's diagonal shown (window) and value dependent (top-k): `own_position`'s other arms
    "frontier_keymask_shown_diagonal": lambda: self_masked_attention("window"),
    "frontier_keymask_selected_diagonal": lambda: self_masked_attention("topk"),
    "frontier_keymask_kept_axis": kept_axis_self_attention,     # a contracted coordinate the map keeps: no Gram
    "frontier_pool": pool_graph,
    "frontier_pool_random_bias": random_bias_pool_graph,
    "frontier_attnres": attnres_graph,
    "frontier_depth_read_random": random_query_depth_read_graph,
    "frontier_mix": mix_graph,
    "frontier_mix_keyed": keyed_mix_graph,
    "frontier_mix_fixed_sums": fixed_sum_mix_graph,
    "frontier_mix_targets": targets_mix_graph,
    "frontier_grouped": grouped_block,
    "frontier_grouped_routed": grouped_routed_graph,
    "frontier_grouped_routed_zero": lambda: grouped_routed_graph(zero_init=True),
    "frontier_shortconv": shortconv_graph,
    "frontier_shortconv_growing": growing_shortconv_graph,
    "frontier_shortconv_growing_zero": lambda: growing_shortconv_graph(zero_init=True),
    "frontier_sink_softmax": sink_softmax_graph,
    "frontier_sink_softmax_growing_random": growing_sink_softmax_graph,
    # copies (`copies`): the deviation channel, a residual and a stream on a copy axis
    "frontier_gated_broadcast": lambda: M.gated_residual(broadcast=True),
    "frontier_route": route_graph,
    "frontier_route_unnormalized": lambda: route_graph(normalize=False),
    "frontier_route_act_values": lambda: route_graph(values_act=True),
    "frontier_route_private": private_route_graph,
    "frontier_feature_softmax": lambda: route_graph(normalize=False, softmax=True),
    "frontier_score_bias": score_bias_graph,
    "frontier_score_bias_shared": shared_score_bias_graph,
    "frontier_sinkhorn": sinkhorn_graph,
    "frontier_delta_rule": delta_rule_graph,
    "frontier_hyper_residual": hyper_residual_graph,
    "frontier_spatial_pool": spatial_pool_graph,
    "frontier_spatial_transform": spatial_transform_graph,
    "frontier_feature_reduce": feature_reduce_graph,
    "frontier_unfold": unfold_graph,
    "frontier_zero": zero_graph,
    "frontier_chart": chart_graph,
    "frontier_scan": scan_graph,
    "frontier_layer_norm": layer_norm_graph,
    "frontier_zero_gain_norm": zero_gain_norm_graph,
    "frontier_floor_bound": floor_bound_graph,
    # post-norm: the map's own gains' and biases' writes beside the matrices' changes passing through it
    "frontier_stream_map": lambda: stream_map_graph(weights=True),
    **SHARED_GRAPHS,

    # depth-tied blocks (the `dt` assumption: coherent forward bound, delta and tied gradient) and the sum over expand copies
    # (the `cc` assumption: common part present / absent)
    "deep_tied": lambda: M.deep_transformer(tied_depth=True),
    "deep_tied_modern": lambda: M.deep_transformer(modern=True, tied_depth=True),
    "hyper_residual_tied": lambda: _tie_blocks(hyper_residual_graph()),
    "attnres_tied": lambda: _tie_blocks(attnres_graph()),
    "copy_sum_trainable": lambda: M.copy_sum(),
    "copy_sum_frozen": lambda: M.copy_sum(trainable=False),
    "structural": structural,
    "selections": selections_graph,
    "zero_init_tied": zero_init_tied_graph,
    "act_ranges": range_graph,
    "l2_norm_gain": l2_norm_gain_graph,
    # two readouts of one hidden state (the share of each is what the derivation sets; `init_grads` and `weak_shares` below
    # set the rule-level shares directly). The stop-gradient variant is not in the rule model.
    "two_heads": lambda: M.two_heads(),
    # one-hot / position-index inputs over dims that grow with width (column lookups: fan-in 1 whatever the dim's size),
    # a zero-initialised position table, and a lookup matrix that a tied readout also uses densely
    "lookup_growing": lambda: M.lookup_mlp(positions=True),
    "lookup_tied": lambda: M.lookup_mlp(tied=True),
    # dropout (a noise source: the noise channels' calls are recorded too)
    "dropout_mlp": lambda: M.dropout_mlp(),
    "dropout_mlp_example": lambda: M.dropout_mlp(per="example"),
    "dropout_mlp_derived": lambda: M.dropout_mlp(ratio=None),
    "dropout_stack": lambda: M.dropout_stack(1),
    "dropout_stack_example_half": lambda: M.dropout_stack(Fraction(1, 2), per="example"),
    "dropout_stack_derived": lambda: M.dropout_stack(1, ratio=None),
    # pretrained frozen weights (a random part and a grown part, no update): rules.forward adds the grown part's action
    # branches the architectures above never reach (the coverage gate in tests/test_rulecheck.py asks for each): the
    # identity, sin and gelu_tanh activations (output ~ input), weight sharing making the scores coherent at init, both kinds of
    # dropout mask in one graph, an op whose input never changes
    "mlp2_identity": lambda: M.mlp(2, "identity"),
    "mlp2_sin": lambda: M.mlp(2, "sin"),
    "mlp2_gelu_tanh": lambda: M.mlp(2, "gelu_tanh"),
    "mlp2_bounded_decay": lambda: M.mlp(2, "bounded_decay"),
    "mlp2_softplus": lambda: M.mlp(2, "softplus"),
    "mlp2_sqrt_softplus": lambda: M.mlp(2, "sqrt_softplus"),
    "mlp2_relu6": lambda: M.mlp(2, "relu6"),
    "mlp2_hardsigmoid": lambda: M.mlp(2, "hardsigmoid"),
    "mlp2_hardswish": lambda: M.mlp(2, "hardswish"),
    "mlp2_abs": lambda: M.mlp(2, "abs"),
    "mlp2_leaky_relu": lambda: M.mlp(2, "leaky_relu"),
    "mlp2_sqrt": sqrt_of_floored_graph,
    "upstream_tails": upstream_tails_graph,
    "shared_qk_attention": shared_qk_attention,
    "dropout_both_kinds": dropout_both_kinds,
    "rope_fixed_input": rope_on_fixed_input,
}
OPTS = {**SHARED_OPTIMIZERS,
        # Muon with an explicit per-step hard-use rank cap (update_ranks; FLAT_UPDATE_ACTION's cap term)
        "muon_rank": Chain(Orthogonal(rank=Mono.of(positions=1)), "muon"),
        # alternating row / column normalisation: flat, unit-RMS entries
        "balanced": Chain(Balanced()),
        # fixed shape-rescaling of Muon's entries; represented by the resulting parameter scales and flat structure
        "muon_rms": Chain(UnitRMS())}
ASSUME = {
    **SHARED_ASSUMPTIONS,
    # a vanishing built share on every contraction the graphs have (a readout / head): the coherent term lowered by it
    "weak_shares": Assumptions(propagation=Propagation(tuple((name, Mono.of(width="-1/2", depth="-1/4"))
                                                            for name in ("W_out", "unembed", "Wout", "W_side")))),

}
# also run with every assumption set
FULL = {*FULL_ASSUMPTIONS, "structural", "dropout_mlp", "dropout_stack", "two_heads", "deep_normalized_logit",
        "lookup_growing", "frontier_pool", "frontier_pool_random_bias", "frontier_attnres", "frontier_mix",
        "frontier_grouped", "frontier_grouped_routed", "frontier_grouped_routed_zero",
        "frontier_shortconv_growing", "frontier_shortconv_growing_zero", "frontier_sink_softmax_growing_random",
        "frontier_route", "frontier_route_unnormalized", "frontier_sinkhorn"}
# only these optimizers (the hourglass alone takes ~3 s per derivation; the MoE blocks' attribute corpora outgrow 15 GB)
SLOW = {"hdit": ("adam", "hyperp"), "moe": ("adam",), "moe_unnormalized": ("adam",)}
RANKED = {"deep_modern_tied_pos", "deep", "transformer", "mlp2_relu", "lookup_growing"}     # the graphs run with these:
RANK_OPTS = ("muon_rank", "balanced", "muon_rms")
SHARDS = 12    # the corpus' shards: each is built, and compared with the Lean model, as its own test


# ----- serialisation (protocol: formal/TensorEngine/Rules/Query.lean) -------------------------------------------

def _parse_mono(s: str) -> Mono:
    if s == "1":
        return Mono()
    return Mono.from_dict({a: Fraction(p) for a, p in (item.split(":") for item in s.split(","))})


def _parse_opt(s: str):
    return None if s == "_" else _parse_mono(s)


class _Context:
    """A standalone rule context: the channel, the resolved multiplier and the assumptions of one call, and the copy
    deviations of the op's inputs (per input, None: all absent); it records the rule's `require_le` and `emit` calls."""

    def __init__(self, assumptions, channel="shared", factor=None, exact=None,
                 deviation_axis="", deviations=None, inputs=(), tied=False):
        self.assumptions, self.channel, self._factor, self._exact = assumptions, channel, factor, exact
        self.requires, self.emits = [], []
        self.deviation_axis, self.tied = deviation_axis, tied
        self.deviations = {}
        for t, d in zip(inputs, deviations or ()):
            assert self.deviations.setdefault(id(t), d) == d, f"two copy deviations of {t.name}"

    def require_le(self, expr, bound, why):
        self.requires.append((expr, bound))

    def regime(self, *args):
        pass

    def issue(self, message):
        pass

    def emit(self, channel, term):
        self.emits.append((channel, term))

    def saturate(self, op, x, cap):
        return x.min(cap)

    def minimum(self, op, left, right):
        return left.min(right)

    def factor(self, op):
        if self._factor is None:
            raise KeyError("factor")
        return self._factor

    def deviation(self, tensor, axis):
        return self.deviations.get(id(tensor))      # as solve's context, in every channel


def _expected(terms, requires=(), emits=()):
    return (tuple(terms), tuple(requires), tuple(emits))


# the change channels in `solve._delta_terms`' order (a `delta_terms` answer's), with their inputs' query keys
DELTA_TERMS_KEYS = ("dxs_s", "dxs_l", "dxs_p", "dxs_g")
assert len(DELTA_TERMS_KEYS) == len(rules.CHANGE_CHANNELS)
DELTA_TERMS_CHANNELS = tuple(zip(rules.CHANGE_CHANNELS, DELTA_TERMS_KEYS))


ERROR = "error"
STEPS = tuple(map(Fraction, (-1, "-1/2", "1/2", 1)))     # the moves of `_moved` along one axis


def _scales(xs, dxs, g, p, factor, devs) -> list:
    """A call's scales as (role, scale) pairs (None where absent), in `_moved`'s order; a role is the argument and
    the position within it, so it names the same scale in calls of any arity."""
    params = (("sigma", p.sigma), ("mu", p.mu), ("grown", p.grown)) if p is not None else ()
    return [*((("x", j), m) for j, m in enumerate(xs)), *((("dx", j), m) for j, m in enumerate(dxs)), (("g",), g),
            (("factor",), factor), *(((name,), m) for name, m in params),
            *((("dev", j, k), t) for j, terms in enumerate(devs or ()) for k, t in enumerate(terms or ()))]


def _moved(xs, dxs, g, p, factor, devs, axes):
    """The call's scales (xs, dxs, g, p, factor, devs) with one present scale moved by each of `STEPS` along each of
    ``axes`` in turn (none without axes). One scale at a time: an order between scales that only a gap above 1 or a
    joint move flips is not reached here."""
    flat = [m for _, m in _scales(xs, dxs, g, p, factor, devs)]
    for i, m in enumerate(flat):
        if m is None:
            continue
        for ax, step in itertools.product(axes, STEPS):
            rest = iter([*flat[:i], m + Mono.from_dict({ax: step}), *flat[i + 1:]])
            ys, dys, (h, f) = [next(rest) for _ in xs], [next(rest) for _ in dxs], (next(rest), next(rest))
            q = None if p is None else rules.ParamScales(next(rest), next(rest), next(rest))
            yield ys, dys, h, q, f, _map_devs(devs, lambda t: next(rest))


def _axes(op, *monos) -> list[str]:
    """Every axis the call involves (its inputs' scales, the op's sizes and attrs), plus width and depth."""
    found = {"width", "depth"}
    sizes = [t.size for t in op.inputs] + [op.output.size]
    if op.param is not None:
        sizes += [op.param.fan_in, op.param.fan_out]
    attrs = [v for v in op.attrs.values() if isinstance(v, Mono)]
    for m in [*monos, *sizes, *attrs]:
        if isinstance(m, (Mono, Envelope)):
            found |= m.axes
    return sorted(found)


_RULE_ARMS: list[set] = []      # sinks for the rule-set arms taken inside query calls (`_build_attribute_corpus`)
# sinks for the (rule, op kind, role, axis) keys the recorded calls read and those moved (`_build_attribute_corpus`)
_MOVE_COVERAGE: list[tuple[set, set]] = []


_OP_FIELDS: dict | None = None     # while `_record` runs: (op id, assumptions id) -> (op, assumptions, `rf.op_fields`)


def _op_fields(op, a) -> dict:
    """`rf.op_fields`, once per (op, assumptions) of a `_record` run: it reads them, the graph reachable from the op and
    `vocabulary.FLAGS`, all fixed while a run evaluates (the memo keeps the objects, so their ids stay theirs)."""
    memo = _OP_FIELDS
    if memo is None:
        return rf.op_fields(op, a)
    key = id(op), id(a)
    if key not in memo:
        memo[key] = op, a, rf.op_fields(op, a)
    return memo[key][2]


def _call_fields(fn: str, op, xs, dxs, g, p, factor, exact, a, channel, deviation_axis="", deviations=None) -> dict:
    """The fields of `_call`'s query."""
    # the op's own activation alignment (`rules.activation_alignment`): the per-op override resolved as the rules read it
    fields = {**_op_fields(op, a), **rf.assumption_fields(a, op), "aa": rules.activation_alignment(op, a),
              "xs": rf.monos(xs)}
    if fn in ("forward", "delta"):
        fields.update(rf.param_fields(p), channel=channel,
                      factor=rf.opt(factor if "factor" in op.attrs else None), exact=rf.opt(exact),
                      deviation_axis=rf.token(deviation_axis) if deviation_axis else "-",
                      deviations=rf.deviations(op, deviations))
        if fn == "delta":
            fields.update(dxs=rf.monos(dxs))
    elif fn == "backward":
        fields.update(rf.param_fields(p), factor=rf.opt(factor), g=rf.mono(g))
        # Read the term labels, independently of pointwise.pullback's lengths from the physical layout.
        if len(op.inputs) > 1 and (d := term_memo.term_for(primitives.of(op), op)) and (axes := pointwise.broadcasts(d)):
            lengths = {}
            for i, ks in axes.items():
                labels = [d.out.labels[k] for k in ks if d.out.labels[k].sort not in (BATCH, POSITION)]
                if labels:
                    lengths[i] = sum((label.terms for label in labels), Mono())
            if lengths:
                fields["peer_copies"] = rf.monos([lengths.get(i) for i in range(len(op.inputs))])
    else:
        fields.update(factor=rf.mono(factor))
    return fields


def _call(impl: dict, fn: str, *args, tied=False):
    """One query line and its expected answer: the rule `fn` of rules.py (``impl[fn]``) called on these inputs
    (``tied``: in a tied parameter's copy run, which the query does not carry: it changes what is stated, no value)."""
    return rf.query(fn, _call_fields(fn, *args)), _expected_answer(impl, fn, *args, tied=tied)


def _expected_answer(impl: dict, fn: str, op, xs, dxs, g, p, factor, exact, a, channel,
                     deviation_axis="", deviations=None, tied=False, comparison=False):
    """The answer of `_call`'s rule: ``ERROR`` where the rule raises, `rf.Piecewise` where a term is piecewise."""
    has_factor = "factor" in op.attrs
    try:
        # the rule runs inside `window()`: the branches taken here are the ones the comparison exercises
        if fn in ("forward", "delta"):
            ctx = _Context(a, channel, factor if has_factor else None, exact, deviation_axis, deviations, op.inputs,
                           tied)
            with contextlib.nullcontext() if comparison else window():
                out = (impl["forward"](op, xs, p, ctx) if fn == "forward" else impl["delta"](op, xs, dxs, p, ctx))
            expected = _expected(out, ctx.requires, ctx.emits)
        elif fn == "backward":
            with contextlib.nullcontext() if comparison else window():
                expected = _expected(impl["backward"](op, xs, g, p, factor, a))
        else:
            with contextlib.nullcontext() if comparison else window():
                expected = _expected([impl["param_activation"](op, xs, a, factor)])
    except projections.CoverageError:
        raise
    except Exception:            # noqa: BLE001  (the Lean model must fail too)
        expected = ERROR
    if expected != ERROR:
        terms, requires, emits = expected
        rf.monos([*terms, *(m for pair in requires for m in pair), *(m for _, m in emits)])
    return expected


def _rays(axes) -> list[dict[str, Fraction]]:
    """The rays a piecewise query is compared on: each axis, each pair at rates 1:1, 1:2 and 2:1, all at once."""
    one = Fraction(1)
    pairs = [{a: x, b: y} for i, a in enumerate(axes) for b in axes[i + 1:]
             for x, y in ((one, one), (one, 2 * one), (2 * one, one))]
    return [{a: one} for a in axes] + pairs + ([{a: one for a in axes}] if len(axes) > 2 else [])


def _along(m, rates):
    return None if m is None else along_scale(m, rates)


def _along_param(p, rates):
    return None if p is None else rules.ParamScales(*(_along(m, rates) for m in (p.sigma, p.mu, p.grown)))


def _along_args(args, rates):
    """An evaluation's arguments on the graph grown along ``rates`` (`Graph.along`): every scale one power law."""
    graph, scales, assumptions, factors = args
    g = graph.along(rates)
    return (g, {name: _along_param(s, rates) for name, s in scales.items()},
            solve._along_assumptions(assumptions, rates, graph, g),
            None if factors is None else {name: _along(m, rates) for name, m in factors.items()})


def _copies(op, ctx) -> tuple:
    """The context's deviation axis and, for an op with a copy axis, each input's copy deviation along it."""
    if "copy_axis" not in op.attrs:
        return ctx.deviation_axis or "", None
    return ctx.deviation_axis or "", [ctx.deviation(t, op.attrs["copy_axis"].name) for t in op.inputs]


def _map_devs(devs, f):
    """Copy deviations (per input: None, [] or [term]) with ``f`` applied to every term."""
    return None if devs is None else [None if d is None else [f(t) for t in d] for d in devs]


def _declares_own_parameter_regime_read(op) -> bool:
    return op.param is not None and any(read.input_index is None for read in primitives.of(op).regime_reads(op))


def _record(args, queries: dict, moves: bool = True, memoise: bool = True, only=None) -> list:
    """Re-run the evaluation `args` with the four rules wrapped; add each call to ``queries`` (query -> expected
    answer), and, with ``moves``, each call with a scale not yet moved along one of its axes in its context (rule, op
    kind, assumptions, channel, copy axis; a piecewise call: in any context of its kind) with its scales moved
    (`_moved`). A call with a piecewise scale among its inputs
    or results is added along rays (`_rays`): made again on the graph grown along each (`Graph.along`). ``memoise``
    records a repeated call (and a repeated `delta_terms` replay) once. ``only`` (rule, op kind): record only those calls (the evaluation and the
    replays, whose rule calls are recorded too, run whole)."""
    real = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}
    owner = {id(op): args[0] for op in args[0].ops}      # the graph of each op (projected graphs included)
    grown: dict = {}
    along_assumed: dict = {}
    done: dict = {}         # `once`'s: key -> (the objects whose ids are in it, the logs of its run)
    moved: set = set()      # (rule, op kind, assumptions, channel, copy axis, role, axis): the moves recorded
    read: set = set()       # (rule, op kind, role, axis): those moved in any context

    def once(key, keep, compute) -> None:
        """Record a call's queries once per key (rules are pure functions of their arguments and the graph is fixed
        while it evaluates); a repeat replays the rule branches the first run logged (its claim reads are `unlogged`:
        the engine's `claims_used` around the recorded rule sees only that rule's)."""
        if not memoise:
            compute()
        elif key in done and done[key][1].replayable():
            done[key][1].replay()
        else:       # a first run, or one logged without the readings this caller collects
            done[key] = keep, rule_memo.recorded(compute)[1]

    def along(op, rates):
        """Op's graph grown along ``rates``, op's copy in it, and op's graph."""
        graph = owner[id(op)]
        key = id(graph), tuple(sorted(rates.items()))
        if key not in grown:
            g = graph.along(rates)
            grown[key] = g, dict(zip(map(id, graph.ops), g.ops))
            owner.update({id(o): g for o in g.ops})
        g, ops = grown[key]
        return g, ops[id(op)], graph

    def along_assumptions(a, rates, graph, h):
        """`solve._along_assumptions`, one object per (assumptions, grown graph): `add` keys calls on its id."""
        key = id(a), id(h)
        if key not in along_assumed:
            along_assumed[key] = a, solve._along_assumptions(a, rates, graph, h)
        return along_assumed[key][1]

    # Different moves can become the identical call along a ray. Share those replays within this immutable
    # recording only; never key on the serialized query, whose potential collisions we are testing.
    projected = rule_memo.OnceMemo()

    def sample(fn, op, xs, dxs, g, p, factor, exact, a, channel, axis, devs):
        def run():
            return _call(real, fn, op, xs, dxs, g, p, factor, exact, a, channel, axis, devs)
        if not memoise:
            return run()
        key = (fn, op, exact_key(xs), exact_key(dxs), exact_key(g), rule_memo.param_key(p), exact_key(factor),
               exact_key(exact), id(a), channel, axis, exact_key(devs))
        return projected.call(key, a, run)

    def record(fn, op, xs, dxs, g, p, factor, exact, a, channel, checked, copies) -> bool:
        """Add the call's queries; whether it is piecewise (made along rays)."""
        axis, devs = copies
        piecewise = False
        try:
            calls = [_call(real, fn, op, xs, dxs, g, p, factor, exact, a, channel, axis, devs)]
        except rf.Piecewise:
            piecewise = True
            calls = []
            for rates in _rays(_axes(op, *xs, *dxs, g, factor, exact, *((p.sigma, p.mu, p.grown) if p else ()),
                                     *(t for d in devs or () for t in d or ()))):
                h, hop, graph = along(op, rates)
                calls.append(sample(fn, hop, [_along(x, rates) for x in xs],
                                   [_along(d, rates) for d in dxs], _along(g, rates), _along_param(p, rates),
                                   _along(factor, rates), _along(exact, rates),
                                   along_assumptions(a, rates, graph, h), channel, axis,
                                   _map_devs(devs, lambda t: _along(t, rates))))
        for q, expected in calls:
            if checked:
                assert expected != ERROR, q
                assert queries.setdefault(q, expected) == expected, q
            else:
                queries.setdefault(q, expected)
        return piecewise

    def add(fn, op, xs, dxs=(), g=None, p=None, factor=None, exact=None, a=Assumptions(), channel="shared",
            copies=("", None)):
        if (only is not None and only != (fn, op.kind)) or claims_core.attribution() is not None:
            return      # under attribution a rule's readings are tagged (`attainment.Symbolic`): not the plain rule's

        def compute():
            piecewise = record(fn, op, xs, dxs, g, p, factor, exact, a, channel, True, copies)
            axes = _axes(op, *xs, *dxs, g, factor, exact, *((p.sigma, p.mu, p.grown) if p is not None else ()))
            scaled = [(role, ax) for role, m in _scales(xs, dxs, g, p, factor, copies[1]) if m is not None
                      for ax in axes]
            reached = {(fn, op.kind, id(a), channel, copies[0], role, ax) for role, ax in scaled}
            kind_read = {(fn, op.kind, role, ax) for role, ax in scaled}
            for reads, _ in _MOVE_COVERAGE if moves else ():
                reads |= kind_read
            # each kind's scales are moved along each axis a call reads them on; a piecewise call, remade on every ray
            # (`_rays`), only where no other context of its kind moves that scale along that axis
            if moves and not (kind_read <= read if piecewise else reached <= moved):
                moved.update(reached)
                read.update(kind_read)
                for _, moves_made in _MOVE_COVERAGE:
                    moves_made |= kind_read
                for ys, dys, h, q, f, devs in _moved(xs, dxs, g, p, factor, copies[1], axes):
                    record(fn, op, ys, dys, h, q, f, ys[0] if exact is not None else None, a, channel, False,
                           (copies[0], devs))
            if p is not None and not (fn == "forward" and _declares_own_parameter_regime_read(op)):
                # The Lean model cannot represent this malformed missing-scales call.
                record(fn, op, xs, dxs, g, None, factor, exact, a, channel, False, copies)

        devs = None if copies[1] is None else tuple(None if d is None else exact_key(d) for d in copies[1])
        with unlogged(), shifted(None):     # the probes stay out of the rule's claim reads and tags (`bound_types`)
            once((fn, id(op), exact_key(list(xs)), exact_key(list(dxs)), exact_key(g), rule_memo.param_key(p),
                  exact_key(factor), exact_key(exact), id(a), channel, copies[0], devs), (op, a), compute)

    def factor_of(op, ctx):
        return ctx.factor(op) if "factor" in op.attrs else None

    def forward(op, xs, p, ctx):
        # a pretrained weight's grown part is read through the op's delta rule, which a norm gives its input's exact
        # scale (evaluation reads the input scale itself)
        add("forward", op, xs, p=p, factor=factor_of(op, ctx), exact=xs[0] if xs else None, a=ctx.assumptions,
            channel=ctx.channel, copies=_copies(op, ctx))
        return real["forward"](op, xs, p, ctx)

    def delta(op, xs, dxs, p, ctx):
        add("delta", op, xs, dxs, p=p, factor=factor_of(op, ctx), exact=xs[0] if xs else None, a=ctx.assumptions,
            channel=ctx.channel, copies=_copies(op, ctx))
        return real["delta"](op, xs, dxs, p, ctx)

    def backward(op, xs, g, p, factor, a):
        add("backward", op, xs, g=g, p=p, factor=factor, a=a)
        return real["backward"](op, xs, g, p, factor, a)

    def param_activation(op, xs, a, factor=Mono()):
        add("param_activation", op, xs, factor=factor, a=a)
        return real["param_activation"](op, xs, a, factor)

    real_terms = solve._delta_terms
    real_propagate = solve._propagate
    propagation_calls = []

    def propagate(*propagate_args):
        out = real_propagate(*propagate_args)
        _, scales, ctx, streams, *_ = propagate_args
        if not ctx.assumptions.earliest:        # as `_propagate_calls`
            propagation_calls.append((scales, ctx, dict(streams), out))
        return out

    def delta_terms_query(graph, op, xs, change, live, frozen, a, factors):
        # replay on a fresh evaluation context (the same multipliers and assumptions)
        replay = solve._EvalContext(graph, a, factors)
        expected = real_terms(op, xs, change, live, frozen, replay)
        fields = {**rf.op_fields(op, a), **rf.param_fields(live), **rf.assumption_fields(a, op),
                  "factor": rf.opt(replay.factor(op)) if "factor" in op.attrs else "_",
                  "exact": rf.opt(xs[0] if xs else None),
                  "deviations": rf.deviations(op, _copies(op, replay)[1]), "xs": rf.monos(xs)}
        for c, key in DELTA_TERMS_CHANNELS:
            fields[key] = rf.monos([change[t][c] for t in rules.operands(op)])
        # the channels' terms, `None`-separated
        terms: tuple = ()
        for i, (c, _) in enumerate(DELTA_TERMS_CHANNELS):
            terms += ((None,) if i else ()) + tuple(expected[c])
        answer = (terms, (), ())
        rf.monos([m for m in terms if m is not None])     # a piecewise term raises: the call is compared along rays
        if only is None:
            q = rf.query("delta_terms", fields)
            assert queries.setdefault(q, answer) == answer, q

    def delta_terms(op, xs, change, live, frozen, ctx):
        out = real_terms(op, xs, change, live, frozen, ctx)

        def queries_of():
            try:
                delta_terms_query(ctx.graph, op, xs, change, live, frozen, ctx.assumptions, ctx.factors)
            except rf.Piecewise:
                axes = _axes(op, *xs, *(v for t in rules.operands(op) for v in change[t].values()),
                             *((live.sigma, live.mu, live.grown) if live else ()))
                for rates in _rays(axes):
                    h, hop, graph = along(op, rates)
                    delta_terms_query(h, hop, [_along(x, rates) for x in xs],
                                      {h.tensors[t.name]: {c: _along(v, rates) for c, v in change[t].items()}
                                       for t in rules.operands(op)},
                                      _along_param(live, rates), _along_param(frozen, rates),
                                      along_assumptions(ctx.assumptions, rates, graph, h),
                                      {name: _along(m, rates) for name, m in ctx.factors.items()})

        with unlogged(), shifted(None):     # as `add`
            once(("delta_terms", id(ctx.graph), id(op), exact_key(list(xs)),
                  tuple(tuple((c, exact_key(v)) for c, v in change[t].items()) for t in rules.operands(op)),
                  rule_memo.param_key(live), rule_memo.param_key(frozen), id(ctx.assumptions),
                  tuple((name, exact_key(m)) for name, m in ctx.factors.items())), (ctx.graph, op, ctx.assumptions),
                 queries_of)
        return out

    wrapped = {"forward": forward, "delta": delta, "backward": backward, "param_activation": param_activation}
    global _OP_FIELDS
    try:
        _OP_FIELDS = {}
        for name, fn in wrapped.items():
            setattr(rules, name, fn)
        solve._delta_terms = delta_terms
        solve._propagate = propagate
        with term_memo.scope():     # one binding per op, as in derive_for; every rule still runs
            solve._evaluated(*args, unsettled=True)     # its rule calls are recorded, settled or not
    finally:
        _OP_FIELDS = None
        for name, fn in real.items():
            setattr(rules, name, fn)
        solve._delta_terms = real_terms
        solve._propagate = real_propagate
    return propagation_calls


def _pinned(args):
    """``args`` with the propagation shares the evaluation ends with: that one evaluation (not the fixed-point
    iteration around it) is what a sweep query is of."""
    if args[2].propagation is not None:
        return args
    graph = args[0]
    derived = solve._evaluated(*args, unsettled=True)
    return (graph, args[1], replace(solve.resolve_assumptions(graph, args[2]),
                                    propagation=provenance.derive_propagation(derived)), *args[3:])


def _refused_solve(*unused):
    raise solve.Unsolved("the Lean model's sweep is the plain Kleene iteration")


def _propagate_calls(args) -> list:
    """Every call of `solve._propagate` in the evaluation ``args``, run as the plain Kleene iteration the Lean model
    runs (the exact solve refused, `solve.SOLVE_AFTER` at the cap; tests/test_stream_fixed_point.py checks the solve
    against its limit): (scales, ctx, streams in, its output), but those of a proof's swept step
    (`solve._constant_growth`): a proved early stop then shows as fewer iterations than the Lean model's capped run;
    and those at a block's earliest layer (`solve.earliest_layer`: other ops held, not the sweep the Lean model runs)."""
    captured = []
    real, solve_after, least = solve._propagate, solve.SOLVE_AFTER, solve._least_fixed_point

    def spy(g, scales, ctx, streams, *rest):
        out = real(g, scales, ctx, streams, *rest)
        if not sweeping() and not ctx.assumptions.earliest:
            captured.append((scales, ctx, dict(streams), out))
        return out

    solve._propagate, solve.SOLVE_AFTER, solve._least_fixed_point = spy, solve.MAX_STREAM_ITERATIONS, _refused_solve
    try:
        solve._evaluated(*args, unsettled=True)
    finally:
        solve._propagate, solve.SOLVE_AFTER, solve._least_fixed_point = real, solve_after, least
    return captured


def _sweep_query(args, values_only: bool = False, calls=None) -> tuple[str, tuple]:
    """The `sweep` query of the evaluation `args` and its expected answer: solve's own run of `_propagate` (every
    call recorded; the last one is the result), its convergence and the streams it ends with. ``values_only``: per
    tensor name (inputs, then op outputs), its forward scale and change per channel instead."""
    graph = args[0]
    assert calls is None or args[2].propagation is not None, "recorded calls are of the pinned evaluation"
    args = _pinned(args)
    if calls is None:
        calls = _propagate_calls(args)
    # the last round of `solve._sweep`: the changes' convergence at the copies' final deviations
    calls = [c for c in calls if c[1].deviations is calls[-1][1].deviations]
    scales, ctx, streams_in, (fwd, change, updated) = calls[-1]
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    order = inputs + [op.output for op in graph.ops]
    if values_only:
        return {t.name: [fwd[t], *(change[t][c] for c in rules.CHANGE_CHANNELS)] for t in order}
    assert len(order) == len(graph.tensors) == len(fwd), "every tensor is a graph input or one op's output"
    index = {t: i for i, t in enumerate(order)}
    encoded = []
    for op in graph.ops:
        name = op.param.name if op.param else None
        a = ctx.assumptions
        fields = {**rf.op_fields(op, a), **rf.param_fields(scales.get(name)), **rf.assumption_fields(a, op),
                  "factor": rf.opt(ctx.factor(op)) if "factor" in op.attrs else "_",
                  "exact": rf.opt(fwd[op.inputs[0]]) if op.inputs else "_",
                  # its operands (`rules.operands`): the inputs, then any further tensor its change rule reads
                  "in": ".".join(str(index[t]) for t in rules.operands(op)) or "-",
                  "stream": rf.token(graph.stream_of(op.output).name) if op.kind in solve.STREAM_OPS else "_"}
        if "copy_axis" in op.attrs:     # solve's copy deviation of each input along it (`Deviation`, `OnCopies`)
            fields.update(deviations=rf.deviations(op, _copies(op, ctx)[1]))
        encoded.append(quote(" ".join(f"{k}={v}" for k, v in fields.items()), safe=""))
    query = rf.query("sweep", {"n_in": str(len(inputs)), "strict": "0", "cap": str(solve.MAX_STREAM_ITERATIONS),
                             "ops": ",".join(encoded) or "-"})
    # a pass from no change that repeats at its result skips the confirming pass the Lean model runs (`ctx.repeats`)
    confirmed = ctx.repeats and updated != streams_in
    converged = confirmed or updated == streams_in
    vals = ";".join("~".join([rf.mono(fwd[t]), *(rf.opt(change[t][c]) for c in rules.CHANGE_CHANNELS)])
                    for t in order) or "-"
    streams = "|".join(f"{rf.token(k)}>{rf.opt(v[rules.Channel.PROP])}~{rf.opt(v[rules.Channel.PROP_GROWN])}"
                       for k, v in updated.items()) or "-"
    return query, ("sweep", f"ok iters={len(calls) + int(confirmed)} conv={int(converged)} vals={vals} streams={streams}")


def _sweep_queries(args, calls=None) -> list[tuple[str, tuple]]:
    """Query an evaluation directly or along the finite ray sample returned by `_rays`."""
    args = _pinned(args)
    if calls is None:
        calls = _propagate_calls(args)
    try:
        return [_sweep_query(args, calls=calls)]
    except rf.Piecewise:
        return [_sweep_query(_along_args(args, rates)) for rates in _rays(_evaluation_axes(calls))]


def _envelope_axes(value) -> set[str]:
    """The axes of every piecewise scale inside ``value`` (nested mappings, sequences and records)."""
    if isinstance(value, Envelope):
        return set(value.axes)
    if isinstance(value, dict):
        value = list(value.values())
    elif hasattr(value, "__dataclass_fields__"):
        value = [getattr(value, f) for f in value.__dataclass_fields__]
    if isinstance(value, (list, tuple, set, frozenset)):
        return set().union(*(_envelope_axes(v) for v in value))
    return set()


def _evaluation_axes(calls) -> list[str]:
    """Every axis of a piecewise value the sweep query of recorded `_propagate` calls encodes: the parameters' scales,
    the multipliers, the copies' deviations, the forward scales, every channel's change and every stream's prop /
    prop_grown value. Called only once a query met a piecewise value, so it is never empty."""
    axes = set().union(*(_envelope_axes([scales, ctx.factors, ctx.deviations, streams, out])
                         for scales, ctx, streams, out in calls))
    assert axes, "a piecewise value the recorded evaluation does not hold"
    return sorted(axes)


@requires_lean
def test_sweep_compares_both_stream_values():
    """A stream's init-map and grown-map values are compared separately: on the deep transformer both are present and
    differ (depth^-1/2 through the blocks' independent init maps, Theta(1) through the grown maps), and an expected
    answer with the pair swapped is a mismatch."""
    args = _final_evaluation(SHARED_GRAPHS["deep"](), ADAM, Assumptions())
    queries = dict(_sweep_queries(args))

    def streams(answer):
        return [part.split(">", 1) for part in answer.split(" streams=", 1)[1].split("|")]

    pairs = [value.split("~") for answer in queries.values() for _, value in streams(answer[1])]
    assert pairs and all(p != "_" and g != "_" and p != g for p, g in pairs), pairs
    assert not _mismatches(queries)
    swapped = {q: (kind, answer.split(" streams=", 1)[0] + " streams=" + "|".join(
        f"{name}>{'~'.join(reversed(value.split('~')))}" for name, value in streams(answer)))
        for q, (kind, answer) in queries.items()}
    assert len(_mismatches(swapped)) == len(queries)


def test_sweep_query_reuses_recorded_propagation(monkeypatch):
    graph = M.mlp(1, "relu")
    args = _final_evaluation(graph, ADAM, Assumptions())
    expected = _sweep_query(args)
    calls = _record(args, {})
    monkeypatch.setattr(solve, "_evaluated", lambda *unused: pytest.fail("recomputed the recorded sweep"))
    assert _sweep_query(args, calls=calls) == expected


def test_record_skips_only_repeated_calls_of_the_recording_rules(monkeypatch):
    """Skipping a repeated call changes no query or answer, under the real rules and under a changed one."""
    args = _final_evaluation(M.mlp(1, "relu"), ADAM, Assumptions())

    def recorded(memoise):
        queries: dict = {}
        _record(args, queries, memoise=memoise)
        return queries

    def calls_made(memoise):
        made = []
        with monkeypatch.context() as patch:
            for name in ("forward", "delta", "backward", "param_activation"):
                patch.setattr(rules, name, lambda *a, real=getattr(rules, name): made.append(1) or real(*a))
            recorded(memoise)
        return len(made)

    first = recorded(True)
    assert first == recorded(False)
    assert calls_made(True) < calls_made(False)
    real = rules.delta
    monkeypatch.setattr(rules, "delta", lambda op, *a: [t + Mono.of(width=1) for t in real(op, *a)]
                        if op.kind == "linear" else real(op, *a))
    changed = recorded(True)
    assert changed == recorded(False)
    assert {q: v for q, v in changed.items() if q.startswith("delta ")} != {
        q: v for q, v in first.items() if q.startswith("delta ")}


@pytest.mark.parametrize("mutated", (False, True))
def test_record_of_only_one_rule_and_kind_records_the_full_runs_calls_of_it(monkeypatch, mutated):
    """`_record`'s ``only`` filter keeps exactly the full recording's queries of that rule and op kind, under the real
    rules and under a changed one (the mutation test's use)."""
    args = _final_evaluation(M.mlp(1, "relu"), ADAM, Assumptions())
    if mutated:
        real = rules.delta
        monkeypatch.setattr(rules, "delta", lambda op, *a: [t + Mono.of(width=1) for t in real(op, *a)]
                            if op.kind == "linear" else real(op, *a))
    for fn, kind in (("delta", "linear"), ("backward", "act")):
        full: dict = {}
        _record(args, full)
        only: dict = {}
        _record(args, only, only=(fn, kind))
        assert only == {q: v for q, v in full.items() if q.startswith(fn + " ") and f" kind={kind} " in q}
        assert only and len(only) < len(full)


@requires_lean
def test_sweep_carries_the_copy_deviations():
    """The stream's copy deviation (a value here) reaches Lean's sweep: the mixing change acts on it, not on the whole
    stream, so the stream converges as in solve; without the deviations Lean's sweep diverges."""
    args = _final_evaluation(GRAPHS["frontier_hyper_residual"](), ADAM, Assumptions())
    queries = dict(_sweep_queries(args))
    assert all("%20deviations%3D" in q for q in queries)
    assert all(e[1].split()[2] == "conv=1" for e in queries.values())
    assert not _mismatches(queries)
    dropped = {re.sub(r"%20deviations%3D(?:(?!%20|,).)*", "", q): e
               for q, e in queries.items()}
    assert all("deviation" not in q for q in dropped)
    assert _mismatches(dropped)


def test_copy_axis_name_is_encoded():
    """The attribute witnesses cover `copy_axis` through its size; its name reaches the protocol as `copy_axis`, which
    is what `DeviatingAlong` compares the context's deviation axis with."""
    op = next(op for op in hyper_residual_graph().ops if op.kind == "hyper_residual")
    other = next(op for op in GRAPHS["mlp2_relu"]().ops if op.kind == "linear")
    assert rf.op_fields(op, Assumptions())["copy_axis"] == op.attrs["copy_axis"].name != "-"
    assert rf.op_fields(other, Assumptions())["copy_axis"] == "-"
    op.attrs["copy_axis"] = replace(op.attrs["copy_axis"], name="-")
    fields = _call_fields("delta", op, [], [], None, None, None, None, Assumptions(), "deviation", "-")
    assert fields["copy_axis"] == fields["deviation_axis"] == rf.token("-") != "-"


def _final_evaluation(graph: Graph, optimizer, assumptions: Assumptions, init_independent_of: tuple = ()):
    """Arguments of the exact evaluation `derive_for` ends with: `derive_for` itself runs (so the assumptions it
    fills in, structures, update ranks, init coherence, and coupling diagnostics are the real ones); the last
    evaluation of the graph it derived (``graph`` less the parameters it does not step, `unstepped_graph`) is the
    final one. ``init_independent_of`` is passed to `derive_for`."""
    captured = []
    real = solve._evaluated

    def spy(g, scales, assumptions=Assumptions(), factors=None, unsettled=False):
        captured.append((g, scales, assumptions, factors))
        return real(g, scales, assumptions, factors, unsettled)

    solve._evaluated = spy
    try:
        derived = solve.derive_for(graph, optimizer, assumptions, init_independent_of).graph
    finally:
        solve._evaluated = real
    return [c for c in captured if c[0] is derived][-1]


def final_values(graph: Graph, optimizer, assumptions: Assumptions = Assumptions(),
                 init_independent_of: tuple = ()) -> dict[str, list]:
    """Per tensor name, its forward scale and change per channel in the evaluation `derive_for` ends with: the values
    `sweep_builtin` has the Lean model check for the same arguments."""
    return _sweep_query(_final_evaluation(graph, optimizer, assumptions, init_independent_of), values_only=True)


def _expect(fn, *args) -> tuple | str:
    """The expected answer of a helper call (a list of monomials), or ERROR if rules.py raises."""
    try:
        with window():
            out = fn(*args)
    except Exception:            # noqa: BLE001  (the Lean model must fail too)
        return ERROR
    return _expected(out if isinstance(out, list) else [out])


def _helper_queries(queries: dict) -> None:
    n, L, P = Mono.of(width=1), Mono.of(depth=1), Mono.of(positions=1)

    def add(name, fn, **fields):
        """One helper call; a piecewise result is compared along rays (`_rays`), every argument projected."""
        def encode(v):
            return rf.monos(v) if isinstance(v, list) else v if isinstance(v, str) else rf.rank(v) if isinstance(
                v, ExactRank) else rf.opt(v)

        def at(v, rates):
            if isinstance(v, ExactRank):
                return ExactRank(_along(v.r, rates))
            return [at(x, rates) for x in v] if isinstance(v, list) else v if isinstance(v, str) else _along(v, rates)

        expected = _expect(fn, *fields.values())
        if expected == ERROR or not any(isinstance(m, Envelope) for m in expected[0]):
            queries[rf.query(name, {k: encode(v) for k, v in fields.items()})] = expected
            return
        monos = [m.r if isinstance(m, ExactRank) else m for v in fields.values()
                 for m in (v if isinstance(v, list) else [v]) if isinstance(v, (list, Mono, ExactRank))]
        for rates in _rays(sorted({a for m in monos if m is not None for a in m.axes})):
            projected = {k: at(v, rates) for k, v in fields.items()}
            queries[rf.query(name, {k: encode(v) for k, v in projected.items()})] = _expect(fn, *projected.values())

    sizes = [Mono(), n, n * 2, n + L, n * Fraction(1, 2) + P, L - n]
    hows = ["aligned", "independent", "1/2", "1/3", "0", "2"]
    for size in sizes:
        for how in hows:
            add("sum_gains", rules.sum_gains, size=size, how=how)
            add("init_gain", rules.init_gain, size=size)
            add("effective_count", rules._effective_count, size=size, how=how)
        for alignment in ("aligned", "independent"):
            for beta in ("1", "1/2", "0"):
                a = Assumptions(activation_alignment=alignment, value_independence=beta)
                queries[rf.query("value_change_gains", {"size": rf.opt(size), **rf.assumption_fields(a, None)})] = _expect(
                    rules.value_change_gains, size, a)
    for fi in sizes:
        for fo in sizes:
            for how in ["aligned", "independent", "sign", "flat", "1/2"]:
                for pos in (Mono(), P):
                    for rank in (None, Mono(), P, ExactRank(P), ExactRank(n * 2)):
                        add("update_gains", rules.update_gains, fi=fi, fo=fo, how=how, positions=pos, rank=rank)
            for share in (None, Mono(), n * Fraction(-1, 2), L * -1, n * -2 + L * Fraction(-1, 2), P * -1):
                add("propagation_gain", rules.propagation_gain, fi=fi, fo=fo, share=share)
    term_lists = [[n, n], [n, L], [n + L, n, L], [Mono(), n * -1, n], [n * Fraction(1, 2) + P, n * Fraction(1, 2), n],
                  [L, n, L, n + L, Mono()]]
    for terms in term_lists:
        add("prune", rules._prune, terms=list(terms))


def _run_lean(queries: list[str]) -> list[str]:
    return run_exe(build_exe("rulecheck"), queries)


def _parse_answer(line: str):
    assert line.startswith("ok "), line
    fields = dict(tok.split("=", 1) for tok in line[3:].split(" "))
    terms = () if fields["terms"] == "-" else tuple(_parse_opt(t) for t in fields["terms"].split(";"))
    requires = () if fields["req"] == "-" else tuple(
        tuple(_parse_mono(x) for x in item.split("<=")) for item in fields["req"].split(";"))
    emits = () if fields["emit"] == "-" else tuple(
        (ch, _parse_mono(m)) for ch, m in (item.split(">") for item in fields["emit"].split(";")))
    return terms, requires, emits


def _grid_unit(unit: tuple, queries: dict, failed: list) -> None:
    gname, aname, oname = unit
    try:
        args = _final_evaluation(GRAPHS[gname](), OPTS[oname], ASSUME[aname])
    except solve.DerivationError as e:
        failed.append(f"{gname}/{oname}/{aname}: {type(e).__name__}")
        return
    propagation_calls = _record(args, queries)
    for q, expected in _sweep_queries(args, propagation_calls):
        assert queries.setdefault(q, expected) == expected, q


def _rank_probe(uses: Mono, d: tuple, wide: tuple, base_uses: int) -> Graph:
    """Dense input (8) -> W_in -> W (``d`` x ``wide``: (width exponent, base size)) -> head (8), every use counted
    ``base_uses`` at the base and growing like ``uses``: a rank='auto' Muon reads W's rank exactly (`ExactRank`)."""
    g = Graph(uses=uses)
    hidden, out = g.dim("d", width=d[0], base_size=d[1]), g.dim("o", width=wide[0], base_size=wide[1])
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), hidden, "W_in", base_uses=base_uses),
              "relu", name="h0")
    h = g.act(g.linear(h, out, "W", base_uses=base_uses), "relu", name="h1")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=base_uses))
    return g


def _exact_rank_unit(queries: dict) -> None:
    """Exact ranks (`ExactRank`, the shared rank reading) in the update gains: W's fans ~ width (64) with R = seq (16),
    r = seq; fan_out ~ n^2 (4) with fan_in ~ n (64), r = n^2, which re-minning with the fans would read as n."""
    for graph in (_rank_probe(Mono.of(seq=1), (1, 64), (1, 64), 16), _rank_probe(Mono(), (1, 64), (2, 4), 2048)):
        args = _final_evaluation(graph, Chain(Orthogonal(rank="auto")), Assumptions())
        assert any(isinstance(m, ExactRank) for _, m in args[2].update_ranks), args[2].update_ranks
        _record(args, queries)
    # routed split delta (`defn.matrix.SPLIT_DELTA`: coherent and own update parts) at an exact rank, per channel
    graph = routed_linear_graph()
    scales = rules.ParamScales(Mono.of(width=Fraction(-1, 2)), Mono.of(batch=Fraction(-1, 3)), Mono())
    for rank in (ExactRank(Mono.of(width=1)), ExactRank(Mono())):
        a = Assumptions(update_alignment="flat", update_ranks=(("W", rank),))
        for channel in ("shared", "local"):
            queries.update(_direct_query(graph, "linear", "delta", [Mono.of(width=Fraction(-1, 4))], dxs=[None],
                                         p=scales, assumptions=a, channel=channel))
    # its zero-init forward at a grown part, flat: the selected rows' gains (`defn.matrix._forward_gains`, #336)
    queries.update(_direct_query(graph, "linear", "forward", [Mono.of(width=Fraction(-1, 4))],
                                 p=rules.ParamScales(None, None, Mono()), assumptions=Assumptions(update_alignment="flat")))


def _frontier_mix_unit(queries: dict) -> None:
    graph = mix_graph()
    mixed = next(op.output for op in graph.ops if op.kind == "mix")
    args = _final_evaluation(graph, ADAM, Assumptions(init_coherent=_every(mixed.producer)))
    _record(args, queries)


def _frontier_depth_read_unit(queries: dict) -> None:
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                              update_ranks=(("read", Mono()),))
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    for dxs, p in (([None, None], rules.ParamScales(None, Mono.of(batch=Fraction(-3, 10)), None)),
                   ([Mono.of(width=Fraction(2, 9)), None],
                    rules.ParamScales(None, None, Mono.of(positions=Fraction(-4, 9))))):
        queries.update(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p, assumptions=assumptions))
    # a random query on a changed key, in the propagated channels (the init map's logit change)
    for channel in ("prop", "prop_grown"):
        queries.update(_direct_query(graph, "depth_read", "delta", xs, dxs=[None, Mono.of(width=Fraction(-1, 5))],
                                     p=rules.ParamScales(Mono.of(width=Fraction(-1, 2)), None, None),
                                     assumptions=assumptions, channel=channel))


def _term_frontier_unit(queries):
    """Both step slopes and a non-flat derivative chart, with a live and an absent change."""
    from tensor_engine.defn import term as t
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    cube = g.define(t.Defn(t.co("pow", x, t.Const((), 3))), [h], "cube")
    for value in (g.step(h, "positive"), g.step(h, "round"), cube):
        op = value.producer
        for fn, dx in (("forward", None), ("delta", None), ("delta", Mono()), ("backward", None)):
            q, answer = _call({fn: getattr(rules, fn)}, fn, op, [d.size], [dx], Mono(), None, None, None,
                              Assumptions(), "shared")
            assert answer != ERROR
            queries[q] = answer


def _frontier_grouped_routed_unit(queries: dict) -> None:
    graph = grouped_routed_graph()
    op = next(op for op in graph.ops if op.kind == "grouped")
    # A common input's coherent cotangent sums over the active members only.
    op.attrs["coherent_members"] = True
    queries.update(_direct_query(graph, "grouped", "backward", [Mono()], p=rules.ParamScales(Mono(), None)))
    op.attrs["coherent_members"] = False
    op.attrs["support_over"] = graph.dim("wrong", experts=1)
    q, expected = _call({"backward": rules.backward}, "backward", op,
                        [Mono.of(width=Fraction(-2, 7))], (), Mono.of(batch=Fraction(-1, 7)),
                        rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, Mono.of(batch=Fraction(-1, 5))),
                        Mono.of(depth=Fraction(-1, 11)), None, Assumptions(), "shared")
    assert expected == ERROR
    queries[q] = expected


def _routed_linear_unit(queries: dict) -> None:
    graph = routed_linear_graph()
    op = next(op for op in graph.ops if op.kind == "linear")
    scales = rules.ParamScales(Mono.of(width=-2), None, Mono())
    for routed in (True, False):
        if not routed:
            del op.attrs["support_over"]
            del op.attrs["support"]
        q, expected = _call({"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales,
                            Mono(), None, Assumptions(), "shared")
        queries[q] = expected


def _frontier_shortconv_growing_unit(queries: dict) -> None:
    graph = growing_shortconv_graph()
    queries.update(_direct_query(
        graph, "shortconv", "delta", [Mono.of(width=Fraction(-1, 5))],
        dxs=[Mono.of(batch=Fraction(2, 9))],
        p=rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, None),
        assumptions=Assumptions(propagation=Propagation(default=None))))
    # a trained tap map (update and grown part) on a change of the window, the activations contracting independently
    queries.update(_direct_query(
        graph, "shortconv", "delta", [Mono.of(width=Fraction(-1, 5))],
        dxs=[Mono.of(batch=Fraction(2, 9))],
        p=rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), Mono.of(depth=Fraction(-1, 4)),
                            Mono.of(width=Fraction(-1, 6))),
        assumptions=Assumptions(activation_alignment="independent")))


def _builtin(queries: dict, name: str, args) -> None:
    """A sweep the Lean model also defines. Where solve's scales are piecewise, the Lean model's componentwise ones
    (on its own multi-axis graph) bound them globally; the separate `sweep` comparisons cover only `_rays`."""
    try:
        _, expected = _sweep_query(args)
    except rf.Piecewise:
        expected = ("sweep_bound", _sweep_query(args, values_only=True))
    builtin = {"name": name, "strict": "0", "cap": str(solve.MAX_STREAM_ITERATIONS)}
    queries[rf.query("sweep_builtin", builtin)] = expected


def _slow_stream_args():
    """40 sweeps to converge along width (unconverged at a cap below 40); where depth grows too, the fixed point jumps
    at width = 4 depth (below it the stream never moves, above it the norm caps it): not one piecewise power law, so
    the plain sweeps stop at their cap there and the Lean model's componentwise values are checked as a bound."""
    slow = (*M.slow_stream(-5), Assumptions(), None)
    _, expected = _sweep_query(_along_args(slow, {"width": Fraction(1)}))
    cap = solve.MAX_STREAM_ITERATIONS
    assert (f" iters={cap} conv=0 " if cap < 40 else " iters=40 conv=1 ") in expected[1]
    return slow


# the graphs the end-to-end corollaries are about (formal/TensorEngine/Rules/Examples.lean): their evaluation in Lean
# must be solve's on the derived mlp2_relu, attn_plain and deep / Adam networks; each is one unit
_BUILTIN_SWEEPS = {
    "mlp2_relu_adam": lambda: _final_evaluation(GRAPHS["mlp2_relu"](), ADAM, Assumptions()),
    "attn_plain_adam": lambda: _final_evaluation(GRAPHS["attn_plain"](), ADAM, Assumptions()),
    "deep_adam": lambda: _final_evaluation(GRAPHS["deep"](), ADAM, Assumptions()),
    # (Rules/AttnHeadDim.lean) the attention block with a fixed number of heads, head_dim growing
    "attn_head_dim_adam": lambda: _final_evaluation(M.attention_block(grow="head_dim"), ADAM, Assumptions()),
    # (Rules/ExamplesMore.lean) mlp2_relu with Muon, plain and rank-capped, nGPT's normalized stream, a normalised
    # concatenation, and a hand-written stream needing 40 sweeps (above the Lean default cap, within solve's)
    "mlp2_relu_muon": lambda: _final_evaluation(GRAPHS["mlp2_relu"](), MUON, Assumptions()),
    "mlp2_relu_muon_rank": lambda: _final_evaluation(GRAPHS["mlp2_relu"](), OPTS["muon_rank"], Assumptions()),
    "ngpt_sphere": lambda: _final_evaluation(GRAPHS["deep_normalized_logit"](), OPTS["ngpt"], Assumptions()),
    "cat_norm_adam": lambda: _final_evaluation(M.cat_norm(), ADAM, Assumptions()),
    # (Rules/ExamplesParallel.lean) a parallel block: RoPE, multi-query expand, window keymask, SwiGLU, LayerScale gain
    "parallel_block_adam": lambda: _final_evaluation(M.parallel_block(), ADAM, Assumptions()),
    "slow_stream": _slow_stream_args,
    # (Rules/PreNormStack.lean, the TrainedDeep theorems) the pre-norm relu-MLP stack with Adam: alpha = 1 derived,
    # alpha = 1/2 imposed with init independent of depth (Depth-muP)
    "prenorm_stack_adam": lambda: _final_evaluation(M.prenorm_mlp_stack(None), ADAM, Assumptions(), ()),
    "prenorm_stack_half_adam": lambda: _final_evaluation(M.prenorm_mlp_stack(Mono.of(depth="-1/2")), ADAM,
                                                         Assumptions(), ("depth",)),
}
_FRONTIER_UNITS = {   # name -> (the graph names that select it, or None for the unfiltered build only; the unit)
    "frontier_mix": (("frontier_mix",), _frontier_mix_unit),
    "frontier_depth_read": (("frontier_depth_read",), _frontier_depth_read_unit),
    "frontier_grouped_routed": (("frontier_grouped_routed",), _frontier_grouped_routed_unit),
    "routed_linear": ((), _routed_linear_unit),
    "exact_rank": ((), _exact_rank_unit),
    "term_frontier": ((), _term_frontier_unit),
    "frontier_shortconv_growing": (("frontier_shortconv_growing",), _frontier_shortconv_growing_unit),
    "frontier_variants": (("frontier_delta_rule", "frontier_hyper_residual", "frontier_mix_fixed_sums"),
                          lambda queries: queries.update(_frontier_variant_queries())),
    "coherent_averages": ((), lambda queries: queries.update(_coherent_average_queries())),
    "coherent_reduction": ((), lambda queries: queries.update(_coherent_reduction_query())),
    "partial_coherence": ((), lambda queries: queries.update(_partial_coherence_queries())),
    "coherent_params": ((), lambda queries: queries.update(_coherent_param_queries())),
    "coherent_members": ((), lambda queries: queries.update(_coherent_members_queries())),
    "route_flip": ((), lambda queries: queries.update(_route_flip_queries())),
    "copy_tie": ((), lambda queries: queries.update(_copy_tie_queries())),
}


def _cells(gname: str) -> list[tuple[str, str]]:
    """The graph's (assumptions, optimizer) cells: Adam under default assumptions and under every other assumption set
    the graph is run with; for a `FULL` or `RANKED` graph also every other optimizer under default assumptions (the
    `RANK_OPTS` only for a `RANKED` one). Branch-level only: the gates (`UNEXERCISED_BRANCHES`,
    `UNEXERCISED_RULE_ARMS`, listed from the whole grid) pin the taken branch and rule-set arm sets to the whole
    grid's, but the dropped cells' values (rule answers, sweeps, derivation failures) are not compared."""
    assumed = [a for a in ASSUME if a == "default" or gname in ASSUMPTION_GRAPHS.get(a, FULL)]
    opts = [o for o in OPTS if o != "adam" and o in SLOW.get(gname, OPTS) and (o not in RANK_OPTS or gname in RANKED)]
    return [(a, "adam") for a in assumed] + [("default", o) for o in opts if gname in FULL or gname in RANKED]


def _units(graphs=None, builtin: bool = True) -> list:
    """The independent pieces of `collect`, in its order: a (graph, assumptions, optimizer) cell (`_cells`), then the
    named extras."""
    units: list = [(gname, aname, oname) for gname in GRAPHS if graphs is None or gname in graphs
                   for aname, oname in _cells(gname)]
    units += [name for name, (selected, _) in _FRONTIER_UNITS.items()
              if graphs is None or set(selected) & set(graphs)]
    if builtin:
        units += [*_BUILTIN_SWEEPS, "helper_queries"]
    return units


def _collect_unit(unit, queries: dict, failed: list) -> None:
    """Add one unit's queries to ``queries`` (a unit reads none of them: units are independent)."""
    if isinstance(unit, tuple):
        _grid_unit(unit, queries, failed)
    elif unit in _FRONTIER_UNITS:
        _FRONTIER_UNITS[unit][1](queries)
    elif unit == "helper_queries":
        _helper_queries(queries)
    else:
        _builtin(queries, unit, _BUILTIN_SWEEPS[unit]())


def _collect_units(units) -> tuple[dict, list[str]]:
    queries: dict = {}
    failed: list = []
    for unit in units:
        _collect_unit(unit, queries, failed)
    return queries, failed


def collect(graphs=None, builtin: bool = True) -> tuple[dict, list[str]]:
    """All queries (query line -> expected answer) and the derivations that failed (skipped). ``graphs``: only these
    names of `GRAPHS` (default all); ``builtin`` False: leave out the graphs defined in Lean and the helper grid."""
    return _collect_units(_units(graphs, builtin))


def recorder_scope() -> tuple[list, set]:
    """What the branch recorder watches: the rules module, and the module of every primitive the Lean model covers
    (`tests.test_rulecheck.MODELLED_KINDS`); the rule functions that always count (run or not): the four dispatchers in
    rules.py and each modelled primitive's own ``forward`` / ``delta`` / ``backward`` / ``param_activation``."""
    from tensor_engine import primitives
    from tests.test_rulecheck import MODELLED_KINDS
    root = Path(rules.__file__).resolve().parent.parent
    modules = {rules.__name__: rules}
    functions = {(Path(rules.__file__).resolve().relative_to(root).as_posix(), name)
                 for name in ("forward", "delta", "backward", "param_activation")}
    for kind in sorted(MODELLED_KINDS):
        cls = type(primitives.PRIMITIVES[kind])
        module = importlib.import_module(cls.__module__)
        modules[module.__name__] = module
        rel = Path(module.__file__).resolve().relative_to(root).as_posix()
        functions |= {(rel, f"{cls.__qualname__}.{name}") for name in
                      ("forward", "delta", "backward", "param_activation") if name in vars(cls)}
    return list(modules.values()), functions


@READS
def test_every_scale_a_rule_reads_is_moved():
    """The move policy (`_record`) moves every (rule, op kind, role, axis) a recorded call reads, in some context."""
    reads, moves = _attribute_summary()[4]
    assert reads and not reads - moves, (f"{len(reads - moves)} of {len(reads)} read keys never moved",
                                         sorted(reads - moves)[:20])


def collected():
    """The collected queries, failures and branches (None without `sys.monitoring`): the queries,
    the derivations skipped and the branches (`tests.branch_coverage.Arm`, taken or not) of the rules while the
    queries' expected answers were computed."""
    queries, failed, arms, *_ = _attribute_summary()
    return queries, failed, arms


def _tail_flag_queries():
    """Probe the actual range guards, including the loss of the draw law after loading a weight.

    No exponent answer is requested at an unsupported activation. This protocol query asks
    precisely which premises hold. Bind the independent ceiling proof before measuring the
    flag readers; their tail computations (including a tied or loaded map) are cold.
    """
    from types import SimpleNamespace
    from tensor_engine.primitives.base import entry_ceiling

    def cases():
        yield upstream_tails_graph().tensors["bounded"].producer, (False, False)
        yield range_graph().tensors["nonpositive_exp"].producer, (False, True)
        g = Graph()
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W")
        op = g.act(h, "exp").producer
        yield op, (True, False)
        g.freeze("W", pretrained=True)
        yield op, (False, False)

    queries = {}
    names = ("subgaussian_input", "nonpositive_input")
    for op, expected in cases():
        x, = op.inputs
        env = SimpleNamespace(op=op)
        with term_memo.scope():
            entry_ceiling(x)
            with window():
                flags = {name: vocabulary.FLAGS[name](env) for name in names}
            assert tuple(flags.values()) == expected
            args = next(_attribute_rule_args({"forward": rules.forward}, op))
            fields = _call_fields(*args[1:])
            fields["names"] = "|".join(map(camel, names))
            assert all(fields[name] == str(int(flags[name])) for name in names)
            queries[rf.query("flags", fields)] = "forward", flags
        # The same projection and dependency check as in a full recorded evaluation.
        observed = {}
        with term_memo.scope(), _attribute_accesses([observed]):
            assert {name: vocabulary.FLAGS[name](env) for name in names} == flags
        assert not any(observed.values()), observed
    return queries


@requires_lean
def test_the_range_flags_distinguish_loaded_weights():
    mismatches = _flag_mismatches(_frontier()[0])
    assert not mismatches, mismatches


def _mask_frontier_queries():
    """Exercise the cold hidden-diagonal reader on self scores of different matrix uses.

    A blocking mask removes the coherent diagonal, whereas row selection alone
    cannot prove its exclusion. Query both the ordinary and grouped selection.
    """
    from tests.rulecheck_mask_frontier import reduction_sources

    g = Graph()
    d, out = g.dim("d", width=2), g.dim("out", width=2)
    group, tap = g.dim("members"), g.dim("tap")
    x = g.input("x", d, encoding="dense")
    many = g.input("bank", (group, d), encoding="dense")
    h = g.linear(x, out, "map", zero_init=True)
    reverse = g.linear(h, d, "reverse", shared="map")
    reverse.producer.attrs.update(support_over=d, support=Mono())
    batch = g.grouped(many, group, out, "batched")
    conv = g.conv(x, out, tap, "conv")
    windows = g.grouped_conv(many, group, out, d, tap, "windows")
    windows.producer.attrs["spatial"] = {"kernel_size": (3,)}
    singleton = g.linear(x, out, "singleton")
    singleton.producer.attrs["physical_shape"] = ("batch", out)
    queries = {}

    def check(scores, mask, hidden):
        call = next(_attribute_rule_args({"forward": rules.forward}, mask.producer))
        gram = total_size(scores.producer.attrs["over"]) * Fraction(1, 2)
        assumptions = Assumptions(hidden_diagonals=((scores.name, gram),))
        reads = {}
        query, answer = _instrument_attribute_call((*call[:9], assumptions, *call[10:]), reads)
        assert not any(reads.values()), reads
        assert f"hidden_diagonal={rf.opt(gram if hidden else None)}" in query.split()
        x_scale, *_ = call[3]
        assert answer == ((x_scale + gram if hidden else x_scale,), (), ())
        assert queries.setdefault(query, answer) == answer

    for value in (h, reverse, batch, conv, windows, singleton):
        scores = g.contract(value, value, over=value.dims[-1], name="self_" + value.name)
        check(scores, g.keymask(scores, "mask_" + value.name, "blocks", block=group), True)
    scores = g.contract(h, h, out, "scores")
    scores.producer.attrs["physical_shape"] = ("batch", Mono(), Mono())
    for name, block in (("chosen", None), ("blocked", group)):
        check(scores, g.keymask(scores, name, "topk", selector=scores, count=1, block=block), False)

    def reject(mask, reason):
        # A malformed layout must be refused on both sides, never a successful query.
        call = next(_attribute_rule_args({"forward": rules.forward}, mask.producer))
        with term_memo.scope():
            assert _expected_answer(*call, comparison=True) == ERROR
        with pytest.raises(ValueError, match=reason):
            _call_fields(*call[1:])

    y = g.linear(x, d, "broken")
    mask = g.keymask(g.contract(y, y, d, "pairs"), "block", "blocks", block=group)
    y.producer.param = replace(y.producer.param, in_dims=(d, d))
    reject(mask, "fewer dims than")
    reduction_sources(check, reject)
    return queries


def _constructor_frontier():
    """Cold optional labelled arguments: an executed slope, a Dim count and selection bias."""
    g = Graph()
    members = g.dim("members", base_size=4, experts=1)
    scores = g.input("scores", members, encoding="dense")
    values = g.input("values", (members, g.dim("d")), encoding="dense")
    active = g.dim("active", base_size=2)
    for result in (g.act(scores, "leaky_relu", negative_slope=0.25),
                   g.route(scores, values, members, active, "selected", selection_bias=True)):
        yield next(_attribute_rule_args({"forward": rules.forward}, result.producer))
    for op in dict.fromkeys(op for _, _, ops in _coordinated_cases() for op in ops):
        yield next(_attribute_rule_args({"forward": rules.forward}, op))


@cached.cache
def _frontier():
    """Generate the direct comparisons and their evidence together, never on a coverage-only replay."""
    with BranchRecorder(*recorder_scope()) as recorder:
        flags = _tail_flag_queries()
        direct = _mask_frontier_queries()
        for call in _constructor_frontier():
            query, answer = _instrument_attribute_call(call, {})
            assert answer != ERROR
            assert direct.setdefault(query, answer) == answer
    return flags, direct, recorder.arms()


@requires_lean
def test_the_mask_reader_distinguishes_blocking_from_selection():
    mismatches = _mismatches(_frontier()[1])
    assert not mismatches, mismatches


@pytest.mark.skipif(not HAVE_MONITORING, reason="branch recording needs sys.monitoring (Python 3.12+)")
@READS
def test_every_branch_of_a_modelled_rule_is_exercised():
    from tests.test_rulecheck import GROWN_PART, UNEXERCISED_BRANCHES
    queries, failed, arms = collected()
    assert not failed, failed
    # Add direct wire/guard comparisons to the same branch universe as the corpus.
    arms = _merged_arms([arms, _frontier()[2]])
    taken = {arm.key: was_taken for arm, was_taken in arms}
    assert len(taken) == len(arms), "two branches with the same source text in one function: key them apart"
    # the universe did not collapse: the rules' dispatchers and the grown-part branch are in (every kind's own rules are
    # its rule set's, whose arms `test_every_rule_set_branch_is_exercised` gates)
    assert taken[GROWN_PART] is True
    files = {arm.file.rsplit("/", 1)[-1] for arm, _ in arms}
    assert "rules.py" in files, files
    unlisted = unreviewed(arms, UNEXERCISED_BRANCHES)
    assert unlisted is None, ("branches of the modelled rules no differential query reaches (add a graph or a query "
                              "that does, or list them in UNEXERCISED_BRANCHES with a reason):\n" + unlisted)
    stale = sorted(set(UNEXERCISED_BRANCHES) - {arm.key for arm, was_taken in arms if not was_taken})
    assert not stale, f"UNEXERCISED_BRANCHES lists branches that are exercised or gone (remove them): {stale}"
    assert all(UNEXERCISED_BRANCHES.values())


@READS
def test_every_rule_set_branch_is_exercised():
    """The rule sets' own branches (`rulelang`: each `If` arm, each `Case` alternative) run while the queries' expected
    answers are computed, or are listed with a reason (`tests.test_rulecheck.UNEXERCISED_RULE_ARMS`). A branch several
    rule sets share (grouped's linear rules) is one Lean definition: it counts once, labelled with all of them. Only the
    arms the model reads count."""
    from tensor_engine.rulelang.lean import arms, rule_sets
    from tests.test_rulecheck import UNEXERCISED_RULE_ARMS
    owners: dict = {}
    numbers = _node_numbers()
    for rs in rule_sets():
        for (_, direction, node_id, arm), (name, _, text, _) in arms(rs).items():
            names, _ = owners.get((direction, numbers[node_id], arm), ((), text))
            owners[direction, numbers[node_id], arm] = (names + (name,), text)
    labels = {key: ("/".join(names), key[0], text, key[2]) for key, (names, text) in owners.items()}
    taken = {key[1:] for key in _attribute_summary()[3]}
    assert taken <= set(labels)
    missing = {labels[key] for key in set(labels) - taken}
    unlisted = sorted(missing - set(UNEXERCISED_RULE_ARMS))
    assert not unlisted, "rule-set branches no differential query reaches:\n" + "\n".join(map(str, unlisted))
    stale = sorted(set(UNEXERCISED_RULE_ARMS) - missing)
    assert not stale, f"UNEXERCISED_RULE_ARMS lists arms that are exercised or gone: {stale}"
    assert all(UNEXERCISED_RULE_ARMS.values())


def _bounds(answer: str, values: dict) -> bool:
    """Whether a `sweep` answer's values bound ``values`` (solve's, piecewise) from above on every ray."""
    fields = dict(tok.split("=", 1) for tok in answer[3:].split(" ")) if answer.startswith("ok ") else {}
    lean = [[_parse_opt(v) for v in t.split("~")] for t in fields.get("vals", "-").split(";")]
    return len(lean) == len(values) and all(
        len(l) == len(v) and all((a is None) == (b is None) and (a is None or b.le(a)) for a, b in zip(l, v))
        for l, v in zip(lean, values.values()))


def _mismatches(queries: dict) -> list[str]:
    lines = list(queries)
    return [f"{q[:300]}\n  python: {str(queries[q])[:2000]}\n  lean:   {ans[:2000]}"
            for q, ans in zip(lines, _run_lean(lines))
            if (not ans.startswith("error") if queries[q] == ERROR
                else ans != queries[q][1] if queries[q][0] == "sweep"
                else not _bounds(ans, queries[q][1]) if queries[q][0] == "sweep_bound"
                else not ans.startswith("ok ") or _parse_answer(ans) != queries[q])]


def _regime_evaluator_query(xs, saturates: bool):
    graph = Graph()
    dim = graph.dim("hidden", width=1)
    op = graph.act(graph.input("x", dim), "relu").producer
    fields = {**rf.op_fields(op, Assumptions()), **rf.assumption_fields(Assumptions(), op), "xs": rf.monos(xs),
              "saturates": "1" if saturates else "0"}
    ctx = _Context(Assumptions())
    rule_set = RuleSet("regime_probe", Regime(0, "input", saturates, Input(1)), NOTHING, ())
    try:
        expected = _expected(semantics.forward(rule_set, op, xs, None, ctx), ctx.requires, ctx.emits)
    except Exception:  # noqa: BLE001  (the Lean evaluator must reject the same missing gain)
        expected = ERROR
    return rf.query("eval_regime", fields), expected


@requires_lean
def test_regime_evaluators_agree_on_nonzero_gain_and_missing_gain():
    operand = Mono.of(width=Fraction(-2, 3))
    gain = Mono.of(depth=Fraction(3, 5))
    saturating = _regime_evaluator_query([operand, gain], True)
    nonsaturating = _regime_evaluator_query([operand, gain], False)
    missing_gain = _regime_evaluator_query([operand], True)
    assert saturating[1] == ((), ((operand + gain, Mono()),), ())
    assert nonsaturating[1] == ((), (), ())
    assert missing_gain[1] == ERROR
    assert not _mismatches(dict((saturating, nonsaturating, missing_gain)))


def _flag_queries(graphs) -> dict[str, tuple[str, dict]]:
    """A `flags` query per rule call of ``graphs``' corpus -> (the rule, the flags it read and their values): an answer
    agreeing on every flag takes each flag-guarded arm the Python rule took."""
    module = importlib.import_module(__name__)
    real_call, real_flags = _call, dict(vocabulary.FLAGS)
    read: dict = {}
    calling = [False]       # only the rule's own reads record (neither the derivation's calls nor field computation do)
    queries: dict = {}

    def reading(name):
        def flag(env):
            value = real_flags[name](env)
            assert not calling[0] or read.setdefault(name, value) == value, name
            return value
        return flag

    def call(impl, fn, *args):
        read.clear()

        def rule(*rule_args):
            calling[0] = True
            try:
                return impl[fn](*rule_args)
            finally:
                calling[0] = False

        try:
            return real_call({**impl, fn: rule}, fn, *args)
        finally:
            if read and fn in ("forward", "delta", "backward"):
                names = sorted(read)
                fields = {**_call_fields(fn, *args), "names": "|".join(map(camel, names))}
                queries[rf.query("flags", fields)] = (fn, {n: read[n] for n in names})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_call", call)
        for name in real_flags:
            patch.setitem(vocabulary.FLAGS, name, reading(name))
        collect(graphs, builtin=False)
    return queries


def _flag_mismatches(queries: dict) -> list[str]:
    expected = {q: "ok flags=" + "|".join(f"{camel(n)}:{int(v)}" for n, v in read.items())
                for q, (_, read) in queries.items()}
    return [f"{q[:300]}\n  python: {expected[q]}\n  lean:   {ans}"
            for q, ans in zip(expected, _run_lean(list(expected))) if ans != expected[q]]


@requires_lean
def test_lean_takes_the_flag_arms_python_takes_on_the_range_graph():
    """Lean reads every flag of every rule call on `range_graph` as Python does, each on-range activation's
    `subgaussian_input`, and `nonpositive_input` where it has claims there, both ways in each rule (its arms' claims
    read alike, so only this tells them apart); either field sent as 0 fails."""
    queries = _flag_queries(("act_ranges",))
    rules_ = ("forward", "delta", "backward")
    for flag, fns in (("subgaussian_input", {fn for fn, a in ACTIVATIONS.items() if a.on_range is not None}),
                      ("nonpositive_input", {fn for fn, a in ACTIVATIONS.items() if a.nonpositive is not None})):
        seen = {(rule, re.search(r" fn=(\w+) ", q).group(1), read[flag])
                for q, (rule, read) in queries.items() if flag in read}
        assert seen == {(rule, fn, value) for rule in rules_ for fn in fns for value in (False, True)}, (flag, seen)
    mismatches = _flag_mismatches(queries)
    assert not mismatches, "\n".join(mismatches[:10])
    real = rf.op_fields
    for flag in ("subgaussian_input", "nonpositive_input"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rf, "op_fields", lambda op, a: {**real(op, a), flag: "0"})
            assert _flag_mismatches(_flag_queries(("act_ranges",))), flag


@requires_lean
def test_lean_takes_the_floor_bound_arms_python_takes():
    """Lean reads `floor_bound` as Python does, true and false (`floor_bound_graph`, `layer_norm_graph`); the field
    sent as 0 fails."""
    graphs = ("frontier_floor_bound", "frontier_layer_norm")
    queries = _flag_queries(graphs)
    seen = {(rule, read["floor_bound"]) for rule, read in queries.values() if "floor_bound" in read}
    assert seen == {(rule, value) for rule in ("forward", "delta", "backward") for value in (False, True)}, seen
    mismatches = _flag_mismatches(queries)
    assert not mismatches, "\n".join(mismatches[:10])
    real = rf.op_fields
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rf, "op_fields", lambda op, a: {**real(op, a), "floor_bound": "0"})
        assert _flag_mismatches(_flag_queries(graphs))


@requires_lean
@pytest.mark.parametrize("shard", range(SHARDS))
def test_lean_rule_model_equals_rules_py(shard):
    queries, failed, *_ = _loaded(corpus_shard(shard)[0])
    mismatches = _mismatches(queries)
    counts: dict = {}
    for q in queries:
        fn = q.split(" ", 1)[0]
        counts[fn] = counts.get(fn, 0) + 1
    print(f"{len(queries)} distinct queries {counts}; derivations skipped: {failed}")
    assert not failed, failed
    assert not mismatches, f"{len(mismatches)} disagreements, first ones:\n" + "\n".join(mismatches[:10])


@READS
def test_the_queries_reach_every_kind_channel_and_reading():
    queries, _, _ = collected()
    lines = list(queries)
    # every op kind and every channel of every rule was exercised
    kinds = {q.split(" kind=", 1)[1].split(" ", 1)[0] for q in lines if " kind=" in q}
    from tests.test_rulecheck import MODELLED_KINDS
    assert kinds >= MODELLED_KINDS, kinds
    assert all(any(q.startswith("delta ") and f" channel={c} " in q for q in lines)
               for c in ("shared", "local", "prop", "prop_grown", "deviation", "noise", "example_noise"))
    # the kinds whose change routes a map's init / grown parts (`Acting`) or reads the coherence the channel picks over
    # depth (`depth_how`), in the grown-map channel
    grown = [kind for kind, p in primitives.PRIMITIVES.items()
             if any(isinstance(n, Acting) or isinstance(n, Str) and n.name == "depth_how"
                    for n in walk(p.rule_set.delta))]
    assert {"residual", "linear", "grouped"} <= set(grown), grown
    for kind in grown:
        assert any(q.startswith("delta ") and f" kind={kind} " in q and " channel=prop_grown " in q
                   for q in lines), kind
    assert any(re.search(r" dxs_g=\S*[^_;\-\s]", q) for q in lines if q.startswith("delta_terms ")), \
        "a delta_terms query with a prop_grown change"
    # dropout in every rule direction, per coordinate and per example, and the noise channels' rules of other ops
    for fn in ("forward", "delta", "backward"):
        for per in ("coordinate", "example"):
            assert any(q.startswith(fn + " ") and " kind=dropout " in q and f" per={per} " in q
                       for q in lines), (fn, per)
    assert any(q.startswith("delta ") and " channel=noise " in q and " kind=linear " in q for q in lines)
    assert any(q.startswith("delta ") and " channel=example_noise " in q and " kind=residual " in q for q in lines)
    # weight reuse (init-coherent ops) and capped Muon ranks occur among the queries
    assert any(" ic=" in q and " ic=_ " not in q and " ic=- " not in q for q in lines)
    assert any(q.startswith("forward ") and " kind=feature_reduce " in q and " ic=_ " not in q and " ic=- " not in q
               for q in lines)
    assert any(" ur=" in q and " ur=- " not in q for q in lines)
    # coherent averages: each mixing kind read by no op coherent, and an averaging one also with its count named
    averaged = rf.token(AVERAGED)
    for graph, kind, _ in _mixing_cases():
        forwards = [q for q in lines if q.startswith("forward ") and f" kind={kind} " in q]
        if _averaged_count(next(op for op in graph.ops if op.kind == kind)):
            assert any(averaged in q for q in forwards), kind
        assert any(" ic=- " in q for q in forwards), kind
    # the whole propagation: every derivation's sweep, residual streams iterated to their fixed point
    sweeps = [queries[q][1] for q in lines if q.startswith("sweep ")]
    assert len(sweeps) == len({q.split(" ops=", 1)[1] for q in lines if q.startswith("sweep ")})
    assert any(" iters=1 " not in a and " conv=1 " in a for a in sweeps), "a stream needed more than one sweep"
    stream_values = [part.split(">", 1)[1].split("~") for a in sweeps for part in a.split("streams=", 1)[1].split("|")
                     if ">" in part]
    assert any(grown != "_" for _, grown in stream_values), "a stream with a prop_grown value"


def _rewired(kind: str, fn: str, wrong):
    """rules.<fn> with op kind ``kind`` rewired to ``wrong(real, *args)``: a wiring bug."""
    real = getattr(rules, fn)

    def patched(op, *args):
        return wrong(real, op, *args) if op.kind == kind else real(op, *args)
    return patched


# Re-introduce the two rule bugs found earlier (and one more wiring slip) into rules.py, in memory: the comparison must
# see each one. 1: attention backward to the values without the sum over the keys; 2: sigmoid read as a bounded
# activation (output scale = the input's); 3: contract backward with the operands swapped.
WIRING_BUGS = {
    "attend_values_no_key_sum": ("ATTEND_BACKWARD_VALUES", None),
    "sigmoid_as_bounded": ("forward", _rewired("act", "forward", lambda real, op, xs, p, ctx:
                                               [xs[0]] if op.attrs["fn"] == "sigmoid" else real(op, xs, p, ctx))),
    "contract_backward_swapped": ("backward", _rewired("contract", "backward", lambda real, op, xs, g, p, f, a:
                                                       real(op, xs[::-1], g, p, f, a))),
}


@pytest.mark.parametrize("bug", sorted(WIRING_BUGS))
@requires_lean
def test_comparison_sees_a_wiring_bug(bug, monkeypatch):
    name, value = WIRING_BUGS[bug]
    if value is None:      # the claim without the sum: count's coefficient dropped from the coherent term
        original = getattr(claims, name)
        value = replace(original, terms=(tuple((k, c) for k, c in original.terms[0] if k != "count"),)
                        + original.terms[1:])
    else:
        original = getattr(rules, name)
    # Patch every module that holds the object (rules may move into per-primitive modules), not only `rules`.
    patch_everywhere(monkeypatch, name, original, value)
    queries: dict = {}
    for gname in ("attn_norm_unit", "structural"):
        _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), queries)
    assert _mismatches(queries), bug


@requires_lean
def test_comparison_sees_the_tied_and_copy_sum_readings(monkeypatch):
    """The `dt` / `cc` assumptions reach the Lean model: the tied graphs and the copy-sum graphs agree with the real rules,
    and a rule that ignores which streams are tied, or which copy sums have a common part, is seen."""
    def queries() -> dict:
        found: dict = {}
        for gname in ("deep_tied", "copy_sum_trainable", "copy_sum_frozen"):
            _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), found)
        return found
    assert not _mismatches(queries())
    assert any(" dt=" in q and " dt=- " not in q for q in queries()), "no tied stream among the queries"
    assert any(" cc=" in q and " cc=_ " not in q and " cc=- " not in q for q in queries())
    assert any(" cc=- " in q and " kind=expand " in q for q in queries()), "no copy sum without a common part"
    with monkeypatch.context() as m:
        m.setitem(vocabulary.FLAGS, "copy_common", lambda env: True)            # every sum read as having a common part
        assert _mismatches(queries())
    with monkeypatch.context() as m:
        m.setattr(rules, "stream_depth_tied", lambda op, a: False)               # every stream read as untied
        assert _mismatches(queries())


def _dropout_queries() -> dict:
    queries: dict = {}
    for gname in ("dropout_mlp_example", "dropout_stack"):
        _record(_final_evaluation(GRAPHS[gname](), ADAM, Assumptions()), queries)
    return queries


@requires_lean
def test_comparison_sees_a_dropout_wiring_bug(monkeypatch):
    """The dropout cases are compared: with the real rules the dropout graphs agree, and a per-example mask injecting
    into the per-coordinate channel (the channel its noise term goes to is a wiring choice), or the noise claim read
    without the ratio (as a Python-side claim edit the model copies), is seen by the comparison where the model's
    own reading differs."""
    assert not _mismatches(_dropout_queries())
    with monkeypatch.context() as m:
        m.setitem(vocabulary.STRS, "per", lambda env: "coordinate")
        assert _mismatches(_dropout_queries())
    original = claims.DROPOUT_FORWARD       # the forward identity read as if the mask had no noise ratio
    patch_everywhere(monkeypatch, "DROPOUT_FORWARD", original,
                     replace(original, terms=original.terms[:1]))
    assert _mismatches(_dropout_queries())


@pytest.mark.parametrize("direction", ("forward", "delta", "backward"))
@requires_lean
def test_comparison_sees_each_depth_stack_direction_mutated(direction, monkeypatch):
    """Every newly modelled direction is present and a one-axis exponent mutation is rejected."""
    queries: dict = {}
    args = _final_evaluation(depth_stack_graph(), ADAM, Assumptions())
    _record(args, queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith(direction + " ") and " kind=depth_stack " in q}
    assert selected, direction
    if direction == "delta":
        # Check present and absent input changes: the stack's state starts as its input (a stream's start).
        graph = depth_stack_graph()
        op = next(op for op in graph.ops if op.kind == "depth_stack")
        ctx = solve._EvalContext(graph, Assumptions(), {})
        assert rules.delta(op, [Mono.of(width=2)], [Mono.of(width=1, depth=3)], None,
                           ctx) == [Mono.of(width=1, depth=3)]
        assert rules.delta(op, [Mono.of(width=2)], [None], None, ctx) == []
        assert any(" dxs=_" in q for q in selected), "the absent-change case was not recorded"
        assert any(" dxs=_" not in q for q in selected), "no nonempty depth-stack change was recorded"
    real = getattr(rules, direction)

    def wrong(op, *args):
        terms = real(op, *args)
        if op.kind != "depth_stack":
            return terms
        if direction == "backward":
            return [None if term is None else term + Mono.of(width=1) for term in terms]
        return [term + Mono.of(width=1) for term in terms]

    monkeypatch.setattr(rules, direction, wrong)
    changed: dict = {}
    _record(args, changed)
    changed = {q: answer for q, answer in changed.items() if q.startswith(direction + " ") and
               " kind=depth_stack " in q}
    assert _mismatches(changed)


NEW_KIND_GRAPHS = {
    "pointwise": chart_graph,
    "stop_gradient": stop_gradient_graph,
    "keymask": keymask_graph,
    "pool": pool_graph,
    "depth_push": attnres_graph,
    "depth_read": attnres_graph,
    "mix": mix_graph,
    "grouped": grouped_block,
    "shortconv": shortconv_graph,
    "sink_softmax": sink_softmax_graph,
    "route": route_graph,
    "feature_softmax": lambda: route_graph(normalize=False, softmax=True),
    "score_bias": score_bias_graph,
    "sinkhorn": sinkhorn_graph,
    "delta_rule": delta_rule_graph,
    "hyper_residual": hyper_residual_graph,
}


class _EmitShifted:
    """The wrapped rule context with every emitted term moved by one width power; all else is read through."""

    def __init__(self, ctx):
        self._ctx = ctx

    def emit(self, channel, term):
        self._ctx.emit(channel, term + Mono.of(width=1))

    def __getattr__(self, name):
        return getattr(self._ctx, name)


@cached.cache
def _kind_mutation_baseline(factory):
    args = _final_evaluation(factory(), ADAM, Assumptions())
    queries: dict = {}
    _record(args, queries)
    fields = tuple(f" kind={kind} " for kind, build in NEW_KIND_GRAPHS.items() if build is factory)
    return args, tuple(q for q in queries if any(field in q for field in fields))


@pytest.mark.parametrize(("kind", "direction"), [
    (kind, direction)
    for kind in NEW_KIND_GRAPHS
    for direction in (("forward", "delta", "backward", "param_activation") if kind in
                      {"pool", "depth_read", "grouped", "shortconv", "sink_softmax", "score_bias"}
                      else ("forward", "delta", "backward"))
])
@requires_lean
def test_comparison_sees_each_new_kind_direction_mutated(kind, direction, monkeypatch):
    """Every new rule direction is queried, and changing its result is detected by the Lean comparison."""
    baseline, queries = _kind_mutation_baseline(NEW_KIND_GRAPHS[kind])
    selected = [q for q in queries if q.startswith(direction + " ") and f" kind={kind} " in q]
    assert selected, (kind, direction)
    if direction == "delta":
        changes = [q.split(" dxs=", 1)[1].split(" ", 1)[0].split(";") for q in selected]
        assert any(parts[0] == "_" for parts in changes), (kind, "absent")
        assert any(parts[0] != "_" for parts in changes), (kind, "nonempty")

    real = getattr(rules, direction)

    def wrong(op, *args):
        if op.kind != kind:
            return real(op, *args)
        if direction == "delta":        # emitted terms too: a routing emit moves a term, it is still the rule's result
            result = real(op, *args[:-1], _EmitShifted(args[-1]))
        else:
            result = real(op, *args)
        if direction == "param_activation":
            return result + Mono.of(width=1)
        if direction == "backward":
            if not result:
                return [Mono.of(width=1)]
            return [None if term is None else term + Mono.of(width=1) for term in result]
        return [term + Mono.of(width=1) for term in result]

    monkeypatch.setattr(rules, direction, wrong)
    changed: dict = {}
    _record(cached.deepcopy(baseline), changed, only=(direction, kind))
    assert changed and all(q.startswith(direction + " ") and f" kind={kind} " in q for q in changed)
    assert _mismatches(changed)


def _direct_pool_queries(dxs, p, assumptions) -> dict:
    """One deliberately nondegenerate pool delta call, independent of a solver-selected update pattern."""
    op = next(op for op in pool_graph().ops if op.kind == "pool")
    xs = [Mono.of(width=Fraction(-1, 3)), Mono.of(depth=Fraction(-1, 4))]
    q, expected = _call({"delta": rules.delta}, "delta", op, xs, dxs, None, p, None, None,
                        assumptions, "shared")
    assert expected != ERROR
    return {q: expected}


@requires_lean
def test_pool_forward_sees_mean_term_and_value_independence(monkeypatch):
    """A partially correlated value field rejects a pool model that retains only its independent noise mean."""
    graph = pool_graph()
    args = _final_evaluation(graph, ADAM, ASSUME["indep_act_beta_half"])
    queries: dict = {}
    _record(args, queries, moves=False)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith("forward ") and " kind=pool " in q}
    assert selected
    assert all(" vi=1/2 " in q and " aa=independent " in q for q in selected)

    real = rules.forward

    def without_common_mean(op, xs, p, ctx):
        if op.kind != "pool":
            return real(op, xs, p, ctx)
        size = op.attrs["block"].size * (2 if op.attrs["overlap"] else 1)
        return [xs[0] - size / 2]

    monkeypatch.setattr(rules, "forward", without_common_mean)
    changed: dict = {}
    _record(args, changed, moves=False)
    changed = {q: answer for q, answer in changed.items()
               if q.startswith("forward ") and " kind=pool " in q}
    assert _mismatches(changed)


@requires_lean
def test_pool_delta_sees_independent_activation_gain(monkeypatch):
    """Independent activation alignment rejects a pool model that always uses coherent weight changes."""
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/2")
    queries = _direct_pool_queries([Mono.of(width=Fraction(-1, 2)), Mono.of(depth=Fraction(-1, 3))], None,
                                   assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def aligned(op, xs, dxs, p, ctx):
        if op.kind != "pool":
            return real(op, xs, dxs, p, ctx)
        ctx.assumptions = replace(ctx.assumptions, activation_alignment="aligned")
        return real(op, xs, dxs, p, ctx)

    monkeypatch.setattr(rules, "delta", aligned)
    changed = _direct_pool_queries([Mono.of(width=Fraction(-1, 2)), Mono.of(depth=Fraction(-1, 3))], None,
                                   assumptions)
    assert _mismatches(changed)


@pytest.mark.parametrize(("dxs", "p"), [
    ([None, Mono.of(depth=Fraction(-1, 3))], None),
    ([None, None], rules.ParamScales(None, Mono.of(width=Fraction(-1, 4)), Mono())),
])
@requires_lean
def test_pool_delta_sees_logits_or_bias_change_without_values_change(dxs, p, monkeypatch):
    """Logits-only and bias-only changes contribute even when the pooled values themselves do not change."""
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/2")
    queries = _direct_pool_queries(dxs, p, assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def requires_values_change(op, xs, changes, scales, ctx):
        if op.kind == "pool" and changes[0] is None:
            return []
        return real(op, xs, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", requires_values_change)
    assert _mismatches(_direct_pool_queries(dxs, p, assumptions))


@cached.cache
def _grown(graph: Graph, rates: tuple) -> Graph:
    """``graph`` grown along ``rates`` (`Graph.along`), once per graph and ray: direct queries of one graph share it."""
    return graph.along(dict(rates))


def _direct_query(graph, kind, fn, xs, *, dxs=None, p=None, assumptions=None, channel="shared",
                  deviation_axis="", deviations=None, expected_error=False, name=None, tied=False) -> dict:
    """One nondegenerate primitive query, without relying on the solver's selected scales (``name``: the op's output,
    default the first op of the kind)."""
    op = next(op for op in graph.ops if op.kind == kind and name in (None, op.output.name))
    a = assumptions or Assumptions()
    g, factor, impl = Mono.of(batch=Fraction(-1, 7)), Mono.of(depth=Fraction(-1, 11)), {fn: getattr(rules, fn)}
    try:
        calls = [_call(impl, fn, op, xs, dxs, g, p, factor, None, a, channel, deviation_axis, deviations, tied=tied)]
    except rf.Piecewise:      # compared along rays (module doc), as `_record` does
        calls = []
        for rates in _rays(_axes(op, *xs, *(dxs or ()), g, factor, *((p.sigma, p.mu, p.grown) if p else ()),
                                 *(t for d in deviations or () for t in d or ()))):
            h = _grown(graph, tuple(sorted(rates.items())))
            calls.append(_call(impl, fn, h.ops[graph.ops.index(op)], [_along(x, rates) for x in xs],
                               dxs and [_along(d, rates) for d in dxs], _along(g, rates), _along_param(p, rates),
                               _along(factor, rates), None, solve._along_assumptions(a, rates, graph, h), channel,
                               deviation_axis, _map_devs(deviations, lambda t: _along(t, rates)), tied=tied))
    assert all((expected == ERROR) == expected_error for _, expected in calls)
    return dict(calls)


def _mixing_cases() -> tuple:
    """(graph, kind, parameter scales) of each mixing primitive `_coherent_average_queries` reads."""
    return ((GRAPHS["attn_plain"](), "attend", None),
            (random_bias_pool_graph(), "pool", rules.ParamScales(Mono(), None, None)),
            (delta_rule_variant(decay="absent", erase=False), "delta_rule", None),
            (route_graph(), "route", None),
            (attnres_graph(), "depth_read", rules.ParamScales(None, None, None)))


def _averaged_count(op) -> tuple:
    """``op``'s averaged count as an `Assumptions.init_coherent` entry may name it (`rules.coherence_dims`), if any."""
    return tuple(d.name for d in rules.coherence_dims(op) if d.name == AVERAGED)


def _coherent_average_queries() -> dict:
    """Each mixing primitive's forward with no op read coherent (its independent read) and, where it averages over a
    count (`rules.coherence_dims`), with its average read coherent (`Assumptions.init_coherent` naming that count)."""
    queries = {}
    for graph, kind, p in _mixing_cases():
        op = next(op for op in graph.ops if op.kind == kind)
        xs = [Mono.of(width=Fraction(-1, 2 + i)) for i in range(len(op.inputs))]
        averaged = _averaged_count(op)
        for entries in (((op.output, averaged),), ()) if averaged else ((),):
            queries.update(_direct_query(graph, kind, "forward", xs, p=p,
                                         assumptions=Assumptions(init_coherent=entries)))
    return queries


def _route_flip_queries() -> dict:
    """A route's change with its ranking operand changing, the step re-selecting (its jump read uncorrelated or, the
    average coherent, aligned; its margin law's beta 1, 2 or 1/2: `Assumptions.route_margin_exponent`), its selections
    held (`Assumptions.held_selection`) or every member selected."""
    xs = [Mono.of(width=Fraction(-1, 2 + i)) for i in range(3)]
    dxs = [Mono.of(width=Fraction(-1, 5)), None, Mono.of(width=Fraction(-2, 3))]
    routed = route_graph()
    cases = ((route_graph(), Assumptions()),
             (routed, Assumptions(init_coherent=((routed.tensors["routed"], (AVERAGED,)),))),
             *((route_graph(), Assumptions(route_margin_exponent=beta)) for beta in (2, Fraction(1, 2))),
             (route_graph(), Assumptions(held_selection=True)), (route_graph(every=True), Assumptions()))
    return {q: e for graph, a in cases
            for q, e in _direct_query(graph, "route", "delta", xs, dxs=dxs, assumptions=a).items()}


def _every(op) -> tuple:
    """`Assumptions.init_coherent` reading ``op``'s sum coherent along every dim it sums over."""
    return ((op.output, tuple(d.name for d in op.attrs["over"])),)


def _coherent_position_mean_graph() -> Graph:
    """A mean over the positions of a relu and a contraction of the input with itself."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    g.loss(g.position_reduce(g.act(x, "relu", name="y"), "mean", keepdim=True), CROSS_ENTROPY)
    g.loss(g.contract(x, x, over=d, name="self"))
    return g


@requires_lean
def test_a_coherent_mean_witnessed_on_a_snapshot_of_its_op_agrees_with_lean():
    """The `coherent_reduction` extra's position mean, its count's size mutated on a copy of the op as the corpus records
    one (the assumptions still hold the original op): the query reads the copy's coherent entry, as its rule does
    (`rulecheck_fields.assumption_fields`), so Lean answers Python's distinct answers."""
    g = _coherent_position_mean_graph()
    a = Assumptions(init_coherent=((g.tensors["mean"], (SUMMED,)),))
    snapshot = copy.deepcopy(g.tensors["mean"].producer)
    calls = []
    for size in (Mono(), Mono.of(width=1)):
        snapshot.attrs["size"] = size
        calls.append(_call({"forward": rules.forward}, "forward", snapshot, [Mono.of(width=Fraction(-1, 3))], None,
                           Mono.of(batch=Fraction(-1, 7)), None, Mono.of(depth=Fraction(-1, 11)), None, a, "shared",
                           "", None))
    assert calls[0][1] != calls[1][1]
    assert [_parse_answer(line) for line in _run_lean([q for q, _ in calls])] == [answer for _, answer in calls]


def _coherent_reduction_query() -> dict:
    """A feature reduction's and a position reduction's forward with their entries coherent at init
    (`Assumptions.init_coherent`: the reduced features, the summed count `graph.SUMMED`), and a contraction of a tensor
    with itself (read coherent whatever init_coherent says)."""
    graph = feature_reduce_graph()
    op = next(op for op in graph.ops if op.kind == "feature_reduce")
    queries = _direct_query(graph, "feature_reduce", "forward", [Mono.of(width=Fraction(-1, 3))],
                            assumptions=Assumptions(init_coherent=_every(op)))
    g = _coherent_position_mean_graph()
    queries.update(_direct_query(g, "position_reduce", "forward", [Mono.of(width=Fraction(-1, 3))],
                                 assumptions=Assumptions(init_coherent=((g.tensors["mean"], (SUMMED,)),))))
    queries.update(_direct_query(g, "contract", "forward", [Mono.of(width=Fraction(-1, 3))] * 2))
    return queries


def _two_axis_graph() -> Graph:
    """A feature reduction, a contraction, a mix and a linear map, each over two dims growing along different axes."""
    g = Graph()
    c, b, one = g.dim("c", width=1), g.dim("b", depth=1), g.dim("one", base_size=1)
    t, u = (g.input(name, (c, b), encoding="dense") for name in ("t", "u"))
    g.loss(g.feature_reduce(t, (c, b), (one, one), "summed", "sum", (2, 3), True))
    g.loss(g.contract(t, u, (c, b), "scores"))
    g.loss(g.mix(u, g.input("v", (c, b, one), encoding="dense"), (c, b), "mixed"))
    g.loss(g.linear(t, (one,), "mapped"))
    return g


def _partial_coherence_queries() -> dict:
    """Forwards read coherent at init along one of their two summed dims (`Assumptions.init_coherent`): an aligned sum
    over it of CLT sums over the other."""
    graph = _two_axis_graph()
    xs = [Mono.of(width=Fraction(-1, 3)), Mono.of(depth=Fraction(1, 5))]
    queries = {}
    for kind, name in (("feature_reduce", "summed"), ("contract", "scores"), ("mix", "mixed"), ("linear", "mapped")):
        p = rules.ParamScales(Mono.of(width=Fraction(-1, 2)), None) if kind == "linear" else None
        for dims in (("c",), ("b",)):
            a = Assumptions(init_coherent=((graph.tensors[name], dims),))
            queries.update(_direct_query(graph, kind, "forward", xs[:len(graph.tensors[name].producer.inputs)],
                                         p=p, assumptions=a))
    return queries


def _coherent_members_queries() -> dict:
    """A broadcast group's backward where its members' sum is read coherent: G growing members of one input, through
    abs (even in each W_c), averaged into a fixed readout, so `provenance.copy_sums` reads the sum a bound and
    `refresh_use_attrs` sets ``coherent_members`` (the graph of `test_copy_sum._grouped_members`)."""
    g = Graph()
    members, h, one = g.dim("G", width=1), g.dim("h", base_size=8), g.dim("one", base_size=1)
    e = g.linear(g.input("tok", (g.dim("vocab", base_size=16),), "one_hot"), (g.dim("d", base_size=8),), "E")
    y = g.act(g.grouped(e, members, (h,), "W_g"), "abs", "a")
    y.layout = ("batch", Mono(), members, h)
    g.loss(g.linear(g.feature_reduce(y, members, (one, h), "mean", "mean", (2,), True), (g.dim("classes", base_size=8),),
                    "W_out"), CROSS_ENTROPY)
    refresh_use_attrs(g)
    op = next(op for op in g.ops if op.kind == "grouped")
    assert op.attrs["coherent_members"]
    return _direct_query(g, "grouped", "backward", [Mono.of(width=Fraction(1, 3))],
                         p=rules.ParamScales(Mono.of(width=Fraction(-1, 2)), None),
                         assumptions=solve.resolve_assumptions(g, Assumptions(gradient_scale="init")))


def _coherent_param_queries() -> dict:
    """Each broadcast parameter use's gradient with its mean resolved as the solver resolves it
    (`solve.resolve_assumptions`, `provenance.broadcast_parameter_means`), at both gradient scales, and with a supplied
    Theta(1) mean, which applies at init too: its sum read coherent along its copies."""
    graphs = {**GRAPHS, **NEW_KIND_GRAPHS}
    queries = {}
    built = {}      # a graph's uses share its rays' grown graphs (`_grown`) and, in the scope, their copy sums
    with provenance.memoized({}):
        for gname, name in (("frontier_mix_fixed_sums", "S_pre"), ("frontier_attnres", "read_attn0"),
                            ("frontier_attnres", "ln_attn0"), ("frontier_sink_softmax", "probs"),
                            ("deep_normalized_logit", "res_attn"), ("deep_normalized_logit", "logit_scale"),
                            ("hdit", "skip")):
            graph = built[gname] = built.get(gname) or graphs[gname]()
            op = graph.tensors[name].producer
            xs = [Mono.of(width=Fraction(1, 3 + i)) for i in range(len(op.inputs))]
            for a in (Assumptions(), Assumptions(gradient_scale="init"),
                      Assumptions(gradient_scale="init", broadcast_means=((name, BroadcastMean(Mono())),))):
                queries.update(_direct_query(graph, op.kind, "param_activation", xs, name=name,
                                             assumptions=solve.resolve_assumptions(graph, a)))
    return queries


def _copy_tie_queries() -> dict:
    """A linear's change in the deviation channel as a tied parameter's copy run reads it (`Context.tied`), at a growing
    fan-in: the same answer as the untied run (the premise it states instead: tests/test_copy_ties.py)."""
    graph = GRAPHS["mlp2_relu"]()
    p = rules.ParamScales(Mono.of(width=Fraction(-1, 2)), Mono.of(width=Fraction(-1)), Mono.of(width=Fraction(-1, 2)))
    args = dict(dxs=[Mono.of(batch=Fraction(-1, 3))], p=p, channel="deviation", deviation_axis="d", deviations=[None],
                name="W_h1")
    xs = [Mono.of(width=Fraction(-1, 5))]
    tied = _direct_query(graph, "linear", "delta", xs, tied=True, **args)
    assert tied == _direct_query(graph, "linear", "delta", xs, **args)
    return tied


def _frontier_variant_queries() -> dict:
    """Direct calls expose each structural scan/stream branch and each input's first-order contribution."""
    queries = {}
    delta_cases = (
        (delta_rule_variant(decay="scalar"), Assumptions(gradient_scale="init")),
        (delta_rule_variant(decay="absent", erase=False), Assumptions()),
        (delta_rule_variant(erase=False), Assumptions(activation_alignment="independent")),
        (delta_rule_variant(same_qk=True), Assumptions()),
        (delta_rule_variant(gap=True), Assumptions()),
        (delta_rule_variant(transform="identity"), Assumptions()),
        (delta_rule_variant(transform="relu"), Assumptions()),
        (delta_rule_variant(beta=False), Assumptions()),        # erasure without a write strength
    )
    for graph, assumptions in delta_cases:
        op = next(op for op in graph.ops if op.kind == "delta_rule")
        xs = [Mono.of(width=Fraction(i, 9)) for i in range(1, len(op.inputs) + 1)]
        queries.update(_direct_query(graph, "delta_rule", "forward", xs, assumptions=assumptions))
        queries.update(_direct_query(graph, "delta_rule", "backward", xs, assumptions=assumptions))
        for index in range(len(xs)):
            dxs = [None] * len(xs)
            dxs[index] = Mono.of(batch=Fraction(index + 1, 11))
            queries.update(_direct_query(graph, "delta_rule", "delta", xs, dxs=dxs,
                                         assumptions=assumptions))

    queries.update(_hyper_residual_queries())
    queries.update(_fixed_sum_mix_queries())
    # a lerp's step gradient at init (no derivation evaluates a lerp graph at that gradient scale): its mean is one
    # that training builds, so the init reading sees noise alone
    lerp_graph = M.hdit_graph()
    lerp = next(op for op in lerp_graph.ops if op.kind == "lerp")
    init = Assumptions(gradient_scale="init",
                       broadcast_means=((lerp.output.name, BroadcastMean(Mono(), training_only=True)),))
    queries.update(_direct_query(lerp_graph, "lerp", "param_activation",
                                 [Mono.of(width=Fraction(1, 3)), Mono.of(width=Fraction(1, 5))], assumptions=init))
    return queries


def _hyper_residual_queries() -> dict:
    """Exact (eps = 0) and executed (eps > 0, a column defect) mixing with an explicit stream deviation, in the shared
    and the geometric-memory deviation channel; the other inputs carry a deviation of their own, which the rule must not
    read."""
    queries = {}
    other = [Mono.of(width=Fraction(1, 6))]

    def stream(deviation):
        return [deviation, other, other, None]

    xs = [Mono.of(width=Fraction(-1, 5)), Mono(), Mono.of(depth=Fraction(-1, 7)),
          Mono.of(width=Fraction(1, 9))]
    dxs = [Mono.of(batch=Fraction(-1, 3)), Mono.of(width=Fraction(-2, 7)), None, None]
    for eps in (0.0, 1e-6):
        graph = hyper_residual_graph(eps=eps)
        axis = next(op for op in graph.ops if op.kind == "hyper_residual").inputs[0].dims[0].name
        # both changes, the stream's only and the mixing's only
        for changes in (dxs, [dxs[0], None, None, None], [None, dxs[1], None, None]):
            for channel in ("shared", "deviation"):
                queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, channel=channel,
                                             deviation_axis=axis if channel == "deviation" else "",
                                             deviations=stream([Mono.of(depth=Fraction(-3, 8))])))
            queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, deviations=stream(None)))
            # exact copies: the mixing change annihilates them
            queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, deviations=stream([])))
            # the context in another flow's deviation channel still answers for the copy axis (as solve's does): the
            # depth-summed path reads the copy deviation (a value, exact copies, none)
            for deviation in ([Mono.of(depth=Fraction(-3, 8))], [], None):
                queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, channel="deviation",
                                             deviation_axis="d", deviations=stream(deviation)))
        # a write change and a mixing change in each propagated channel
        for changes in ([None, None, Mono.of(batch=Fraction(-1, 4)), None], [None, dxs[1], None, None]):
            for channel in ("prop", "prop_grown"):
                queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, channel=channel))
        for scale in ("init", "training"):
            queries.update(_direct_query(graph, "hyper_residual", "backward", xs,
                                         assumptions=Assumptions(gradient_scale=scale)))
    queries.update(_hyper_residual_defect_queries(xs))
    return queries


def _fixed_sum_mix_queries() -> dict:
    """The Sinkhorn-weighted read of copies (`fixed_sum_mix_graph`), each operand changing, with the values' copy
    deviation a value, exact or absent (the weights carry one of their own, which the rule must not read), in the shared
    channel and the deviation channels along the copy axis and along another; a Sinkhorn projection with eps > 0 does
    not fix the sums."""
    queries = {}
    xs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))]
    for graph in (fixed_sum_mix_graph(), fixed_sum_mix_graph(eps=1e-3)):
        for dxs in ([Mono.of(batch=Fraction(-1, 3)), Mono.of(width=Fraction(-2, 7))],
                    [Mono.of(batch=Fraction(-1, 3)), None], [None, Mono.of(width=Fraction(-2, 7))]):
            for deviation in ([Mono.of(depth=Fraction(-3, 8))], [], None):
                deviations = [[Mono.of(width=Fraction(1, 6))], deviation]
                for channel, axis in (("shared", ""), ("deviation", "n"), ("deviation", "d")):
                    queries.update(_direct_query(graph, "mix", "delta", xs, dxs=dxs, channel=channel,
                                                 deviation_axis=axis, deviations=deviations, name="mixed"))
    return queries


@requires_lean
def test_fixed_sum_mix_delta_reads_the_values_deviation(monkeypatch):
    """Lean's model matches a fixed-sum mixing change acting on the values' copy deviation alone; reading it on the
    whole values (no deviation), or reading the weights' deviation, is seen."""
    assert not _mismatches(_fixed_sum_mix_queries())
    real = rules.delta

    def misread(op, xs, dxs, p, ctx):
        if op.kind == "mix":
            weights, values = op.inputs
            ctx.deviations = {id(values): ctx.deviations.get(id(weights))}
        return real(op, xs, dxs, p, ctx)

    monkeypatch.setattr(rules, "delta", misread)
    assert _mismatches(_fixed_sum_mix_queries())


def _hyper_residual_defect_queries(xs) -> dict:
    """The mixing's defect as the op carries it: its forward step and a defect that leaks the stream over the blocks
    (undetermined)."""
    queries = {}

    def op_of(**attrs):
        graph = hyper_residual_graph(eps=1e-6)
        next(op for op in graph.ops if op.kind == "hyper_residual").attrs.update(attrs)
        return graph

    queries.update(_direct_query(op_of(), "hyper_residual", "forward", xs))
    queries.update(_direct_query(op_of(defect=Mono.of(depth=Fraction(1, 2))), "hyper_residual", "forward", xs,
                                 expected_error=True))
    return queries


def test_each_propagated_channel_is_its_own_query():
    """A map acting on a propagated change is queried per channel, routing included: a random matrix's grown action
    leaves the init-map channel for the grown-map one, and its init action leaves the grown-map channel for the
    init-map one (`rules.acting_routes`)."""
    PROP, GROWN = rules.Channel.PROP, rules.Channel.PROP_GROWN
    op = next(op for op in GRAPHS["mlp2_relu"]().ops if op.kind == "linear")
    xs, dxs = [Mono()], [Mono.of(batch=1)]
    p = rules.ParamScales(Mono.of(width=-1), None, Mono.of(depth=1))
    (prop_query, prop), (grown_query, grown) = (
        _call({"delta": rules.delta}, "delta", op, xs, dxs, None, p, Mono(), None, Assumptions(), c)
        for c in (PROP, GROWN))
    assert " channel=prop " in prop_query and " channel=prop_grown " in grown_query
    assert [c for c, _ in prop[2]] == [GROWN] and [c for c, _ in grown[2]] == [PROP]
    assert prop[0] == tuple(t for _, t in grown[2]) and grown[0] == tuple(t for _, t in prop[2])


@requires_lean
def test_comparison_sees_the_grown_map_channel(monkeypatch):
    """The comparison is exact in the grown-map channel: the routing of an acting map off, or the grown-map channel
    read independently over depth (residual's near-identity response off), is seen."""
    def queries():
        found: dict = {}
        _record(_final_evaluation(GRAPHS["deep"](), ADAM, Assumptions()), found, moves=False)
        return found

    assert not _mismatches(queries())
    depth_coherence = rules.depth_coherence
    with monkeypatch.context() as m:
        m.setattr(rules, "acting_routes", lambda channel, decorrelates: (None, None))
        assert _mismatches(queries())
    monkeypatch.setattr(rules, "depth_coherence", lambda channel, op, a: depth_coherence(
        rules.Channel.PROP if channel == rules.Channel.PROP_GROWN else channel, op, a))
    assert _mismatches(queries())


@requires_lean
def test_hyper_residual_delta_reads_the_deviation_and_the_defect(monkeypatch):
    """Lean's model matches the mixing change's action on the stream's deviation and, with a column defect, on its mean;
    the contract rejects reading the change on the whole stream."""
    assert not _mismatches(_hyper_residual_queries())
    real = rules.delta

    def without_deviation(op, xs, dxs, p, ctx):
        if op.kind == "hyper_residual":
            ctx.deviations = {}
        return real(op, xs, dxs, p, ctx)

    monkeypatch.setattr(rules, "delta", without_deviation)
    assert _mismatches(_hyper_residual_queries())


@requires_lean
def test_delta_rule_same_qk_uses_coherent_growing_key_contraction():
    """Identity of the first two inputs reaches Lean even though delta_rule has three inputs."""
    queries = _direct_query(same_qk_delta_rule_graph(), "delta_rule", "forward",
                            [Mono(), Mono(), Mono()])
    query, expected = next(iter(queries.items()))
    assert " same=1 " in query
    assert expected[0] == (Mono.of(width=1),)
    assert not _mismatches(queries)


@pytest.mark.parametrize(("coherent", "alignment"), [(False, "independent"), (True, "aligned")])
@requires_lean
def test_mix_growing_sum_gains_are_distinct(coherent, alignment, monkeypatch):
    """A growing sum distinguishes coherent/orthogonal forward and aligned/independent changes."""
    graph = growing_mix_graph()
    op = next(op for op in graph.ops if op.kind == "mix")
    assumptions = Assumptions(init_coherent=_every(op) if coherent else (), activation_alignment=alignment)
    xs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))]
    forward = _direct_query(graph, "mix", "forward", xs, p=None, assumptions=assumptions)
    delta = _direct_query(graph, "mix", "delta", xs,
                          dxs=[Mono.of(width=Fraction(3, 8)), None], assumptions=assumptions)
    assert not _mismatches({**forward, **delta})

    real_forward = rules.forward
    real_delta = rules.delta

    def swapped_forward(current, values, scales, ctx):
        if current.kind == "mix":
            marked = () if coherent else _every(current)
            ctx.assumptions = replace(ctx.assumptions, init_coherent=marked)
        return real_forward(current, values, scales, ctx)

    def swapped_delta(current, values, changes, scales, ctx):
        if current.kind == "mix":
            other = "aligned" if alignment == "independent" else "independent"
            ctx.assumptions = replace(ctx.assumptions, activation_alignment=other)
        return real_delta(current, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "forward", swapped_forward)
    assert _mismatches(_direct_query(graph, "mix", "forward", xs, p=None, assumptions=assumptions))
    monkeypatch.setattr(rules, "forward", real_forward)
    monkeypatch.setattr(rules, "delta", swapped_delta)
    assert _mismatches(_direct_query(graph, "mix", "delta", xs,
                                     dxs=[Mono.of(width=Fraction(3, 8)), None], assumptions=assumptions))


def test_a_per_op_activation_alignment_is_queried_as_that_ops_alignment():
    """A per-op override (`Assumptions.activation_alignments`, a first step's reading) reaches the query as the op's own
    alignment, so the Lean rules read exactly what `rules.activation_alignment` gives: the override's query is the
    global setting's, and another op's override leaves it untouched."""
    graph = growing_mix_graph()
    op = next(op for op in graph.ops if op.kind == "mix")
    xs, dxs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))], [Mono.of(width=Fraction(3, 8)), None]

    def delta(**assumptions):
        return _direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=Assumptions(**assumptions))
    assert delta(activation_alignments=((op.output.name, "independent"),)) == delta(
        activation_alignment="independent") != delta()
    assert delta(activation_alignments=(("elsewhere", "independent"),)) == delta()


@requires_lean
def test_a_per_op_activation_alignment_agrees_with_the_lean_rules():
    graph = growing_mix_graph()
    op = next(op for op in graph.ops if op.kind == "mix")
    assumptions = Assumptions(activation_alignments=((op.output.name, "independent"),))
    xs, dxs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))], [Mono.of(width=Fraction(3, 8)), None]
    assert not _mismatches(_direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
@requires_lean
def test_mix_delta_isolates_each_input(changed, monkeypatch):
    """Each mix operand changes alone with a distinct exponent, and dropping either contribution is detected."""
    graph = growing_mix_graph()
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/3")
    xs = [Mono.of(width=Fraction(-2, 5)), Mono.of(depth=Fraction(3, 7))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 5), width=Fraction(changed + 2, 9))
    queries = _direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "mix":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "mix", "delta", xs, dxs=dxs, assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
@requires_lean
def test_depth_read_delta_isolates_each_input(changed, monkeypatch):
    """The stack and partial changes each contribute alone, under nondefault alignment assumptions."""
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat")
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 6), width=Fraction(changed + 2, 11))
    queries = _direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=None, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_read":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=None,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("query_update", "grown_query"))
@requires_lean
def test_depth_read_delta_separates_query_contributions(contribution, monkeypatch):
    """Both query-change paths resolve a rank cap like the Lean model."""
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                              update_ranks=(("read", Mono()),))
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    if contribution == "query_update":
        dxs = [None, None]
        p = rules.ParamScales(None, Mono.of(batch=Fraction(-3, 10)), None)
    else:
        dxs = [Mono.of(width=Fraction(2, 9)), None]
        p = rules.ParamScales(None, None, Mono.of(positions=Fraction(-4, 9)))
    queries = _direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_read":
            scales = replace(scales, mu=None) if contribution == "query_update" else replace(scales, grown=None)
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p,
                                     assumptions=assumptions))


@pytest.mark.parametrize("changed", (0, 1))
@requires_lean
def test_depth_push_delta_isolates_each_input(changed, monkeypatch):
    """The inherited stack and pushed entry changes are each observable alone."""
    graph = depth_push_graph()
    assumptions = Assumptions()
    xs = [Mono.of(width=Fraction(-1, 4)), Mono.of(depth=Fraction(2, 9))]
    dxs = [None, None]
    dxs[changed] = Mono.of(batch=Fraction(changed + 1, 7), width=Fraction(changed + 3, 10))
    queries = _direct_query(graph, "depth_push", "delta", xs, dxs=dxs, assumptions=assumptions)
    assert not _mismatches(queries)
    real = rules.delta

    def dropped(op, values, changes, scales, ctx):
        if op.kind == "depth_push":
            changes = list(changes)
            changes[changed] = None
        return real(op, values, changes, scales, ctx)

    monkeypatch.setattr(rules, "delta", dropped)
    assert _mismatches(_direct_query(graph, "depth_push", "delta", xs, dxs=dxs,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("input", "update", "grown"))
@requires_lean
def test_shortconv_growing_kernel_isolates_each_delta_contribution(contribution, monkeypatch):
    """The random-input, tap-update and grown-tap actions each retain the growing kernel exponent."""
    graph = growing_shortconv_graph()
    xs = [Mono.of(width=Fraction(-2, 7))]
    dxs = [Mono.of(batch=Fraction(1, 5)) if contribution in {"input", "grown"} else None]
    scales = {
        "input": rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, None),
        "update": rules.ParamScales(None, Mono.of(width=Fraction(-1, 4)), None),
        "grown": rules.ParamScales(None, None, Mono.of(positions=Fraction(-2, 9))),
    }[contribution]
    assumptions = Assumptions(activation_alignment="independent", propagation=Propagation(default=None))
    queries = _direct_query(graph, "shortconv", "delta", xs, dxs=dxs, p=scales, assumptions=assumptions)
    assert not _mismatches(queries)

    original = claims.SHORTCONV_WINDOW
    without_kernel = replace(original, terms=tuple(
        tuple((name, coefficient) for name, coefficient in term if name != "taps") for term in original.terms),
        counts=tuple(name for name in original.counts if name != "taps"))
    patch_everywhere(monkeypatch, "SHORTCONV_WINDOW", original, without_kernel)
    assert _mismatches(_direct_query(graph, "shortconv", "delta", xs, dxs=dxs, p=scales,
                                     assumptions=assumptions))


@pytest.mark.parametrize("contribution", ("scores", "sink_update"))
@requires_lean
def test_sink_softmax_growing_keys_isolates_each_delta_contribution(contribution, monkeypatch):
    """Score and sink-logit changes separately depend on the growing number of keys."""
    graph = growing_sink_softmax_graph()
    xs = [Mono.of(width=Fraction(-1, 7))]
    dxs = [Mono.of(batch=Fraction(2, 9)) if contribution == "scores" else None]
    scales = rules.ParamScales(Mono(), Mono.of(depth=Fraction(-1, 5)), None)
    if contribution == "scores":
        scales = replace(scales, mu=None)
    queries = _direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales)
    assert not _mismatches(queries)

    original = claims.SINK_SOFTMAX_NORMALISATION
    without_keys = replace(original, terms=((('keys', Fraction(0)),),))
    patch_everywhere(monkeypatch, "SINK_SOFTMAX_NORMALISATION", original, without_keys)
    mutated = _direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales)
    if contribution == "sink_update":
        assert _mismatches(mutated)
    else:
        # The scores path reads BLOCK_SOFTMAX_DERIVATIVE rather than the normalisation claim.
        derivative = claims.BLOCK_SOFTMAX_DERIVATIVE
        no_size = replace(derivative, terms=tuple(
            tuple((name, coefficient) for name, coefficient in term if name != "size")
            for term in derivative.terms))
        patch_everywhere(monkeypatch, "BLOCK_SOFTMAX_DERIVATIVE", derivative, no_size)
        assert _mismatches(_direct_query(graph, "sink_softmax", "delta", xs, dxs=dxs, p=scales))


@requires_lean
def test_grouped_routing_encodes_absent_valid_and_invalid_distinctly():
    """A route over a non-group dimension is an error, not the absent-route default."""
    graph = grouped_routed_graph()
    op = next(op for op in graph.ops if op.kind == "grouped")
    xs = [Mono.of(width=Fraction(-2, 7))]
    scales = rules.ParamScales(Mono.of(depth=Fraction(-1, 3)), None, None)     # one term: not piecewise
    queries = {}
    valid, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                            Assumptions(), "shared")
    assert " routed_group=1 " in valid and expected != ERROR
    queries[valid] = expected
    del op.attrs["support_over"]
    absent, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                             Assumptions(), "shared")
    assert " routed_group=0 " in absent and expected != ERROR
    queries[absent] = expected
    op.attrs["support_over"] = gdim = graph.dim("wrong", experts=1)
    invalid, expected = _call({"backward": rules.backward}, "backward", op, xs, (), Mono(), scales, Mono(), None,
                              Assumptions(), "shared")
    assert gdim not in op.param.group_dims
    assert " routed_group=2 " in invalid and expected == ERROR
    queries[invalid] = expected
    assert not _mismatches(queries)


@pytest.mark.parametrize("transpose", (False, True))
@requires_lean
def test_linear_output_routing_changes_query_and_answer(transpose):
    graph = routed_linear_graph(transpose=transpose)
    op = next(op for op in graph.ops if op.kind == "linear" and "support_over" in op.attrs)
    scales = rules.ParamScales(Mono.of(width=-2), None, Mono())
    routed, routed_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")
    del op.attrs["support_over"]
    del op.attrs["support"]
    dense, dense_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")

    assert " support=1 " in routed and " routed_output=width:1 " in routed
    assert f" transpose={int(transpose)} " in routed
    assert " support=_ " in dense and " routed_output=_ " in dense
    assert routed != dense
    assert routed_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())
    assert dense_answer == ((Mono.of(width=1),), (), ())
    assert not _mismatches({routed: routed_answer, dense: dense_answer})


def _attribute_rule_args(impl, op):
    assumptions = (*ASSUME.values(), Assumptions(propagation=Propagation(default=None)))
    ranks = ((op.param.name, Mono.of(positions=1)),) if op.param else ()
    variants = [replace(a, update_alignment=alignment, update_ranks=ranks)         # `replace` is the generator's cost
                for a in assumptions for alignment in ("aligned", "sign", "flat")]
    xs = [Mono.of(depth=Fraction(i + 1, 7)) for i in range(len(op.inputs))]
    dxs = [Mono.of(batch=Fraction(i + 1, 5)) for i in range(len(op.inputs))]
    for fn in impl:
        if fn == "delta" and (rs := primitives.of(op).rule_set) is not None:
            # Make the first fixed-sum read live before the upstream proof is cached.
            for source in _fixed_sources(rs, fn):
                axis = source.axis
                if axis in op.attrs:
                    yield (impl, fn, op, list(xs), list(dxs), Mono(), None, Mono(), Mono(), variants[0],
                           "deviation", op.attrs[axis].name, [[] for _ in xs])
        for variant in variants:
            for scales in (rules.ParamScales(Mono.of(width=-5), Mono(), None),
                           rules.ParamScales(None, None, Mono()), None):
                for channel in solve.CHANNELS if fn == "delta" else ("shared",):
                    yield impl, fn, op, list(xs), list(dxs), Mono(), scales, Mono(), Mono(), variant, channel


@functools.cache
def _observable_storage(cls):
    from tensor_engine.attributes import Attributes
    return issubclass(cls, Attributes) and all(
        getattr(cls, name) is getattr(Attributes, name)
        for name in ("get", "__getitem__", "__contains__", "keys", "items", "values", "__iter__", "__len__",
                     "copy", "__eq__", "__ne__"))


class _RecordedAttrs:
    """Identify the owner but leave its native Attributes object in the evaluator's hands."""

    def __init__(self, active):
        self.active = active
        self.current = None
        self.owners = {}

    def __get__(self, owner, cls=None):
        if owner is None:
            return self
        try:
            value = vars(owner)["attrs"]
        except KeyError:
            raise AttributeError("attrs") from None
        live = self.active[0]
        if live is not None:
            if self.current is not live:
                self.current = live
                self.owners.clear()
            if type(value) is dict:
                from tensor_engine.attributes import Attributes
                # A test may attach a dictionary to an otherwise attribute-less graph.
                # Engine records already own native storage (Editable.__setattr__).
                value = Attributes(value)
            if not _observable_storage(type(value)):
                self.active[1].append(projections.CoverageError(("unsupported storage", type(value))))
            self.owners[id(value)] = owner, None
        return value

    def __set__(self, owner, value):
        vars(owner)["attrs"] = value

    def __delete__(self, owner):
        try:
            del vars(owner)["attrs"]
        except KeyError:
            raise AttributeError("attrs") from None


@dataclass(frozen=True)
class _SelectorRead:
    key: str
    field: str


@contextlib.contextmanager
def _attribute_accesses(active_reads):
    """Record every ``attrs`` read of a graph object (`Op` declares ``attrs``, and `Tensor` reads its producer's; the
    descriptor is installed on every graph class so a test's own ``attrs`` owner is tracked too) while
    ``active_reads`` is set, through a descriptor only on that name: every other attribute access keeps the
    interpreter's own path."""
    graph_module = importlib.import_module("tensor_engine.graph")
    keymask_module = importlib.import_module("tensor_engine.primitives.keymask")

    from tensor_engine import attributes
    raw_read = attributes.read
    raw_get = dict.get
    storage = _RecordedAttrs(active_reads)

    raw = None

    def backing(mapping, key):
        original = key
        live = active_reads[0]
        if live is not None and isinstance(mapping, attributes.Attributes):
            store = storage.owners.get(id(mapping)) if storage.current is live else None
            if store is None:
                active_reads[1].append(projections.CoverageError(("untracked storage", key)))
            else:
                owner, column = store
                if column is not None:
                    key = column
                elif key is not None and isinstance(child := raw_get(mapping, key), attributes.Attributes):
                    storage.owners[id(child)] = owner, key
                if key is None and sys._getframe(1).f_code is attributes.Attributes.keys.__code__:
                    if (state := term_memo._current.get()) is not None and (state.binding or isinstance(live, _Builder)):
                        key = operands.KEYS
                if raw is not None:
                    raw.setdefault(owner, set()).add(key)
                state = term_memo._current.get()
                if state is not None and state.binding and isinstance(live, _Evaluation):
                    live.construction.setdefault(owner, set()).add(key)
                else:
                    live.setdefault(owner, set()).add(key)
        return raw_read(mapping, original)

    def whole(method):
        # The remaining dictionary observers do not go through Attributes.read.
        def observe(mapping, *args):
            backing(mapping, None)
            return method(mapping, *args)
        return observe

    from tests.rulecheck_chart_evidence import _Trace
    uniform = functools.cache(_uniform_selectors)
    case, string = semantics._EVALUATORS[rulelang.Case], semantics._str
    selector = None
    branch, holds = semantics._EVALUATORS[rulelang.If], semantics.holds
    condition = None
    exports = rulelang_lean.dispatch()

    def decide(node, env):
        nonlocal condition
        before = condition
        condition = None
        try:
            if (active_reads[0] is not None and isinstance(node.cond, rulelang.Flag)
                    and env.rule_set is not None and env.rule_set is exports[env.direction].get(env.op.kind)
                    and node.cond.name in _equal_reading_flags(env.op.kind)):
                condition = node.cond
            return branch(node, env)
        finally:
            condition = before

    def read_flag(expr, env):
        nonlocal condition
        if (active_reads[0] is not None and isinstance(expr, rulelang.FixedSums)
                and env.rule_set is exports[env.direction].get(env.op.kind)):
            value = holds(expr, env)
            term_memo.table("rulecheck fixed bits").setdefault(expr.input, set()).add(value)
            return value
        if condition is None or condition is not expr:
            return holds(expr, env)
        condition = None
        saved, trace = active_reads[0], _Trace()
        active_reads[0] = trace
        try:
            result = holds(expr, env)
            active_reads[0] = None
            if set(trace) == {env.op} and sum(trace[env.op].values()) == 1:
                key, = trace[env.op]
                if key is not None and result is bool(dict.get(vars(env.op)["attrs"], key)):
                    saved.setdefault(env.op, set()).add(_SelectorRead(key, expr.name))
                    trace.clear()
            return result
        finally:
            active_reads[0] = saved
            for owner, keys in trace.items():
                saved.setdefault(owner, set()).update(keys)

    def choose(node, env):
        # Scope the receipt to the single selector evaluation, not the chosen arm or Python helpers.
        nonlocal selector
        before = selector
        selector = None
        try:
            if (active_reads[0] is not None and env.rule_set is not None
                    and node in uniform(env.rule_set, env.direction)
                    and exports[env.direction].get(env.op.kind) is env.rule_set):
                selector = node.s
            return case(node, env)
        finally:
            selector = before

    def read_string(expr, env):
        nonlocal selector
        if selector is None or expr is not selector:
            return string(expr, env)
        selector = None
        saved, trace = active_reads[0], _Trace()
        active_reads[0] = trace
        try:
            result = string(expr, env)
            active_reads[0] = None
            if trace == {env.op: Counter({expr.name: 1})} and result == dict.__getitem__(vars(env.op)["attrs"], expr.name):
                saved.setdefault(env.op, set()).add(_SelectorRead(expr.name, expr.name))
                trace.clear()
            return result
        finally:
            active_reads[0] = saved
            for owner, keys in trace.items():
                saved.setdefault(owner, set()).update(keys)

    def projected(reader, reference, *, flag=False):
        # The Lean flag-arm probes and test_keymask_diagonal check consumption. Independently
        # check source and value here. A warm certificate can reuse reads but cannot add any.
        def read(*args):
            nonlocal raw
            saved = active_reads[0]
            if saved is None:
                return reader(*args)
            expected, actual = _Trace(), _Trace()
            try:
                # The specification is a function of its explicit operands and the
                # zero set. Reuse its trace only within this immutable graph scope.
                # The actual reader always runs and never sees the reference cache.
                table = getattr(term_memo._current.get(), "reference", {})
                init = (provenance.memoized_state() or {}).get("init")
                owner = args[0].op if flag else args[0]
                key = reference, owner, id(init), None if flag else id(args[1])
                if key not in table:
                    active_reads[0] = expected
                    previous, raw = raw, None
                    token = term_memo._current.set(term_memo._Scope())
                    try:
                        with outside(), provenance.memoized(init or {}):
                            value = reference(*args)
                    except Exception as error:
                        raise projections.CoverageError("cannot verify derived input") from error
                    finally:
                        term_memo._current.reset(token)
                        raw = previous
                    table[key] = value, expected, init, None if flag else args[1]
                value, expected, _, _ = table[key]
                active_reads[0] = actual
                with outside() if flag else contextlib.nullcontext():
                    result = reader(*args)
                if value != result:
                    raise projections.CoverageError(("wrong derived input", value, result))
                return result
            finally:
                active_reads[0] = saved
                for owner, counts in actual.items():
                    if extra := counts - expected.get(owner, Counter()):
                        saved.setdefault(owner, set()).update(extra)
        return read

    from tensor_engine.defn import rules as terms
    bind = terms.instantiate

    def checking(op, *args, **kw):
        live = active_reads[0]
        if not isinstance(live, _Evaluation) or op is not live.consumer:
            return bind(op, *args, **kw)
        # A guard and the executor may read the same key. Keep their accounts separate.
        active_reads[0] = live.guards
        try:
            return bind(op, *args, **kw)
        finally:
            active_reads[0] = live

    from tests import rulecheck_chart_evidence as wires
    from tensor_engine.defn import scalar, slots, writes

    in_wire = False

    def chart_wire(encode, check):
        verify = wires.observe(encode, check, active_reads)

        def observed(*args, **kw):
            nonlocal in_wire
            live, before = active_reads[0], in_wire
            if live is None or not (before or isinstance(live, _Evaluation)
                                    and rf._chart_fields(primitives.of(live.consumer).rule_set)):
                return encode(*args, **kw)
            in_wire = True
            try:
                return verify(*args, **kw)
            except AssertionError as error:
                raise projections.CoverageError(str(error)) from error
            finally:
                in_wire = before
        return observed

    changes = [
        (vars(scalar), "_encode", chart_wire(scalar._encode, wires.check_scalar)),
        (vars(slots), "_wire", chart_wire(slots._wire, wires.check_slots)),
        (vars(writes), "draw", chart_wire(writes.draw, wires.check_draw)),
        (semantics._EVALUATORS, rulelang.If, decide),
        (vars(semantics), "holds", read_flag),
        (semantics._EVALUATORS, rulelang.Case, choose),
        (vars(semantics), "_str", read_string),
        (vars(terms), "instantiate", checking),
        (vars(keymask_module), "hidden_diagonal", projected(keymask_module.hidden_diagonal, projections.diagonal)),
        *((vocabulary.FLAGS, k, projected(vocabulary.FLAGS[k], v, flag=True)) for k, v in projections.FLAGS.items())
    ]

    @contextlib.contextmanager
    def tracing(trace, reference=False):
        nonlocal raw
        raw = trace
        if reference:
            for table, key, value in originals:
                table[key] = value
        try:
            yield
        finally:
            if reference:
                for table, key, value in changes:
                    table[key] = value
            raw = None

    originals = [(table, key, table[key]) for table, key, _ in changes]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(attributes, "read", backing)
        for method in (dict.copy, dict.__eq__, dict.__ne__):
            patch.setattr(attributes.Attributes, method.__name__, whole(method))
        for table, key, value in changes:
            patch.setitem(table, key, value)
        for cls in vars(graph_module).values():
            if isinstance(cls, type) and cls.__module__ == graph_module.__name__:
                patch.setattr(cls, "attrs", storage, raising=False)
        with projections.observe_bypasses(active_reads, backing.__code__) as failures:
            active_reads.extend((failures, tracing))
            try:
                yield
            finally:
                del active_reads[1:]


class _Builder(dict):
    """Construction including an explicit keys() observation on an already-warm term."""


class _Evaluation(dict):
    """Cold observation. A declaration's predicate never pays for a read by its caller."""

    def __init__(self, consumer, *, guard=False):
        self.consumer = consumer
        self.construction = {}
        if not guard:
            self.guards = _Evaluation(consumer, guard=True)
            self.guards.construction = self.construction


def _instrument_attribute_call(args, reads):
    active_reads = [None]
    with _attribute_accesses(active_reads):
        return _call_with_attribute_reads(args, reads, active_reads)


def _instrumented(impl, fn, reads, active_reads):
    """``impl`` with its rule ``fn`` recording the attribute reads it makes into ``reads``."""
    def instrument(*rule_args):
        active_reads[0] = reads
        try:
            return impl[fn](*rule_args)
        finally:
            active_reads[0] = None

    return {**impl, fn: instrument}


@functools.cache
def _fixed_sources(rs, direction):
    return frozenset(n for root in dict(rs.roots())[direction] for n in walk(root)
                     if isinstance(n, rulelang.FixedSums))


def _check_peer_axes(op, d):
    """The retained features summed by a peer pullback must be the leading feature axes that input lacks."""
    from tensor_engine.defn import term as t
    # Establish the layout obligation independently of broadcast discovery, including wrapped peers.
    from tensor_engine.physical_layout import factors
    reference = max(op.inputs, key=lambda x: len(x.physical_layout or ()))
    layout = reference.physical_layout or ()
    rank = len(layout)
    # A pointwise join is also visible without consulting the candidate term: the output retains the
    # longest operand's features and every shorter operand matches its executed trailing axes.
    join = rank and reference.dims == op.output.dims and all(
        x.physical_layout is not None and x.physical_layout == layout[rank - len(x.physical_layout):]
        for x in op.inputs)
    if join or primitives.of(op).sums_operands:
        assert d is not None, "missing peer term"
    else:
        if d is None:
            return
        peer = any(isinstance(v, t.Move) and isinstance(v.ix, t.Bc) and v.ix.axis == v.ix.extent
                   for v in t.walk(d.out))
        if not peer and not pointwise.same_coordinates(d.out):
            return
    axes = pointwise.broadcasts(d)
    if not rank and not axes:
        return
    assert len(d.out.labels) == rank, "peer broadcast rank"
    features = {i for i, entry in enumerate(layout) if all(part in reference.dims for part in factors(entry))}
    reported = {i for i, lab in enumerate(d.out.labels) if lab.sort not in (BATCH, POSITION)}
    assert features == reported, "peer feature roles"
    for i in features:
        assert d.out.labels[i].terms == total_size(factors(layout[i])), "peer feature extent"
    for i, x in enumerate(op.inputs):
        if x.physical_layout is not None:
            absent = set(range(rank - len(x.physical_layout)))
            assert axes.get(i, set()) & features == absent & features, "peer broadcast axes"


def _binding(op, active_reads, live=None):
    """Check that the term cache actually tracks every observed source dependency, including absent keys.
    This guards reuse, not term semantics: each caller must still check the projection it consumes."""
    state = term_memo._current.get()
    bindings = term_memo.table("rulecheck dependencies")
    if op not in bindings:
        state.observe(op)
        binding = _Builder()
        active_reads[0] = binding
        try:
            if op in state.terms:
                # The solver (or another operation's binding) got there first.
                primitives.of(op).defn(op)
            else:
                term_memo.term_for(primitives.of(op), op)
        finally:
            active_reads[0] = None
        for owner, attrs in binding.items():
            for key in attrs:
                assert (id(owner.attrs), None if key == operands.KEYS else key) in state.keys, ("untracked term dependency", key)
        bindings[op] = binding
    if live is not None:
        for owner, attrs in bindings[op].items():
            live.setdefault(owner, set()).update(attrs)
    return state.terms[op]


def _different_operand(value):
    """Choose a different operand, retaining its representation (including optionals)."""
    if isinstance(value, Mono):
        return value + Mono.of(width=1)
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float, Fraction)):
        return value + 1
    if isinstance(value, Dim):
        return None
    if isinstance(value, str):
        return value + "_different"
    assert value is None
    return Graph().dim("other", width=1)


@dataclass(frozen=True)
class _BindingRead:
    """A read by the direction-independent binder, not a directional evaluator read."""
    key: str | None


def _challenge_operands(op, out, cell, guards, declared, *, bind=None):
    """Corrupt one actual labelled argument at a time, keeping the term fixed."""
    from tensor_engine.defn import rules as terms
    checked = set()
    for key, value, default in operands.labelled(cell):
        assert key in guards.get(op, ()), f"unchecked labelled operand {key}"
        if value is operands.PRESENT:
            changed = dict(op.attrs)
            del changed[key]
            with _fixed_term_argument(op, changed):
                with pytest.raises(solve.DerivationError):
                    terms.matches_domain(op, out, cell)
                with pytest.raises(solve.DerivationError):
                    terms.instantiate(op, None, declared)
            checked.add(key)
            continue
        assert op.attrs.get(key, default) == value, key
        with _fixed_term_argument(op, {**op.attrs, key: _different_operand(value)}):
            assert terms.matches_domain(op, out, cell) is False, key
            if declared.source is not None:
                with pytest.raises(solve.DerivationError):
                    terms.instantiate(op, out if bind else None, declared, requested=cell if bind else None)
            if bind:
                with pytest.raises(AssertionError, match="unbound evidence transfer"):
                    bind()
        checked.add(key)
    return checked


def _check_domain(op, primitive, reads, active_reads):
    """Check the actual domain and declaration. Preserve non-equality reads as obligations."""
    from tensor_engine.defn import rules as terms
    receipts = term_memo.table("rulecheck domains")
    if op not in receipts:
        out = term_memo.term_for(primitive, op).out
        rs = primitive.rule_set
        guards = {}
        active_reads[0] = guards
        try:
            checked = terms.instantiate(op, None, rs)
            actual = primitive._rules(op)
            assert checked is actual is rs
            exports = term_memo.table("rulecheck exports")
            if not exports:
                exports.update(rulelang_lean.dispatch())
            for fn in rulelang.DIRECTIONS:
                if primitive.runs_rule_set(fn):
                    assert exports[fn].get(op.kind) is rs, ("wrong exported declaration", op.kind, fn)
        finally:
            active_reads[0] = None
        cell = terms.read(out, local=True, declared=rs)
        assert terms.matches_domain(op, out, cell)
        verified = _challenge_operands(op, out, cell, guards, rs)
        receipts[op] = guards, verified
    guards, verified = receipts[op]
    for owner, keys in guards.items():
        reads.setdefault(owner, set()).update(_BindingRead(key) for key in keys
                                             if owner is not op or key not in verified)
    return verified


@functools.cache
def _reads_coherent_count(rs, fn):
    return any(isinstance(n, rulelang.Var) and n.name == "coherent_size"
               for root in dict(rs.roots())[fn] for n in walk(root))


def _bind_summed_count(op, active_reads):
    """The coherent entry's implicit summed extent is a term operand, carried by the ic field.

    Reconstruct it from distinct executed additive axes, not from the rule's nominal size
    (which can vary separately on a witness snapshot).
    """
    from tensor_engine.defn import term as t
    d = _binding(op, active_reads)
    assert d is not None, "implicit sum needs an executable term"
    # Direct additive reductions execute over exactly Red.over, including axes
    # reinserted later by a keepdim movement. Do not reuse the classifier under test.
    axes = {lab for node in t.walk(d.out) if isinstance(node, t.Red) and node.how in ("mean", "sum")
            for lab in node.over if lab.sort in (t.BATCH, t.POSITION, t.KEY) and lab.count is not None}
    assert axes, "missing implicit sum axes"
    return sum((lab.count for lab in axes), Mono())


def _check_summed_count(op, field, expected):
    entries = dict(part.split(">", 1) for part in field.split("|") if ">" in part)
    sent = entries.get(rf.token(op.output.name), "").split(";")
    assert f"{rf.token(SUMMED)}~{rf.mono(expected)}" in sent, "wrong implicit sum count"


def _bind_inputs(fn, op, reads, active_reads):
    """Only term construction and the declaration guard bind ahead of the observed rule."""
    primitive = primitives.of(op)
    rs = primitive.rule_set
    chart = rf._chart_fields(rs)
    # Even on calls to an undefined direction, audit the chart and its full input proof. Only the
    # binding exists in that case; any actual evaluation reads are always recorded separately.
    binding = {} if chart and not primitive.defines(fn) else reads
    verified = set()
    construction = {}
    if rs.source is not None:
        _binding(op, active_reads, binding if chart else construction)
        verified = _check_domain(op, primitive, reads, active_reads)
    if fn == "backward" and len(op.inputs) > 1:
        checked = term_memo.table("rulecheck peer axes")
        term = _binding(op, active_reads, construction)
        if op not in checked:
            _check_peer_axes(op, term)
            checked[op] = term
    if fn == "forward" and rs.forward_homogeneity is not None:
        _binding(op, active_reads, construction)
    for source in _fixed_sources(rs, fn):
        producer = op.inputs[source.input].producer
        if op.attrs.get(source.axis) is not None and producer is not None:
            for node in (op, producer):
                _binding(node, active_reads, construction)
    if chart:
        _chart_inputs(op, binding, active_reads)
        if binding is not reads:
            for owner, keys in binding.items():
                reads.setdefault(owner, set()).update(key if isinstance(key, operands.Lookup) else _BindingRead(key)
                                                     for key in keys)
    return verified, construction


def _chart_producer(parent, evidence, active_reads):
    """Check the effective transfer even for a hand declaration, before using this producer's evidence."""
    from tensor_engine.defn import rules as terms
    primitive = primitives.of(parent)
    rs = primitive.rule_set
    construction = {}
    d = _binding(parent, active_reads, construction)
    for owner, keys in construction.items():
        operands.retain(owner, keys, evidence)
    assert d is not None, "chart evidence requires an executable source"
    from tensor_engine.defn.term import Input as Port

    def bind():
        cell = terms.read(d.out, local=True, declared=rs)
        assert cell.transfer is not None and terms.matches_domain(parent, d.out, cell), "unbound evidence transfer"
        assert len(cell.operands) == len(parent.inputs) and all(
            isinstance(a.node, Port) and a.node.index == i for i, a in enumerate(cell.operands)
        ), "chart evidence ports"
        assert terms.instantiate(parent, d.out, rs, requested=cell) is rs
        return cell

    guards = {}
    active_reads[0] = guards
    try:
        cell = bind()
    finally:
        active_reads[0] = None
    verified = _challenge_operands(parent, d.out, cell, guards, rs, bind=bind)
    for owner, keys in guards.items():
        evidence.setdefault(owner, set()).update(k for k in keys if owner is not parent or k not in verified)


def _chart_inputs(op, reads, active_reads):
    """Cold traversal shared across chart calls. Resolve evidence only at a chart input."""
    from tensor_engine.defn import scalar, slots, writes
    from tensor_engine.primitives.base import _upstream, centred_write, entry_ceiling, entry_floor
    from tests import rulecheck_chart_evidence as wires

    cache = term_memo.table("rulecheck charts")
    if not cache:
        cache.update(scope=term_memo._Scope(), nodes={}, index=Index(),
                     provenance={"init": provenance.memoized_state()["init"]})
    receipts, index = cache["nodes"], cache["index"]
    for x in op.inputs:
        upstream = _upstream(x, receipts)
        if upstream:
            token = term_memo._current.set(cache["scope"])
            facts = provenance._memo.set(cache["provenance"])
            try:
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(scalar, "_encode", wires.observe(scalar._encode, wires.check_scalar, active_reads))
                    patch.setattr(slots, "_wire", wires.observe(slots._wire, wires.check_slots, active_reads))
                    patch.setattr(writes, "draw", wires.observe(writes.draw, wires.check_draw, active_reads))
                    for parent in upstream:
                        evidence = {}
                        _chart_producer(parent, evidence, active_reads)
                        active_reads[0] = evidence
                        try:
                            slots.facts(primitives.of(parent), parent)
                            entry_floor(parent.output)
                            entry_ceiling(parent.output)
                            centred_write(parent.output)
                        finally:
                            active_reads[0] = None
                        receipt = None
                        for port in parent.inputs:
                            receipt = index.union(receipt, receipts.get(port.producer))
                        for owner, keys in evidence.items():
                            for key in keys:
                                receipt = index.add(receipt, (owner, key))
                        receipts[parent] = receipt
            finally:
                provenance._memo.reset(facts)
                term_memo._current.reset(token)
        receipt = receipts.get(x.producer)
        if receipt is not None:
            for owner, key in receipt:
                reads.setdefault(owner, set()).add(key)
        entry_floor(x)
        entry_ceiling(x)
        centred_write(x)


@contextlib.contextmanager
def _rule_inputs(args, reads, active_reads):
    """Record binding separately. Failures here are not rule answers. Evaluation still owes all its witnesses."""
    _, fn, op, *_ = args
    with term_memo.scope(), (provenance.memoized({}) if provenance.memoized_state() is None
                             else contextlib.nullcontext()):
        verified, construction = _bind_inputs(fn, op, reads, active_reads)
        a, summed = args[9], None
        if (a.init_coherent and SUMMED in rules.coherent_dims(op, a)
                and _reads_coherent_count(primitives.of(op).rule_set, fn)):
            summed = _bind_summed_count(op, active_reads)
            _binding(op, active_reads, construction)
        for owner, keys in construction.items():
            operands.retain(owner, keys, reads)
        try:
            yield summed, verified
        finally:
            if len(active_reads) > 1 and active_reads[1]:
                error = active_reads[1][0]
                raise projections.CoverageError(f"instrumentation changed the rule answer: bypass {error}") from error


@contextlib.contextmanager
def _fresh_evaluator():
    """An ordinary outermost reading: no terms, declarations or facts installed."""
    init = provenance.memoized_state()["init"]
    token = term_memo._current.set(None)
    try:
        with term_memo.scope(), provenance.memoized(init):
            yield
    finally:
        term_memo._current.reset(token)


def _observed_answer(args, reads, active_reads, verified, tied=False):
    from tests.rulecheck_chart_evidence import _Trace
    op = args[2]
    measured, actual, ordinary = _Evaluation(op), _Trace(), _Trace()
    trace = active_reads[2]
    with _fresh_evaluator(), trace(actual), semantics.record_branches() as taken:
        impl = _instrumented(args[0], args[1], measured, active_reads)
        observed = _expected_answer(impl, *args[1:], tied=tied)
        bits = term_memo._current.get().facts.get("rulecheck fixed bits")
    with _fresh_evaluator(), trace(ordinary, reference=True):
        impl = _instrumented(args[0], args[1], {}, active_reads)
        expected = _expected_answer(impl, *args[1:], tied=tied, comparison=True)
        assert observed == expected, "instrumentation changed the rule answer"
        assert actual == ordinary, ("instrumentation changed the rule reads", actual, ordinary)
    for owner, keys in measured.items():
        reads.setdefault(owner, set()).update(keys)
    for owner, keys in measured.guards.items():
        reads.setdefault(owner, set()).update(_BindingRead(k) for k in keys
                                             if owner is not op or k not in verified)
    for owner, keys in measured.construction.items():
        if owner is op and not primitives.of(op).defines(args[1]) and rf._chart_fields(primitives.of(op).rule_set):
            reads.setdefault(owner, set()).update(_BindingRead(key) for key in keys)
        else:
            operands.retain(owner, keys, reads)
    return observed, bits, taken


def _check_fixed_bits(fields, bits):
    sent = fields.get("fixed_sums", "").split(";")
    for slot, values in bits.items():
        if sent == ["-"] and fields.get("copy_axis") == "-":
            assert values == {False}, "fixed_sums"
            continue
        assert slot < len(sent) and {str(int(value)) for value in values} == {sent[slot]}, "fixed_sums"


def _call_with_attribute_reads(args, reads, active_reads, tied=False):
    # A piecewise call is compared on its rays instead. Do not count unsent branches.
    with compared(), _rule_inputs(args, reads, active_reads) as (summed, verified):
        answer, bits, taken = _observed_answer(args, reads, active_reads, verified, tied)
        with _fresh_evaluator():
            query = rf.query(args[1], _call_fields(*args[1:]))
        if summed is not None or bits:
            fields = dict(part.split("=", 1) for part in query.split()[1:])
            if bits:
                _check_fixed_bits(fields, bits)
            if summed is not None:
                _check_summed_count(args[2], fields.get("ic", ""), summed)
    for sink in _RULE_ARMS:
        sink.update(taken)
    return query, answer


def _replay_attribute_reads(args, reads, active_reads):
    """Replay without serializing. A recorder failure must not look like a legitimate rule refusal."""
    with _rule_inputs(args, reads, active_reads) as (summed, verified):
        observed, bits, _ = _observed_answer(args, reads, active_reads, verified)
        if bits:
            with _fresh_evaluator():
                _check_fixed_bits(rf.op_fields(args[2], args[9]), bits)
        if summed is not None:
            with _fresh_evaluator():
                _check_summed_count(args[2], rf.assumption_fields(args[9], args[2]).get("ic", ""), summed)
        return observed


_GRAPH_OBJECTS = (Op, Tensor, Param, Graph)      # the mutable ones


class _SharedCopies:
    """Deep copies sharing what they reach in common (two versions of an op with unchanged attrs share one copy, so
    their calls of one query merge) while every graph object copied so far is as it was then, its fields and ``attrs``'
    values compared one level deep; a change starts fresh copies."""

    def __init__(self):
        self.memo: dict = {}
        self.copied: list = []      # the graph objects copied so far
        self.fields: list = []      # their fields when copied

    def __call__(self, value):
        if list(map(vars, self.copied)) != self.fields:        # the snapshots' copied containers compare by value
            self.__init__()
        kept = self.memo.setdefault(id(self.memo), [])      # deepcopy's list of every object it copied
        start, entries = len(kept), len(self.memo)
        out = copy.deepcopy(value, self.memo)
        # CPython's `copy` keeps each object it copies there: a copy it did not list would go unchecked
        assert len(kept) - start == len(self.memo) - entries, (
            "copy.deepcopy no longer keeps what it copies in memo[id(memo)]: list the copies another way")
        self.copied += [obj for obj in kept[start:] if isinstance(obj, _GRAPH_OBJECTS)]
        self.fields += map(_fields, self.copied[len(self.fields):])
        return out


def _shallow(value):
    """``value``, a container copied (its items not); a graph-owned container (`attributes._List`, `_Nested`) too."""
    base = next((base for base in (list, dict, set) if isinstance(value, base)), None)
    return value if base is None else base.copy(value)


def _fields(obj) -> dict:
    """``obj``'s instance fields, its containers and ``attrs``' values copied one level deep."""
    fields = {name: _shallow(value) for name, value in vars(obj).items()}
    if "attrs" in fields:
        fields["attrs"] = {name: _shallow(value) for name, value in fields["attrs"].items()}
    return fields


def _build_attribute_corpus(units=None):
    """The corpus of these ``units`` of `collect` (default all): its queries, failures, branch arms, the rule calls
    with the attributes each read, the rule-set arms, and the move coverage (the (rule, op kind, role, axis) keys read,
    those moved)."""
    calls = {}
    snapshots = {}
    copies = _SharedCopies()
    real = _call
    module = importlib.import_module(__name__)
    active_reads = [None]

    def gather():
        """`collect` (patched by probes), or ``units`` with a copier each: a unit's graphs are its own, so a copier
        kept across units merges no call while its check rescans every earlier unit's copies (quadratic)."""
        nonlocal copies
        if units is None:
            return collect()
        queries, failed = {}, []
        for unit in units:
            copies = _SharedCopies()
            _collect_unit(unit, queries, failed)
        return queries, failed

    def record(*args, tied=False):
        reads = {}
        module._call = real       # instrument only the rule, excluding serialization's own attribute accesses
        try:
            result = _call_with_attribute_reads(args, reads, active_reads, tied)
        finally:
            module._call = record
        original = args[2]
        versions = snapshots.setdefault(id(original), [])
        state = {owner: owner.attrs.copy() for owner in (*reads, original)}
        version = next((version for version in versions if version[0] == state), None)
        if version is None:
            op, owners = copies((original, tuple(state)))
            version = (state, op, dict(zip(state, owners)))
            versions.append(version)
        _, op, owners = version
        recorded = {owners[owner]: attrs for owner, attrs in reads.items()}
        key = (id(op), result[0])
        if key in calls:
            for owner, attrs in recorded.items():
                calls[key][1].setdefault(owner, set()).update(attrs)
        else:
            calls[key] = ((args[0], args[1], op, *args[3:]), recorded)
        return result

    module._call = record
    rule_arms: set = set()
    coverage = (set(), set())
    _RULE_ARMS.append(rule_arms)
    _MOVE_COVERAGE.append(coverage)
    try:
        with _attribute_accesses(active_reads):
            if HAVE_MONITORING:
                modules, functions = recorder_scope()
                with BranchRecorder(modules, functions) as recorder:
                    queries, failed = gather()
                arms = recorder.arms()
            else:
                queries, failed = gather()
                arms = None
    finally:
        module._call = real
        _RULE_ARMS.remove(rule_arms)
        _MOVE_COVERAGE.remove(coverage)
    return queries, failed, arms, tuple(calls.values()), frozenset(rule_arms), coverage


@contextlib.contextmanager
def _gc_paused():
    """Around a load only: millions of long-lived objects are created, and collection passes over them cost more than
    they free (during a build, pausing saves no time and costs memory)."""
    enabled = gc.isenabled()
    gc.collect()                                          # the graphs are cyclic: drop earlier copies before a new one
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _node_numbers() -> dict:
    """The number of each rule-set node in a fixed walk order: its id differs between processes, its number not."""
    from tensor_engine.rulelang import walk
    from tensor_engine.rulelang.lean import rule_sets
    numbers: dict = {}
    for rs in rule_sets():
        for _, roots in rs.roots():
            for root in roots:
                for node in walk(root):
                    numbers.setdefault(id(node), len(numbers))
    return numbers


class _SourcePickler(pickle.Pickler):
    """Pickles a `_TensorSource` by number: the chunks of one stream then share one object per source. The numbers
    count from ``first``, so streams of different builds do not meet."""

    def __init__(self, file, numbers, first=0):
        super().__init__(file)
        self.numbers = numbers
        self.first = first

    def persistent_id(self, obj):
        return self.first + self.numbers.setdefault(id(obj), len(self.numbers)) if type(obj) is _TensorSource else None


class _SourceUnpickler(pickle.Unpickler):
    def __init__(self, file, sources):
        super().__init__(file)
        self.sources = sources

    def persistent_load(self, number):
        return self.sources.setdefault(number, _TensorSource())


CALLS_PER_CHUNK = 5000
UNITS_PER_TASK = 12             # units of `collect` built in one process (the recorder's setup is paid once)
TASK_NUMBERS = 1 << 32          # `_TensorSource` numbers of one task


def _corpus_task(graphs, builtin: bool, picked: range):
    """The corpus of the ``picked`` units of ``_units(graphs, builtin)``: (queries, failures, arms, rule arms by node
    number, move coverage, its calls in chunks), each chunk pickled on its own with its sources numbered from
    ``picked[0] * TASK_NUMBERS``."""
    units = _units(graphs, builtin)
    queries, failed, arms, calls, rule_arms, coverage = _build_attribute_corpus([units[i] for i in picked])
    numbers = _node_numbers()
    rule_arms = frozenset((name, direction, numbers[node_id], arm) for name, direction, node_id, arm in rule_arms)
    chunks, sources = [], {}
    for start in range(0, len(calls), CALLS_PER_CHUNK):
        out = io.BytesIO()
        _SourcePickler(out, sources, picked[0] * TASK_NUMBERS).dump(calls[start:start + CALLS_PER_CHUNK])
        chunks.append(out.getvalue())
    return queries, failed, arms, rule_arms, coverage, chunks


def _merged_arms(arms_lists) -> list | None:
    """The arms of one recorder over all the units: each arm taken in any list, in the one recorder's order, which
    counts the functions any list has an arm of."""
    if arms_lists[0] is None:
        return None
    modules, functions = recorder_scope()
    taken = {arm for arms in arms_lists for arm, was_taken in arms if was_taken}
    counted = {(arm.file, arm.function) for arms in arms_lists for arm, _ in arms}
    merged = [(arm, arm in taken) for arm, _ in BranchRecorder(modules, functions | counted).arms()]
    assert {arm for arms in arms_lists for arm, _ in arms} <= {arm for arm, _ in merged}
    return merged


def _build_corpus_payloads(graphs=None, builtin: bool = True, per_task: int = UNITS_PER_TASK, shard: int = 0,
                           shards: int = 1) -> bytes:
    """Shard ``shard`` of ``shards`` of the corpus of `collect`'s units (``graphs``, ``builtin``): its summary and its
    calls in chunks, each pickled on its own, after a header of the part count and the parts' lengths. Built in runs of
    ``per_task`` units, one after another (the shards are what builds in parallel, `corpus`).
    The cells are dealt round-robin to all shards but the last (neighbouring cells, often alike in cost, spread out),
    which holds the named extras.
    """
    units = _units(graphs, builtin)
    cells = sum(isinstance(unit, tuple) for unit in units)      # `_units` lists the cells before the extras
    if shards == 1:
        picked = range(len(units))
    elif shard == shards - 1:
        picked = range(cells, len(units))
    else:
        picked = range(shard, cells, shards - 1)
    results = [_corpus_task(graphs, builtin, picked[lo:lo + per_task]) for lo in range(0, len(picked), per_task)]
    queries: dict = {}
    for part, *_ in results:
        for query, expected in part.items():
            assert queries.setdefault(query, expected) == expected, query
    failed = [line for _, part, *_ in results for line in part]
    arms = _merged_arms([arms for _, _, arms, *_ in results])
    rule_arms = frozenset().union(*(rule_arms for *_, rule_arms, _, _ in results))
    coverage = tuple(set().union(*(coverage[i] for *_, coverage, _ in results)) for i in range(2))
    parts = [pickle.dumps((queries, failed, arms, rule_arms, coverage)),
             *(chunk for *_, chunks in results for chunk in chunks)]
    del queries, failed, arms, rule_arms, coverage
    header = b"".join(n.to_bytes(8, "big") for n in (len(parts), *map(len, parts)))
    return b"".join([header, *parts])


def _split_corpus_payloads(body):
    """The summary and the chunks of calls of a corpus entry (views, no copies)."""
    count = int.from_bytes(body[:8], "big")
    sizes = [int.from_bytes(body[8 + 8 * i:16 + 8 * i], "big") for i in range(count)]
    offset = 8 + 8 * count
    parts = []
    for size in sizes:
        parts.append(body[offset:offset + size])
        offset += size
    return parts[0], parts[1:]


def _corpus_entry(shard: int, wait: bool = True):
    """Shard ``shard``'s entry, built once per run (None for a caller not to ``wait`` while another builds it)."""
    return disk_cache.payload("corpus", f"{__name__}:_build_corpus_payloads",
                              (None, True, UNITS_PER_TASK, shard, SHARDS), wait=wait)


@cached.cache
def corpus_shard(shard: int):
    """The summary pickle and call chunks of one shard of the corpus."""
    return _split_corpus_payloads(_corpus_entry(shard))


@cached.cache
def corpus() -> list:
    """Every shard's summary and call chunks (as `corpus_shard`), the same objects on every call. The shards no process
    builds yet build first, at most this worker's share of the cores at once (`child_process.share`), each in an
    interpreter of its own; then the others are read as they are built. The workers needing the corpus thus build it
    together, each shard once, a builder at a time per core."""
    with concurrent.futures.ThreadPoolExecutor(min(SHARDS, child_process.share())) as pool:
        found = list(pool.map(lambda shard: _corpus_entry(shard, wait=False), range(SHARDS)))
    return [_split_corpus_payloads(_corpus_entry(shard) if body is None else body) for shard, body in enumerate(found)]


def _loaded(payload):
    with _gc_paused():
        return pickle.loads(payload)


def _attribute_summary():
    """A fresh copy of the corpus' queries, failures, branches, rule-set arms and move coverage (each shard's merged),
    without its calls."""
    summaries = [summary for summary, _ in corpus()]    # built before the load's gc pause
    parts = [_loaded(summary) for summary in summaries]
    queries: dict = {}
    for part, *_ in parts:
        for query, expected in part.items():
            assert queries.setdefault(query, expected) == expected, query
    failed = [line for _, part, *_ in parts for line in part]
    arms = _merged_arms([arms for _, _, arms, *_ in parts])
    coverage = tuple(set().union(*(part[4][i] for part in parts)) for i in range(2))
    return queries, failed, arms, frozenset().union(*(rule_arms for *_, rule_arms, _ in parts)), coverage


def _calls_of(chunks):
    # a chunk's graphs are its own: only the `_TensorSource`s are shared across chunks
    sources: dict = {}
    for chunk in chunks:
        collecting = gc.isenabled()
        gc.disable()                # a chunk's objects are long-lived: a full pass over the rest of the heap per chunk
        try:                        # costs more than the load
            calls = _SourceUnpickler(io.BytesIO(chunk), sources).load()
        finally:
            if collecting:
                gc.enable()
        yield from calls


def _attribute_calls():
    """The corpus' calls ``(args, recorded reads)``, one chunk in memory at a time; every stream is a fresh copy."""
    return _calls_of([chunk for _, chunks in corpus() for chunk in chunks])


@cached.cache
def _attribute_corpus_evidence():
    scales, capped, channels = set(), False, set()
    states = {}
    for args, _ in _attribute_calls():
        op, assumptions = args[2], args[9]
        scales.add(assumptions.gradient_scale)
        capped |= bool(assumptions.update_ranks)
        if args[1] == "delta":
            channels.add(args[10])
        if op.kind == "linear":
            states.setdefault(id(op.output.source), set()).add("support_over" in op.attrs)
    return scales, capped, channels, {False, True} in states.values()


@READS
def test_attribute_discovery_query_paths_cover_corpus_assumptions():
    queries = _attribute_summary()[0]
    scales, capped, channels, _ = _attribute_corpus_evidence()
    assert all(shard is again for shard, again in zip(corpus(), corpus()))
    again = _attribute_summary()[0]
    assert again == queries and again is not queries
    assert scales >= {"init", "training"}
    assert capped
    assert channels == set(rules.Channel)


@READS
def test_attribute_corpus_preserves_mutated_query_owners():
    _, _, _, preserves_versions = _attribute_corpus_evidence()
    assert preserves_versions


def test_a_call_answers_what_expected_answer_does():
    """The witness search compares `_expected_answer`s, not `_call`s (`_encoding_witness`)."""
    impl = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}
    compared = errors = 0
    for factory in (GRAPHS["frontier_mix"], GRAPHS["frontier_grouped"], GRAPHS["frontier_shortconv"],
                    GRAPHS["frontier_depth_stack"], GRAPHS["mlp2_relu"], GRAPHS["structural"]):
        for op in factory().ops:
            for args in itertools.islice(_attribute_rule_args(impl, op), 0, None, 11):
                try:
                    _, answer = _call(*args)
                except rf.Piecewise:
                    continue
                assert answer == _expected_answer(*args)
                compared += 1
                errors += answer == ERROR
    assert compared > 500 and 0 < errors < compared


def _live_direction_calls():
    """Contexts making parameter and support counts observable in the direction that reads them."""
    g = Graph(uses=Mono.of(width=1))
    d, members = g.dim("d", width=1), g.dim("members", width=1)
    op = g.grouped(g.input("x", d, encoding="dense"), members, d, "w", zero_init=True).producer
    op.attrs.update(support_over=members, support=Mono(), positions=members.size)
    yield g, ({"forward": rules.forward}, "forward", op, [Mono()], [], None, rules.ParamScales(None, None, Mono()),
           Mono(), None, Assumptions(update_alignment="sign"), "shared")
    for graph in (growing_sink_softmax_graph(), asymmetric_grouped_graph()):
        for op in graph.ops:
            if op.param is not None:
                args = next(_attribute_rule_args({"param_activation": rules.param_activation}, op))
                yield graph, _mean_call(args)


def _mean_call(args):
    a = Assumptions(broadcast_means=((args[2].output.name, BroadcastMean(None)),))
    return *args[:9], a, *args[10:]


def _attribute_supplemental_calls():
    from tests.test_rulecheck import MODELLED_KINDS
    impl = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}
    factories = [*GRAPHS.values(), growing_mix_graph, depth_push_graph, routed_linear_graph,
                 asymmetric_grouped_graph]
    graphs = [factory() for factory in factories]
    candidates = [(graph, op) for graph in graphs for op in graph.ops if op.kind in MODELLED_KINDS]
    supplemental = [args for _, op in candidates for args in _attribute_rule_args(impl, op)]
    for graph, args in _live_direction_calls():
        candidates.append((graph, args[2]))
        supplemental.append(args)
    return candidates, tuple(supplemental)


def _attribute_reads(active_reads, *, trust_recorded_reads, paths=None, loads=None):
    """Every attribute read of every modelled rule call of the corpora, as (args, owner, attribute)."""
    from tests.test_rulecheck import MODELLED_KINDS

    def replay(batch):
        # Keep structural observations across the immutable traversal. End it before mutating witness fields.
        pending = []
        with term_memo.scope(), provenance.memoized({}):
            for args, recorded in batch:
                if args[2].kind not in MODELLED_KINDS:
                    continue
                actual = {owner: set(attrs) for owner, attrs in recorded.items()}
                try:
                    _replay_attribute_reads(args, actual, active_reads)
                except rf.Piecewise:
                    pass
                pending.extend(events(args, actual))
        return indexed(pending)

    seen = set()

    def events(args, actual):
        for owner, keys in actual.items():
            if loads is not None:
                request = owner, frozenset(k for k in keys if isinstance(k, operands.Lookup))
                if request[1] and request not in seen:
                    loads.record(owner, request[1])
                    seen.add(request)
            for key in keys:
                if loads is None or not isinstance(key, operands.Lookup):
                    yield args, owner, key

    def indexed(batch):
        seen.clear()  # only this immutable batch may reuse a storage projection
        if paths is not None:
            _index_sources(batch, paths)
        return batch

    if trust_recorded_reads:
        stream = iter(_attribute_calls())
        while chunk := list(itertools.islice(stream, CALLS_PER_CHUNK)):
            yield from indexed([event for args, recorded in chunk if args[2].kind in MODELLED_KINDS
                                for event in events(args, recorded)])
    else:
        # Only the small, private mutation corpora replay stored calls; the disk corpus trusts its read sets.
        yield from replay(_attribute_calls())
    candidates, supplemental = _attribute_supplemental_calls()
    graphs = {op: graph for graph, op in candidates}
    for _, group in itertools.groupby(supplemental, lambda args: graphs[args[2]]):
        yield from replay((args, {}) for args in group)


@contextlib.contextmanager
def _fixed_term_argument(owner, values):
    """Temporarily substitute one locally owned mapping, without invalidating the term under test."""
    from tensor_engine.attributes import Attributes
    saved = owner.attrs
    try:
        object.__setattr__(owner, "attrs", Attributes(values))
        yield
    finally:
        object.__setattr__(owner, "attrs", saved)


@contextlib.contextmanager
def _argument(owner, attrs, attr, value):
    """Rebind each variant against its own graph, even if the caller has warmed the original."""
    token = term_memo._current.set(None)
    try:
        with _fixed_term_argument(owner, {**attrs, attr: value}):
            yield
    finally:
        term_memo._current.reset(token)


def _coordinated_cases():
    """Graph fixtures for fields that must change with other ports or metadata. No invalid graph is a witness."""
    g = Graph()
    a, b = g.dim("a", width=2), g.dim("b", width=1)
    x = g.input("x", (a, b), encoding="dense")
    suffixes = tuple(g.norm(x, f"n{len(ds)}", gain=False, over=ds, kind="l2").producer
                     for ds in ((b,), (a, b)))
    directions = ("forward", "backward", "delta")
    for direction in directions:
        yield "over", direction, suffixes
    yield "over", "param_activation", tuple(
        g.norm(x, f"gain{len(ds)}", gain=True, over=ds, kind="l2").producer for ds in ((b,), (a, b)))

    g = Graph()
    x = g.input("x", g.dim("feature"), encoding="dense")
    scans = tuple(g.scan(x, fn, fn, 1).producer for fn in ("sum", "prod"))
    for direction in ("forward", "delta"):
        yield "fn", direction, scans

    g = Graph()
    heads, key, val = g.dim("heads"), g.dim("key", width=1), g.dim("value", width=1)
    q, k, v = (g.input(name, (heads, d), encoding="dense") for name, d in (("q", key), ("k", key), ("v", val)))
    gate = g.input("gate", heads, encoding="dense")
    write = g.delta_rule(q, k, v, None, gate, "write", erase=False).producer
    forget = g.delta_rule(q, k, v, gate, None, "forget", erase=False).producer
    # Explicitly absent granularity is the same absent argument on the wire and in transition.matches.
    # This lets the pure backward instruction read it on the crossed slot assignment too.
    write.attrs["per"] = None
    for direction in directions:
        yield "slots", direction, (write, forget)
    yield "per", "backward", tuple(delta_rule_variant(decay=x).tensors["scan"].producer
                                   for x in ("scalar", "channel"))
    routes = tuple(route_graph(every=x).tensors["routed"].producer for x in (False, True))
    for direction in directions:
        yield "top", direction, routes
    yield "selects_all", "delta", routes


def _coordinated_witnesses(active_reads, only, records):
    """Witness input data, not answers. Recheck both genuine bindings and the one-field effect on replay."""
    for attr, fn, ops in _coordinated_cases():
        if only is not None and attr != only[1]:
            continue
        args = []
        values = []
        for op in ops:
            call = next(_attribute_rule_args({fn: getattr(rules, fn)}, op))
            if fn == "param_activation":
                call = _mean_call(call)
            if fn == "delta":
                # Exercise every actual port, including ranking or logits appended by rules.operands.
                ports = rules.operands(op)
                xs = [Mono.of(width=i + 1) for i, _ in enumerate(ports)]
                changes = [-x for x in xs]
                call = (*call[:3], xs, changes, *call[5:8], xs[0],
                        Assumptions(activation_alignment="independent"), *call[10:])
            probes = [call]
            if fn == "delta":  # a private member change separates from the shared one at initialisation
                probes.append((*call[:9], replace(call[9], gradient_scale="init"), "local"))
            for probe in probes:
                reads = {}
                _, answer = _call_with_attribute_reads(probe, reads, active_reads)
                assert answer != ERROR and attr in reads.get(op, ()), (attr, fn)
                records.extend((probe, owner, key) for owner, keys in reads.items() for key in keys)
            args.append(call)
            values.append(op.attrs[attr])
        encoded = [rf.mono(v.size) if isinstance(v, Reduction) else rf.mono(v) if isinstance(v, Mono)
                   else "|".join(map(rf.token, v)) if isinstance(v, tuple)
                   else str(int(v)) if isinstance(v, bool) else v for v in values]
        assert encoded[0] != encoded[1]
        first, _ = ops
        yield args[0], first, first.attrs.copy(), attr, values, attr, encoded, args


# the protocol field an upstream op's attribute reaches: the stream an op's input is a view of, or the sums its
# producer fixes (a Sinkhorn projection's rows and eps)
UPSTREAM_FIELDS = {"depth": "stack_depth", "copy_axis": "fixed_sums", "rows": "fixed_sums", "eps": "fixed_sums"}


def _encoding_witness(key, args, owner, values, fields, charts):
    """A witness that ``key``'s attribute changes the answer of the call ``args`` (``owner``'s attribute set to each of
    a pair of values), or None where this context has none."""
    _, attr = key
    op = args[2]
    chart = rf._chart_fields(primitives.of(op).rule_set)
    if chart and owner is op:
        donors = [donor.attrs[attr] for donor in charts().ops if attr in donor.attrs
                  and rf._chart_fields(primitives.of(donor).rule_set) == chart
                  and tuple(x.dims for x in donor.inputs) == tuple(x.dims for x in op.inputs)]
        for pair in itertools.combinations(donors, 2):
            witness = _probe_attribute(key, args, owner, values, fields, pair, chart)
            if witness and witness[-2][0] != witness[-2][1]:
                return witness
    ordinary = _probe_attribute(key, args, owner, values, fields)
    if ordinary is not None or attr != "fn":
        return ordinary
    # Offer the registry's contrasting slopes to every function field. Binding and the two
    # successful answer evaluations select a witness, never the owner's stored function name.
    slopes = tuple(next(fn for fn, leaf in STEP_LEAVES.items() if leaf.slope == slope) for slope in (0, 1))
    return _probe_attribute(key, args, owner, {**values, attr: slopes}, fields)


@functools.cache
def _refusal_guards(rs, fn):
    """The monomial fields which decide explicit RuleLang refusals in this declaration."""
    result, parents = {}, Counter()
    pending = list(dict(rs.roots())[fn])
    seen = set()
    for node in pending:
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, rulelang.If) and isinstance(node.then, rulelang.Fail):
            for value in walk(node.cond):
                if isinstance(value, rulelang.Attr):
                    result.setdefault(value.name, set()).add(node.then)
        children = list(rulelang.children(node))
        parents.update(child for child in children if isinstance(child, rulelang.Fail))
        pending.extend(children)
    return {name: {node for node in guards if parents[node] == 1} for name, guards in result.items()}


def _fails_by_rule(args, attr):
    """Distinguish a declared Fail arm from all other errors (including a failed binding)."""
    fn, op = args[1:3]
    rs = primitives.of(op).rule_set
    if rulelang_lean.dispatch()[fn].get(op.kind) is not rs:
        return False
    guards = _refusal_guards(rs, fn).get(attr)
    if not guards:
        return False
    fired, escaped = [], []
    real = semantics._EVALUATORS[rulelang.Fail]

    def observe(node, env):
        try:
            return real(node, env)
        except solve.DerivationError as error:
            if node in guards and env.op is op and env.rule_set is rs and env.direction == fn:
                fired.append(error)
            raise

    def boundary(*values):
        try:
            return args[0][fn](*values)
        except solve.DerivationError as error:
            escaped.append(error)
            raise

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(semantics._EVALUATORS, rulelang.Fail, observe)
        return (_expected_answer({fn: boundary}, *args[1:]) == ERROR and len(escaped) == 1
                and any(escaped[0] is error for error in fired))


def _probe_attribute(key, args, owner, values, fields, pair=None, chart=(), *, guard=False):
    _, attr = key
    op, a = args[2], args[9]
    graph = Graph()
    saved = owner.attrs.copy()
    try:
        if guard:
            pair = (Mono.of(depth=-1), Mono.of(depth=1))
        elif chart:
            assert pair is not None
        elif attr == "support_over":
            if owner.param is None or not owner.param.out_dims:
                return None
            pair = (None, owner.param.out_dims[0])
            owner.attrs["support"] = Mono()
        elif attr == "copy_axis" and attr not in owner.attrs:
            return None                     # read as absent: witnessed where an op has one
        elif attr == "copy_axis" or owner is not op and isinstance(owner.attrs.get(attr), Dim):
            # a dim read by name too (`FixedSums`, `Deviation`; an input's producer's): the owner's own, another
            pair = (owner.attrs[attr], graph.dim(f"encoding_b_{len(graph.dims)}", width=3))
        elif attr == "slots":               # the op's own names, the last two swapped
            slots = tuple(owner.attrs["slots"])
            pair = (slots, slots[:-2] + slots[:-3:-1])
        elif attr in {"over", "kernel", "block", "rows", "targets"}:
            pair = (graph.dim(f"encoding_a_{len(graph.dims)}", width=1),
                    graph.dim(f"encoding_b_{len(graph.dims)}", width=3))
        else:
            pair = values.get(attr, (Mono(), Mono.of(width=1)))
        if attr in {"over", "targets"}:          # mutated in the representation the op stores (a dim, or dims)
            pair = tuple(Reduction((value,)) if isinstance(saved.get(attr), Reduction) else
                         (value,) if isinstance(saved.get(attr), tuple) else value for value in pair)
        attrs = owner.attrs.copy()
        try:
            answers = []
            for value in pair:
                with _argument(owner, attrs, attr, value):
                    answer = _expected_answer(*args)
                    if answer == ERROR and not (guard and _fails_by_rule(args, attr)):
                        return None
                    answers.append(answer)
            if answers[0] == answers[1] or guard != (ERROR in answers):
                return None
            for value in pair:
                with _argument(owner, attrs, attr, value):
                    _call(*args)
        except (rf.Piecewise, FeaturePlacementError):
            return None
        # another owner's attribute has only the fields of `UPSTREAM_FIELDS` (None: none, which fails the check)
        field = (chart or fields.get(attr, attr)) if owner is op else UPSTREAM_FIELDS.get(attr)
        encoded = []
        for value in pair:
            if field in ("fixed_sums", "read_share"):         # fields the encoder computes from the attribute
                owner.attrs[attr] = value
                encoded.append(rf.op_fields(op, a)[field])
            elif isinstance(field, tuple):      # the attribute's own field, and those the encoder derives from it
                owner.attrs[attr] = value
                found = rf.op_fields(op, a)
                encoded.append(tuple(rf.opt(None if value is None else value.size) if name == attr else found[name]
                                     for name in field))
            elif attr in {"over", "kernel", "block", "rows", "support_over", "targets", "copy_axis"}:
                if isinstance(value, tuple):
                    size = total_size(value)
                else:
                    size = value.size if value is not None else None
                encoded.append(rf.opt(size))
            elif attr == "transform":
                encoded.append(str(int(inserts_constant(value))))
            elif attr == "constant_gain":
                encoded.append(str(int(value == 0)))
            elif isinstance(value, bool):
                encoded.append(str(int(value)))
            elif isinstance(value, Mono):
                encoded.append(rf.mono(value))
            elif isinstance(value, tuple):
                encoded.append("|".join(value))
            else:
                encoded.append(value)
        return args, owner, {**attrs, attr: pair[-1]}, attr, pair, field, encoded, None
    finally:
        owner.attrs.clear()
        owner.attrs.update(saved)


def _reading_shape(node):
    """``node`` up to the names of the claims it reads: a claim stands for the data its exponent reading uses."""
    if isinstance(node, rulelang.Claim):
        c = getattr(claims, node.name)
        data = (c.terms, c.constants, c.counts, c.terms_kind, c.power, c.term_constants)
        return "Claim", data, node.present, _reading_shape(node.args)
    if isinstance(node, (rulelang.Expr, rulelang.Cond, Str)):
        return type(node).__name__, *(_reading_shape(value) for value in vars(node).values())
    if isinstance(node, tuple):
        return tuple(_reading_shape(value) for value in node)
    return node


@functools.cache
def _equal_reading_flags(kind: str) -> frozenset[str]:
    """The flags ``kind``'s rules (all of them: the dispatch holds its rule set) read only in `If`s whose arms have one
    `_reading_shape`; the Lean rules are generated from these (`Rules/Gen.lean`, staleness-tested)."""
    rs = primitives.PRIMITIVES[kind].rule_set
    if any(rulelang_lean.dispatch()[d].get(kind) is not rs for d, roots in rs.roots() if roots):
        return frozenset()
    nodes = [n for _, roots in rs.roots() for root in roots for n in walk(root)]
    read = Counter(n.name for n in nodes if isinstance(n, rulelang.Flag))
    covered = Counter(f.name for n in nodes if isinstance(n, rulelang.If)
                      and _reading_shape(n.then) == _reading_shape(n.orelse)
                      for f in walk(n.cond) if isinstance(f, rulelang.Flag))
    return frozenset(flag for flag, count in read.items() if covered[flag] == count)


def _uniform_selectors(rs, direction):
    """String cases selecting exactly the same exponent program. Claim.exponent uses only terms (_evaluate)."""
    @functools.cache
    def reading(node):
        if isinstance(node, rulelang.If) and isinstance(node.cond, rulelang.Flag):
            a, b = reading(node.then), reading(node.orelse)
            return a if a == b else None
        if (isinstance(node, rulelang.Claim) and not node.present
                and all(isinstance(v, rulelang.Var) for _, v in node.args)):
            return getattr(claims, node.name).terms, _reading_shape(node.args)
        return None

    pending = list(dict(rs.roots()).get(direction, ()))
    seen, matched = set(), set()
    for node in pending:
        if id(node) not in seen:
            seen.add(id(node))
            if isinstance(node, rulelang.Case) and isinstance(node.s, Str):
                readings = [reading(expr) for _, expr in node.cases]
                if readings and readings[0] is not None and all(r == readings[0] for r in readings):
                    matched.add(node)
            pending.extend(rulelang.children(node))
    return matched


def _equal_reading_exemption(key, args, owner, values, field, observe) -> bool:
    """The actual selector or a flag of equal readings must still change its encoded field."""
    kind, attr = key
    op, a = args[2], args[9]
    pair = values.get(attr)      # a flag's attribute has a declared pair of values
    if owner is not op or pair is None:
        return False
    saved = op.attrs.copy()
    encoded = []
    for value in pair:
        with _argument(op, saved, attr, value):
            encoded.append(rf.op_fields(op, a))
            expected = str(int(value)) if isinstance(value, bool) else rf.token(value)
            if encoded[-1].get(field) != expected:
                return False
    changed = {field for field in encoded[0].keys() | encoded[1].keys()
               if encoded[0].get(field) != encoded[1].get(field)}
    if changed != {field}:
        return False
    for value in pair:
        with _argument(op, saved, attr, value):
            assert observe(args) != ERROR, key
    return True


@dataclass(frozen=True)
class _PrivateSource:
    """A competing route cannot spend any other (consumer, owner) pair's evidence."""
    consumer: Op
    owner: Op

    def __repr__(self):
        return f"fork({self.consumer.output.name}, {self.owner.output.name})"


def _source_key(op, owner, key, paths=None, origins=None):
    """Only share an obligation where its shortest input path is proved without a fork."""
    if op is owner:
        return key
    if paths is None:
        paths = {}
        _index_sources([((None, None, op), owner, None)], paths)
    path = paths[op, owner]
    if path is None:
        original = origins if origins is not None else {}
        path = _PrivateSource(original.get(op, op), original.get(owner, owner))
    return (*key, path)


def _build_attribute_encoding_witnesses(*, trust_recorded_reads=False, only=None, loads=None):
    """One witness per (source, direction), restricted to ``only`` in focused mutation tests.

    Keep just the first witness per obligation as the calls stream through one chunk at a time.
    """
    obligations, guards = set(), set()
    if loads is None:
        loads = operands.Loads()
    values = {
        "per": ("coordinate", "example"), "normalized": (False, True), "normalize": (False, True),
        "member_values": (False, True), "private_input": (False, True), "selects_all": (False, True),
        "coherent_members": (False, True),
        "fn": ("identity", "sigmoid"), "norm_kind": ("rms", "l2"), "constant_gain": (1.0, 0.0),
        "batched": (False, True), "transpose": (False, True), "erase": (False, True),
        "transform": (("pad", (1, 1), 0), ("pad", (1, 1), 0.25)),      # no constant / a nonzero constant written
        "eps": (0.0, 1e-3),                 # a Sinkhorn projection's column sums: fixed / not
        "slice": (False, True),
    }
    # copy_axis is witnessed through its size; its name is read through the deviation and the deviation axis, which
    # the direct queries (`_hyper_residual_queries`) and the sweep carry (`test_copy_axis_name_is_encoded`)
    # a route is carried by its own size and by how it meets the parameter (`_op_fields`; Lean reads all three)
    fields = {"support_over": ("support_over", "routed_group", "routed_output"), "over": "over",
              "transform": "inserts_constant", "constant_gain": "zero_gain", "copy_axis": "copy_axis_size",
              "uses": "read_share", "use_batch": "read_share"}
    witnesses, directional = {}, {}
    records, paths, extra_reads, origins = [], {}, [], {}
    selectors, raw = set(), set()

    def observe(args):
        reads = {}
        _, answer = _call_with_attribute_reads(args, reads, active_reads)
        # A dependency may be live only in this variant. Copy the call and its owners together
        # before leaving _argument; restoring the graph must not change any queued obligation.
        memo = {}
        snapshot, observed = copy.deepcopy((args, reads), memo)
        # Counterfactuals change one mapping, never the ports. Retain the identity of
        # the graph each copied observation belongs to, including for non-transferable forks.
        for source in (args[2], *reads):
            origins[memo[id(source)]] = origins.get(source, source)
        extra_reads.extend((snapshot, owner, key) for owner, keys in observed.items() for key in keys)
        return answer

    def variants():
        # Process to closure. Each new pair/exemption adds its variants just once, including incidental reads.
        while extra_reads:
            batch = extra_reads.copy()
            extra_reads.clear()
            _index_sources(batch, paths)
            yield from batch

    def observe_pair(witness):
        args, owner, attrs, attr, pair, *_ = witness
        for value in pair:
            with _argument(owner, attrs, attr, value):
                assert observe(args) != ERROR or _fails_by_rule(args, attr)

    charts = functools.cache(chart_graph)
    active_reads = [None]

    def instruction(args):
        # No graph binding on a crossed instruction. Its reads still need real graph witnesses.
        observed = {}
        impl, fn, op, *_ = args
        with term_memo.scope(), provenance.memoized({}):
            result = _expected_answer(_instrumented(impl, fn, observed, active_reads), *args[1:])
        for owner, keys in observed.items():
            for attr in keys:
                if isinstance(attr, _SelectorRead):
                    attr = attr.key
                assert attr is not None, "unwitnessed whole attribute mapping on instruction"
                key = op.kind, attr
                if only is None or only == key:
                    obligation = _source_key(op, owner, key), fn
                    obligations.add(obligation)
                    raw.add(obligation)
        if active_reads[1]:
            raise projections.CoverageError(("instruction bypass", active_reads[1][0]))
        return result

    with _attribute_accesses(active_reads):
        for pair in _coordinated_witnesses(active_reads, only, records):
            args, owner, _, attr, *_ = pair
            key = (owner.kind, attr)
            if only is None or only == key:
                list(_attribute_witness_calls({key: pair}, instruction))
                witnesses[key, args[1]] = pair
        slot_op = delta_rule_variant().tensors["scan"].producer
        call = next(_attribute_rule_args({"backward": rules.backward}, slot_op))
        _slot_permutation_queries(slot_op, call, instruction)
        _index_sources(records, paths)
        corpus = _attribute_reads(active_reads, trust_recorded_reads=trust_recorded_reads, paths=paths, loads=loads)
        for args, owner, read in itertools.chain(records, corpus, variants()):
            if isinstance(read, operands.Lookup):
                loads.record(owner, (read,))
                continue
            guard = isinstance(read, _BindingRead)
            selector = isinstance(read, _SelectorRead)
            attr = read.key if guard or selector else read
            key = (args[2].kind, attr)
            if only is not None and key != only:
                continue
            assert attr is not None, f"unwitnessed whole attribute mapping on {args[2]}"
            source = _source_key(args[2], owner, key, paths, origins)
            if guard:
                guards.add(source)
                continue
            obligation = (source, args[1])
            obligations.add(obligation)
            if not selector:
                raw.add(obligation)
            if owner is not args[2] and attr not in UPSTREAM_FIELDS:
                continue  # unencodable: leave this obligation in missing
            if obligation not in witnesses:
                witness = _encoding_witness(key, args, owner, values, fields, charts)
                if witness:
                    observe_pair(witness)
                    witnesses[obligation] = witness
                elif (selector and obligation not in selectors
                      and _equal_reading_exemption(key, args, owner, values, read.field, observe)):
                    selectors.add(obligation)
                elif (owner is args[2] and obligation not in directional
                      and attr in _refusal_guards(primitives.of(owner).rule_set, args[1])):
                    if extra := _probe_attribute(key, args, owner, values, fields, guard=True):
                        observe_pair(extra)
                        directional[obligation] = extra
    # Never replace the positive source witness by a refusal. A refusal can only be additional evidence
    # in a different direction, where an explicitly guarded RuleLang Fail is an observable answer.
    positive = {key for key, _ in witnesses}
    for obligation, extra in directional.items():
        if obligation[0] in positive:
            witnesses.setdefault(obligation, extra)
    missing = obligations - witnesses.keys() - (selectors - raw)
    missing.update((source, "domain") for source in guards - positive)
    assert not missing, f"No differing Python answers for attributes: {sorted(missing, key=repr)}"
    result = {}
    for (source, fn), witness in witnesses.items():
        result[source if source not in result else (*source, fn)] = witness
    return result


def _build_witness_payload() -> bytes:
    loads = operands.Loads()
    witnesses = _build_attribute_encoding_witnesses(trust_recorded_reads=True, loads=loads)
    return pickle.dumps((witnesses, loads.queries))


_attribute_witness_payload = disk_cache.entry("witnesses", f"{__name__}:_build_witness_payload")


def prebuild() -> None:
    """The corpus is shared. Only its two witness consumers request the secondary cache."""
    corpus()


def _attribute_encoding_witnesses():
    return _loaded(_attribute_witness_payload())[0]


def _attribute_witness_calls(witnesses, instruction=None):
    for key, (args, owner, attrs, attr, pair, field, encoded, variants) in witnesses.items():
        calls = []
        for i, value in enumerate(pair):
            if variants:
                calls.append(_call(*variants[i]))
            else:
                with _argument(owner, attrs, attr, value):
                    calls.append(_call(*args))
                    if calls[-1][1] == ERROR:
                        assert _fails_by_rule(args, attr), key
        assert calls[0][0] != calls[1][0], key
        for (query, answer), value in zip(calls, encoded):
            if variants:
                assert answer != ERROR, key
            sent = dict(token.split("=", 1) for token in query.split()[1:])
            assert (tuple(map(sent.get, field)) if isinstance(field, tuple) else sent.get(field)) == value, key
        assert calls[0][1] != calls[1][1], key
        yield key, calls
        if variants:
            # Coordinated graph changes alone do not prove use of this field. Cross it alone in each
            # direction at the instruction boundary, with the original ports and every other field fixed.
            for i, (_, fn, op, *rest) in enumerate(variants):
                query, answer = calls[i]
                crossed = replace(op, attrs={**op.attrs, attr: pair[1-i]})
                run = functools.partial(getattr(semantics, fn), primitives.of(op)._rules(op))
                args = ({fn: run}, fn, crossed, *rest)
                expected = instruction(args) if instruction else _expected_answer(*args)
                assert expected not in (ERROR, answer), key
                wire = " ".join(f"{field}={encoded[1-i]}" if part.partition("=")[0] == field else part
                                for part in query.split())
                yield (*key, "instruction", i), [calls[i], (wire, expected)]


def _assert_attribute_encoding(witnesses):
    list(_attribute_witness_calls(witnesses))


def _slot_permutation_queries(op, args, instruction=None):
    # Reordering a recurrence is not a legal graph edit. Keep the original argument-order probe separately.
    bound = primitives.of(op)._rules(op)
    run = functools.partial(semantics.backward, bound)
    queries = {}
    slots = op.attrs["slots"]
    for names in (slots, slots[:-2] + slots[:-3:-1]):
        argument = replace(op, attrs={**op.attrs, "slots": names})
        probe = ({"backward": run}, "backward", argument, *args[3:])
        q, answer = _call(*probe)
        if instruction:
            assert instruction(probe) == answer
        assert answer != ERROR and f" slots={'|'.join(names)} " in q
        assert answer not in queries.values()
        queries[q] = answer
    return queries


@requires_lean
def test_lean_consumes_the_slot_permutation():
    op = delta_rule_variant().tensors["scan"].producer
    args = next(_attribute_rule_args({"backward": rules.backward}, op))
    assert not _mismatches(_slot_permutation_queries(op, args))


def test_slots_attribute_witness_encoding(monkeypatch):
    module = importlib.import_module(__name__)
    graph = delta_rule_variant()
    op = next(op for op in graph.ops if op.kind == "delta_rule")
    impl = {"backward": rules.backward}
    args = next(_attribute_rule_args(impl, op))
    monkeypatch.setattr(module, "_attribute_calls", lambda: iter(((args, {}),)))
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: ([], ()))
    witnesses = _build_attribute_encoding_witnesses()
    key = ("delta_rule", "slots")
    witness = witnesses[key]
    assert witness[-2] == ["q|k|v|beta", "q|k|v|decay"]
    _slot_permutation_queries(op, args)
    _assert_attribute_encoding({key: witness})
    real = rf.op_fields

    def discard(op, a):
        fields = real(op, a)
        fields["slots"] = "q|k|v|beta|decay"
        return fields

    from tensor_engine import attributes
    with monkeypatch.context() as patch:
        patch.setattr(attributes, "read", lambda *_: None)
        with pytest.raises(AssertionError, match="untracked term dependency"):
            _build_attribute_encoding_witnesses(only=key)

    def broken_encoder(*args):
        raise ValueError("unrelated encoder failure")

    with monkeypatch.context() as patch:
        from tensor_engine.defn import rules as terms
        bind = terms.instantiate

        def reject_both(owner, *arguments, **kwargs):
            if len(owner.inputs) == 4:
                raise solve.DerivationError("unrelated binding rejection")
            return bind(owner, *arguments, **kwargs)

        patch.setattr(terms, "instantiate", reject_both)
        with pytest.raises(solve.DerivationError, match="unrelated binding rejection"):
            _build_attribute_encoding_witnesses(only=key)

    with monkeypatch.context() as patch:
        patch.setattr(term_memo, "term_for", broken_encoder)
        with pytest.raises(ValueError, match="unrelated encoder failure"):
            _build_attribute_encoding_witnesses(only=key)

    with monkeypatch.context() as patch:
        patch.setattr(rf, "op_fields", broken_encoder)
        with pytest.raises(ValueError, match="unrelated encoder failure"):
            _build_attribute_encoding_witnesses(only=key)

    monkeypatch.setattr(rf, "op_fields", discard)
    with pytest.raises(AssertionError, match="slots"):
        _assert_attribute_encoding({key: witness})


@pytest.mark.parametrize("mutation", (None, "different_terms", "unencoded"))
def test_equal_reading_choices_are_exempt_only_when_checked(monkeypatch, mutation):
    """A selection's flag chooses between claims of identical readings, so ``slice`` is owed no differing answer. Not
    exempted: a choice between claims whose terms differ (a duplicated term: the backward's max, so its answers,
    unchanged), or a flag the encoder drops."""
    module = importlib.import_module(__name__)
    op = next(op for op in selections_graph().ops if op.output.name == "repeated")
    calls = []
    for args in _attribute_rule_args({"forward": rules.forward, "backward": rules.backward}, op):
        reads = {}
        _instrument_attribute_call(args, reads)
        calls.append((args, reads))
    monkeypatch.setattr(module, "_attribute_calls", lambda: iter(calls))
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: ([], ()))
    if mutation == "different_terms":
        scatter = claims.SELECT_BACKWARD_SCATTER
        monkeypatch.setattr(claims, "SELECT_BACKWARD_SCATTER",
                            replace(scatter, terms=scatter.terms * 2, counts=(), terms_kind="alternatives"))
    if mutation == "unencoded":
        real = rf.op_fields
        monkeypatch.setattr(rf, "op_fields", lambda op, a, enc=None: {**real(op, a, enc), "selects_entries": "0"})
    _equal_reading_flags.cache_clear()
    try:
        if mutation is None:
            assert ("reshape", "slice") not in _build_attribute_encoding_witnesses()
        else:
            with pytest.raises(AssertionError, match=r"\('reshape', 'slice'\)"):
                _build_attribute_encoding_witnesses()
    finally:
        _equal_reading_flags.cache_clear()


@pytest.mark.parametrize("dependency", ("upstream", "current", "other"))
def test_every_attribute_read_is_owed_a_witness(monkeypatch, dependency):
    """A rule's read of an upstream op's attribute (the decay gate's ``fn``) is owed a witness like the op's own, and so
    is another attribute of that owner: a read that changes no answer fails the witness search; the op's own ``fn``
    read that changes the answer is witnessed."""
    module = importlib.import_module(__name__)
    graph = delta_rule_variant(gap=True)
    op = next(op for op in graph.ops if op.kind == "delta_rule")
    gate = op.inputs[op.attrs["slots"].index("decay")].producer
    assert gate.kind == "act" and gate.attrs["fn"] == "bounded_decay"
    real = rules.forward

    def forward(op, xs, p, ctx):
        terms = real(op, xs, p, ctx)
        if dependency == "upstream":
            gate.attrs.get("fn")
        if dependency == "current":
            terms = [term + (Mono() if op.attrs.get("fn", "identity") == "identity"
                             else Mono.of(width=1)) for term in terms]
        if dependency == "other":
            gate.attrs.get("unencoded_diagnostic", Mono())
        return terms

    args = next(_attribute_rule_args({"forward": forward}, op))
    reads = {}
    _instrument_attribute_call(args, reads)
    assert ("fn" in reads.get(gate, ())) == (dependency == "upstream")
    monkeypatch.setattr(module, "_attribute_calls", lambda: iter(((args, reads),)))
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: ([], ()))
    if dependency != "current":       # the read changes no answer, so no witness exists for it
        with pytest.raises(AssertionError, match="fn" if dependency == "upstream" else "unencoded_diagnostic"):
            _build_attribute_encoding_witnesses()
        return
    witnesses = _build_attribute_encoding_witnesses()
    assert witnesses[("delta_rule", "fn")][1] is op
    _assert_attribute_encoding(witnesses)


def _use_attribute_call(monkeypatch, args, *, reads=None, supplemental=((), ())):
    """Feed the witness search the test's private calls."""
    module = importlib.import_module(__name__)
    record = (args, {} if reads is None else reads)
    monkeypatch.setattr(module, "_attribute_calls", lambda: iter((record,)))
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: supplemental)


def _focused_linear_args(scales, assumptions=Assumptions()):
    """A dense linear forward call with unequal, growing fans."""
    # The corpus path remains covered by test_every_attribute_read_is_owed_a_witness.
    graph = Graph()
    inp, out = graph.dim("in", width=4), graph.dim("out", width=2)
    op = graph.linear(graph.input("x", inp, encoding="dense"), out, "W", zero_init=scales.sigma is None).producer
    return ({"forward": rules.forward}, "forward", op, [Mono()], (), Mono(), scales, Mono(), None, assumptions, "shared")


@READS
def test_a_mutated_corpus_stream_leaves_later_streams_untouched():
    stream = _attribute_calls()
    args, reads = next(stream)
    reads.setdefault(args[2], set()).add("cache_probe")
    del stream, args, reads                                 # one chunk alive at a time
    reopened = itertools.islice(_attribute_calls(), 2 * CALLS_PER_CHUNK)
    assert all("cache_probe" not in attrs for _, owner_reads in reopened for attrs in owner_reads.values())


def test_other_owner_helper_attribute_read_fails_encoding_coverage(monkeypatch):
    op = next(op for op in random_query_depth_read_graph().ops if op.kind == "depth_read")
    args = next(_attribute_rule_args({"forward": rules.forward}, op))
    _use_attribute_call(monkeypatch, args)
    real = vocabulary.VARS["output_size"]

    def output_size(env):       # a vocabulary reader of another owner's attribute that the exporter does not encode
        if env.op.kind != "depth_read":
            return real(env)
        return real(env) + stack_start(env.op.inputs[0]).attrs.get("helper_stack_depth", Mono())

    monkeypatch.setitem(vocabulary.VARS, "output_size", output_size)
    key = _source_key(op, stack_start(op.inputs[0]), ("depth_read", "helper_stack_depth"))
    with pytest.raises(AssertionError, match="helper_stack_depth"):
        _build_attribute_encoding_witnesses(only=key[:2])
    # Even though discovery now fails earlier, retain the independent differing-answer and discard checks.
    witness = _probe_attribute(key[:2], args, stack_start(op.inputs[0]), {}, {})
    assert witness is not None
    witnesses = {key: witness}
    args, owner, *_ = witnesses[key]
    assert owner is stack_start(args[2].inputs[0])
    assert owner is not args[2]
    with pytest.raises(AssertionError, match="helper_stack_depth"):
        _assert_attribute_encoding({key: witnesses[key]})


def test_attribute_discovery_tracks_graph_and_other_owner_snapshots(monkeypatch):
    module = importlib.import_module(__name__)
    graph = attnres_graph()
    op = next(op for op in graph.ops if op.kind == "depth_read")
    owner = stack_start(op.inputs[0])
    graph.attrs = {"graph_probe": Mono()}
    op.attrs["graph_owner"] = graph

    def forward(op, *args):
        return op.attrs["graph_owner"].attrs.get("graph_probe") + stack_start(op.inputs[0]).attrs.get("owner_probe", Mono())

    args = next(args for args in _attribute_rule_args({"forward": forward}, op))
    reads = {}
    original = owner.attrs
    _instrument_attribute_call(args, reads)
    assert reads[graph] == {"graph_probe"}
    assert reads[owner] == {"owner_probe"}
    assert owner.attrs is original
    assert graph.attrs == {"graph_probe": Mono()}

    def collect_probe():
        queries = {}
        for value in (Mono(), Mono.of(width=1)):
            owner.attrs["owner_probe"] = value
            query, answer = module._call(*args)
            queries[query] = answer
        return queries, []

    monkeypatch.setattr(module, "collect", collect_probe)
    calls = _build_attribute_corpus()[3]
    assert len(calls) == 2
    states = []
    for recorded_args, recorded_reads in calls:
        recorded_owner = stack_start(recorded_args[2].inputs[0])
        recorded_graph = recorded_args[2].attrs["graph_owner"]
        assert recorded_reads[recorded_graph] == {"graph_probe"}
        assert recorded_graph is not graph
        assert recorded_owner in recorded_reads
        states.append(recorded_owner.attrs["owner_probe"])
        replayed = {}
        _instrument_attribute_call(recorded_args, replayed)
        assert recorded_owner in replayed
        assert replayed[recorded_graph] == {"graph_probe"}
    assert states == [Mono(), Mono.of(width=1)]


def test_attribute_snapshots_reuse_owners_across_read_sets(monkeypatch):
    module = importlib.import_module(__name__)
    graph = attnres_graph()
    op = next(op for op in graph.ops if op.kind == "depth_stack")

    def unread(op, *args):
        return Mono()

    def read(op, *args):
        return op.attrs.get("probe", Mono())

    args = next(_attribute_rule_args({"forward": unread}, op))

    def collect_probe():
        module._call(*args)
        module._call({"forward": read}, *args[1:])
        return {}, []

    monkeypatch.setattr(module, "collect", collect_probe)
    calls = _build_attribute_corpus()[3]
    assert len(calls) == 1
    recorded_args, reads = calls[0]
    assert reads[recorded_args[2]] == {"probe"}


class _StructurePickler(_SourcePickler):
    """Pickles each exponent value (Mono, Envelope, Var, Affine) inside ``root`` on its own: its `lru_cache`d
    constructors share one object between equal values in a warm process only, and a pickle's memo would encode that."""

    def __init__(self, file, root):
        super().__init__(file, {})
        self.root = root

    def persistent_id(self, obj):
        if obj is not self.root and type(obj) in (Mono, Envelope, Var, Affine):
            return _structure(obj)
        return super().persistent_id(obj)


def _structure(value) -> bytes:
    """``value`` pickled with its `_TensorSource`s numbered: equal for structurally equal copies."""
    out = io.BytesIO()
    _StructurePickler(out, value).dump(value)
    return out.getvalue()


def test_shared_copies_share_a_graph_until_a_copied_object_changes():
    """`_SharedCopies` copies an op's upstream once for every op of it, each copy equal to a fresh deep copy; a change
    to any object copied so far (an op's ``attrs`` in place, a container inside them, another field, a tensor's)
    starts fresh copies."""
    graph = attnres_graph()
    norm = next(op for op in graph.ops if op.output.name == "ln_attn0")
    linear = next(op for op in graph.ops if op.output.name == "W_q0")
    norm.attrs["probe_list"] = []
    copies = _SharedCopies()
    copied = copies(linear)
    upstream = copies(norm)
    assert upstream is copied.inputs[0].producer and upstream is not norm
    assert _structure(upstream) == _structure(copy.deepcopy(norm))
    assert _structure(copied) == _structure(copy.deepcopy(linear))
    for change in (lambda: norm.attrs.update(probe=Mono()), lambda: norm.attrs["probe_list"].append(Mono()),
                   lambda: setattr(norm, "own_pairs", "probe"), lambda: setattr(norm.inputs[0], "layout", ("probe",))):
        change()
        again = copies(linear)
        assert again is not copied and again.inputs[0].producer is not upstream
        assert _structure(again) == _structure(copy.deepcopy(linear))
        copied, upstream = again, again.inputs[0].producer
    assert upstream.attrs["probe"] == Mono() and upstream.attrs["probe_list"] == [Mono()]
    assert upstream.own_pairs == "probe"
    assert upstream.inputs[0].layout == ("probe",)


def test_corpus_with_shared_copies_equals_the_corpus_with_a_fresh_deepcopy_per_version(monkeypatch):
    """The corpus of a few small units of `collect` built with `_SharedCopies` equals the one built with a fresh
    ``copy.deepcopy`` per recorded version: queries, arms and each call's structure (read owners with their attrs)."""
    module = importlib.import_module(__name__)
    restarts, reused = [], []

    class Counted(_SharedCopies):
        """Counts its restarts (a copied object changed) and the calls that shared copies kept without restarting."""
        def __init__(self):
            restarts.append(hasattr(self, "memo"))
            super().__init__()

        def __call__(self, value):
            before, warm = self.copied, bool(self.copied)       # a restart binds a new list
            out = super().__call__(value)
            reused.append(warm and self.copied is before)
            return out

    # a unit whose ops share an upstream (frontier_mix) and one that changes copied attrs between calls (routed_linear)
    units = ["frontier_mix", "frontier_depth_read", "frontier_grouped_routed", "routed_linear"]
    monkeypatch.setattr(module, "_SharedCopies", Counted)
    shared = _build_attribute_corpus(units)
    assert any(restarts) and any(reused), (restarts, reused)        # both paths of `_SharedCopies` are exercised
    monkeypatch.setattr(module, "_SharedCopies", lambda: copy.deepcopy)
    fresh = _build_attribute_corpus(units)
    assert shared[:3] == fresh[:3] and shared[4] == fresh[4] and shared[0] and shared[3]

    def per_call(calls):
        """Each call's arguments and read owners pickled one by one (the sharing between them is the copies' own)."""
        return sorted((tuple(map(_structure, args)),
                       sorted((_structure(owner), sorted(attrs, key=repr)) for owner, attrs in reads.items()))
                      for args, reads in calls)

    assert per_call(shared[3]) == per_call(fresh[3])


def test_attribute_reads_are_recorded_only_while_a_rule_executes_and_only_for_attrs():
    graph = attnres_graph()
    op = next(op for op in graph.ops if op.kind == "depth_read")
    attrs = vars(op)["attrs"]
    expected = attrs.copy()
    reads = {}
    active_reads = [None]
    with _attribute_accesses(active_reads):
        assert op.attrs is attrs
        active_reads[0] = reads
        assert op.attrs.get("absent") is None and "other" not in op.attrs
        assert op.kind == "depth_read" and op.inputs and reads == {op: {"absent", "other"}}
        assert getattr(op, "attrs").get("third") is None and reads == {op: {"absent", "other", "third"}}
        copy = replace(op)
        assert copy.kind == op.kind and copy.attrs.get("fourth") is None and reads[copy] == {"fourth"}
        assert reads[op] == {"absent", "other", "third"}
        assert op.attrs == expected and None in reads[op]
        op.attrs = {"replaced": 1}
        active_reads[0] = None
        assert op.attrs == {"replaced": 1}
    assert "attrs" not in vars(type(op)) and op.attrs == {"replaced": 1}
    with pytest.raises(projections.CoverageError, match="bypass"):
        with _attribute_accesses([{}]):
            assert op.attrs is vars(op)["attrs"]
            dict.get(op.attrs, "bypass")


def test_supplemental_calls_are_built_independently():
    first_candidates, first = _attribute_supplemental_calls()
    second_candidates, second = _attribute_supplemental_calls()
    assert len(first) == len(second) > 0 and len(first_candidates) == len(second_candidates)
    first_ops = {id(op) for _, op in first_candidates}
    second_ops = {id(op) for _, op in second_candidates}
    assert not first_ops & second_ops
    assert {id(args[2]) for args in first} <= first_ops and {id(args[2]) for args in second} <= second_ops
    for _, op in first_candidates:
        op.attrs["probe"] = Mono()
    assert not any("probe" in op.attrs for _, op in second_candidates)


def test_serialization_caches_equal_fresh_formatting():
    names = ["W", "h.0.attn q", "a/b", "w%1", "é"]
    assert [rf.token(n) for n in names] == [rf.token(n) for n in names] == [quote(n, safe="") for n in names]
    assert len({rf.token(n) for n in names}) == len(names)
    monos = [Mono(), Mono.of(width=1), Mono.of(width=Fraction(1, 2), depth=-3), Mono.of(width=Fraction(1, 3))]
    fresh = [("1" if not m.powers else ",".join(f"{a}:{p}" for a, p in m.powers)) for m in monos]
    assert [rf.mono(m) for m in monos] == [rf.mono(m) for m in monos] == fresh
    assert len(set(fresh)) == len(monos)
    with pytest.raises(rf.Piecewise):
        rf.mono(Envelope(((Mono(), Mono.of(width=1)),)))


def test_attribute_witness_search_restores_owner_attributes(monkeypatch):
    corpus_args = _focused_linear_args(rules.ParamScales(Mono(), None, None))
    linear = corpus_args[2]
    graph = random_query_depth_read_graph()
    read = next(op for op in graph.ops if op.kind == "depth_read")
    stack = stack_start(read.inputs[0])
    supplemental_args = next(_attribute_rule_args({"backward": rules.backward}, read))
    supplemental = (((graph, read), (graph, stack)), (supplemental_args,))
    owners = {op: op.attrs.copy() for op in (linear, read, stack)}
    reads = {}
    _instrument_attribute_call(corpus_args, reads)
    _use_attribute_call(monkeypatch, corpus_args, reads=reads, supplemental=supplemental)
    witnesses = _build_attribute_encoding_witnesses(trust_recorded_reads=True)
    for key, owner in ((("linear", "transpose"), linear), (_source_key(read, stack, ("depth_read", "depth")), stack)):
        assert witnesses[key][1] is owner and witnesses[key][2] != owners[owner]
    for owner, attrs in owners.items():
        assert owner.attrs == attrs


def test_finite_rank_helper_attribute_read_fails_encoding_coverage(monkeypatch):
    assumptions = Assumptions(update_alignment="flat", update_ranks=(("W", Mono()),))
    args = _focused_linear_args(rules.ParamScales(None, None, Mono()), assumptions)
    _use_attribute_call(monkeypatch, args)
    real = rules.update_rank

    def rank(op, assumptions):
        cap = real(op, assumptions)
        if cap is not None:
            return cap + op.attrs.get("helper_finite_rank", Mono())
        return cap

    monkeypatch.setattr(rules, "update_rank", rank)
    key = ("linear", "helper_finite_rank")
    witnesses = _build_attribute_encoding_witnesses(only=key)
    assert key in witnesses
    args = witnesses[key][0]
    assert args[2].param.name in dict(args[9].update_ranks)
    with pytest.raises(AssertionError, match="helper_finite_rank"):
        _assert_attribute_encoding({key: witnesses[key]})


def test_init_only_helper_attribute_read_fails_encoding_coverage(monkeypatch):
    args = _focused_linear_args(rules.ParamScales(None, None, Mono()), Assumptions(gradient_scale="init"))
    _use_attribute_call(monkeypatch, args)
    real = rules.param_structure

    def structure(op, assumptions):
        if op.kind == "linear" and assumptions.gradient_scale == "init":
            extra = op.attrs.get("helper_init_structure", Mono())
            return "aligned" if extra == Mono() else "flat"
        return real(op, assumptions)

    monkeypatch.setattr(rules, "param_structure", structure)
    key = ("linear", "helper_init_structure")
    witnesses = _build_attribute_encoding_witnesses(only=key)
    assert key in witnesses
    assert witnesses[key][0][9].gradient_scale == "init"
    with pytest.raises(AssertionError, match="helper_init_structure"):
        _assert_attribute_encoding({key: witnesses[key]})


def helper_only_attribute_read_test(*accesses):
    """`test_helper_only_attribute_read_fails_encoding_coverage` for these ``accesses``: one topic file each, so
    `--dist loadfile` runs them apart."""
    @pytest.mark.parametrize("access", accesses)
    def test_helper_only_attribute_read_fails_encoding_coverage(monkeypatch, access):
        args = _focused_linear_args(rules.ParamScales(Mono(), None, None))
        _use_attribute_call(monkeypatch, args)
        real = vocabulary.VARS["param_fan_in"]

        def fan_in(env):
            op = env.op
            if access == "get":
                extra = op.attrs.get("helper_only", Mono())
            elif access == "subscript":
                try:
                    extra = op.attrs["helper_only"]
                except KeyError:
                    extra = Mono()
            else:
                extra = Mono.of(width=1) if "helper_only" in op.attrs else Mono()
            return real(env) + extra

        monkeypatch.setitem(vocabulary.VARS, "param_fan_in", fan_in)
        key = ("linear", "helper_only")
        if access == "contains":
            with pytest.raises(AssertionError, match="No differing Python answers for attributes: .*helper_only"):
                _build_attribute_encoding_witnesses(only=key)
        else:
            witnesses = _build_attribute_encoding_witnesses(only=key)
            assert key in witnesses
            with pytest.raises(AssertionError, match="helper_only"):
                _assert_attribute_encoding(witnesses)

    return test_helper_only_attribute_read_fails_encoding_coverage


@requires_lean
@READS
def test_every_attribute_witness_pair_is_consumed_by_protocol():
    """The executable must preserve every attribute-only difference in Python's answers."""
    witnesses, loads = _loaded(_attribute_witness_payload())
    assert loads
    for (query, expected), actual in zip(loads.items(), _run_lean(list(loads)), strict=True):
        assert actual == expected, (query, expected, actual)
    pairs = list(_attribute_witness_calls(witnesses))
    queries = [query for _, calls in pairs for query, _ in calls]
    answers = [ERROR if line.startswith("error ") else _parse_answer(line) for line in _run_lean(queries)]
    for i, (key, calls) in enumerate(pairs):
        actual = answers[2 * i:2 * i + 2]
        expected = [answer for _, answer in calls]
        assert actual == expected, (key, calls, actual)
        assert actual[0] != actual[1], key


@READS
def test_every_modelled_rule_attribute_has_a_protocol_encoding(monkeypatch):
    """Different Python answers require distinct serialized attribute values."""
    witnesses = _attribute_encoding_witnesses()
    _assert_attribute_encoding(witnesses)
    real = rf.op_fields
    # Emptying rf.op_fields for every op suppresses every witness field, so one key detects it.
    key = next(iter(witnesses))
    monkeypatch.setattr(rf, "op_fields", lambda op, a: {})
    with pytest.raises((AssertionError, KeyError)):
        _assert_attribute_encoding({key: witnesses[key]})
    monkeypatch.setattr(rf, "op_fields", real)
    for key, witness in witnesses.items():
        *_, field, _, _ = witness
        def discard(op, a):
            result = real(op, a)
            if op.kind == key[0]:
                for name in (field,) if isinstance(field, str) else field:
                    result.pop(name, None)
            return result

        monkeypatch.setattr(rf, "op_fields", discard)
        with pytest.raises((AssertionError, KeyError)):
            _assert_attribute_encoding({key: witness})
        monkeypatch.setattr(rf, "op_fields", real)


@pytest.mark.parametrize(("field", "encoded", "discarded"), [
    ("positions", "positions=width:2", "positions=_"),
    ("action_positions", "action_positions=width:3", "action_positions=_"),
    ("backward_action_positions", "backward_action_positions=depth:4", "backward_action_positions=_"),
    ("batched", "batched=1", "batched=0"),
    ("support", "support=batch:5", "support=_"),
    ("routed_output", "routed_output=width:1", "routed_output=_"),
])
def test_rule_attribute_values_cannot_be_discarded(monkeypatch, field, encoded, discarded):
    """Each influential grouped/linear attribute is encoded by value, not merely by field name."""
    graph = Graph()
    members = graph.dim("members")
    inp, out = graph.dim("in"), graph.dim("out", width=1)
    op = graph.grouped(graph.input("x", (members, inp), encoding="dense"), members, out, "W",
                       positions=Mono.of(width=2)).producer
    op.attrs.update(action_positions=Mono.of(width=3), backward_action_positions=Mono.of(depth=4),
                    support=Mono.of(batch=5), support_over=out)

    def serialize():
        query, _ = _call({"backward": rules.backward}, "backward", op, [Mono()], (), Mono(),
                         rules.ParamScales(None, None, Mono()), Mono(), None,
                         Assumptions(update_alignment="sign"), "shared")
        assert encoded in query

    serialize()
    real = rf.op_fields

    def discard(value, a):
        fields = real(value, a)
        fields[field] = discarded.split("=", 1)[1]
        return fields

    monkeypatch.setattr(rf, "op_fields", discard)
    with pytest.raises(AssertionError):
        serialize()


@pytest.mark.parametrize("batched", (False, True))
@requires_lean
def test_grouped_backward_position_override_changes_query_and_answer(batched):
    graph = Graph()
    members = graph.dim("members")
    inp = graph.dim("in", width=1)
    out = graph.dim("out", width=1)
    x = graph.input("x", (members, inp) if batched else inp, encoding="dense")
    op = graph.grouped(x, members, out, "W_group", positions=Mono()).producer
    scales = rules.ParamScales(None, None, Mono())
    assumptions = Assumptions(update_alignment="sign")

    base, base_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        assumptions, "shared")
    op.attrs["backward_action_positions"] = Mono.of(width=1)
    overridden, overridden_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        assumptions, "shared")

    assert " backward_action_positions=_ " in base
    assert " backward_action_positions=width:1 " in overridden
    assert base != overridden
    assert base_answer == ((Mono.of(width=1),), (), ())
    assert overridden_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())
    assert not _mismatches({base: base_answer, overridden: overridden_answer})


@requires_lean
def test_grouped_action_position_override_changes_forward_query_and_answer():
    graph = Graph()
    inp = graph.dim("in", width=1)
    op = graph.grouped(graph.input("x", inp, encoding="dense"), graph.dim("members"),
                       graph.dim("out", width=1), "W_group", zero_init=True, positions=Mono()).producer
    scales = rules.ParamScales(None, None, Mono())
    assumptions = Assumptions(update_alignment="sign")

    base, base_answer = _call(
        {"forward": rules.forward}, "forward", op, [Mono()], (), None, scales, Mono(), None,
        assumptions, "shared")
    op.attrs["action_positions"] = Mono.of(width=1)
    overridden, overridden_answer = _call(
        {"forward": rules.forward}, "forward", op, [Mono()], (), None, scales, Mono(), None,
        assumptions, "shared")

    assert " action_positions=_ " in base
    assert " action_positions=width:1 " in overridden
    assert base != overridden
    assert base_answer == ((Mono.of(width=1),), (), ())
    assert overridden_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())
    assert not _mismatches({base: base_answer, overridden: overridden_answer})


@requires_lean
def test_batched_grouped_output_routing_is_distinct_and_sparse():
    """Routing over a contracted output block uses sparse backward, unlike an unrelated routed dimension."""
    graph = Graph()
    members = graph.dim("members", groups=1)
    inp = graph.dim("in")
    out = graph.dim("out", width=1)
    op = graph.grouped(graph.input("x", (members, inp), encoding="dense"), members, out, "W_group").producer
    op.attrs["support"] = Mono()
    scales = rules.ParamScales(None, None, Mono())

    op.attrs["support_over"] = out
    routed, routed_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")
    assert " routed_group=2 " in routed and " routed_output=width:1 " in routed
    assert routed_answer == ((Mono.of(width=Fraction(1, 2)),), (), ())

    op.attrs["support_over"] = graph.dim("unrelated", experts=1)
    unrelated, unrelated_answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(), scales, Mono(), None,
        Assumptions(), "shared")
    assert " routed_group=2 " in unrelated and " routed_output=_ " in unrelated
    assert unrelated_answer == ((Mono.of(width=1),), (), ())
    assert routed != unrelated
    assert not _mismatches({routed: routed_answer, unrelated: unrelated_answer})


@requires_lean
def test_broadcast_grouped_output_routing_is_an_error():
    graph = Graph()
    members = graph.dim("members", groups=1)
    inp = graph.dim("in", width=1)
    out = graph.dim("out", width=1)
    op = graph.grouped(graph.input("x", inp, encoding="dense"), members, out, "W_group").producer
    op.attrs.update(support_over=out, support=Mono())
    query, answer = _call(
        {"backward": rules.backward}, "backward", op, [Mono()], (), Mono(),
        rules.ParamScales(None, None, Mono.of(width=1)), Mono(), None,
        Assumptions(update_alignment="sign"), "shared")
    assert " routed_group=2 " in query and " routed_output=width:1 " in query
    assert answer == ERROR
    assert not _mismatches({query: answer})


@requires_lean
def test_grouped_lookup_uses_one_selected_column_and_dense_uses_member_fan_in():
    """A grouped lookup has effective fan-in one; a dense grouped map contracts over each member's full fan-in."""
    queries = {}
    for encoding, expected_selects, expected in (("one_hot", "1", Mono()),
                                                  ("dense", "0", Mono.of(width=Fraction(1, 2)))):
        graph = Graph()
        inp = graph.dim("in", width=1)
        op = graph.grouped(graph.input("x", inp, encoding=encoding), graph.dim("members", groups=1),
                           graph.dim("out", width=1), "W_group").producer
        query, answer = _call({"forward": rules.forward}, "forward", op, [Mono()], (), None,
                              rules.ParamScales(Mono(), None, None), Mono(), None, Assumptions(), "shared")
        assert f" selects={expected_selects} " in query
        assert answer == ((expected,), (), ())
        queries[query] = answer
    assert not _mismatches(queries)


@requires_lean
def test_sweep_comparison_sees_a_loop_change(monkeypatch):
    """The sweep comparison sees a change of evaluate's loop: one sweep only (the stream not yet at its fixed point),
    while the query keeps the real cap."""
    args = _final_evaluation(GRAPHS["deep"](), ADAM, Assumptions())
    cap = solve.MAX_STREAM_ITERATIONS
    q, real = _sweep_query(args)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    capped, expected = _sweep_query(args)
    assert expected != real
    assert capped == q.replace(f" cap={cap} ", " cap=1 ") != q
    assert _mismatches({q: expected}) and not _mismatches({capped: expected})


def _lookup_queries() -> dict:
    queries: dict = {}
    for gname in ("lookup_growing", "lookup_tied"):
        for opt in (ADAM, MUON):
            _record(_final_evaluation(GRAPHS[gname](), opt, Assumptions()), queries)
    return queries


@requires_lean
def test_comparison_sees_a_lookup_wiring_bug(monkeypatch):
    """A one-hot input over a growing dim is compared: the real rules agree with the model, and a lookup read as a dense
    sum over its fan-in (the old rule), or the claim's one-term constant changed, is seen. The misread is the Python
    rules' alone: the query (`rulecheck_fields`) still describes the lookup, so the Lean model reads it correctly (before
    the fields moved there, the patch reached the query too and both sides misread it)."""
    from tensor_engine import param_geometry
    assert not _mismatches(_lookup_queries())
    with monkeypatch.context() as m:
        for holder in holders_of("is_lookup_input", param_geometry.is_lookup_input):
            if holder is not rulecheck_fields:      # the rules misread the lookup; the query still describes it
                m.setattr(holder, "is_lookup_input", lambda t: False)
        assert _mismatches(_lookup_queries())
    original = claims.LINEAR_LOOKUP
    patch_everywhere(monkeypatch, "LINEAR_LOOKUP", original, replace(original, constants=(("fan_in", Fraction(1)),)))
    assert _mismatches(_lookup_queries())


@requires_lean
def test_term_broadcast_pullbacks_reach_lean(monkeypatch):
    """A shorter operand sums over exactly the leading feature axes it lacks."""
    import torch

    g = Graph()
    d, e = g.dim("d", width=1, base_size=3), g.dim("e", depth=2, base_size=4)
    f = g.dim("f", heads=1, base_size=5)
    rhs = g.act(g.input("right", f, encoding="dense"), "relu")
    rhs.producer.attrs.update(physical_shape=("batch", f), source_batch_axis=0)
    queries, dropped = {}, []
    grad = Mono.of(batch=-1)
    for axes in ((), (d,), (d, e)):
        lhs = g.act(g.input(f"left{len(axes)}", (*axes, f), encoding="dense"), "relu")
        lhs.producer.attrs.update(physical_shape=(*axes, Mono.of(positions=1), "batch", f),
                                  source_batch_axis=len(axes) + 1)
        shape = tuple(dim.base_size for dim in axes)
        for i, inputs in enumerate(((lhs, rhs), (rhs, lhs))):
            op = g._op("add", inputs, lhs.dims, f"sum{len(axes)}_{i}").producer
            if len(axes) == 1:
                shorter = primitives.of(op).defn(op)
            xs = {lhs: torch.ones(*shape, 7, 2, 5, requires_grad=True), rhs: torch.ones(2, 5, requires_grad=True)}
            y = primitives.of(op).run(op, [xs[t] for t in inputs], None, None)
            # The rule is per position: the full adjoint also sums the seven positions.
            assert y.shape == (*shape, 7, 2, 5)
            count = 7
            for extent in shape:
                count *= extent
            assert torch.equal(torch.autograd.grad(y.sum(), xs[rhs])[0], torch.full_like(xs[rhs], count))
            for scale, power in (("training", 1), ("init", Fraction(1, 2))):
                query, answer = _call({"backward": rules.backward}, "backward", op, [Mono(), Mono()],
                                      (), grad, None, None, None, Assumptions(gradient_scale=scale), "shared")
                expected = tuple(grad + total_size(axes) * power if t is rhs else grad for t in inputs)
                assert answer == (expected, (), ())
                assert (" peer_copies=" in query) == bool(axes)
                queries[query] = answer
                if axes:
                    dropped.append(re.sub(r" peer_copies=\S+", "", query))
    assert not _mismatches(queries)
    replies = _run_lean(dropped)
    assert len(replies) == len(dropped)
    for line in replies:
        assert _parse_answer(line) == ((grad, grad), (), ())
    malformed = re.sub(r" peer_copies=\S+", " peer_copies=width:1", query)
    assert _run_lean([malformed])[0].startswith("error ")

    with monkeypatch.context() as patch:
        patch.setattr(pointwise, "summed", pointwise.broadcasts)  # double-count the position axis
        query, wrong = _call({"backward": rules.backward}, "backward", op, [Mono(), Mono()],
                             (), grad, None, None, None, Assumptions(), "shared")
        assert wrong != ERROR and _mismatches({query: wrong})

    # Same hand declaration, wrong term. Both broadcast readers would agree without the layout check.
    args = next(_attribute_rule_args({"backward": rules.backward}, op))
    _use_attribute_call(monkeypatch, args)
    with monkeypatch.context() as patch:
        patch.setitem(op.attrs, "redirect", shorter)
        patch.setitem(vars(primitives.of(op)), "defn", lambda owner: owner.attrs["redirect"])
        with pytest.raises(AssertionError, match="peer broadcast rank"):
            _build_attribute_encoding_witnesses()

    with monkeypatch.context() as patch:
        from tensor_engine.defn import term as t
        dfn = primitives.of(op).defn(op)
        ports = tuple(t.Input(dfn.out.labels, i) for i in range(len(inputs)))
        missing = replace(dfn, out=replace(dfn.out, args=ports))
        patch.setitem(vars(primitives.of(op)), "defn", lambda owner: missing)
        with pytest.raises(AssertionError, match="peer broadcast axes"):
            _build_attribute_encoding_witnesses()

    with monkeypatch.context() as patch:
        # Even a replacement with no peer move and no coordinatewise marker still has to fit the ports.
        unrecognised = replace(dfn, out=t.Ein(dfn.out.labels, ports))
        assert not pointwise.same_coordinates(unrecognised.out)
        patch.setitem(vars(primitives.of(op)), "defn", lambda owner: unrecognised)
        with pytest.raises(AssertionError, match="peer broadcast axes"):
            _build_attribute_encoding_witnesses()

    with monkeypatch.context() as patch:
        patch.setattr(pointwise, "broadcasts", lambda definition: {})
        with pytest.raises(AssertionError, match="peer broadcast axes"):
            _build_attribute_encoding_witnesses()

    with monkeypatch.context() as patch:
        labels = (replace(dfn.out.labels[0], sort=POSITION), *dfn.out.labels[1:])
        wrong = replace(dfn, out=replace(dfn.out, labels=labels))
        patch.setitem(vars(primitives.of(op)), "defn", lambda owner: wrong)
        with pytest.raises(AssertionError, match="peer feature roles"):
            _build_attribute_encoding_witnesses()

    with monkeypatch.context() as patch:
        patch.setitem(vars(primitives.of(op)), "defn", lambda owner: None)
        with pytest.raises(AssertionError, match="missing peer term"):
            _build_attribute_encoding_witnesses()

    # A new lookup in the pullback itself must not disappear behind the binding boundary.
    real = pointwise.copies

    def misread(owner, axes):
        return real(owner, axes) + owner.attrs.get("extra_copies", Mono())

    monkeypatch.setattr(pointwise, "copies", misread)
    key = (op.kind, "extra_copies")
    witnesses = _build_attribute_encoding_witnesses(only=key)
    assert key in witnesses
    with pytest.raises(AssertionError, match="extra_copies"):
        _assert_attribute_encoding(witnesses)


@requires_lean
def test_term_chart_reaches_lean(monkeypatch):
    """The leading degree of a polynomial on a growing input, and that of its derivative."""
    from tensor_engine.defn import term as t
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    cube = t.co("pow", x, t.Const((), 3))
    queries = {}
    for i, (expr, degree) in enumerate((
        (t.co("add", cube, x), 3),
        (t.co("add", x, t.co("mul", x, t.co("sq", x))), 3),
        (t.co("add", x, t.co("mul", t.co("mul", x, x), x)), 3),
        (t.co("sub", t.co("pow", x, t.Const((), 4)), t.co("mul", t.Const((), 2), x)), 4),
        (t.co("mul", t.co("add", cube, x), t.co("sub", x, t.Const((), 2))), 4),
        (t.co("add", t.co("pow", t.co("sub", x, t.Const((), 3)), t.Const((), 5)), x), 5),
    )):
        op = g.define(t.Defn(expr), [h], f"region{i}").producer
        for fn, power in (("forward", degree), ("backward", degree - 1)):
            arg = Mono.of(width=1)
            query, answer = _call({fn: getattr(rules, fn)}, fn, op, [arg], (), Mono(), None, None, None,
                                  Assumptions(), "shared")
            assert max(v.get("width") for v in answer[0]) == power
            assert queries.setdefault(query, answer) == answer
    assert not _mismatches(queries)

    from tensor_engine.defn import regions
    real = regions._input_law

    def misread(out, source):
        source.producer.attrs.get("unwitnessed_chart_guard")
        return real(out, source)

    monkeypatch.setattr(regions, "_input_law", misread)
    args = next(_attribute_rule_args({"forward": rules.forward}, op))
    _use_attribute_call(monkeypatch, args)
    with pytest.raises(AssertionError, match="unwitnessed_chart_guard"):
        _build_attribute_encoding_witnesses(only=(op.kind, "unwitnessed_chart_guard"))
