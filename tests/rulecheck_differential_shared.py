"""Differential test: the Lean model of the engine's exponent rules (formal/TensorEngine/Rules/Model.lean, evaluated by
the `rulecheck` executable) against `tensor_engine/rules.py`, on every rule call of real derivations.

For each graph x optimizer x assumption set (the behaviour-dump set, plus a structural graph covering expand, concat,
sigmoid, conv and a zero-initialised matrix), the parameterization is solved (the fixed point of `solve.derive`, without
the multi-axis coupling pass), and its exact evaluation (`solve._evaluated`) is re-run with `rules.forward`,
`rules.delta` (every channel), `rules.backward` and `rules.param_activation` wrapped: each call's op, inputs, parameter
scales, context (channel, resolved multiplier, exact input scale, assumptions) becomes a query, and its result, the
`ctx.require_le` checks and the `ctx.emit` terms it made are the expected answer. The helpers `sum_gains`,
`init_gain`, `update_gains`, `propagation_gain`, `_effective_count`, `value_change_gains` and `_prune` are also queried
directly on a grid.

Equality is exact: the same list of monomials in the same order (rational exponents), the same checks, the same
emitted terms; in Lean's one `prop` channel, the engine's merged PROP / PROP_GROWN change, the same sets (their
consumers take a maximum or a conjunction): see `merged_prop` and `LEAN_BELOW_MERGED`. All queries go through one
executable call. Protocol: formal/TensorEngine/Rules/Protocol.lean.

The whole propagation is compared too (`sweep`, formal/TensorEngine/Rules/Sweep.lean): for every derivation, the
Lean model of `solve._propagate` iterated to the residual streams' fixed point (`evaluate`'s loop) must give every
tensor's forward scale and change per channel, the streams' accumulated changes, the convergence and the number of
sweeps that solve's own run gave (its last `_propagate` call).
The perturbed copies shift every input scale along every axis the call involves (positions, seq, depth_outer, ...).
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
import multiprocessing
import os
import pickle
import re
import random
from pathlib import Path
from urllib.parse import quote
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import Assumptions, Graph, Mono, Propagation, claims, primitives, provenance, rules, solve
from tensor_engine.exponents import Envelope, mono_max
from tensor_engine.assumptions import USES_RANK, BroadcastMean
from tensor_engine.calculus import ADAM, MUON, SGD, Chain, Orthogonal, Sphere
from tensor_engine.update_norms import Balanced, UnitRMS
from tensor_engine.graph import Reduction, _TensorSource, along_scale, total_size
from tensor_engine.param_geometry import is_lookup_input
from tensor_engine.model_zoo import models as M
from tests import disk_cache
from tests.cached import cache
from tests.branch_coverage import HAVE_MONITORING, BranchRecorder, window
from tests.derivation_grid import ASSUMPTIONS as SHARED_ASSUMPTIONS
from tests.derivation_grid import FULL_ASSUMPTIONS, GRAPHS as SHARED_GRAPHS, OPTIMIZERS as SHARED_OPTIMIZERS
from tests.models_coverage import dropout_both_kinds, rope_on_fixed_input, shared_qk_attention
from tensor_engine.primitives.keymask import conformance_graph as keymask_graph
from tensor_engine.primitives.pool import conformance_graph as pool_graph
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tensor_engine.primitives.stop_gradient import conformance_graph as stop_gradient_graph
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.depth_stack import stack_start, stack_depth
from tensor_engine.primitives.mix import _conformance_graph as mix_graph, _summed as mix_summed
from tensor_engine.primitives.grouped import grouped_block
from tensor_engine.primitives.shortconv import conformance_graph as shortconv_graph
from tensor_engine.primitives.sink_softmax import conformance_graph as sink_softmax_graph
from tensor_engine.primitives.sinkhorn import _conformance_graph as sinkhorn_graph
from tensor_engine.primitives.delta_rule import conformance_graph as delta_rule_graph
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_residual_graph
from tensor_engine.primitives.spatial_transform import conformance_graph as spatial_transform_graph, inserts_constant
from tensor_engine.primitives.spatial_pool import conformance_graph as spatial_pool_graph
from tensor_engine.rulelang import NOTHING, Input, Regime, RuleSet, semantics, vocabulary
from tests.lean_runner import build_exe, requires_lean, run_exe
from tests.patching import patch_everywhere



def depth_stack_graph() -> Graph:
    g = Graph()
    d = g.dim("hidden", width=1)
    x = g.linear(g.input("x", d), d, "W")
    g.loss(g.depth_stack(x, "stack", depth=Mono.of(depth=1)))
    return g


def random_bias_pool_graph() -> Graph:
    """Pool whose positional bias has a random initial part, complementing the zero-init conformance graph."""
    g = Graph()
    feats, d = g.dim("feats"), g.dim("hidden", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    pooled = g.pool(h, g.linear(h, d, "W_logits", zero_init=True), block, "pooled", zero_init=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"))
    return g


def random_query_depth_read_graph() -> Graph:
    """A depth read with a random query, complementing AttnRes's zero-initialised queries."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("x", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", zero_init=False))
    return g


def keyed_mix_graph() -> Graph:
    """A mix whose coefficient gradient also sums over broadcast key positions."""
    g = Graph()
    n, keys, d = g.dim("n"), g.dim("keys", positions=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix", keys=keys.size))
    return g


def targets_mix_graph() -> Graph:
    """A mix into a growing number of targets: its values' gradient sums over them (`Mix.backward`)."""
    g = Graph()
    n, targets, d = g.dim("n"), g.dim("targets", width=1), g.dim("hidden", width=1)
    weights = g.input("weights", (n, targets), encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix"))
    return g


def growing_mix_graph() -> Graph:
    """A mix whose summation dimension has a nonzero exponent."""
    g = Graph()
    n, d = g.dim("terms", heads=1), g.dim("hidden", width=1)
    weights = g.input("weights", n, encoding="dense")
    values = g.input("values", (n, d), encoding="dense")
    g.loss(g.mix(weights, values, n, "mix"))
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
    g.loss(g.depth_push(stack, g.input("entry", d), "push"))
    return g


def partial_depth_read_graph() -> Graph:
    """A two-input depth read, used to isolate its stack and partial contributions."""
    g = Graph()
    d = g.dim("hidden", width=1)
    stack = g.depth_stack(g.input("stack_input", d), "stack", depth=Mono.of(depth=1))
    g.loss(g.depth_read(stack, "read", partial=g.input("partial", d), zero_init=False,
                        positions=Mono.of(positions=Fraction(2, 3))))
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
    rep = g.expand(g.linear(cat, kv, "Wk"), (kv, grp), "rep")
    flat = g.reshape(rep, (g.dim("flat", width=1),), "flat")
    z = g.scale(g.linear(flat, n, "Wz", zero_init=True), Mono.of(width="-1/2"), "z")
    gate = g.offset(g.act(g.linear(cat, n, "Wg"), "silu", "sg"), "gate")
    y = g.gain(g.mul(z, gate, "zg"), "gain", (n,))
    g.loss(g.linear(g.add(y, h1, "sum"), d_out, "Wout"))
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
    g.loss(g.grouped(g.input("x", inp, encoding="dense"), g.dim("members", groups=1), out, "W"))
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


def route_graph(*, normalize: bool = True, softmax: bool = False) -> Graph:
    g = Graph()
    members = g.dim("members", base_size=1, experts=1)
    top = Mono.of(experts=Fraction(1, 2))
    hidden = g.dim("hidden", width=1)
    source = g.input("source", g.dim("in", width=1), encoding="dense")
    scores = g.linear(source, members, "W_scores")
    if softmax:         # router probabilities over the members
        scores = g.feature_softmax(scores, members, "probs")
    values = g.linear(source, (members, hidden), "W_values")
    routed = g.route(scores, values, members, top, "routed", normalize=normalize, top_base_size=1,
                     scale=Mono.of(experts=Fraction(-1, 3)))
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
    g.loss(op.output)
    return g


def delta_rule_variant(*, decay: str = "channel", erase: bool = True, same_qk: bool = False,
                       gap: bool = False, transform: str | None = None) -> Graph:
    """A small scan graph for structural branches the end-to-end conformance case does not select."""
    g = Graph()
    heads, key, value = g.dim("heads"), g.dim("key", width=1), g.dim("value", width=1)
    q = g.input("q", (heads, key), encoding="dense")
    k = q if same_qk else g.input("k", (heads, key), encoding="dense")
    v = g.input("v", (heads, value), encoding="dense")
    beta = g.input("beta", heads, encoding="dense")
    gate = None
    if decay != "absent":
        dims = heads if decay == "scalar" else (heads, key)
        raw = g.input("decay_raw", dims, encoding="dense")
        gate = g.act(raw, "bounded_decay", "decay") if gap else raw
        if transform is not None:
            gate = g.act(gate, transform, "decay_transform")
    out = g.delta_rule(q, k, v, gate, beta, "scan", memory=Mono.of(width=1), erase=erase)
    g.loss(out)
    return g


GRAPHS = {
    "frontier_depth_stack": depth_stack_graph,
    "frontier_stop_gradient": stop_gradient_graph,
    "frontier_keymask": keymask_graph,
    "frontier_pool": pool_graph,
    "frontier_pool_random_bias": random_bias_pool_graph,
    "frontier_attnres": attnres_graph,
    "frontier_depth_read_random": random_query_depth_read_graph,
    "frontier_mix": mix_graph,
    "frontier_mix_keyed": keyed_mix_graph,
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
    "frontier_feature_softmax": lambda: route_graph(normalize=False, softmax=True),
    "frontier_score_bias": score_bias_graph,
    "frontier_sinkhorn": sinkhorn_graph,
    "frontier_delta_rule": delta_rule_graph,
    "frontier_hyper_residual": hyper_residual_graph,
    "frontier_spatial_pool": spatial_pool_graph,
    "frontier_spatial_transform": spatial_transform_graph,
    **SHARED_GRAPHS,

    # depth-tied blocks (the `dt` assumption: coherent forward bound, delta and tied gradient) and the sum over expand copies
    # (the `cc` assumption: common part present / absent)
    "deep_tied": lambda: M.deep_transformer(tied_depth=True),
    "deep_tied_modern": lambda: M.deep_transformer(modern=True, tied_depth=True),
    "copy_sum_trainable": lambda: M.copy_sum(),
    "copy_sum_frozen": lambda: M.copy_sum(trainable=False),
    "structural": structural,
    "zero_init_tied": zero_init_tied_graph,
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
    "shared_qk_attention": shared_qk_attention,
    "dropout_both_kinds": dropout_both_kinds,
    "rope_fixed_input": rope_on_fixed_input,
}
OPTS = {**SHARED_OPTIMIZERS,
        # Muon with an explicit per-step hard-use rank cap (update_ranks; FLAT_UPDATE_ACTION's cap term)
        "muon_rank": Chain(Orthogonal(rank=Mono.of(positions=1)), "muon"),
        # a rank cap that follows each use's hard outer-product count (`USES_RANK`, resolved by the linear rule)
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
SLOW = {"hdit": ("adam", "hyperp")}       # only these optimizers (the hourglass alone takes ~3 s per derivation)
RANKED = {"deep_modern_tied_pos", "deep", "transformer", "mlp2_relu", "lookup_growing"}     # the graphs run with these:
RANK_OPTS = ("muon_rank", "balanced", "muon_rms")


# ----- serialisation (protocol: formal/TensorEngine/Rules/Protocol.lean) -------------------------------------------

class _Piecewise(Exception):
    """A piecewise scale in a query: the call is compared along rays instead (module doc)."""


@functools.cache
def _powers(powers: tuple) -> str:
    return "1" if not powers else ",".join(f"{a}:{p}" for a, p in powers)


def _m(m: Mono) -> str:
    if isinstance(m, Envelope):
        raise _Piecewise(str(m))
    return _powers(m.powers)


def _o(m) -> str:
    return "_" if m is None else _m(m)


def _dev(terms) -> str:
    """`ctx.deviation`'s answer: None absent, [] exact copies, [value]."""
    return "_" if terms is None else "exact" if not terms else _m(terms[0])


def _l(ms) -> str:
    return "-" if not ms else ";".join(_o(m) for m in ms)


def _parse_mono(s: str) -> Mono:
    if s == "1":
        return Mono()
    return Mono.from_dict({a: Fraction(p) for a, p in (item.split(":") for item in s.split(","))})


def _parse_opt(s: str):
    return None if s == "_" else _parse_mono(s)


@functools.cache
def _name(name: str) -> str:
    """A tensor or parameter name as one protocol token (names are compared, never interpreted)."""
    return quote(name, safe="")


def _assumption_fields(a: Assumptions) -> dict:
    ic = "_" if a.init_coherent is None else "|".join(_name(t.name) for t in a.init_coherent) or "-"
    return {"ua": a.update_alignment, "st": "|".join(f"{_name(n)}>{h}" for n, h in a.structures) or "-",
            "pr": "|".join(f"{_name(u)}>{_o(share)}" for u, share in (a.propagation or Propagation()).shares) or "-",
            "prd": _o((a.propagation or Propagation()).default),
            "aa": a.activation_alignment, "gs": a.gradient_scale,
            "vi": a.value_independence,
            # a name's cap is the last entry of the dict; the sentinel `USES_RANK` goes in its own list
            "ur": "|".join(f"{_name(n)}>{_m(m)}" for n, m in dict(a.update_ranks).items() if m != USES_RANK) or "-",
            "uru": "|".join(_name(n) for n, m in dict(a.update_ranks).items() if m == USES_RANK) or "-", "ic": ic,
            "ca": "|".join(_name(n) for n in a.coherent_averages or ()) or "-",
            "dt": "|".join(_name(n) for n in a.depth_tied or ()) or "-",
            "cc": "_" if a.copy_common is None else "|".join(_name(n) for n in a.copy_common) or "-",
            "bm": "|".join(f"{_name(n)}>{_o(m.exponent)}>{int(m.training_only)}" for n, m in a.broadcast_means or ())
            or "-"}


def _dims(d) -> tuple:
    return d if isinstance(d, tuple) else (d,)       # rope's `over` is one Dim


def _op_fields(op) -> dict:
    p, at = op.param, op.attrs
    f = {"kind": op.kind, "fn": at.get("fn", "-"), "pname": _name(p.name) if p else "_",
         "pin": _m(p.fan_in) if p else "1", "pout": _m(p.fan_out) if p else "1",
         "transpose": "1" if at.get("transpose") else "0", "norm_kind": at.get("norm_kind") or "-",
         "over": _m(at["over"].size if op.kind == "norm" else total_size(_dims(at["over"]))) if "over" in at else "_",
         "normalized": "1" if at.get("normalized") else "0",
         "inserts_constant": "1" if op.kind == "spatial_transform" and inserts_constant(at["transform"]) else "0",
         "normalize": "1" if at.get("normalize") else "0",
         "same": "1" if len(op.inputs) >= 2 and op.inputs[0] is op.inputs[1] else "0",
         "insizes": _l([t.size for t in op.inputs]), "outsize": _m(op.output.size),
         "oname": _name(op.output.name), "per": at.get("per", "-"),
         # a matrix map of a one-hot graph input is a column lookup (claims.LINEAR_LOOKUP): read at fan-in 1
         "selects": "1" if op.kind in {"linear", "grouped"} and is_lookup_input(op.inputs[0]) else "0"}
    for key in ("positions", "uses", "action_positions", "backward_action_positions", "keys", "depth", "size"):
        f[key] = _o(at[key]) if key in at else "_"
    f["top"] = _o(at.get("top"))
    f["rows"] = _m(getattr(at["rows"], "size", at["rows"])) if at.get("rows") is not None else "_"
    f["block"] = _m(at["block"].size) if at.get("block") is not None else "_"
    if op.kind == "depth_push":
        start = stack_start(op.inputs[0])
        f["depth"] = _m(start.attrs["depth"])
    elif op.kind == "depth_read":
        f["depth"] = _m(stack_depth(op.inputs[0]))
    f["summed"] = _m(mix_summed(op)) if op.kind == "mix" else "_"
    f["targets"] = _m(total_size(at["targets"])) if op.kind == "mix" and at.get("targets") else "_"
    f["kernel"] = _m(at["kernel"].size) if op.kind == "shortconv" else "_"
    f["group"] = _m(p.group) if op.kind == "grouped" else "_"
    f["support"] = _o(at.get("support")) if op.kind in {"linear", "grouped"} else "_"
    over = at.get("support_over") if op.kind in {"linear", "grouped"} else None
    f["support_over"] = "_" if over is None else _m(over.size)
    f["batched"] = "1" if at.get("batched") else "0"
    f["slots"] = "|".join(at["slots"]) if op.kind == "delta_rule" else "-"
    f["key_size"] = _m(op.inputs[0].dims[-1].size) if op.kind == "delta_rule" else "_"
    f["value_size"] = _m(op.inputs[2].dims[-1].size) if op.kind == "delta_rule" else "_"
    f["memory"] = _o(at.get("memory")) if op.kind == "delta_rule" else "_"
    f["erase"] = "1" if at.get("erase") else "0"
    f["scalar_decay"] = "1" if op.kind == "delta_rule" and "decay" in at["slots"] and \
        op.inputs[at["slots"].index("decay")].dims != op.inputs[0].dims else "0"
    f["stream_size"] = _m(op.inputs[0].dims[0].size) if op.kind == "hyper_residual" else "_"
    f["feature_size"] = _m(total_size(op.inputs[0].dims[1:])) if op.kind == "hyper_residual" else "_"
    f["defect"] = _o(at.get("defect")) if op.kind == "hyper_residual" else "_"
    f["stream_axis"] = op.inputs[0].dims[0].name if op.kind == "hyper_residual" else "-"
    if op.kind not in {"linear", "grouped"} or at.get("support_over") is None:
        f["routed_group"] = "0"
        f["routed_output"] = "_"
    else:
        over = at["support_over"]
        output_dims = p.in_dims if at.get("transpose") else p.out_dims
        is_output_route = over in output_dims
        f["routed_group"] = "1" if op.kind == "grouped" and over in p.group_dims else \
            ("0" if is_output_route and (op.kind == "linear" or at.get("batched")) else "2")
        f["routed_output"] = _m(over.size) if is_output_route and \
            (op.kind == "linear" or at.get("batched")) else "_"
    return f


def _param_fields(p) -> dict:
    if p is None:
        return {"p": "0"}
    return {"p": "1", "sigma": _o(p.sigma), "mu": _o(p.mu), "grown": _o(p.grown)}


def _query(fn: str, fields: dict) -> str:
    for k, v in fields.items():
        assert v and " " not in v, (k, v)
    return fn + " " + " ".join(f"{k}={v}" for k, v in fields.items())


class _Context:
    """A standalone rule context: the channel, the resolved multiplier and the assumptions of one call; it records
    the rule's `require_le` and `emit` calls."""

    def __init__(self, assumptions, channel="shared", factor=None, exact=None,
                 deviation_axis="", deviation=None):
        self.assumptions, self.channel, self._factor, self._exact = assumptions, channel, factor, exact
        self.requires, self.emits = [], []
        self.deviation_axis = deviation_axis
        self._deviation = deviation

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
        return self._deviation if axis == self.deviation_axis else None


def _expected(terms, requires=(), emits=()):
    return (tuple(terms), tuple(requires), tuple(emits))


PROPAGATED = (rules.Channel.PROP, rules.Channel.PROP_GROWN)


def _order_key(item) -> str:
    """Sort key of a term, a check ``(expr, bound)`` or an emit ``(channel, term)`` (``str``, so that a piecewise scale
    does not raise here)."""
    return str(tuple(getattr(x, "value", x) for x in item) if isinstance(item, tuple) else item)


def _distinct_sorted(items) -> list:
    """The distinct items in one fixed order."""
    kept = []
    for item in items:
        if item not in kept:
            kept.append(item)
    return sorted(kept, key=_order_key)


def merged_prop(by_channel: dict) -> tuple:
    """Python's answer to a query in the Lean model's `prop` channel: the merged max(PROP, PROP_GROWN) change (Lean
    reads it independently over depth, so it is below this answer on `LEAN_BELOW_MERGED`). Correspondence:
    * incoming: Lean's `dxs_p` (and a stream's `prop` value) is the merged change M; Python is run with M in BOTH
      incoming channels (one `rules.delta` call per channel, or one `_delta_terms` with both set to M);
    * outgoing: a term either run returns or emits into PROP or PROP_GROWN is a term of Lean's `prop` (a routing
      emit moves a term between the two halves, never out of the sum); an emit into any other channel is kept;
    * the answer is the distinct terms, checks and emits of the two runs in one fixed order: the consumers take a
      maximum or a conjunction, and the two runs repeat every term that no routing separates.
    ``by_channel`` maps each of `PROPAGATED` to that run's `_expected` triple (terms, requires, emits); `solve`'s
    per-channel term lists (emits already folded in) are passed as ``(terms, (), ())``."""
    terms, requires, emits = [], [], []
    for channel in PROPAGATED:
        returned, required, emitted = by_channel[channel]
        terms += [*returned, *(term for c, term in emitted if c in PROPAGATED)]
        requires += required
        emits += [(c, term) for c, term in emitted if c not in PROPAGATED]
    return _expected(_distinct_sorted(terms), _distinct_sorted(requires), _distinct_sorted(emits))


class _AtLeast(tuple):
    """A merged answer strictly above the Lean model's: ``lean`` is the answer the Lean model must give, exactly."""

    lean: tuple


@contextlib.contextmanager
def _lean_reading():
    """The Lean model's reading of the propagated change: independent over depth in both halves, init-map and
    grown-map terms kept together (PROP_GROWN read as PROP, no routing)."""
    depth_coherence = rules.depth_coherence
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rules, "acting_routes", lambda channel, decorrelates: (None, None))
        patch.setattr(rules, "depth_coherence", lambda channel, tied=False: depth_coherence(
            rules.Channel.PROP if channel == rules.Channel.PROP_GROWN else channel, tied))
        yield


# The op kinds whose merged `prop` answer can be strictly above the Lean model's (`_lean_reading`), each with the
# difference: there Lean's `prop` under-reads the engine. `_bounded` raises on any other kind, and
# `test_lean_below_merged_kinds_are_exercised` on an entry no query needs.
LEAN_BELOW_MERGED = {
    "residual": "PROP_GROWN adds the blocks' changes coherently over depth (aligned sum), Lean independently",
    "depth_push": "PROP_GROWN adds the pushed changes coherently over depth (aligned sum), Lean independently",
    "hyper_residual": "PROP_GROWN sums the writes and the mixing's change coherently over depth, Lean independently",
}


def _bounded(op, merged: tuple, lean: tuple) -> tuple:
    """``merged``, flagged `_AtLeast` (carrying ``lean``) where it is above the Lean model's answer."""
    if merged == lean:
        return merged
    # each Lean term is bounded by a merged one (a coherent depth sum replaces Lean's independent one: bigger, not more)
    assert all(any(t.le(m) for m in merged[0]) for t in lean[0]) and all(c in merged[1] for c in lean[1]) and (
        lean[2] == merged[2]), ("the merged answer must bound the Lean model's", lean, merged)
    assert op.kind in LEAN_BELOW_MERGED, f"{op.kind}: the merged answer is above the Lean model's; add a reason"
    flagged = _AtLeast(merged)
    flagged.lean = lean
    return flagged


def merged_change(by_channel: dict):
    """A tensor's merged propagated change, the maximum of its PROP and PROP_GROWN values (None: neither changes)."""
    return mono_max(merged_prop({c: ([by_channel[c]] if by_channel[c] is not None else [], (), ())
                                 for c in PROPAGATED})[0])


ERROR = "error"
VARIANTS = 2       # perturbed copies of every recorded call


def _shift(m, rng, axes):
    """m times a random monomial over ``axes`` (None stays None): breaks coincidences such as equal operand scales."""
    if m is None:
        return None
    return m + Mono.from_dict({ax: Fraction(rng.randint(-4, 4), rng.choice((1, 2, 4))) for ax in axes})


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


@contextlib.contextmanager
def _rule_window():
    """`window()`, and the rule-set arms (`semantics.record_branches`) taken inside it."""
    with window(), semantics.record_branches() as taken:
        try:
            yield
        finally:
            for sink in _RULE_ARMS:
                sink |= taken


def _factor_and_merge(op, fn: str, channel):
    """Whether the op reads a `factor`, and whether the query is in Lean's one `prop` channel (`merged_prop`)."""
    return "factor" in op.attrs, fn == "delta" and channel in PROPAGATED


def _call(impl: dict, fn: str, op, xs, dxs, g, p, factor, exact, a, channel,
          deviation_axis="", deviation=None):
    """One query line and its expected answer: the rule `fn` of rules.py (``impl[fn]``) called on these inputs."""
    has_factor, merged = _factor_and_merge(op, fn, channel)
    fields = {**_op_fields(op), **_assumption_fields(a), "xs": _l(xs)}
    if fn in ("forward", "delta"):
        fields.update(_param_fields(p), channel="prop" if merged else channel,
                      factor=_o(factor if has_factor else None), exact=_o(exact),
                      deviation_axis=deviation_axis or "-", deviation=_dev(deviation))
        if fn == "delta":
            fields.update(dxs=_l(dxs))
    elif fn == "backward":
        fields.update(_param_fields(p), factor=_o(factor), g=_m(g))
    else:
        fields.update(factor=_m(factor))
    expected = _expected_answer(impl, fn, op, xs, dxs, g, p, factor, exact, a, channel, deviation_axis, deviation,
                                has_factor=has_factor, merged=merged)
    return _query(fn, fields), expected


def _expected_answer(impl: dict, fn: str, op, xs, dxs, g, p, factor, exact, a, channel,
                     deviation_axis="", deviation=None, *, has_factor=None, merged=None):
    """The answer of `_call`'s rule: ``ERROR`` where the rule raises, `_Piecewise` where a term is piecewise."""
    if has_factor is None:
        has_factor, merged = _factor_and_merge(op, fn, channel)
    lean = None
    try:
        # the rule runs inside `window()`: the branches taken here are the ones the comparison exercises
        if fn in ("forward", "delta"):
            def run(channel):
                ctx = _Context(a, channel, factor if has_factor else None, exact, deviation_axis, deviation)
                out = (impl["forward"](op, xs, p, ctx) if fn == "forward" else impl["delta"](op, xs, dxs, p, ctx))
                return _expected(out, ctx.requires, ctx.emits)

            with _rule_window():
                if merged:
                    runs = {c: run(c) for c in PROPAGATED}
                    expected = merged_prop(runs)
                    with _lean_reading():
                        lean = merged_prop({**runs, rules.Channel.PROP: run(rules.Channel.PROP),
                                            rules.Channel.PROP_GROWN: _expected(())})
                else:
                    expected = run(channel)
        elif fn == "backward":
            with _rule_window():
                expected = _expected(impl["backward"](op, xs, g, p, factor, a))
        else:
            with _rule_window():
                expected = _expected([impl["param_activation"](op, xs, a, factor)])
    except Exception:            # noqa: BLE001  (the Lean model must fail too)
        expected = ERROR
    if expected != ERROR:
        terms, requires, emits = expected
        _l([*terms, *(m for pair in requires for m in pair), *(m for _, m in emits)])
        if merged:
            expected = _bounded(op, expected, lean)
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


def _declares_own_parameter_regime_read(op) -> bool:
    return op.param is not None and any(read.input_index is None for read in primitives.of(op).regime_reads(op))


def _record(args, queries: dict, variants: int = VARIANTS, memoise: bool = True) -> list:
    """Re-run the evaluation `args` with the four rules wrapped; add each call (and `variants` copies with every input
    scale shifted at random) to ``queries`` (query -> expected answer). A call with a piecewise scale among its inputs
    or results is added along rays (`_rays`): made again on the graph grown along each (`Graph.along`). ``memoise``
    skips a call repeating one already added."""
    real = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}
    owner = {id(op): args[0] for op in args[0].ops}      # the graph of each op (projected graphs included)
    grown: dict = {}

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

    def record(fn, op, xs, dxs, g, p, factor, exact, a, channel, checked):
        try:
            calls = [_call(real, fn, op, xs, dxs, g, p, factor, exact, a, channel)]
        except _Piecewise:
            calls = []
            for rates in _rays(_axes(op, *xs, *dxs, g, factor, exact, *((p.sigma, p.mu, p.grown) if p else ()))):
                h, hop, graph = along(op, rates)
                calls.append(_call(real, fn, hop, [_along(x, rates) for x in xs],
                                   [_along(d, rates) for d in dxs], _along(g, rates), _along_param(p, rates),
                                   _along(factor, rates), _along(exact, rates),
                                   solve._along_assumptions(a, rates, graph, h), channel))
        for q, expected in calls:
            if checked:
                assert expected != ERROR, q
                assert queries.setdefault(q, expected) == expected, q
            else:
                queries.setdefault(q, expected)
        return calls

    seen: set = set()       # the rules are deterministic: a call repeating one already added adds the same queries

    def add(fn, op, xs, dxs=(), g=None, p=None, factor=None, exact=None, a=Assumptions(), channel="shared"):
        call = fn, id(op), tuple(xs), tuple(dxs), g, p, factor, exact, a, channel
        if memoise and call in seen:
            return
        seen.add(call)
        (q, _), *_ = record(fn, op, xs, dxs, g, p, factor, exact, a, channel, checked=True)
        rng = random.Random(q)
        axes = _axes(op, *xs, *dxs, g, factor, exact, *((p.sigma, p.mu, p.grown) if p is not None else ()))
        for _ in range(variants):
            sh = lambda m: _shift(m, rng, axes)       # noqa: E731
            ps = None if p is None else rules.ParamScales(sh(p.sigma), sh(p.mu), sh(p.grown))
            sxs = [sh(x) for x in xs]
            record(fn, op, sxs, [sh(d) for d in dxs], sh(g), ps, sh(factor), sxs[0] if exact is not None else None,
                   a, channel, checked=False)
        if p is not None and not (fn == "forward" and _declares_own_parameter_regime_read(op)):
            # The Lean model cannot represent this malformed missing-scales call.
            record(fn, op, xs, dxs, g, None, factor, exact, a, channel, checked=False)

    def factor_of(op, ctx):
        return ctx.factor(op) if "factor" in op.attrs else None

    def forward(op, xs, p, ctx):
        # a pretrained weight's grown part is read through the op's delta rule, which a norm gives its input's exact
        # scale (evaluation reads the input scale itself)
        add("forward", op, xs, p=p, factor=factor_of(op, ctx), exact=xs[0] if xs else None, a=ctx.assumptions,
            channel=ctx.channel)
        return real["forward"](op, xs, p, ctx)

    replaying = []      # while set, `delta` is not recorded: the replay of a `delta_terms` row without its grown channel

    def delta(op, xs, dxs, p, ctx):
        if not replaying:
            add("delta", op, xs, dxs, p=p, factor=factor_of(op, ctx), exact=xs[0] if xs else None,
                a=ctx.assumptions, channel=ctx.channel)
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
        propagation_calls.append((scales, ctx, dict(streams), out))
        return out

    replayed: set = set()

    def delta_terms_query(graph, op, xs, change, live, frozen, a, factors):
        call = (id(op), tuple(xs), tuple(tuple(change[t].items()) for t in op.inputs), live, frozen, a,
                tuple(factors.items()))
        if call in replayed:
            return
        replayed.add(call)
        # replay on a fresh evaluation context (the same multipliers and assumptions)
        replay = solve._EvalContext(graph, a, factors)
        merged = {t: {**change[t], **dict.fromkeys(PROPAGATED, merged_change(change[t]))} for t in op.inputs}
        expected = real_terms(op, xs, merged, live, frozen, replay)
        fields = {**_op_fields(op), **_param_fields(live), **_assumption_fields(a),
                  "factor": _o(replay.factor(op)) if "factor" in op.attrs else "_", "exact": _o(xs[0] if xs else None),
                  "xs": _l(xs)}
        for c, key in (("shared", "dxs_s"), ("local", "dxs_l"), ("prop", "dxs_p")):
            fields[key] = _l([merged[t][c] for t in op.inputs])
        prop, _, _ = merged_prop({c: (expected[c], (), ()) for c in PROPAGATED})
        terms = (*expected["shared"], None, *expected["local"], None, *prop)
        answer = (terms, (), ())
        _l([m for m in terms if m is not None])
        replaying.append(True)
        try:
            with _lean_reading():
                lean_terms = real_terms(op, xs, merged, live, frozen, solve._EvalContext(graph, a, factors))
        finally:
            replaying.pop()
        lean_prop, _, _ = merged_prop({c: (lean_terms[c], (), ()) for c in PROPAGATED})
        if isinstance(_bounded(op, _expected(prop), _expected(lean_prop)), _AtLeast):
            answer = _AtLeast(answer)
            answer.lean = ((*expected["shared"], None, *expected["local"], None, *lean_prop), (), ())
        q = _query("delta_terms", fields)
        assert queries.setdefault(q, answer) == answer, q

    def delta_terms(op, xs, change, live, frozen, ctx):
        out = real_terms(op, xs, change, live, frozen, ctx)
        try:
            delta_terms_query(ctx.graph, op, xs, change, live, frozen, ctx.assumptions, ctx.factors)
        except _Piecewise:
            axes = _axes(op, *xs, *(v for t in op.inputs for v in change[t].values()),
                         *((live.sigma, live.mu, live.grown) if live else ()))
            for rates in _rays(axes):
                h, hop, graph = along(op, rates)
                delta_terms_query(h, hop, [_along(x, rates) for x in xs],
                                  {h.tensors[t.name]: {c: _along(v, rates) for c, v in change[t].items()}
                                   for t in op.inputs},
                                  _along_param(live, rates), _along_param(frozen, rates),
                                  solve._along_assumptions(ctx.assumptions, rates, graph, h),
                                  {name: _along(m, rates) for name, m in ctx.factors.items()})
        return out

    wrapped = {"forward": forward, "delta": delta, "backward": backward, "param_activation": param_activation}
    try:
        for name, fn in wrapped.items():
            setattr(rules, name, fn)
        solve._delta_terms = delta_terms
        solve._propagate = propagate
        solve._evaluated(*args)
    finally:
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
    derived = solve._evaluated(*args)
    return (graph, args[1], replace(solve.resolve_assumptions(graph, args[2]),
                                    propagation=provenance.derive_propagation(derived)), *args[3:])


def _sweep_values(answer: str) -> list:
    fields = dict(tok.split("=", 1) for tok in answer[3:].split(" "))
    return [[_parse_opt(v) for v in t.split("~")] for t in fields["vals"].split(";")] + [
        [_parse_opt(t.split(">")[1])] for t in fields["streams"].split("|") if t != "-"]


def _sweep_query(args, values_only: bool = False, calls=None):
    """The `sweep` query of the evaluation `args` and the Lean model's answer. A graph with an op kind of
    `LEAN_BELOW_MERGED` is also swept in `_lean_reading` (Lean's own); that answer must not be above the merged one
    and is the expected one, so that a sweep is never compared looser than the deltas it is made of."""
    if values_only:
        return _sweep_answer(args, True, calls)
    query, answer = _sweep_answer(args, False, calls)
    if not any(op.kind in LEAN_BELOW_MERGED for op in args[0].ops):
        return query, answer
    with _lean_reading():
        _, lean = _sweep_answer(_pinned(args), False, None)
    below, above = _sweep_values(lean[1]), _sweep_values(answer[1])
    assert len(below) == len(above) and all(
        len(l) == len(m) and all((x is None) == (y is None) and (x is None or x.le(y)) for x, y in zip(l, m))
        for l, m in zip(below, above)), ("the Lean reading of a sweep is above the merged one", lean, answer)
    return query, lean


def _sweep_answer(args, values_only: bool = False, calls=None) -> tuple[str, tuple]:
    """solve's own run of `_propagate` (every call recorded; the last one is the result), its convergence and the
    streams it ends with. ``values_only``: per tensor name (inputs, then op outputs), its forward scale and change per
    channel instead."""
    graph = args[0]
    assert calls is None or args[2].propagation is not None, "recorded calls are of the pinned evaluation"
    args = _pinned(args)
    captured = []
    real = solve._propagate

    def spy(g, scales, ctx, streams, *rest):
        out = real(g, scales, ctx, streams, *rest)
        captured.append((scales, ctx, dict(streams), out))
        return out

    if calls is None:
        solve._propagate = spy
        try:
            solve._evaluated(*args)
        finally:
            solve._propagate = real
        calls = captured
    # the last round of `solve._sweep`: the changes' convergence at the copies' final deviations
    calls = [c for c in calls if c[1].deviations is calls[-1][1].deviations]
    scales, ctx, streams_in, (fwd, change, updated) = calls[-1]
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    order = inputs + [op.output for op in graph.ops]
    if values_only:
        return {t.name: [fwd[t], change[t]["shared"], change[t]["local"], merged_change(change[t])] for t in order}
    assert len(order) == len(graph.tensors) == len(fwd), "every tensor is a graph input or one op's output"
    index = {t: i for i, t in enumerate(order)}
    encoded = []
    for op in graph.ops:
        name = op.param.name if op.param else None
        fields = {**_op_fields(op), **_param_fields(scales.get(name)), **_assumption_fields(ctx.assumptions),
                  "factor": _o(ctx.factor(op)) if "factor" in op.attrs else "_",
                  "exact": _o(fwd[op.inputs[0]]) if op.inputs else "_",
                  "in": ".".join(str(index[t]) for t in op.inputs) or "-",
                  "stream": _name(graph.stream_of(op.output).name) if op.kind in solve.STREAM_OPS else "_"}
        if op.kind == "hyper_residual":     # solve's copy deviations of the stream, read by the mixing's change
            axis = op.inputs[0].dims[0].name
            fields.update(deviation_axis=axis, deviation=_dev(ctx.deviation(op.inputs[0], axis)))
        encoded.append(quote(" ".join(f"{k}={v}" for k, v in fields.items()), safe=""))
    query = _query("sweep", {"n_in": str(len(inputs)), "strict": "0", "cap": str(solve.MAX_STREAM_ITERATIONS),
                             "ops": ",".join(encoded) or "-"})
    def merged(streams):
        return {k: merged_change(v) for k, v in streams.items()}

    converged = merged(updated) == merged(streams_in)
    final = streams_in if converged else updated
    vals = ";".join("~".join([_m(fwd[t]), _o(change[t]["shared"]), _o(change[t]["local"]),
                              _o(merged_change(change[t]))]) for t in order) or "-"
    streams = "|".join(f"{_name(k)}>{_o(merged_change(v))}" for k, v in final.items()) or "-"
    return query, ("sweep", f"ok iters={len(calls)} conv={int(converged)} vals={vals} streams={streams}")


def _sweep_queries(args, calls=None) -> list[tuple[str, tuple]]:
    """Query an evaluation directly or along the finite ray sample returned by `_rays`."""
    try:
        return [_sweep_query(args, calls=calls)]
    except _Piecewise:
        d = solve._evaluated(*args)
        axes = sorted({a for kind in (d.forward, d.delta) for v in kind.values() if isinstance(v, Envelope)
                       for a in v.axes})
        return [_sweep_query(_along_args(args, rates)) for rates in _rays(axes)]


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


@requires_lean
def test_sweep_carries_the_copy_deviations():
    """The stream's copy deviation (a value here) reaches Lean's sweep: the mixing change acts on it, not on the whole
    stream, so the stream converges as in solve; without the deviations Lean's sweep diverges."""
    args = _final_evaluation(GRAPHS["frontier_hyper_residual"](), ADAM, Assumptions())
    queries = dict(_sweep_queries(args))
    assert all("%20deviation%3D" in q for q in queries)
    assert all(e[1].split()[2] == "conv=1" for e in queries.values())
    assert not _mismatches(queries)
    dropped = {re.sub(r"%20deviation_axis%3D\w+%20deviation%3D(?:(?!%20|,).)*", "", q): e
               for q, e in queries.items()}
    assert all("deviation" not in q for q in dropped)
    assert _mismatches(dropped)


def _final_evaluation(graph: Graph, optimizer, assumptions: Assumptions, init_independent_of: tuple = ()):
    """Arguments of the exact evaluation `derive_for` ends with: `derive_for` itself runs (so the assumptions it
    fills in, structures, update ranks, init coherence, and coupling diagnostics are the real ones); the last
    evaluation of the graph itself is the final one. ``init_independent_of`` is passed to `derive_for`."""
    captured = []
    real = solve._evaluated

    def spy(g, scales, assumptions=Assumptions(), factors=None):
        if g is graph:
            captured.append((g, scales, assumptions, factors))
        return real(g, scales, assumptions, factors)

    solve._evaluated = spy
    try:
        solve.derive_for(graph, optimizer, assumptions, init_independent_of)
    finally:
        solve._evaluated = real
    return captured[-1]


def final_values(graph: Graph, optimizer, assumptions: Assumptions = Assumptions(),
                 init_independent_of: tuple = ()) -> dict[str, list]:
    """Per tensor name, its forward scale and shared, local and merged changes in the evaluation `derive_for` ends
    with: the values `sweep_builtin` has the Lean model check for the same arguments."""
    return _sweep_answer(_final_evaluation(graph, optimizer, assumptions, init_independent_of), values_only=True)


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
            return _l(v) if isinstance(v, list) else v if isinstance(v, str) else _o(v)

        def at(v, rates):
            return [at(x, rates) for x in v] if isinstance(v, list) else v if isinstance(v, str) else _along(v, rates)

        expected = _expect(fn, *fields.values())
        if expected == ERROR or not any(isinstance(m, Envelope) for m in expected[0]):
            queries[_query(name, {k: encode(v) for k, v in fields.items()})] = expected
            return
        monos = [m for v in fields.values() for m in (v if isinstance(v, list) else [v]) if isinstance(v, (list, Mono))]
        for rates in _rays(sorted({a for m in monos if m is not None for a in m.axes})):
            projected = {k: at(v, rates) for k, v in fields.items()}
            queries[_query(name, {k: encode(v) for k, v in projected.items()})] = _expect(fn, *projected.values())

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
                queries[_query("value_change_gains", {"size": _o(size), **_assumption_fields(a)})] = _expect(
                    rules.value_change_gains, size, a)
    for fi in sizes:
        for fo in sizes:
            for how in ["aligned", "independent", "sign", "flat", "1/2"]:
                for pos in (Mono(), P):
                    for rank in (None, Mono(), P):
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


def _frontier_mix_unit(queries: dict) -> None:
    graph = mix_graph()
    mixed = next(op.output for op in graph.ops if op.kind == "mix")
    args = _final_evaluation(graph, ADAM, Assumptions(init_coherent=(mixed,)))
    _record(args, queries)


def _frontier_depth_read_unit(queries: dict) -> None:
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                              update_ranks=(("read", USES_RANK),))
    xs = [Mono.of(width=Fraction(-2, 7)), Mono.of(depth=Fraction(3, 8))]
    for dxs, p in (([None, None], rules.ParamScales(None, Mono.of(batch=Fraction(-3, 10)), None)),
                   ([Mono.of(width=Fraction(2, 9)), None],
                    rules.ParamScales(None, None, Mono.of(positions=Fraction(-4, 9))))):
        queries.update(_direct_query(graph, "depth_read", "delta", xs, dxs=dxs, p=p, assumptions=assumptions))
    # a random query on a changed key, in the propagated channels (the init map's logit change)
    queries.update(_direct_query(graph, "depth_read", "delta", xs, dxs=[None, Mono.of(width=Fraction(-1, 5))],
                                 p=rules.ParamScales(Mono.of(width=Fraction(-1, 2)), None, None),
                                 assumptions=assumptions, channel="prop"))


def _frontier_grouped_routed_unit(queries: dict) -> None:
    graph = grouped_routed_graph()
    op = next(op for op in graph.ops if op.kind == "grouped")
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


def _builtin(queries: dict, name: str, args) -> None:
    """A sweep the Lean model also defines. Where solve's scales are piecewise, the Lean model's componentwise ones
    (on its own multi-axis graph) bound them globally; the separate `sweep` comparisons cover only `_rays`."""
    try:
        _, expected = _sweep_query(args)
        if any(op.kind in LEAN_BELOW_MERGED for op in args[0].ops):
            # the Lean model's reading is what solve's own sweep gives here, not only below it
            assert _sweep_answer(args)[1] == expected, ("solve's sweep differs from the Lean reading", name)
    except _Piecewise:
        expected = ("sweep_bound", _sweep_query(args, values_only=True))
    queries[_query("sweep_builtin", {"name": name, "strict": "0", "cap": str(solve.MAX_STREAM_ITERATIONS)})] = expected


def _slow_stream_args():
    """40 sweeps to converge along width (unconverged at a cap below 40); where depth grows too, the fixed point jumps
    at width = 4 depth (below it the stream never moves, above it the norm caps it): not one piecewise power law, so
    solve stops at its cap there and the Lean model's componentwise values are checked as a bound."""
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
    # concatenation, and a hand-written stream needing 40 sweeps (solve stops at 20, not converged)
    "mlp2_relu_muon": lambda: _final_evaluation(GRAPHS["mlp2_relu"](), MUON, Assumptions()),
    "mlp2_relu_muon_rank": lambda: _final_evaluation(GRAPHS["mlp2_relu"](), OPTS["muon_rank"], Assumptions()),
    "ngpt_sphere": lambda: _final_evaluation(GRAPHS["deep_normalized_logit"](), OPTS["ngpt"], Assumptions()),
    "cat_norm_adam": lambda: _final_evaluation(M.cat_norm(), ADAM, Assumptions()),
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
    "frontier_shortconv_growing": (("frontier_shortconv_growing",), _frontier_shortconv_growing_unit),
    "frontier_variants": (("frontier_delta_rule", "frontier_hyper_residual"),
                          lambda queries: queries.update(_frontier_variant_queries())),
    "coherent_averages": ((), lambda queries: queries.update(_coherent_average_queries())),
}


def _units(graphs=None, builtin: bool = True) -> list:
    """The independent pieces of `collect`, in its order: a (graph, assumptions, optimizer) cell of the grid, then
    the named extras."""
    units: list = [(gname, aname, oname)
                   for gname in GRAPHS if graphs is None or gname in graphs
                   for aname in ASSUME if aname == "default" or gname in FULL
                   for oname in OPTS if oname in SLOW.get(gname, OPTS) and not (oname in RANK_OPTS and gname not in RANKED)]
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


def collected():
    """The collected queries, failures and branches (None without `sys.monitoring`): the queries,
    the derivations skipped and the branches (`tests.branch_coverage.Arm`, taken or not) of the rules while the
    queries' expected answers were computed."""
    queries, failed, arms, _ = _attribute_summary()
    return queries, failed, arms


@pytest.mark.skipif(not HAVE_MONITORING, reason="branch recording needs sys.monitoring (Python 3.12+)")
def test_every_branch_of_a_modelled_rule_is_exercised():
    from tests.test_rulecheck import GROWN_PART, UNEXERCISED_BRANCHES
    queries, failed, arms = collected()
    assert not failed, failed
    taken = {arm.key: was_taken for arm, was_taken in arms}
    assert len(taken) == len(arms), "two branches with the same source text in one function: key them apart"
    # the universe did not collapse: the rules' dispatchers, the primitives' own rules and the grown-part branch are in
    assert taken[GROWN_PART] is True
    files = {arm.file.rsplit("/", 1)[-1] for arm, _ in arms}
    assert {"rules.py", "attend.py", "dropout.py", "pool.py"} <= files, files
    missing = {arm.key: arm for arm, was_taken in arms if not was_taken}
    unlisted = sorted(set(missing) - set(UNEXERCISED_BRANCHES))
    assert not unlisted, ("branches of the modelled rules no differential query reaches (add a graph or a query that "
                          "does, or list them in UNEXERCISED_BRANCHES with a reason):\n"
                          + "\n".join(f"  {missing[key]}\n    key = {key}" for key in unlisted))
    stale = sorted(set(UNEXERCISED_BRANCHES) - set(missing))
    assert not stale, f"UNEXERCISED_BRANCHES lists branches that are exercised or gone (remove them): {stale}"
    assert all(UNEXERCISED_BRANCHES.values())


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
    # Python also runs the branches on a channel the model does not have (`lean_view`), which Lean does not read
    python_only = {(key[1], numbers[key[2]], key[3]) for rs in rule_sets()
                   for key in set(arms(rs, view=lambda n: n)) - set(arms(rs))}
    taken = {key[1:] for key in _attribute_summary()[3]} - python_only
    assert taken <= set(labels)
    missing = {labels[key] for key in set(labels) - taken}
    unlisted = sorted(missing - set(UNEXERCISED_RULE_ARMS))
    assert not unlisted, "rule-set branches no differential query reaches:\n" + "\n".join(map(str, unlisted))
    stale = sorted(set(UNEXERCISED_RULE_ARMS) - missing)
    assert not stale, f"UNEXERCISED_RULE_ARMS lists arms that are exercised or gone: {stale}"
    assert all(UNEXERCISED_RULE_ARMS.values())


@pytest.mark.skipif(not HAVE_MONITORING, reason="branch recording needs sys.monitoring (Python 3.12+)")
def test_the_gate_catches_a_rule_branch_no_query_reaches():
    """The drift T5 introduced: `rules.forward` gained a branch for a pretrained weight's grown part, no differential
    graph had a pretrained weight, and nothing flagged it. Without a pretrained graph among the queries the gate sees
    that branch unexercised; with one it is exercised."""
    from tests.test_rulecheck import GROWN_PART
    modules, functions = recorder_scope()

    def taken(graphs):
        with BranchRecorder(modules, functions) as recorder:
            collect(graphs, builtin=False)
        return {arm.key: was_taken for arm, was_taken in recorder.arms()}

    assert taken(("mlp2_relu",))[GROWN_PART] is False
    assert taken(("mlp2_relu", "pretrained_mlp"))[GROWN_PART] is True


def _bounds(answer: str, values: dict) -> bool:
    """Whether a `sweep` answer's values bound ``values`` (solve's, piecewise) from above on every ray."""
    fields = dict(tok.split("=", 1) for tok in answer[3:].split(" ")) if answer.startswith("ok ") else {}
    lean = [[_parse_opt(v) for v in t.split("~")] for t in fields.get("vals", "-").split(";")]
    return len(lean) == len(values) and all(
        len(l) == len(v) and all((a is None) == (b is None) and (a is None or b.le(a)) for a, b in zip(l, v))
        for l, v in zip(lean, values.values()))


def _lean_form(q: str, answer: tuple) -> tuple:
    """Lean's answer in the form of the merged one: its `prop` terms (and checks, emits) distinct and in one order."""
    terms, requires, emits = answer
    if q.startswith("delta_terms "):
        end = max(i for i, t in enumerate(terms) if t is None) + 1
        return (terms[:end] + tuple(_distinct_sorted(terms[end:])), requires, emits)
    if q.startswith("delta ") and " channel=prop " in q:
        return tuple(tuple(_distinct_sorted(part)) for part in answer)
    return answer


def _agrees(q: str, expected: tuple, answer: str) -> bool:
    """Lean's answer against the expected one: equal, or, where the merged answer is strictly above the Lean model's
    (`_AtLeast`), equal to the Lean model's own answer (never merely below the merged one)."""
    if not answer.startswith("ok "):
        return False
    lean = _lean_form(q, _parse_answer(answer))
    return lean == (expected.lean if isinstance(expected, _AtLeast) else expected)


def _mismatches(queries: dict) -> list[str]:
    lines = list(queries)
    return [f"{q[:300]}\n  python: {str(queries[q])[:2000]}\n  lean:   {ans[:2000]}"
            for q, ans in zip(lines, _run_lean(lines))
            if (not ans.startswith("error") if queries[q] == ERROR
                else ans != queries[q][1] if queries[q][0] == "sweep"
                else not _bounds(ans, queries[q][1]) if queries[q][0] == "sweep_bound"
                else not _agrees(q, queries[q], ans))]


def test_lean_below_merged_kinds_are_exercised():
    queries, _, _ = collected()
    bounded = [q for q, expected in queries.items() if isinstance(expected, _AtLeast)]
    kinds = {q.split(" kind=", 1)[1].split(" ", 1)[0] for q in bounded}
    assert kinds == set(LEAN_BELOW_MERGED), kinds
    assert all(LEAN_BELOW_MERGED.values())


def _regime_evaluator_query(xs, saturates: bool):
    graph = Graph()
    dim = graph.dim("hidden", width=1)
    op = graph.act(graph.input("x", dim), "relu").producer
    fields = {**_op_fields(op), **_assumption_fields(Assumptions()), "xs": _l(xs),
              "saturates": "1" if saturates else "0"}
    ctx = _Context(Assumptions())
    rule_set = RuleSet("regime_probe", Regime(0, "input", saturates, Input(1)), NOTHING, ())
    try:
        expected = _expected(semantics.forward(rule_set, op, xs, None, ctx), ctx.requires, ctx.emits)
    except Exception:  # noqa: BLE001  (the Lean evaluator must reject the same missing gain)
        expected = ERROR
    return _query("eval_regime", fields), expected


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


@requires_lean
def test_lean_rule_model_equals_rules_py():
    queries, failed, _ = collected()
    lines = list(queries)
    mismatches = _mismatches(queries)
    counts: dict = {}
    for q in lines:
        fn = q.split(" ", 1)[0]
        counts[fn] = counts.get(fn, 0) + 1
    print(f"{len(lines)} distinct queries {counts}; derivations skipped: {failed}")
    assert not mismatches, f"{len(mismatches)} disagreements, first ones:\n" + "\n".join(mismatches[:10])
    # every op kind and every channel of every rule was exercised
    kinds = {q.split(" kind=", 1)[1].split(" ", 1)[0] for q in lines if " kind=" in q}
    from tests.test_rulecheck import MODELLED_KINDS
    assert kinds >= MODELLED_KINDS, kinds
    assert all(any(q.startswith("delta ") and f" channel={c} " in q for q in lines)
               for c in ("shared", "local", "prop", "noise", "example_noise"))
    # dropout in every rule direction, per coordinate and per example, and the noise channels' rules of other ops
    for fn in ("forward", "delta", "backward"):
        for per in ("coordinate", "example"):
            assert any(q.startswith(fn + " ") and " kind=dropout " in q and f" per={per} " in q
                       for q in lines), (fn, per)
    assert any(q.startswith("delta ") and " channel=noise " in q and " kind=linear " in q for q in lines)
    assert any(q.startswith("delta ") and " channel=example_noise " in q and " kind=residual " in q for q in lines)
    # weight reuse (init-coherent ops) and capped Muon ranks occur among the queries
    assert any(" ic=" in q and " ic=_ " not in q and " ic=- " not in q for q in lines)
    assert any(" ur=" in q and " ur=- " not in q for q in lines)
    # coherent averages: read by the op they name, and named for another op (each kind both ways)
    for kind in ("attend", "pool", "delta_rule", "route", "depth_read"):
        assert any(q.startswith("forward ") and f" kind={kind} " in q and " ca=- " not in q and " ca=other " not in q
                   for q in lines), kind
        assert any(q.startswith("forward ") and f" kind={kind} " in q and " ca=other " in q for q in lines), kind
    # the whole propagation: every derivation's sweep, residual streams iterated to their fixed point
    sweeps = [queries[q][1] for q in lines if q.startswith("sweep ")]
    assert len(sweeps) == len({q.split(" ops=", 1)[1] for q in lines if q.startswith("sweep ")})
    assert any(" iters=1 " not in a and " conv=1 " in a for a in sweeps), "a stream needed more than one sweep"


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
    from tensor_engine.primitives import residual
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
    from tensor_engine.primitives.dropout import Dropout
    assert not _mismatches(_dropout_queries())
    with monkeypatch.context() as m:
        m.setattr(Dropout, "noise_channel", lambda self, op: rules.Channel.NOISE)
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
        # Check weighted and absent input changes.
        graph = depth_stack_graph()
        op = next(op for op in graph.ops if op.kind == "depth_stack")
        ctx = solve._EvalContext(graph, Assumptions(), {})
        assert rules.delta(op, [Mono.of(width=2)], [Mono.of(width=1, depth=3)], None,
                           ctx) == [Mono.of(width=1, depth=2)]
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


@pytest.mark.parametrize("coefficient", (Fraction(0), Fraction(1)))
@requires_lean
def test_comparison_sees_depth_stack_weight_dropped_or_reversed(coefficient, monkeypatch):
    """The nonempty delta queries reject both omission and reversal of the uniform depth coefficient."""
    original = claims.DEPTHMIX_UNIFORM_WEIGHTS
    changed_claim = replace(original, terms=((('sources', coefficient),),))
    patch_everywhere(monkeypatch, "DEPTHMIX_UNIFORM_WEIGHTS", original, changed_claim)
    queries: dict = {}
    _record(_final_evaluation(depth_stack_graph(), ADAM, Assumptions()), queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith("delta ") and " kind=depth_stack " in q and " dxs=_" not in q}
    assert selected
    assert _mismatches(selected)


NEW_KIND_GRAPHS = {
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
    args = _final_evaluation(NEW_KIND_GRAPHS[kind](), ADAM, Assumptions())
    queries: dict = {}
    _record(args, queries)
    selected = {q: answer for q, answer in queries.items()
                if q.startswith(direction + " ") and f" kind={kind} " in q}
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
    _record(args, changed)
    changed = {q: answer for q, answer in changed.items()
               if q.startswith(direction + " ") and f" kind={kind} " in q}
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
    _record(args, queries, variants=0)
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
    _record(args, changed, variants=0)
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


def _direct_query(graph, kind, fn, xs, *, dxs=None, p=None, assumptions=None, channel="shared",
                  deviation_axis="", deviation=None, expected_error=False) -> dict:
    """One nondegenerate primitive query, without relying on the solver's selected scales."""
    op = next(op for op in graph.ops if op.kind == kind)
    a = assumptions or Assumptions()
    q, expected = _call({fn: getattr(rules, fn)}, fn, op, xs, dxs, Mono.of(batch=Fraction(-1, 7)), p,
                        Mono.of(depth=Fraction(-1, 11)), None, a, channel, deviation_axis, deviation)
    assert (expected == ERROR) == expected_error
    return {q: expected}


def _coherent_average_queries() -> dict:
    """Each averaging primitive's forward with its average read coherent (`Assumptions.coherent_averages`), and with
    another op's average read coherent (its own read as before)."""
    queries = {}
    for graph, kind, p in ((GRAPHS["attn_plain"](), "attend", None),
                           (random_bias_pool_graph(), "pool", rules.ParamScales(Mono(), None, None)),
                           (delta_rule_variant(decay="absent", erase=False), "delta_rule", None),
                           (route_graph(), "route", None),
                           (attnres_graph(), "depth_read", rules.ParamScales(None, None, None))):
        op = next(op for op in graph.ops if op.kind == kind)
        xs = [Mono.of(width=Fraction(-1, 2 + i)) for i in range(len(op.inputs))]
        for named in (op.output.name, "other"):
            queries.update(_direct_query(graph, kind, "forward", xs, p=p,
                                         assumptions=Assumptions(coherent_averages=(named,))))
    return queries


def _frontier_variant_queries() -> dict:
    """Direct calls expose each structural scan/stream branch and each input's first-order contribution."""
    queries = {}
    delta_cases = (
        (delta_rule_variant(decay="scalar"), Assumptions(gradient_scale="init")),
        (delta_rule_variant(decay="absent", erase=False), Assumptions()),
        (delta_rule_variant(same_qk=True), Assumptions()),
        (delta_rule_variant(gap=True), Assumptions()),
        (delta_rule_variant(transform="identity"), Assumptions()),
        (delta_rule_variant(transform="relu"), Assumptions()),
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
    and the geometric-memory deviation channel."""
    queries = {}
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
                                             deviation_axis=axis, deviation=[Mono.of(depth=Fraction(-3, 8))]))
            queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes))
            # exact copies: the mixing change annihilates them
            queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, deviation_axis=axis,
                                         deviation=[]))
        # a write change and a mixing change in the propagated channel (Lean's merged `prop`)
        for changes in ([None, None, Mono.of(batch=Fraction(-1, 4)), None], [None, dxs[1], None, None]):
            queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=changes, channel="prop"))
        for scale in ("init", "training"):
            queries.update(_direct_query(graph, "hyper_residual", "backward", xs,
                                         assumptions=Assumptions(gradient_scale=scale)))
        # a deviation along another copy axis takes the depth-summed path
        queries.update(_direct_query(graph, "hyper_residual", "delta", xs, dxs=dxs, channel="deviation",
                                     deviation_axis="d", deviation=[Mono.of(depth=Fraction(-3, 8))]))
    queries.update(_hyper_residual_defect_queries(xs))
    return queries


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


def test_merged_prop_is_the_distinct_union_of_both_runs():
    PROP, GROWN, LOCAL = rules.Channel.PROP, rules.Channel.PROP_GROWN, rules.Channel.LOCAL
    a, b, c, d = Mono.of(width=1), Mono.of(depth=1), Mono.of(batch=1), Mono.of(positions=1)
    check = (a, Mono())
    runs = {PROP: ((a, b), (check,), ((GROWN, c), (LOCAL, a))), GROWN: ((b, d), (check,), ((PROP, a),))}
    assert merged_prop(runs) == _expected(_distinct_sorted([a, b, c, d]), [check], [(LOCAL, a)])
    assert merged_prop({PROP: runs[GROWN], GROWN: runs[PROP]}) == merged_prop(runs)
    assert merged_change({PROP: a, GROWN: b}) == mono_max([a, b])


def test_merged_prop_keeps_a_value_only_the_grown_channel_has():
    PROP, GROWN = rules.Channel.PROP, rules.Channel.PROP_GROWN
    grown = Mono.of(depth=Fraction(1, 2))
    assert merged_change({PROP: None, GROWN: grown}) == grown
    assert merged_change({PROP: None, GROWN: None}) is None
    only_grown = {PROP: ((), (), ()), GROWN: ((grown,), (), ())}
    assert only_grown[GROWN][0] and not only_grown[PROP][0]
    assert merged_prop(only_grown)[0] == (grown,)
    # through a rule: a random matrix's grown action is routed to PROP_GROWN, whichever channel the change arrives in
    op = next(op for op in GRAPHS["mlp2_relu"]().ops if op.kind == "linear")
    xs, dxs = [Mono()], [Mono.of(batch=1)]
    p = rules.ParamScales(Mono.of(width=-1), None, Mono.of(depth=1))
    run = lambda channel: rules.delta(op, xs, dxs, p, _Context(Assumptions(), channel, Mono()))       # noqa: E731
    only_grown = [t for t in run(GROWN) if t not in run(PROP)]
    assert only_grown, "the grown action is routed away from the PROP channel"
    (query, expected), (same_query, same_expected) = (
        _call({"delta": rules.delta}, "delta", op, xs, dxs, None, p, Mono(), None, Assumptions(), c) for c in (PROP, GROWN))
    assert (query, expected) == (same_query, same_expected) and " channel=prop " in query
    assert all(t in expected[0] for t in only_grown)


def test_bounded_flags_a_merged_answer_above_the_lean_one_and_agrees_only_on_the_lean_answer():
    from types import SimpleNamespace
    residual, linear = SimpleNamespace(kind="residual"), SimpleNamespace(kind="linear")
    a, b = Mono.of(width=1), Mono.of(depth=1)
    lean, merged = _expected([a]), _expected([a, b])
    assert not isinstance(_bounded(residual, lean, lean), _AtLeast)
    flagged = _bounded(residual, merged, lean)
    assert isinstance(flagged, _AtLeast) and flagged == merged and flagged.lean == lean
    with pytest.raises(AssertionError, match="must bound"):
        _bounded(residual, _expected([b]), lean)
    with pytest.raises(AssertionError, match="add a reason"):
        _bounded(linear, merged, lean)
    query = "delta kind=residual channel=prop"

    def answer(*terms):
        return f"ok terms={_l(terms)} req=- emit=-"

    assert _agrees(query, flagged, answer(a))                  # the Lean model's own answer
    assert not _agrees(query, flagged, answer())               # empty: below it
    assert not _agrees(query, flagged, answer(b))              # below the merged one, not the Lean model's
    assert not _agrees(query, flagged, answer(a, b))           # the merged answer: above the Lean model's
    assert _agrees(query, lean, answer(a)) and not _agrees(query, lean, answer(a, b))


@requires_lean
def test_hyper_residual_delta_reads_the_deviation_and_the_defect(monkeypatch):
    """Lean's model matches the mixing change's action on the stream's deviation and, with a column defect, on its mean;
    the contract rejects reading the change on the whole stream."""
    assert not _mismatches(_hyper_residual_queries())
    real = rules.delta

    def without_deviation(op, xs, dxs, p, ctx):
        if op.kind == "hyper_residual":
            ctx._deviation = None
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
    assumptions = Assumptions(init_coherent=(op.output,) if coherent else (), activation_alignment=alignment)
    xs = [Mono.of(width=Fraction(-1, 5)), Mono.of(depth=Fraction(2, 7))]
    forward = _direct_query(graph, "mix", "forward", xs, p=None, assumptions=assumptions)
    delta = _direct_query(graph, "mix", "delta", xs,
                          dxs=[Mono.of(width=Fraction(3, 8)), None], assumptions=assumptions)
    assert not _mismatches({**forward, **delta})

    real_forward = rules.forward
    real_delta = rules.delta

    def swapped_forward(current, values, scales, ctx):
        if current.kind == "mix":
            marked = () if coherent else (current.output,)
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
    """Both query-change paths resolve the per-use hard-use rank cap like the Lean model."""
    graph = partial_depth_read_graph()
    assumptions = Assumptions(activation_alignment="independent", update_alignment="flat",
                              update_ranks=(("read", USES_RANK),))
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
        tuple((name, coefficient) for name, coefficient in term if name != "taps") for term in original.terms))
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


class _AttributeReads(dict):
    """Record lookups, including absent keys, only while a rule executes."""

    def __init__(self, attrs, reads):
        super().__init__(attrs)
        self.reads = reads

    def __getitem__(self, key):
        self.reads.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.reads.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.reads.add(key)
        return super().__contains__(key)


def _attribute_rule_args(impl, op):
    assumptions = (*ASSUME.values(), Assumptions(propagation=Propagation(default=None)))
    ranks = ((op.param.name, USES_RANK),) if op.param else ()
    variants = [replace(a, update_alignment=alignment, update_ranks=ranks)         # `replace` is the generator's cost
                for a in assumptions for alignment in ("aligned", "sign", "flat")]
    xs = [Mono.of(depth=Fraction(i + 1, 7)) for i in range(len(op.inputs))]
    dxs = [Mono.of(batch=Fraction(i + 1, 5)) for i in range(len(op.inputs))]
    for fn in impl:
        for variant in variants:
            for scales in (rules.ParamScales(Mono.of(width=-5), Mono(), None),
                           rules.ParamScales(None, None, Mono()), None):
                for channel in solve.CHANNELS if fn == "delta" else ("shared",):
                    yield impl, fn, op, list(xs), list(dxs), Mono(), scales, Mono(), Mono(), variant, channel


class _RecordedAttrs:
    """Data descriptor standing in for an owner's ``attrs`` instance attribute: wraps it while a rule executes."""

    def __init__(self, active_reads):
        self.active_reads = active_reads

    def __get__(self, owner, cls=None):
        if owner is None:
            return self
        try:
            value = vars(owner)["attrs"]
        except KeyError:
            raise AttributeError("attrs") from None
        reads = self.active_reads[0]
        return value if reads is None else _AttributeReads(value, reads.setdefault(owner, set()))

    def __set__(self, owner, value):
        vars(owner)["attrs"] = value

    def __delete__(self, owner):
        try:
            del vars(owner)["attrs"]
        except KeyError:
            raise AttributeError("attrs") from None


@contextlib.contextmanager
def _attribute_accesses(active_reads):
    """Record every ``attrs`` read of a graph object (`Op` declares ``attrs``, and `Tensor` reads its producer's; the
    descriptor is installed on every graph class so a test's own ``attrs`` owner is tracked too) while
    ``active_reads`` is set, through a descriptor only on that name: every other attribute access keeps the
    interpreter's own path."""
    graph_module = importlib.import_module("tensor_engine.graph")
    with pytest.MonkeyPatch.context() as patch:
        for cls in vars(graph_module).values():
            if isinstance(cls, type) and cls.__module__ == graph_module.__name__:
                patch.setattr(cls, "attrs", _RecordedAttrs(active_reads), raising=False)
        yield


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


def _call_with_attribute_reads(args, reads, active_reads):
    return _call(_instrumented(args[0], args[1], reads, active_reads), *args[1:])


def _replay_attribute_reads(args, reads, active_reads):
    """Add the reads of ``args``' rule to ``reads``; its query is not serialized (the replay compares no answer)."""
    return _expected_answer(_instrumented(args[0], args[1], reads, active_reads), *args[1:])


def _build_attribute_corpus(units=None):
    """The corpus of these ``units`` of `collect` (default all): its queries, failures, branch arms, the rule calls
    with the attributes each read, and the rule-set arms."""
    gather = collect if units is None else (lambda: _collect_units(units))
    calls = {}
    snapshots = {}
    real = _call
    module = importlib.import_module(__name__)
    active_reads = [None]

    def record(*args):
        reads = {}
        module._call = real       # instrument only the rule, excluding serialization's own attribute accesses
        try:
            result = _call_with_attribute_reads(args, reads, active_reads)
        finally:
            module._call = record
        original = args[2]
        versions = snapshots.setdefault(id(original), [])
        state = {owner: owner.attrs.copy() for owner in (*reads, original)}
        version = next((version for version in versions if version[0] == state), None)
        if version is None:
            op, owners = copy.deepcopy((original, tuple(state)))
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
    _RULE_ARMS.append(rule_arms)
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
    return queries, failed, arms, tuple(calls.values()), frozenset(rule_arms)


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


def _corpus_task(graphs, builtin: bool, lo: int, hi: int):
    """The corpus of ``_units(graphs, builtin)[lo:hi]``: (queries, failures, arms, rule arms by node number, its calls
    in chunks), each chunk pickled on its own with its sources numbered from ``lo * TASK_NUMBERS``."""
    queries, failed, arms, calls, rule_arms = _build_attribute_corpus(_units(graphs, builtin)[lo:hi])
    numbers = _node_numbers()
    rule_arms = frozenset((name, direction, numbers[node_id], arm) for name, direction, node_id, arm in rule_arms)
    chunks, sources = [], {}
    for start in range(0, len(calls), CALLS_PER_CHUNK):
        out = io.BytesIO()
        _SourcePickler(out, sources, lo * TASK_NUMBERS).dump(calls[start:start + CALLS_PER_CHUNK])
        chunks.append(out.getvalue())
    disk_cache.check_keyed()
    return queries, failed, arms, rule_arms, chunks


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


def _build_corpus_payloads(graphs=None, builtin: bool = True, workers: int | None = None,
                           per_task: int = UNITS_PER_TASK) -> bytes:
    """The corpus of the units of `collect` (``graphs``, ``builtin``): its summary and its calls in chunks, each pickled
    on its own, after a header of the part count and the parts' lengths. The units are independent: up to ``workers``
    processes (default: every core available; the xdist workers that need the corpus wait on its lock meanwhile) build
    runs of ``per_task`` and the results merge in order."""
    count = len(_units(graphs, builtin))
    runs = [(lo, min(lo + per_task, count)) for lo in range(0, count, per_task)]
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(workers or cores, len(runs))
    if workers <= 1:
        results = [_corpus_task(graphs, builtin, lo, hi) for lo, hi in runs]
    else:
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_corpus_task, graphs, builtin, lo, hi) for lo, hi in runs]
            done, pending = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_EXCEPTION)
            if pending:             # a run failed: drop the runs not started and raise its error
                pool.shutdown(cancel_futures=True)
                for future in done:
                    future.result()
            results = [future.result() for future in futures]
    queries: dict = {}
    for part, *_ in results:
        for query, expected in part.items():
            assert queries.setdefault(query, expected) == expected, query
    failed = [line for _, part, *_ in results for line in part]
    arms = _merged_arms([arms for _, _, arms, *_ in results])
    rule_arms = frozenset().union(*(rule_arms for *_, rule_arms, _ in results))
    parts = [pickle.dumps((queries, failed, arms, rule_arms)), *(chunk for *_, chunks in results for chunk in chunks)]
    del queries, failed, arms, rule_arms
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


@cache
def _attribute_corpus_payloads():
    """The corpus' summary pickle and call chunks, built once per run (`tests.disk_cache`)."""
    return _split_corpus_payloads(disk_cache.payload("corpus", f"{__name__}:_build_corpus_payloads"))


def _loaded(payload):
    with _gc_paused():
        return pickle.loads(payload)


def _attribute_summary():
    """A fresh copy of the corpus' queries, failures, branches and rule-set arms, without its calls."""
    return _loaded(_attribute_corpus_payloads()[0])        # the payloads are built before the load's gc pause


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
    return _calls_of(_attribute_corpus_payloads()[1])


@pytest.mark.slow
def test_attribute_discovery_query_paths_cover_corpus_assumptions():
    queries = _attribute_summary()[0]
    scales, capped, uses_rank, channels = set(), False, False, set()
    for args, _ in _attribute_calls():                      # `_call`'s positional assumptions and channel
        assumptions = args[9]
        scales.add(assumptions.gradient_scale)
        capped |= any(rank != USES_RANK for _, rank in assumptions.update_ranks)
        uses_rank |= any(rank == USES_RANK for _, rank in assumptions.update_ranks)
        if args[1] == "delta":
            channels.add(args[10])
    assert _attribute_corpus_payloads() is _attribute_corpus_payloads()
    again = _attribute_summary()[0]
    assert again == queries and again is not queries
    assert scales >= {"init", "training"}
    assert capped
    assert uses_rank
    assert channels == set(rules.Channel)


@pytest.mark.slow
def test_attribute_corpus_preserves_mutated_query_owners():
    states = {}
    for args, _ in _attribute_calls():
        op = args[2]
        if op.kind == "linear":
            states.setdefault(id(op.output.source), set()).add("support_over" in op.attrs)
    assert {False, True} in states.values()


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
                except _Piecewise:
                    continue
                assert answer == _expected_answer(*args)
                compared += 1
                errors += answer == ERROR
    assert compared > 500 and 0 < errors < compared


def _attribute_supplemental_calls():
    impl = {name: getattr(rules, name) for name in ("forward", "delta", "backward", "param_activation")}
    factories = [*GRAPHS.values(), growing_mix_graph, depth_push_graph, routed_linear_graph,
                 asymmetric_grouped_graph]
    graphs = [factory() for factory in factories]
    candidates = [(graph, op) for graph in graphs for op in graph.ops]
    return candidates, tuple(args for _, op in candidates for args in _attribute_rule_args(impl, op))


def _encoding_witness(key, args, owner, values, fields):
    """A witness that ``key``'s attribute changes the answer of the call ``args`` (``owner``'s attribute set to each of
    a pair of values), or None where this context has none."""
    _, attr = key
    op = args[2]
    graph = Graph()
    saved = owner.attrs.copy()
    try:
        if attr == "support_over":
            if not op.param.out_dims:
                return None
            pair = (None, op.param.out_dims[0])
            owner.attrs["support"] = Mono()
        elif attr in {"over", "kernel", "block", "rows", "targets"}:
            pair = (graph.dim(f"encoding_a_{len(graph.dims)}", width=1),
                    graph.dim(f"encoding_b_{len(graph.dims)}", width=3))
        else:
            pair = values.get(attr, (Mono(), Mono.of(width=1)))
        if attr in {"over", "targets"}:          # mutated in the representation the op stores (a dim, or dims)
            pair = tuple(Reduction((value,)) if owner.kind == "norm" else
                         (value,) if isinstance(saved.get(attr), tuple) else value for value in pair)
        calls = []
        try:
            # queries are serialized only where the answers differ: a pair rejected on its answers is rejected by
            # `_call` too (`_call` answers what `_expected_answer` does, and raises `_Piecewise` only into None)
            answers = []
            for value in pair:
                owner.attrs[attr] = value
                answers.append(_expected_answer(*args))
            if answers[0] == answers[1] or ERROR in answers:
                return None
            for value in pair:
                owner.attrs[attr] = value
                calls.append(_call(*args))
        except _Piecewise:
            return None                       # no witness here: this context's mutated answer is piecewise
        field = fields.get(attr, attr)
        if attr == "over" and op.kind == "mix":
            field = "summed"
        encoded = []
        for value in pair:
            if attr in {"over", "kernel", "block", "rows", "support_over", "targets"}:
                if isinstance(value, tuple):
                    size = total_size(value)
                else:
                    size = value.size if value is not None else None
                if attr == "over" and op.kind == "mix":
                    size = op.inputs[1].size - size
                encoded.append(_o(size))
            elif attr == "transform":
                encoded.append(str(int(inserts_constant(value))))
            elif isinstance(value, bool):
                encoded.append(str(int(value)))
            elif isinstance(value, Mono):
                encoded.append(_m(value))
            elif isinstance(value, tuple):
                encoded.append("|".join(value))
            else:
                encoded.append(value)
        return args, owner, owner.attrs.copy(), attr, pair, field, encoded
    finally:
        owner.attrs.clear()
        owner.attrs.update(saved)


def _build_attribute_encoding_witnesses(*, trust_recorded_reads=False):
    """A witness per (kind, attribute) the rules read. The calls stream through once: the first context of a key with
    a witness is kept, the others are dropped, so no more than a chunk of calls is in memory."""
    from tests.test_rulecheck import MODELLED_KINDS, NOT_MODELLED_UPSTREAM_ATTRIBUTES

    reads = {kind: set() for kind in MODELLED_KINDS}
    values = {
        "per": ("coordinate", "example"), "normalized": (False, True), "normalize": (False, True),
        "fn": ("identity", "sigmoid"), "norm_kind": ("rms", "l2"),
        "batched": (False, True), "transpose": (False, True), "erase": (False, True),
        "slots": (("q", "k", "v", "beta", "decay"), ("q", "k", "v", "decay", "beta")),
        "transform": (("pad", (1, 1), 0), ("pad", (1, 1), 0.25)),      # no constant / a nonzero constant written
    }
    fields = {"support_over": "routed_output", "over": "over", "transform": "inserts_constant"}
    witnesses = {}
    _, supplemental = _attribute_supplemental_calls()
    active_reads = [None]
    with _attribute_accesses(active_reads):
        corpus = ((args, recorded_reads, not trust_recorded_reads) for args, recorded_reads in _attribute_calls())
        extra = ((args, {}, True) for args in supplemental)
        for args, recorded_reads, replay in itertools.chain(corpus, extra):
            op = args[2]
            if op.kind not in reads:
                continue
            actual_reads = {owner: set(attrs) for owner, attrs in recorded_reads.items()}
            # Trusting recorded reads is equivalent to replaying only while rules are deterministic and the recorded
            # contexts are not mutated after recording; a piecewise answer raises only when encoded, after the reads.
            if replay:
                try:
                    _replay_attribute_reads(args, actual_reads, active_reads)
                except _Piecewise:
                    pass
            for owner, attrs in actual_reads.items():
                for attr in attrs:
                    upstream = (op.kind, getattr(owner, "kind", None), attr)
                    if owner is not op and upstream in NOT_MODELLED_UPSTREAM_ATTRIBUTES:
                        continue
                    reads[op.kind].add(attr)
                    key = (op.kind, attr)
                    if key not in witnesses and (witness := _encoding_witness(key, args, owner, values, fields)):
                        witnesses[key] = witness
    missing = {(kind, attr) for kind, attrs in reads.items() for attr in attrs} - witnesses.keys()
    assert not missing, f"No differing Python answers for attributes: {sorted(missing)}"
    return witnesses


def _build_witness_payload() -> bytes:
    return pickle.dumps(_build_attribute_encoding_witnesses(trust_recorded_reads=True))


@cache
def _attribute_witness_payload():
    return disk_cache.payload("witnesses", f"{__name__}:_build_witness_payload")


def _attribute_encoding_witnesses():
    return _loaded(_attribute_witness_payload())


def _attribute_witness_calls(witnesses):
    for key, (args, owner, attrs, attr, pair, field, encoded) in witnesses.items():
        saved = owner.attrs.copy()
        owner.attrs.clear()
        owner.attrs.update(attrs)
        calls = []
        try:
            for value in pair:
                owner.attrs[attr] = value
                calls.append(_call(*args))
        finally:
            owner.attrs.clear()
            owner.attrs.update(saved)
        assert calls[0][0] != calls[1][0], key
        for (query, _), value in zip(calls, encoded):
            assert dict(token.split("=", 1) for token in query.split()[1:])[field] == value, key
        assert calls[0][1] != calls[1][1], key
        yield key, calls


def _assert_attribute_encoding(witnesses):
    list(_attribute_witness_calls(witnesses))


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
    assert witness[-1] == ["q|k|v|beta|decay", "q|k|v|decay|beta"]
    _assert_attribute_encoding({key: witness})
    real = _op_fields

    def discard(op):
        fields = real(op)
        fields["slots"] = "q|k|v|beta|decay"
        return fields

    monkeypatch.setattr(module, "_op_fields", discard)
    with pytest.raises(AssertionError, match="slots"):
        _assert_attribute_encoding({key: witness})


@pytest.mark.parametrize("dependency", ("diagnostic", "current", "upstream"))
def test_attribute_witness_diagnostic_gap_is_scoped(monkeypatch, dependency):
    from tensor_engine.primitives import delta_rule

    module = importlib.import_module(__name__)
    graph = delta_rule_variant(gap=True)
    op = next(op for op in graph.ops if op.kind == "delta_rule")
    gate = op.inputs[op.attrs["slots"].index("decay")].producer
    real = rules.forward

    def forward(op, xs, p, ctx):
        terms = real(op, xs, p, ctx)
        if dependency == "current":
            terms = [term + (Mono() if op.attrs.get("fn", "identity") == "identity"
                             else Mono.of(width=1)) for term in terms]
        return terms

    if dependency == "upstream":
        certificate = delta_rule._contraction_certificate

        def contraction_certificate(tensor):
            tensor.producer.attrs.get("unencoded_diagnostic", Mono())
            return certificate(tensor)

        monkeypatch.setattr(delta_rule, "_contraction_certificate", contraction_certificate)
    args = next(_attribute_rule_args({"forward": forward}, op))
    reads = {}
    _instrument_attribute_call(args, reads)
    assert "fn" in reads[gate]
    monkeypatch.setattr(module, "_attribute_calls", lambda: iter(((args, reads),)))
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: ([], ()))
    if dependency == "upstream":
        with pytest.raises(AssertionError, match="unencoded_diagnostic"):
            _build_attribute_encoding_witnesses()
    else:
        witnesses = _build_attribute_encoding_witnesses()
        if dependency == "current":
            assert witnesses[("delta_rule", "fn")][1] is op
        else:
            assert ("delta_rule", "fn") not in witnesses
        _assert_attribute_encoding(witnesses)


@pytest.fixture
def isolated_attribute_corpora(monkeypatch):
    """The supplemental calls of the test, pinned: a private build that its patched rules cannot reach through the
    cache. The corpus' calls stream from their payload, a fresh copy to every reader."""
    module = importlib.import_module(__name__)
    supplemental = _attribute_supplemental_calls()
    monkeypatch.setattr(module, "_attribute_supplemental_calls", lambda: supplemental)


@pytest.mark.slow
def test_a_mutated_corpus_stream_leaves_later_streams_untouched():
    stream = _attribute_calls()
    args, reads = next(stream)
    reads.setdefault(args[2], set()).add("cache_probe")
    del stream, args, reads                                 # one chunk alive at a time
    assert all("cache_probe" not in attrs for _, owner_reads in _attribute_calls() for attrs in owner_reads.values())


@pytest.mark.slow
def test_other_owner_helper_attribute_read_fails_encoding_coverage(monkeypatch, isolated_attribute_corpora):
    from tensor_engine.primitives import depth_read

    real = depth_read.sources

    def sources(op):
        return real(op) + stack_start(op.inputs[0]).attrs.get("helper_stack_depth", Mono())

    monkeypatch.setattr(depth_read, "sources", sources)
    witnesses = _build_attribute_encoding_witnesses()
    key = ("depth_read", "helper_stack_depth")
    assert key in witnesses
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


def test_attribute_reads_are_recorded_only_while_a_rule_executes_and_only_for_attrs():
    graph = attnres_graph()
    op = next(op for op in graph.ops if op.kind == "depth_read")
    attrs = vars(op)["attrs"]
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
        op.attrs = {"replaced": 1}
        active_reads[0] = None
        assert op.attrs == {"replaced": 1}
    assert "attrs" not in vars(type(op)) and op.attrs == {"replaced": 1}


@pytest.mark.slow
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
    assert [_name(n) for n in names] == [_name(n) for n in names] == [quote(n, safe="") for n in names]
    assert len({_name(n) for n in names}) == len(names)
    monos = [Mono(), Mono.of(width=1), Mono.of(width=Fraction(1, 2), depth=-3), Mono.of(width=Fraction(1, 3))]
    fresh = [("1" if not m.powers else ",".join(f"{a}:{p}" for a, p in m.powers)) for m in monos]
    assert [_m(m) for m in monos] == [_m(m) for m in monos] == fresh
    assert len(set(fresh)) == len(monos)
    with pytest.raises(_Piecewise):
        _m(Envelope(((Mono(), Mono.of(width=1)),)))


@pytest.mark.slow
def test_attribute_witness_search_restores_owner_attributes(monkeypatch):
    supplemental = _attribute_supplemental_calls()      # a fresh build per call: pin the one the search uses
    monkeypatch.setattr(importlib.import_module(__name__), "_attribute_supplemental_calls", lambda: supplemental)
    candidates, _ = supplemental
    owners = {op: op.attrs.copy() for _, op in candidates}
    _build_attribute_encoding_witnesses(trust_recorded_reads=True)
    for owner, attrs in owners.items():
        assert owner.attrs == attrs


@pytest.mark.slow
def test_finite_rank_helper_attribute_read_fails_encoding_coverage(monkeypatch, isolated_attribute_corpora):
    real = rules.update_rank

    def rank(op, assumptions):
        cap = real(op, assumptions)
        if cap is not None and dict(assumptions.update_ranks).get(op.param.name) != USES_RANK:
            return cap + op.attrs.get("helper_finite_rank", Mono())
        return cap

    monkeypatch.setattr(rules, "update_rank", rank)
    witnesses = _build_attribute_encoding_witnesses()
    key = ("linear", "helper_finite_rank")
    assert key in witnesses
    args = witnesses[key][0]
    assert dict(args[9].update_ranks)[args[2].param.name] != USES_RANK
    with pytest.raises(AssertionError, match="helper_finite_rank"):
        _assert_attribute_encoding({key: witnesses[key]})


@pytest.mark.slow
def test_init_only_helper_attribute_read_fails_encoding_coverage(monkeypatch, isolated_attribute_corpora):
    real = rules.param_structure

    def structure(op, assumptions):
        if op.kind == "linear" and assumptions.gradient_scale == "init":
            extra = op.attrs.get("helper_init_structure", Mono())
            return "aligned" if extra == Mono() else "flat"
        return real(op, assumptions)

    monkeypatch.setattr(rules, "param_structure", structure)
    witnesses = _build_attribute_encoding_witnesses()
    key = ("linear", "helper_init_structure")
    assert key in witnesses
    assert witnesses[key][0][-2].gradient_scale == "init"
    with pytest.raises(AssertionError, match="helper_init_structure"):
        _assert_attribute_encoding({key: witnesses[key]})


def helper_only_attribute_read_test(*accesses):
    """`test_helper_only_attribute_read_fails_encoding_coverage` for these ``accesses``: one topic file each, so
    `--dist loadfile` runs them apart."""
    @pytest.mark.slow
    @pytest.mark.parametrize("access", accesses)
    def test_helper_only_attribute_read_fails_encoding_coverage(monkeypatch, access, isolated_attribute_corpora):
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
        if access == "contains":
            with pytest.raises(AssertionError, match="helper_only"):
                _build_attribute_encoding_witnesses()
        else:
            witnesses = _build_attribute_encoding_witnesses()
            assert ("linear", "helper_only") in witnesses
            with pytest.raises(AssertionError, match="helper_only"):
                _assert_attribute_encoding(witnesses)

    return test_helper_only_attribute_read_fails_encoding_coverage


@pytest.mark.slow
@requires_lean
def test_every_attribute_witness_pair_is_consumed_by_protocol():
    """The executable must preserve every attribute-only difference in Python's answers."""
    pairs = list(_attribute_witness_calls(_attribute_encoding_witnesses()))
    queries = [query for _, calls in pairs for query, _ in calls]
    answers = [ERROR if line.startswith("error ") else _parse_answer(line) for line in _run_lean(queries)]
    for i, (key, calls) in enumerate(pairs):
        actual = answers[2 * i:2 * i + 2]
        expected = [answer.lean if isinstance(answer, _AtLeast) else answer for _, answer in calls]
        assert actual == expected, (key, calls, actual)
        assert actual[0] != actual[1], key


@pytest.mark.slow
def test_every_modelled_rule_attribute_has_a_protocol_encoding(monkeypatch):
    """Different Python answers require distinct serialized attribute values."""
    witnesses = _attribute_encoding_witnesses()
    _assert_attribute_encoding(witnesses)
    real = _op_fields
    module = importlib.import_module(__name__)
    monkeypatch.setattr(module, "_op_fields", lambda op: {})
    with pytest.raises((AssertionError, KeyError)):
        _assert_attribute_encoding(witnesses)
    monkeypatch.setattr(module, "_op_fields", real)
    for key, (*_, field, _) in witnesses.items():
        def discard(op):
            result = real(op)
            if op.kind == key[0]:
                result.pop(field, None)
            return result

        monkeypatch.setattr(module, "_op_fields", discard)
        with pytest.raises((AssertionError, KeyError)):
            _assert_attribute_encoding(witnesses)
        monkeypatch.setattr(module, "_op_fields", real)


@pytest.mark.parametrize(("field", "encoded", "discarded"), [
    ("positions", "positions=width:2", "positions=_"),
    ("uses", "uses=batch:6", "uses=_"),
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
                    uses=Mono.of(batch=6), support=Mono.of(batch=5), support_over=out)

    def serialize():
        query, _ = _call({"backward": rules.backward}, "backward", op, [Mono()], (), Mono(),
                         rules.ParamScales(None, None, Mono()), Mono(), None,
                         Assumptions(update_alignment="sign"), "shared")
        assert encoded in query

    serialize()
    real = _op_fields

    def discard(value):
        fields = real(value)
        fields[field] = discarded.split("=", 1)[1]
        return fields

    monkeypatch.setattr(__import__(__name__, fromlist=["_op_fields"]), "_op_fields", discard)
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
    assert " routed_group=0 " in routed and " routed_output=width:1 " in routed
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
    assert " routed_group=2 " in query and " routed_output=_ " in query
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
    q, _ = _sweep_query(args)
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 1)
    _, expected = _sweep_query(args)
    assert _mismatches({q: expected})


def _lookup_queries() -> dict:
    queries: dict = {}
    for gname in ("lookup_growing", "lookup_tied"):
        for opt in (ADAM, MUON):
            _record(_final_evaluation(GRAPHS[gname](), opt, Assumptions()), queries)
    return queries


@requires_lean
def test_comparison_sees_a_lookup_wiring_bug(monkeypatch):
    """A one-hot input over a growing dim is compared: the real rules agree with the model, and a lookup read as a dense
    sum over its fan-in (the old rule), or the claim's one-term constant changed, is seen."""
    from tensor_engine import param_geometry
    assert not _mismatches(_lookup_queries())
    with monkeypatch.context() as m:
        patch_everywhere(m, "is_lookup_input", param_geometry.is_lookup_input, lambda t: False)
        assert _mismatches(_lookup_queries())
    original = claims.LINEAR_LOOKUP
    patch_everywhere(monkeypatch, "LINEAR_LOOKUP", original, replace(original, constants=(("fan_in", Fraction(1)),)))
    assert _mismatches(_lookup_queries())
