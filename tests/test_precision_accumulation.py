"""Accumulation precision (`precision.accumulation`, `Primitive.accumulations`): every primitive states its declared sums,
and the errors, assumptions and crossings derived from them."""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from experiments.precision_emulation import recursive_sum
from tensor_engine import ADAM, Graph, Mono, Precision, derive, derive_for, lint
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, NORMALIZED_STREAM_TRANSPORT, PRODUCT_CHANGE_MOMENTS,
                                       ROUTED_SELECTION, FIXED_ID_LAW, SWAMPING_AT_RMS_VALUES, TRAINED_GAIN_READING,
                                       UNIFORM_GROWTH, Assumptions)
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.formats import BF16
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import (lookup_mlp, multi_stream, prenorm_attention_block, prenorm_mlp_stack,
                                            topk_moe)
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Accumulation, Primitive, Sums, UndeclaredSums, derived_factor
from tensor_engine.primitives.delta_rule import UNCORRELATED_SCORES, conformance_graph as delta_rule_graph
from tensor_engine.primitives.depth_read import attnres_graph, source_keys
from tensor_engine.primitives.feature_reduce import ALIGNED_CHANGES
from tensor_engine.assumptions import ALIGNED_MEMBERS, SPREAD_POOLING
from tensor_engine.primitives.hyper_residual import FIXED_MIXING, conformance_graph as hyper_graph
from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.assumptions import UNCORRELATED_WRITES
from tensor_engine.primitives.residual import _normalized as residual_normalized
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tensor_engine.primitives.route import BALANCED_EXPOSURE, SPREAD_ROUTING, UNCORRELATED_MEMBERS, moe_block
from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE, conformance_graph as shortconv_graph
from tests import bands
from tests.cached import cache, copied
from tests.derivation_grid import GRAPHS

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention

ROWS = 512
TORCH_ADAM_BETAS, TORCH_ADAM_EPS = (0.9, 0.999), 1e-8      # torch.optim.Adam's defaults, the measured runs'
BASE = {"vocab": 64, "d_model": 32, "heads": 1, "head_dim": 32}     # head_dim >= 8: K >= 8 in every case
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
def stack() -> Graph:
    """A pre-norm residual MLP stack over depth (``depth`` blocks)."""
    g = Graph()
    d = g.dim("d_model", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    branch = g.linear(g.act(g.linear(g.norm(h, "ln"), d, "W_a"), "relu", name="act"), d, "W_b")
    g.loss(g.linear(g.residual(h, branch, "res"), g.dim("out"), "W_out"))
    return g


def copies() -> Graph:
    """A feature vector repeated into a growing number of copies, each read by its own weights."""
    g = Graph()
    d = g.dim("d")
    e = g.expand(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), (g.dim("copies", width=1), d),
                 "copied", new=(0,))
    g.loss(g.linear(e, g.dim("out"), "W_out"))
    return g


def lookup() -> Graph:
    """A trainable token table and a position-index table into a readout."""
    g = Graph()
    d = g.dim("d", width=1)
    tokens = g.linear(g.input("tokens", g.dim("vocab")), d, "embed")
    table = g.linear(g.input("positions", g.dim("ctx"), encoding="position_index"), d, "pos_embed")
    g.loss(g.linear(g.add(tokens, table, "embedded"), g.dim("out"), "W_out"))
    return g


def reductions() -> Graph:
    """A mean over a growing number of positions of the dense input, and a mean over the width of a hidden layer."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    x = g.input("x", g.dim("in"), encoding="dense")
    g.loss(g.norm(g.position_reduce(x, "pooled", keepdim=True), "normalized", gain=False))
    width = g.dim("width", width=1)
    h = g.linear(x, width, "W_in")
    g.loss(g.linear(g.feature_reduce(h, width, g.dim("one", base_size=1), "mean", "mean", (2,), True),
                    g.dim("out"), "W_mean"), CROSS_ENTROPY)
    return g


def pooled() -> Graph:
    """A softmax pooling with a positional bias over blocks growing along compression, of values (a map of a hidden
    layer) and logits read from an input of their own (logits and values of one input are correlated per channel)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    logits = g.linear(g.input("x_z", g.dim("in_z"), encoding="dense"), d, "W_z")
    pool = g.pool(g.linear(h, d, "W_v"), logits, g.dim("block", compression=1), "pooled")
    g.loss(g.linear(pool, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def grouped() -> Graph:
    """A broadcast group of per-head matrices, then a batched (block-diagonal) group, merged into a readout."""
    g = Graph()
    d, heads, head_dim = g.dim("d_model", width=1), g.dim("heads", groups=1), g.dim("head_dim")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    q = g.act(g.grouped(h, heads, head_dim, "W_q"), "silu", "q_act")
    merged = g.reshape(g.grouped(q, heads, head_dim, "W_block"), (g.dim("merged", groups=1),), "merge")
    g.loss(g.linear(merged, g.dim("out"), "W_out"))
    return g


def mixed() -> Graph:
    """sigmoid weights (n x k targets) and values (n x m) from separate linear maps of one input, mixed over n."""
    g = Graph()
    x = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "ln", gain=False)
    n, k, m = g.dim("n", width=1), g.dim("k"), g.dim("m")
    w = g.act(g.linear(x, (n, k), "W_w"), "sigmoid", name="weights")
    g.loss(g.linear(g.mix(w, g.linear(x, (n, m), "W_v"), n, "mix"), g.dim("out"), "W_out"))
    return g


def sink_attention() -> Graph:
    """Causal attention over growing positions whose softmax has a learned sink per head."""
    seq = Mono.of(seq=1)
    g = Graph(seq=seq, positions=seq, uses=seq)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",))
    probs = g.sink_softmax(scores, "probs", sink="sink", mask="causal")
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def depth_reads() -> Graph:
    """A depth stack (Block AttnRes) of MLP blocks, each reading the stack with a random query, read out at the end."""
    g = Graph()
    d = g.dim("d", width=1)
    stack = g.depth_stack(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stack",
                          depth=Mono.of(depth=1))
    a = g.norm(g.depth_read(stack, "read", zero_init=False), "ln")
    y = g.linear(g.act(g.linear(a, g.dim("ff", width=1), "W_up"), "relu", name="act"), d, "W_down")
    stack = g.depth_push(stack, y, "push")
    g.loss(g.linear(g.depth_read(stack, "read_out", zero_init=False), g.dim("out"), "W_out"))
    return g


def routed() -> Graph:
    """Top-k routing over every member's output (a dense linear), k and the members growing with granularity."""
    g = Graph()
    x = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "ln", gain=False)
    experts, top = g.dim("experts", base_size=8, granularity=1), g.dim("top", base_size=2, granularity=1)
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    values = g.linear(x, (experts, g.dim("e", width=1)), "W_values")
    g.loss(g.linear(g.route(scores, values, experts, top, "routed"), g.dim("out"), "W_out"))
    return g


SETUPS = {"block": (prenorm_attention_block, BASE, {}),
          "stack": (stack, {"in": 16, "d_model": 32, "out": 8}, {"stream": 4}),
          "copies": (copies, {"in": 16, "d": 16, "copies": 32, "out": 8}, {}),
          "lookup": (lookup, {"vocab": 4, "ctx": 256, "d": 128, "out": 64}, {}),
          "row moment": (PRIMITIVES["moment_ratio"].conformance_case().graph, {"in": 16, "d": 32, "out": 8}, {}),
          "reductions": (reductions, {"in": 16, "width": 32, "one": 1, "out": 8}, {}),
          "pooled": (pooled, {"in": 16, "in_z": 16, "d": 16, "block": 8, "out": 8}, {}),
          "grouped": (grouped, {"in": 16, "d_model": 32, "heads": 4, "head_dim": 8, "merged": 32, "out": 8}, {}),
          "mixed": (mixed, {"in": 16, "d": 32, "n": 32, "k": 2, "m": 4, "out": 8}, {}),
          "sink": (sink_attention, {"in": 16, "d": 32, "heads": 2, "head_dim": 8, "out": 8}, {}),
          "depth reads": (depth_reads, {"in": 16, "d": 32, "ff": 32, "out": 8}, {"stack": 16}),
          "routed": (routed, {"in": 16, "d": 32, "experts": 8, "top": 2, "e": 16, "out": 8}, {})}


@cache
def _setup(name):
    build, base, base_depth = SETUPS[name]
    graph = build()
    return graph, derive(graph), base, base_depth


def weight(model, name):
    op = model.graph.tensors[name].producer
    stored = model.params[model._key(op, 0)]
    return op, stored, stored * model.use_multiplier(op), model.factor(op) if op.has_factor else 1.0


def rows(terms, seed: int = 1):
    """terms flattened to (rows, K) and subsampled to ``ROWS`` rows."""
    flat = terms.detach().reshape(-1, terms.shape[-1])
    return flat[torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(seed))[:ROWS]]


# (kind, what) -> (setup, op name, axis, terms(model, rec) -> (terms (..., K), computed from the terms, as shipped),
# the tensors whose gradients it reads)
def _forward(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = rec["merge"][..., None, :] * w
    return terms, f * terms.sum(-1), rec["W_o"]


def _input_gradient(model, rec):
    _, _, w, f = weight(model, "W_o")
    terms = (rec["W_o"].grad[..., :, None] * w).transpose(-1, -2)
    return terms, f * terms.sum(-1), rec["merge"].grad


def _parameter_gradient(name, per_position):
    """A weight gradient: per-position terms (positions first) summed over the batch x positions."""
    def terms(model, rec):
        op, stored, w, f = weight(model, name)
        t = per_position(rec, w).flatten(0, 1)
        t = t.permute(*range(1, t.dim()), 0)
        return t, f * model.use_multiplier(op) * t.sum(-1), stored.grad
    return terms


def _mean_square(name):
    def terms(model, rec):
        op, _, gain, _ = weight(model, name)
        x = rec[op.inputs[0].name]
        centred = x - x.mean(-1, keepdim=True) if op.attrs.get("norm_kind") == "layer" else x
        squares = centred ** 2
        return squares, centred * torch.rsqrt(squares.mean(-1, keepdim=True) + op.attrs["eps"]) * gain, rec[name]
    return terms


def _mean(model, rec):
    op, _, gain, _ = weight(model, "ln_f")
    x = rec[op.inputs[0].name]
    centred = x - x.sum(-1, keepdim=True) / x.shape[-1]
    return x, centred * torch.rsqrt(centred.pow(2).mean(-1, keepdim=True) + op.attrs["eps"]) * gain, rec["ln_f"]


def _contraction(model, rec):
    f = model.factor(model.graph.tensors["scores"].producer)
    terms = rec["W_q"][:, :, None] * rec["W_k"][:, None]                   # (B, Tq, Tk, H, d)
    return terms, f * terms.sum(-1), rec["scores"]


def _last_query(probs):
    return probs[:, -1].transpose(1, 2)                                     # (B, H, Tk): the query seeing every key


def _denominator(model, rec):
    scores = _last_query(rec["scores"])
    terms = torch.exp(scores - scores.amax(-1, keepdim=True))
    return terms, terms / terms.sum(-1, keepdim=True), _last_query(rec["probs"])


def _values(model, rec):
    """One value coordinate per (example, head): the coordinates of one row share its weights, so more would be
    correlated rows."""
    p = _last_query(rec["probs"])                                           # (B, H, Tk)
    terms = p * rec["W_v"][..., 0].transpose(1, 2)                         # (B, H, Tk)
    return terms, terms.sum(-1), rec["attn"][:, -1, :, 0]


def _value_gradient(model, rec):
    p = rec["probs"][:, :, 0]                                               # (B, Tq, H): every query sees key 0
    terms = (p[..., None] * rec["attn"].grad).permute(0, 2, 3, 1)          # (B, H, d, Tq)
    return terms, terms.sum(-1), rec["W_v"].grad[:, 0]


def _depth(model, rec):
    """The stream's start then one branch write per block (the recursive sum the residual executes); K counts the
    blocks."""
    f = model.factor(model.graph.tensors["res"].producer)
    layers = rec["@layers"]
    writes = torch.stack([rec["stream"]] + [f * b for b in layers["W_b"]], -1)
    return writes[..., 1:], writes.sum(-1), layers["res"][-1]


def _contribution(output, operand):
    """The op's own part of ``operand``'s gradient: its output's gradient pulled back through the shipped graph (this
    also adds it to ``operand``'s retained .grad, so read that first)."""
    contribution, = torch.autograd.grad(output, operand, output.grad, retain_graph=True)
    return contribution


def _depth_gradient(model, rec):
    """The stream gradient at its start: the top's, then each block's branch gradient from the last block down."""
    layers = rec["@layers"]
    shipped, top = rec["stream"].grad.clone(), layers["res"][-1].grad    # read before `_contribution` adds to them
    inputs = [rec["stream"]] + layers["res"][:-1]
    branches = [_contribution(ln, h) for ln, h in zip(layers["ln"], inputs)]
    terms = torch.stack([top] + branches[::-1], -1)
    return terms[..., 1:], terms.sum(-1), shipped


def _weighted_gradient(model, rec):
    """sum_k p_k g_k for the query seeing every key; the scores' gradient is p (g - that sum)."""
    p, g = _last_query(rec["probs"]), _last_query(rec["probs"].grad)
    terms = p * g
    return terms, p * (g - terms.sum(-1, keepdim=True)), _last_query(rec["scores"].grad)


def _query_gradient(model, rec):
    f = model.factor(model.graph.tensors["scores"].producer)
    ds = rec["scores"].grad[:, -1]                                          # (B, Tk, H): the query seeing every key
    terms = (ds[..., None] * rec["W_k"]).permute(0, 2, 3, 1)                # (B, H, d, Tk)
    return terms, f * terms.sum(-1), rec["W_q"].grad[:, -1]


def _key_gradient(model, rec):
    f = model.factor(model.graph.tensors["scores"].producer)
    ds = rec["scores"].grad[:, :, 0]                                        # (B, Tq, H): key 0, seen by every query
    terms = (ds[..., None] * rec["W_q"]).permute(0, 2, 3, 1)                # (B, H, d, Tq)
    return terms, f * terms.sum(-1), rec["W_k"].grad[:, 0]


def _radial_gradient(name):
    """sum_i xhat_i (gain g)_i of an RMSNorm: its input gradient is (gain g - xhat that sum / n) / rms."""
    def terms(model, rec):
        op, _, gain, _ = weight(model, name)
        x = rec[op.inputs[0].name]
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + op.attrs["eps"])
        xhat, wg = x / rms, gain * rec[name].grad
        t = xhat * wg
        return t, (wg - xhat * t.sum(-1, keepdim=True) / x.shape[-1]) / rms, _contribution(rec[name], x)
    return terms


def _mean_gradient(model, rec):
    """sum_i (gain g)_i of a LayerNorm: its input gradient is (gain g - that sum / n - xhat mean(xhat gain g)) / sd."""
    op, _, gain, _ = weight(model, "ln_f")
    x = rec[op.inputs[0].name]
    centred = x - x.mean(-1, keepdim=True)
    sd = torch.sqrt(centred.pow(2).mean(-1, keepdim=True) + op.attrs["eps"])
    xhat, wg = centred / sd, gain * rec["ln_f"].grad
    computed = (wg - wg.sum(-1, keepdim=True) / x.shape[-1] - xhat * (xhat * wg).mean(-1, keepdim=True)) / sd
    return wg, computed, _contribution(rec["ln_f"], x)


def _copies_gradient(model, rec):
    terms = rec["copied"].grad.movedim(-2, -1)                             # (B, T, d, copies)
    return terms, terms.sum(-1), rec["W_in"].grad


def _probability_gradient(model, rec):
    terms = rec["attn"].grad[:, :, None] * rec["W_v"][:, None]             # (B, Tq, Tk, H, d)
    return terms, terms.sum(-1), rec["probs"].grad


def _row_gradient(model, rec):
    """Id 0's row: the output gradients at the positions holding it."""
    op, stored, _, f = weight(model, "embed")
    terms = rec["embed"].grad[rec["x"] == 0].T                             # (d, K)
    return terms, f * model.use_multiplier(op) * terms.sum(-1), stored.grad[:, 0]


def _position_row_gradient(model, rec):
    """Position 0's row: the output gradients at position 0 of each sequence."""
    op, stored, _, f = weight(model, "pos_embed")
    terms = rec["pos_embed"].grad[:, 0].T                                  # (d, B)
    return terms, f * model.use_multiplier(op) * terms.sum(-1), stored.grad[:, 0]


def _position_reduction(model, rec):
    terms = rec["x"].transpose(1, 2)                                       # (B, in, T)
    return terms, terms.sum(-1) / terms.shape[-1], rec["pooled"][:, 0]


def _feature_reduction(model, rec):
    terms = rec["W_in"]                                                    # (B, T, width)
    return terms, terms.sum(-1) / terms.shape[-1], rec["mean"][..., 0]


def _blocks(model, t):
    """(B, T, d) -> (B, T / r, d, r): each pooled output's block last."""
    r = model.shape.size(model.graph, "block")
    return t.reshape(t.shape[0], -1, r, t.shape[-1]).transpose(-1, -2)


def _logits(model, rec):
    """The pooled logits with the positional bias (r, d) added, blocked."""
    return _blocks(model, rec["W_z"]) + weight(model, "pooled")[2].T


def _pool_denominator(model, rec):
    z, v = _logits(model, rec), _blocks(model, rec["W_v"])
    terms = torch.exp(z - z.amax(-1, keepdim=True))
    return terms, (terms / terms.sum(-1, keepdim=True) * v).sum(-1), rec["pooled"]


def _pooled_values(model, rec):
    terms = torch.softmax(_logits(model, rec), -1) * _blocks(model, rec["W_v"])
    return terms, terms.sum(-1), rec["pooled"]


def _pool_weighted_gradient(model, rec):
    """sum_j p_j (g v)_j over a block; the logits' gradient is p (g v - that sum)."""
    p, gv = torch.softmax(_logits(model, rec), -1), rec["pooled"].grad[..., None] * _blocks(model, rec["W_v"])
    terms = p * gv
    computed = (p * (gv - terms.sum(-1, keepdim=True))).transpose(-1, -2).reshape(rec["W_z"].shape)
    return terms, computed, rec["W_z"].grad


def _pool_bias_gradient(model, rec):
    """Slot j's bias gradient: the logits' gradients at slot j of every block, over the batch."""
    op, stored, _, _ = weight(model, "pooled")
    p, gv = torch.softmax(_logits(model, rec), -1), rec["pooled"].grad[..., None] * _blocks(model, rec["W_v"])
    terms = (p * (gv - (p * gv).sum(-1, keepdim=True))).flatten(0, 1).permute(2, 1, 0)   # (r, d, B T / r)
    return terms, model.use_multiplier(op) * terms.sum(-1), stored.grad


def _grouped_forward(model, rec):
    _, _, w, f = weight(model, "W_q")
    terms = rec["W_in"][..., None, None, :] * w                            # (B, T, G, out, in)
    return terms, f * terms.sum(-1), rec["W_q"]


def _grouped_input_gradient(model, rec):
    """dx = sum over the members and their outputs of W_g^T dy_g."""
    _, _, w, f = weight(model, "W_q")
    terms = (rec["W_q"].grad[..., None] * w).flatten(2, 3).transpose(-1, -2)  # (B, T, in, G out)
    return terms, f * terms.sum(-1), rec["W_in"].grad


def _mix_forward(model, rec):
    f = model.factor(model.graph.tensors["mix"].producer)
    terms = (rec["weights"][..., None] * rec["W_v"][..., None, :]).movedim(2, -1)    # (B, T, k, m, n)
    return terms, f * terms.sum(-1), rec["mix"]


def _sink_last_query(model, rec):
    """(sink logits, scores, weights) of the query seeing every key: (B, H, Tk) and the sink (H,) as (1, H, 1)."""
    _, _, sink, _ = weight(model, "probs")
    return sink[None, :, None], _last_query(rec["scores"]), _last_query(rec["probs"])


def _sink_denominator(model, rec):
    """The keys' exponentials; the sink's is one more term, added after them."""
    sink, scores, probs = _sink_last_query(model, rec)
    top = torch.maximum(scores.amax(-1, keepdim=True), sink)
    terms = torch.exp(scores - top)
    return terms, terms / (terms.sum(-1, keepdim=True) + torch.exp(sink - top)), probs


def _sink_weighted_gradient(model, rec):
    """sum_k p_k g_k for the query seeing every key (the sink's weight has no gradient)."""
    p, g = _last_query(rec["probs"]), _last_query(rec["probs"].grad)
    terms = p * g
    return terms, p * (g - terms.sum(-1, keepdim=True)), _last_query(rec["scores"].grad)


def _sink_logit_gradient(rec, w):
    """A position's sink-logit gradient: -p_sink sum_k p_k g_k, p_sink = 1 - sum_k p_k."""
    p, g = rec["probs"], rec["probs"].grad                                  # (B, Tq, Tk, H)
    return -(1 - p.sum(2)) * (p * g).sum(2)


def _depth_sources(model, rec):
    """The final read's sources (B, T, S, d), its weights (B, T, S) and logits."""
    _, _, query, _ = weight(model, "read_out")
    values = rec["@layers"]["push"][-1]
    logits = (source_keys(values, (3,)) * query).sum(3)
    return values, torch.softmax(logits, 2), logits


def _depth_denominator(model, rec):
    """The stack's block entries' exponentials; the embedding's (entry 0) is one more term, added first."""
    values, alpha, logits = _depth_sources(model, rec)
    terms = torch.exp(logits - logits.amax(2, keepdim=True))
    return terms[..., 1:], terms / terms.sum(2, keepdim=True), alpha


def _depth_mixture(model, rec):
    """sum_s alpha_s v_s over the block entries (B, T, d, L); the embedding's term is added first."""
    values, alpha, _ = _depth_sources(model, rec)
    terms = (alpha[..., None] * values).movedim(2, -1)
    return terms[..., 1:], terms.sum(-1), rec["read_out"]


def _route_normaliser(model, rec):
    """The selected scores (B, T, k); the route's output from their normalised weights."""
    op = model.graph.tensors["routed"].producer
    scores, values = rec["scores"], rec["W_values"]
    index = scores.topk(model.shape.size(model.graph, "top"), -1).indices
    terms = scores.gather(-1, index)
    chosen = values.gather(2, index[..., None].expand(*index.shape, values.shape[-1]))
    weights = terms / terms.sum(-1, keepdim=True)
    return terms, model.factor(op) * (weights[..., None] * chosen).sum(2), rec["routed"]


def _absolute_moment(model, rec):
    x = rec["lift"]
    return x.abs(), x / x.abs().mean(-1, keepdim=True), rec["ratio"]


def _absolute_pullback(model, rec):
    x, y = rec["lift"], rec["ratio"]
    terms = y * y.grad
    pulled = (y.grad - x.sign() * terms.mean(-1, keepdim=True)) / x.abs().mean(-1, keepdim=True)
    return terms, pulled, _contribution(y, x)


CASES = {
    ("moment_ratio", "mean"): ("row moment", "ratio", "width", _absolute_moment, ()),
    ("moment_ratio", "mean gradient"): ("row moment", "ratio", "width", _absolute_pullback, ("ratio",)),
    ("linear", "forward"): ("block", "W_o", "width", _forward, ()),
    ("linear", "input gradient"): ("block", "W_o", "width", _input_gradient, ("W_o", "merge")),
    ("linear", "weight gradient"): ("block", "W_o", "batch", _parameter_gradient(
        "W_o", lambda rec, w: rec["W_o"].grad[..., :, None] * rec["merge"][..., None, :]), ("W_o",)),
    ("bias", "weight gradient"): ("block", "b_o", "batch", _parameter_gradient(
        "b_o", lambda rec, w: rec["b_o"].grad), ("b_o",)),
    ("gain", "weight gradient"): ("block", "gate", "batch", _parameter_gradient(
        "gate", lambda rec, w: rec["gate"].grad * rec["b_o"]), ("gate",)),
    ("lerp", "weight gradient"): ("block", "mix", "batch", _parameter_gradient(
        "mix", lambda rec, w: rec["mix"].grad * (rec["res"] - rec["x"])), ("mix",)),
    ("norm", "weight gradient"): ("block", "ln", "batch", _parameter_gradient(
        "ln", lambda rec, w: rec["ln"].grad * rec["ln"] / w), ("ln",)),
    ("norm", "mean square"): ("block", "ln", "width", _mean_square("ln"), ()),
    ("norm", "mean"): ("block", "ln_f", "width", _mean, ()),
    ("contract", "contraction"): ("block", "scores", "width", _contraction, ()),
    ("softmax", "denominator"): ("block", "probs", "seq", _denominator, ()),
    ("attend", "values"): ("block", "attn", "seq", _values, ()),
    ("attend", "input 1 gradient"): ("block", "attn", "seq", _value_gradient, ("attn", "W_v")),
    ("attend", "input 0 gradient"): ("block", "attn", "width", _probability_gradient, ("attn", "probs")),
    ("softmax", "denominator gradient"): ("block", "probs", "seq", _weighted_gradient, ("probs", "scores")),
    ("contract", "input 0 gradient"): ("block", "scores", "seq", _query_gradient, ("scores", "W_q")),
    ("contract", "input 1 gradient"): ("block", "scores", "seq", _key_gradient, ("scores", "W_k")),
    ("norm", "radial gradient"): ("stack", "ln", "width", _radial_gradient("ln"), ("ln",)),
    ("norm", "mean gradient"): ("block", "ln_f", "width", _mean_gradient, ("ln_f",)),
    ("residual", "depth gradient"): ("stack", "res", "depth", _depth_gradient, ("stream", "res", "ln")),
    ("residual", "depth"): ("stack", "res", "depth", _depth, ()),
    ("expand", "copies gradient"): ("copies", "copied", "width", _copies_gradient, ("copied", "W_in")),
    ("linear", "row gradient"): ("lookup", "embed", "batch", _row_gradient, ("embed",)),
    # a position table's row sums the batch's gradients at its position: K = B, not growing with seq
    ("linear", "row gradient", "batch"): ("lookup", "pos_embed", "batch", _position_row_gradient, ("pos_embed",)),
    ("linear", "row gradient", "seq"): ("lookup", "pos_embed", "seq", _position_row_gradient, ("pos_embed",)),
    ("position_reduce", "reduction"): ("reductions", "pooled", "seq", _position_reduction, ()),
    ("feature_reduce", "reduction"): ("reductions", "mean", "width", _feature_reduction, ()),
    ("pool", "denominator"): ("pooled", "pooled", "compression", _pool_denominator, ()),
    ("pool", "pooled values"): ("pooled", "pooled", "compression", _pooled_values, ()),
    ("pool", "denominator gradient"): ("pooled", "pooled", "compression", _pool_weighted_gradient, ("pooled", "W_z")),
    ("pool", "weight gradient"): ("pooled", "pooled", "compression", _pool_bias_gradient, ("pooled",)),
    ("grouped", "forward"): ("grouped", "W_q", "width", _grouped_forward, ()),
    ("grouped", "input gradient"): ("grouped", "W_q", "groups", _grouped_input_gradient, ("W_q", "W_in")),
    ("grouped", "weight gradient"): ("grouped", "W_q", "batch", _parameter_gradient(
        "W_q", lambda rec, w: rec["W_q"].grad[..., None] * rec["W_in"][..., None, None, :]), ("W_q",)),
    ("mix", "forward"): ("mixed", "mix", "width", _mix_forward, ()),
    ("sink_softmax", "denominator"): ("sink", "probs", "seq", _sink_denominator, ()),
    ("sink_softmax", "denominator gradient"): ("sink", "probs", "seq", _sink_weighted_gradient, ("probs", "scores")),
    ("sink_softmax", "weight gradient"): ("sink", "probs", "batch", _parameter_gradient(
        "probs", _sink_logit_gradient), ("probs",)),
    ("depth_read", "denominator"): ("depth reads", "read_out", "depth", _depth_denominator, ()),
    ("depth_read", "mixture"): ("depth reads", "read_out", "depth", _depth_mixture, ()),
    ("route", "normaliser"): ("routed", "routed", "granularity", _route_normaliser, ()),
}
# Sums whose growth is checked only against the bound: a causal key's gradients weight its queries by ~1/query, so
# their late terms are tiny next to the partial sum and the slope is noisy (synthetic g_q / q terms in fp16, K = 16 to
# 4096, 512 rows: per-octave slopes 0.37-0.70, round to nearest and stochastic).
# The depth read's mixture: its sources are not exchangeable (each block's entry reads the earlier ones; init gain
# slope 0.73) and their weights vary, so at K = 16 to 256 its round-to-nearest error grows with slope 0.42.
# Declared gains that are trained readings (`TRAINED_GAIN_READING`), which init cannot show. Measured after training:
# the linear forward's (`test_trained_readout_forward_gain`) and the residual depth's
# (`test_trained_depth_gain_is_an_upper_bound`); the others are unvalidated.
TRAINED_GAINS = {("moment_ratio", "mean gradient"),
                 ("contract", "contraction"), ("contract", "input 0 gradient"), ("contract", "input 1 gradient"),
                 ("attend", "values"), ("attend", "input 1 gradient"), ("attend", "input 0 gradient"),
                 ("softmax", "denominator gradient"), ("norm", "radial gradient"), ("norm", "mean gradient"),
                 ("residual", "depth"), ("residual", "depth gradient"), ("expand", "copies gradient"),
                 ("feature_reduce", "reduction"), ("pool", "pooled values"), ("pool", "denominator gradient"),
                 ("grouped", "forward"), ("grouped", "input gradient"),
                 ("mix", "forward"), ("sink_softmax", "denominator gradient"), ("depth_read", "mixture")}
# Trained readings whose terms are independent at init: measured there at K / 2, which the reading must not undercut
# (width, seq, batch, depth, other axes' ratios); compression: blocks of 8 to 128 of 128 positions
def declared(setup: str, name: str, what: str) -> Accumulation:
    graph, d, *_ = _setup(setup)
    op = graph.tensors[name].producer
    return next(s for s in of(op).accumulations(op, d) if s.what == what)


# label -> the offset of a slope off its exponent beyond the seed-set band, measured on held-out seed sets SETS ..
# 2 SETS - 1 (`_gated(case, SETS)`): `tests/known_misses.py`
def test_absolute_power_gain_charges_the_summand_dispersion():
    """One n^(1/6) outlier leaves the sixth moment bounded, but not the eighth."""
    from tensor_engine.assumptions import MOMENT_SUM_DISPERSION
    from tensor_engine.defn import term as t
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    m = t.red("mean", x.labels[2:], t.co("sq", t.co("sq", x)))
    y = g.define(t.Defn(t.co("div", x, t.co("sqrt", t.co("sqrt", m)))), (h,), "ratio")
    g.loss(g.linear(y, g.dim("out"), "head"), CROSS_ENTROPY)
    row, = (s for s in of(y.producer).accumulations(y.producer, derive(g)) if s.forward)
    assert MOMENT_SUM_DISPERSION in row.assumes
    values = torch.ones(4096, dtype=torch.float64)
    values[0] = values.numel() ** (1/6)
    assert values.pow(6).mean() < 2
    assert values.pow(8).mean() > 2 * values.pow(4).mean().square()


def test_row_moment_accumulations_on_repeated_entries():
    """The executed sums on a repeated row attain the aligned reading, including the oblique VJP."""
    g, d, base, _ = _setup("row moment")
    op = g.tensors["ratio"].producer
    sums = of(op).accumulations(op, d)
    original = {}
    for factor in (1, 2):
        repeats = factor * base["d"] // 4
        x = torch.tensor([[[1., -2., 1., -4.]]], dtype=torch.float64).repeat(1, 1, repeats).requires_grad_()
        y = of(op).run(op, [x], None, None)
        y.grad = torch.tensor([[[.5, 2., -1., -3.]]], dtype=x.dtype).repeat(1, 1, repeats)
        for site in sums:
            _, _, axis, read, _ = CASES[op.kind, site.what]
            terms, computed, executed = read(None, {"lift": x, "ratio": y})
            torch.testing.assert_close(computed, executed)
            magnitude = terms.sum(-1).abs() / terms.square().mean(-1).sqrt()
            if factor == 1:
                original[site.what] = (terms.size(-1), magnitude)
            n, gain = original[site.what]
            assert n * site.length.value({axis: factor}) == terms.size(-1)
            torch.testing.assert_close(magnitude, gain * site.gain.value({axis: factor}))


def test_every_primitive_states_its_sums():
    """Every primitive states its sums: the ones not declared yet (a str: it raises), ``Sums.NONE`` (the base rule
    returns none), or ``Sums.DECLARED`` (its term's sums or its own `sum_rule`, with numerical conformance cases or
    hand-derived declarations, `HAND`). Every sum the setups' graphs declare is one of those."""
    undeclared = {kind for kind, p in PRIMITIVES.items() if isinstance(p.sums, str)}
    sum_free = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.NONE}
    declaring = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.DECLARED}
    assert undeclared | sum_free | declaring == set(PRIMITIVES)
    for kind in undeclared:
        with pytest.raises(UndeclaredSums, match="not declared"):
            PRIMITIVES[kind].accumulations(None, None)
    assert all(PRIMITIVES[kind].accumulations(None, None) == () for kind in sum_free)
    assert declaring == {kind for kind, *_ in CASES} | {kind for kind, *_ in HAND.values()}
    for case in TRAINED_GAINS:                       # an unmeasurable gain is one the rule states as a trained reading
        setup, name, *_ = CASES[case]
        assert TRAINED_GAIN_READING in declared(setup, name, case[1]).assumes, case
    in_setups = {(op.kind, s.what) for graph, d, *_ in map(_setup, SETUPS) for op in graph.ops
                 for s in of(op).accumulations(op, d)}
    cases = {case[:2] for case in CASES}
    assert cases <= in_setups <= cases | {(kind, row[0]) for kind, *_, rows in HAND.values() for row in rows}
    assert undeclared == {"sinkhorn"}
    assert {"spatial_pool", "unfold"} <= sum_free         # a fixed window, no scaling axis
    with pytest.raises(TypeError, match="states no `Sums`"):       # an engine bug, not undeclared sums
        type("Bare", (Primitive,), {"kind": "bare", "sums": None})().accumulations(None, None)

    class Declaring(Primitive):
        kind, sums = "declaring", Sums.DECLARED
    with pytest.raises(TypeError, match="no sum rule"):
        Declaring().accumulations(None, None)


def _derived(graph, scale):
    return derive(graph) if scale == "training" else derive_for(graph, ADAM, Assumptions(gradient_scale="init"))


def _scan_declared(op):
    """A scan's declared memory: its read memory where the whole transition contracts, else its span."""
    from tensor_engine.defn.scan import contraction_certificate, erasure_contracts
    slots = op.attrs["slots"]
    certified = ("decay" in slots and contraction_certificate(op.inputs[slots.index("decay")]) is not None
                 and (not op.attrs["erase"] or erasure_contracts(dict(zip(slots, op.inputs)))))
    return op.attrs["memory" if certified else "span"]


# the forward sums whose rules read an effective horizon below the structural count declared: (kind, sum) -> whether
# the op reads one, the horizon its accumulation reads (None: at most the declared) and the count declared
HORIZONS = {("residual", "depth"): (residual_normalized, None, lambda op: op.attrs["depth"]),
            ("delta_rule", "memory"): (lambda op: True, lambda op: op.attrs["memory"], _scan_declared)}


def test_every_forward_accumulation_is_a_declared_forward_sum():
    """A forward sum's term count has one source, `Primitive.forward_sums` (a kind's own or its term's, never both),
    which `feature_softmax.joint_growth` reads. In the setups' and hand cases' graphs (every declaring kind,
    `test_every_primitive_states_its_sums`) a declaring op's forward accumulations are its declared forward sums, names
    unrepeated, each of exactly the declared length but where its rule reads an effective horizon (`HORIZONS`: a
    normalised stream's memory, a scan's; the declaration is then the structural count, a scan's span unless its
    transition is certified). The stream start and the stream map execute no sum but declare their blocks' writes;
    Sinkhorn, its precision sums undeclared, declares its normalisations; the scan declares its fixed prefix sum.
    Undeclared sums raise."""
    declaring = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.DECLARED}
    overriding = {kind for kind, p in PRIMITIVES.items() if type(p).forward_sums is not Primitive.forward_sums}
    termed = {kind for kind, p in PRIMITIVES.items() if type(p).defn is not Primitive.defn}
    assert declaring <= overriding | termed and not overriding & termed and termed - declaring == {"act"}
    assert overriding - declaring == {"stream", "stream_map", "sinkhorn", "scan"}
    graphs = [_setup(name)[:2] for name in SETUPS] + [
        (g, _derived(g, scale)) for g, scale in ((graph(), scale) for _, graph, _, scale, _ in HAND.values())]
    checked, horizons = set(), set()
    for graph, d in graphs:
        for op in graph.ops:
            if isinstance(of(op).sums, str):
                continue
            declared, forward = of(op).forward_sums(op), [s for s in of(op).accumulations(op, d) if s.forward]
            names = [s.what for s in declared]
            assert len(names) == len(set(names)) and len(forward) == len({s.what for s in forward}), op.output.name
            if of(op).sums is Sums.NONE:
                assert forward == [] and all(s.what == "depth" or (s.what, s.length) == ("prefix", ONE)
                                             for s in declared), (op.output.name, names)
                continue
            lengths = {s.what: s.length for s in declared}
            assert {s.what for s in forward} == lengths.keys(), (op.output.name, forward, names)
            for s in forward:
                reads, read, structural = HORIZONS.get((op.kind, s.what), (lambda op: False, None, None))
                if not reads(op):
                    assert s.length == lengths[s.what], (op.output.name, s)
                    continue
                horizons.add((op.kind, s.what))
                assert lengths[s.what] == structural(op) and s.length.le(lengths[s.what]), (op.output.name, s)
                assert read is None or s.length == read(op), (op.output.name, s)
            checked.add(op.kind)
    assert declaring <= checked and horizons == HORIZONS.keys()
    with pytest.raises(UndeclaredSums, match="not declared"):
        type("Bare", (Primitive,), {"kind": "bare", "sums": Sums.DECLARED})().forward_sums(None)


W, L, G, B, T = Mono.of(width=1), Mono.of(depth=1), Mono.of(granularity=1), Mono.of(batch=1), Mono.of(seq=1)
N = Mono.of(experts=1, granularity=1)


# case -> (kind, graph, op, gradient scale, [(what, K, gain, assumptions)]), hand-derived in
# `test_declared_sums_by_hand`. W: width, L: depth (blocks, stack sources), G: granularity (k), B: batch, T: seq,
# N: the experts (experts x granularity).
TR, STRUCTURAL = (TRAINED_GAIN_READING,), ()
NORMALISED = (UNCORRELATED_WRITES, NORMALIZED_STREAM_TRANSPORT)
MIXED = (PRODUCT_CHANGE_MOMENTS, ORTHOGONAL_TERMS)      # stated at the mix, which its gains are read off
def copied_hidden(how):
    """x -> W_in -> its hidden h copied over n (width) -> the copies' sum or mean -> W_out."""
    g = Graph()
    n, d = g.dim("n", width=1), g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    copies = g.expand(h, (n, d), "copies", new=(0,))
    g.loss(g.linear(g.feature_reduce(copies, n, d, how, how, (-2,), False), g.dim("out"), "W_out"))
    return g


HAND = {
    "expand-init": ("expand", lambda: copied_hidden("sum"), "copies", "init", [("copies gradient", W, W, STRUCTURAL)]),
    "expand-init, mean": ("expand", lambda: copied_hidden("mean"), "copies", "init",
                          [("copies gradient", W, W, STRUCTURAL)]),
    "mix": ("mix", mixed, "mix", "training", [
        ("forward", W, W, MIXED + TR), ("input 0 gradient", ONE, ONE, MIXED + TR),
        ("input 1 gradient", ONE, ONE, MIXED + TR)]),
    "route": ("route", moe_block, "routed", "training", [
        ("forward", G, G, (UNCORRELATED_MEMBERS,) + TR), ("normaliser", G, G, (SPREAD_ROUTING,)),
        ("score gradient", W, W, TR), ("normaliser gradient", G, G, TR)]),
    "route-init": ("route", lambda: moe_block().along({"granularity": Fraction(1)}, axis="granularity"), "routed",
                   "init", [("forward", G, G, (UNCORRELATED_MEMBERS,) + TR), ("normaliser", G, G, (SPREAD_ROUTING,)),
                            ("score gradient", ONE, ONE, STRUCTURAL), ("normaliser gradient", G, G / 2, STRUCTURAL)]),
    "feature_softmax": ("feature_softmax", lambda: moe_block("softmax"), "scores", "training", [
        ("denominator", N, N, STRUCTURAL), ("denominator gradient", N, N, TR)]),
    "feature_softmax-init": ("feature_softmax", lambda: moe_block("softmax"), "scores", "init", [
        ("denominator", N, N, STRUCTURAL), ("denominator gradient", N, N / 2, STRUCTURAL)]),
    "score_bias": ("score_bias", score_bias_graph, "biased", "training", [("weight gradient", B, B / 2, STRUCTURAL)]),
    "sink_softmax": ("sink_softmax", sink_attention, "probs", "training", [
        ("denominator", T, T, STRUCTURAL), ("denominator gradient", T, T, TR),
        ("weight gradient", B + T, (B + T) / 2, STRUCTURAL)]),
    "shortconv": ("shortconv", shortconv_graph, "conv", "training", [
        ("window", ONE, ONE, (TAP_INDEPENDENCE,) + TR), ("window gradient", ONE, ONE, TR),
        ("weight gradient", B, B / 2, STRUCTURAL)]),
    "delta_rule": ("delta_rule", delta_rule_graph, "o", "training", [
        ("memory", ONE, ONE, (UNCORRELATED_SCORES,) + TR),
        ("read", W, W, (UNCORRELATED_SCORES,) + TR + (ACTIVATION_ALIGNMENT,)),
        ("erasure", W, W, (UNCORRELATED_SCORES,) + TR + (ACTIVATION_ALIGNMENT,)),
        ("state gradient", ONE, ONE, TR),
        ("value-channel gradient", W, W, TR), ("key-channel gradient", W, W, TR)]),
    "delta_rule-init": ("delta_rule", delta_rule_graph, "o", "init", [
        ("memory", ONE, ONE, (UNCORRELATED_SCORES,) + TR),
        ("read", W, W, (UNCORRELATED_SCORES,) + TR + (ACTIVATION_ALIGNMENT,)),
        ("erasure", W, W, (UNCORRELATED_SCORES,) + TR + (ACTIVATION_ALIGNMENT,)),
        ("state gradient", ONE, ONE, STRUCTURAL),
        ("value-channel gradient", W, W / 2, STRUCTURAL), ("key-channel gradient", W, W / 2, STRUCTURAL)]),
    "hyper_residual": ("hyper_residual", hyper_graph, "res", "training", [
        ("streams", ONE, ONE, STRUCTURAL), ("depth", L, L, (FIXED_MIXING,) + TR), ("depth gradient", L, L, TR),
        ("stream gradient", ONE, ONE, TR), ("mixing gradient", W, W, TR), ("write gradient", W, W, TR),
        ("branch gradient", ONE, ONE, TR)]),
    "depth_read": ("depth_read", attnres_graph, "read_attn0", "training", [
        ("key mean square", W, W, STRUCTURAL), ("logits", W, W, TR), ("denominator", L, L, STRUCTURAL),
        ("mixture", L, ONE, TR), ("mixing-weight gradient", W, W, TR),
        ("denominator gradient", L, L, TR), ("key radial gradient", W, W, TR),
        ("query gradient", L, L, TR), ("weight gradient", B, B / 2, STRUCTURAL)]),
    "depth_read-init": ("depth_read", attnres_graph, "read_attn0", "init", [
        ("key mean square", W, W, STRUCTURAL), ("logits", W, W, TR), ("denominator", L, L, STRUCTURAL),
        ("mixture", L, ONE, TR), ("mixing-weight gradient", W, W / 2, STRUCTURAL),
        ("denominator gradient", L, L / 2, STRUCTURAL), ("key radial gradient", W, W / 2, STRUCTURAL),
        ("query gradient", L, L / 2, STRUCTURAL), ("weight gradient", B, B / 2, STRUCTURAL)]),
    "depth_push": ("depth_push", attnres_graph, "push", "training", [("stack gradient", L, L, TR)]),
    "depth_push-init": ("depth_push", attnres_graph, "push", "init", [("stack gradient", L, L / 2, STRUCTURAL)]),
    "normalised residual": ("residual", lambda: normalised(), "res", "training", [
        ("depth", L, L, NORMALISED), ("mean square", W, W, STRUCTURAL), ("depth gradient", L, L, NORMALISED),
        ("radial gradient", W, W, TR),
        ("weight gradient", B, B / 2, STRUCTURAL)]),
    "normalised residual, alpha 1/2": ("residual", lambda: normalised(Fraction(1, 2)), "res", "training", [
        ("depth", L, L / 2, NORMALISED), ("mean square", W, W, STRUCTURAL), ("depth gradient", L, L / 2, NORMALISED),
        ("radial gradient", W, W, TR),
        ("weight gradient", B, B / 2, STRUCTURAL)]),
}


@pytest.mark.parametrize("case", sorted(HAND))
def test_declared_sums_by_hand(case):
    """Each declared sum's K, gain and the assumptions it rests on, derived by hand (exponents; `rules.sum_gains`:
    K / 2 independent, K aligned; a forward product sum's gain is the output's trained scale over a term's):

    * expand at init: h's copies are identical, so their gradients, each the cotangent's entry, add coherently over
      the n copies (K), whether the copies are summed or averaged.
    * mix: sum_i w_i x_i over n (grows): the trained output n^(1/2) w x over a term w x gives n (its init reading,
      orthogonal terms from different random maps, is K / 2); the weights' gradient sums g x over the values' rest m
      (fixed), the values' gradient sum_k w_ik g_k over the k targets (fixed).
    * route: k = G selected members, the trained output over a term c w v gives k (uncorrelated at init: K / 2); the
      normaliser S = sum of k positive scores = k s (claims.ROUTE_NORMALIZER under spread routing: K); backward a
      score's <g, v_e> over the d_model value coordinates and sum_j s_j dw_j over the k members: K in training, K / 2
      at init. At init along granularity (d_model fixed) the trained output is the routed change, Theta(1): the
      members' coherent changes (aligned over the k members) and the weights' part along the output gradient
      (claims.ROUTE_WEIGHTS_SPLIT, D^-1/2 with D fixed) are each k x k^-1, so over a term of 1/k the gain is k; the
      score gradient's sum over the fixed d_model is 1.
    * feature_softmax (the router's softmax over the N experts): the denominator, N positive exponentials (K); its
      backward sum_e p_e g_e over them (K in training, K / 2 at init), as softmax's (`softmax_sums`).
    * score_bias (a fixed (bucket, head) table read at fixed (query, key) pairs): its rows' gradient sums the batch
      and a fixed count of pairs, independent: B^(1/2), a bias's `weight_gradient`.
    * sink_softmax: the denominator, positive exponentials over T causal keys (K); sum_k p_k g_k over them (K in
      training); the sink's gradient over its B T uses, every position independent (P_eff = T): (B T)^(1/2).
    * shortconv: 4 fixed taps, so the window and its transpose are fixed sums (K = gain = 1); the taps' gradient over
      the batch (the graph has no positions), independent: B^(1/2).
    * delta_rule: memory fixed (the bounded decay); q . S and k_t . S_(t-1) over dk (W), q and k normalised maps of
      different random matrices (CLT at init), the read's change aligned (K, trained); backward over the fixed memory,
      over dv (q's S do, k's G v, beta's, the per-channel decay's) and over dk (v's G^T k, beta's, the erasure's
      k^T G): K in training, K / 2 at init.
    * hyper_residual: n fixed streams (the mixing, M g, sum_k c_k g_k: K = 1); over the L blocks the branch's own change
      is coherent (K, its init and own parts of one scale, asserted); backward one branch gradient per block (K in
      training); the mixing's and the write's g x over the d features (K in training).
    * depth_read (zero, trainable query; n = L stack sources): the keys' mean square over d (squares, K); the logits
      over d, the trainable query read aligned; the softmax denominator over the L sources (positive, K); the mixture,
      the stack's state over L, over its largest term (the embedding's, 1/L of the state the embedding sets: the block
      sums start at L^-1) gives 1; backward g . v_s over d, sum_s alpha_s dalpha_s over L, the keys' radial projection over d (K in
      training, K / 2 at init); the query's gradient over the L sources alike, then over the B uses (B^(1/2)).
    * depth_push: an entry's gradient sums the reads of the L later blocks (K in training, K / 2 at init).
    * normalised residual: c = factor x step = L^-1 (derived, alpha = 1) or L^(-1/2) (imposed); with writes
      uncorrelated with the stream, |(1 - c) x + c b| = 1 - c + O(c^2), so renormalising forgets the past at rate c^2:
      memory min(L, 1/c^2) = L in both; each write c (b - x), b and x of unit scale, adds to a stream 1/c times its
      size (gain L, L^(1/2)), the carried gradient alike; the renormalisation's squares over d (K), its radial
      gradient (K in training); the step's gradient over the batch, independent (B^(1/2))."""
    kind, graph, name, scale, expected = HAND[case]
    g = graph()
    d = derive(g) if scale == "training" else derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    op = g.tensors[name].producer
    assert op.kind == kind
    if kind == "hyper_residual":
        assert d.forward[op.inputs[3].name] == d.own[op.inputs[3].name]
    if kind == "residual":
        assert d.trained(op.inputs[0].name) == d.trained(op.inputs[1].name) == ONE
    expected = [(what, length, gain(d) if callable(gain) else gain, assumes) for what, length, gain, assumes in expected]
    assert [(s.what, s.length, s.gain, s.assumes) for s in of(op).accumulations(op, d)] == expected


# grid graphs that together hold every (kind, sum, length, gain) context the grid's term-declared sums
# (`Primitive.sum_rule`) take; the other grid graphs repeat them
TERM_READ_GRAPHS = ("hdit", "mlp2_relu", "attnres", "attn_norm_unit", "transformer")

# the contexts only the last two hold: the reads over n and the sequence sums, partially aligned ones included
ATTENTION_CONTEXTS = {
    ("attend", "input 0 gradient", "n", "n"), ("attend", "input 0 gradient", "n", "n^(1/2)"),
    ("attend", "input 1 gradient", "seq", "seq"), ("attend", "input 1 gradient", "seq", "seq^(1/2)"),
    ("attend", "values", "seq", "seq"), ("contract", "contraction", "n", "n"),
    ("contract", "input 0 gradient", "seq", "seq"), ("contract", "input 0 gradient", "seq", "seq^(1/2)"),
    ("contract", "input 1 gradient", "seq", "seq"), ("contract", "input 1 gradient", "seq", "seq^(1/2)"),
    ("softmax", "denominator", "seq", "seq"), ("softmax", "denominator gradient", "seq", "seq"),
    ("softmax", "denominator gradient", "seq", "seq^(1/2)")}


def _term_read_kinds(graph) -> set[str]:
    return {op.kind for op in graph.ops if of(op).sums is Sums.DECLARED and type(of(op)).sum_rule is Primitive.sum_rule}


@cache
def _term_reads(name: str) -> list:
    """(scale, kind, output, sum) for every term-declared sum of grid graph ``name`` at both gradient scales."""
    found = []
    for scale in ("training", "init"):
        d = _derived(GRAPHS[name](), scale)
        kinds = _term_read_kinds(d.graph)
        found += [(scale, op.kind, op.output.name, s) for op in d.graph.ops if op.kind in kinds
                  for s in of(op).accumulations(op, d)]
    return found


def test_the_term_read_gain_graphs_cover_every_context_the_grid_holds():
    assert (set().union(*(_term_read_kinds(GRAPHS[n]()) for n in TERM_READ_GRAPHS))
            == set().union(*(_term_read_kinds(graph()) for graph in GRAPHS.values())))
    assert ATTENTION_CONTEXTS <= {(kind, s.what, str(s.length), str(s.gain))
                                  for n in TERM_READ_GRAPHS for _, kind, _, s in _term_reads(n)}


@pytest.mark.parametrize("name", TERM_READ_GRAPHS)
def test_term_read_gains_lie_between_independent_and_aligned(name):
    """At the training and the init gradient scale, every sum of a kind whose sums its term declares
    (`Primitive.sum_rule`) has K / 2 <= gain <= K."""
    for scale, _, output, s in _term_reads(name):
        assert (s.length / 2).le(s.gain) and s.gain.le(s.length), (scale, output, s)


@copied
def _hyper_findings():
    return lint(hyper_graph(), ADAM, precision=Precision(BF16, BF16, BF16))


def test_sinkhorn_backward_sums_are_undeclared():
    """Sinkhorn's backward normalisation sums cancel beyond independent terms (the cotangent tends to one the diagonal
    scalings annihilate): measured here, the ratio |sum| / rms(term) of the earlier steps falls far below the
    independent sqrt(n); so its sums raise, and lint reports them unchecked."""
    torch.manual_seed(0)
    n, steps, x = 8, [], torch.randn(256, 8, 8, dtype=torch.float64).softmax(-1)
    for i in range(9):
        x = x.detach().requires_grad_()
        y = x / x.sum(-2 if i % 2 == 0 else -1, keepdim=True)
        steps.append((x, y, -2 if i % 2 == 0 else -1))
        x = y
    g, ratios = torch.randn_like(x), []
    for x, y, dim in reversed(steps):
        terms = (g * x).detach()
        if not ratios:
            # per matrix: mean of the squared sums over the n of one dim, and mean squared term; ratio^2 -> n (g independent)
            sums, squares = terms.sum(dim).pow(2).mean(-1).numpy(), terms.pow(2).mean((-2, -1)).numpy()
        ratios.append(float(terms.sum(dim).pow(2).mean().sqrt() / terms.pow(2).mean().sqrt()))
        g, = torch.autograd.grad(y, x, g)
    # the squared ratio is a ratio of means over the independent matrices
    assert abs(ratios[0] ** 2 - n) <= bands.ratio(sums, squares, n) and ratios[-1] < 0.05 * n ** 0.5
    found = _hyper_findings()
    # named by the nearest scaling parameter (`findings.nearest_params`: past the bias S_res)
    assert [f.params for f in found if f.kind == "precision unchecked" and "sinkhorn" in f.reason] == [("W_res",)]


def normalised(alpha: Fraction | None = None) -> Graph:
    """The normalised-stream MLP stack; ``alpha``: a residual multiplier L^-alpha imposed (default derived)."""
    return prenorm_mlp_stack(None if alpha is None else Mono.of(depth=-alpha), stream="normalized")


def test_fixed_length_sums_give_no_finding():
    """A sum over a fixed number of terms (streams, taps) has no growing K: lint reports no accumulation for it, and
    round to nearest's swamping says why it has no base value."""
    found = _hyper_findings()
    assert not [f for f in found if f.kind == "accumulation"
                and f.reason.startswith(("streams ", "stream gradient ", "branch gradient "))]
    (window,) = [e for e in accumulation_errors(derive(shortconv_graph()), BF16, "nearest") if e.sum.what == "window"]
    assert window.rho is None and window.why.startswith("a fixed-size sum")


class _Positions(torch.nn.Module):
    """The model zoo's MLP, traced at two sequence lengths too, so its uses count each position."""

    def __init__(self, width, seq):
        super().__init__()
        self.mlp, self.seq = MLP(int(width)), int(seq)

    def forward(self, x):
        return self.mlp(x)


def test_traced_weight_gradient_counts_each_position_once():
    """On a traced model a use's ``uses`` is the measured batch x positions count (`frontend.parameter_uses`), and P_eff
    (``positions``) is not counted again: every weight gradient sums over B x seq terms, for a hand graph too."""
    traced = trace(_Positions, lambda m: (torch.randn(2, m.seq, 32),), None, {"x": "BTF"},
                   axes={"width": (32, 64), "seq": (8, 16)}, objective=CROSS_ENTROPY)
    d = derive(traced.graph)
    gradients = {op.output.name: s for op in traced.graph.ops for s in of(op).accumulations(op, d)
                 if s.what == "weight gradient"}
    assert len(gradients) == 6                       # three linear weights, three biases
    assert {s.length for s in gradients.values()} == {Mono.of(batch=1, seq=1)}
    errors = accumulation_errors(d, BF16, "nearest")
    assert {e.sum.length for e in errors if e.sum.what == "weight gradient"} == {Mono.of(batch=1, seq=1)}
    assert declared("block", "W_o", "weight gradient").length == Mono.of(batch=1, seq=1)


def test_inconsistent_positions_raise():
    g = Graph(positions=Mono.of(seq=1))             # P_eff grows, the hard per-step count is fixed
    g.loss(g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), g.dim("out"), "W"))
    with pytest.raises(ValueError, match="exceeds the hard use count"):
        accumulation_errors(derive(g), BF16, "nearest")


def test_a_linear_use_reads_its_own_output_gradient():
    """A detached parameter gets no gradient, yet its use's input-gradient gain reads the use's own output gradient."""
    g = Graph()
    d = g.dim("d", width=1)
    y = g.linear(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), d, "W")
    y.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(y, d, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert d.params["W"].mu is None and d.grad["W"] is not None
    op = next(op for op in d.graph.ops if op.output.name == "W")
    (gain,) = [s.gain for s in of(op).accumulations(op, d) if s.what == "input gradient"]
    assert gain == d.grad[op.inputs[0].name] - d.grad["W"] - derived_factor(op, d) - d.scales["W"].trained


def _per_sequence_lookups():
    """Token and position tables at uses = P_eff = seq."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x = g.add(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"),
              g.linear(g.input("positions", g.dim("ctx", seq=1), encoding="position_index"), d, "pos_embed"), "x")
    g.loss(g.linear(x, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_incomparable_weight_gradient_counts():
    """A token table read by `copies` broadcast uses per example, its vocab growing: id t's row sums K = B copies /
    vocab terms (`UNIFORM_GROWTH`), at least the one hit of a read row: max(K, 1). Its terms are independent in training
    over batch x P_eff = B (P_eff = 1): K and B are incomparable (copies raise K, vocab lowers it), so the independent
    count is min(K, B) ray by ray, and the gain max(K - min(K, B) / 2, K / 2) = max(K / 2, K - B / 2) = max(B^1/2
    copies^1/2 vocab^-1/2, B^1/2 copies vocab^-1), a trained reading, at least one term's. At init every term is
    independent: K / 2, at least 1."""
    g = Graph(uses=Mono.of(copies=1))
    x = g.linear(g.input("tokens", g.dim("vocab", vocab=1)), g.dim("d", width=1), "embed")
    g.loss(g.linear(x, g.dim("out"), "W_out"))
    op, half = g.tensors["embed"].producer, Fraction(1, 2)
    count = Mono.of(batch=1, copies=1, vocab=-1)
    trained = Mono.of(batch=half, copies=half, vocab=-half).max(Mono.of(batch=half, copies=1, vocab=-1))
    (row,) = of(op).accumulations(op, derive(g))
    assert (row.length, row.gain, row.assumes) == (mono_max([count, ONE]), mono_max([trained, ONE]),
                                                   (TRAINED_GAIN_READING, UNIFORM_GROWTH))
    (row,) = of(op).accumulations(op, derive_for(g, ADAM, Assumptions(gradient_scale="init")))
    assert (row.length, row.gain, row.assumes) == (mono_max([count, ONE]), mono_max([count * half, ONE]),
                                                   (UNIFORM_GROWTH,))


def test_declared_lengths_and_gains():
    """Hand derivations (n: width, B: batch, G: groups, c: compression; gains at the training gradient scale):

    - lookup, id t's row: the output gradients at the positions holding t. A token id holds 1 / vocab of the B x uses
      positions: K = B (uses, vocab fixed: any law held fixed, `FIXED_ID_LAW`), B seq (uses seq), B / n (vocab n:
      `UNIFORM_GROWTH`; at least the read row's one hit: max(B / n, 1)); terms independent
      over batch x P_eff >= K: gain K / 2. A position index: once per sequence, K = B whatever seq, independent
      examples: B^1/2, nothing stated.
    - position_reduce over the seq positions of a graph input (no change): K = seq, independent at init
      (`INDEPENDENT_POSITIONS`): seq^1/2.
    - feature_reduce, the mean over n of h = W_in x: h is Theta(1) with a Theta(1) aligned change, so mean = n^-1 (h
      summed with gain n/2 at init, n for the change): trained 1, factor n^-1, gain 1 - (-n) - 0 = n, a trained reading.
    - pool over c slots: the normaliser's positive terms add aligned, c; the values (Theta(1)) times weights c^-1 give
      an output whose change w dv adds aligned (c^-1 c = 1): gain 1 - (-c) - 0 = c, read with `SPREAD_POOLING`; the
      denominator gradient at the training scale: aligned, c. The positional bias's slot j sums the logits' gradients
      at its slot of the B x T / r blocks (uses fixed): K = B c^-1, at least one, independent blocks (P_eff = positions
      / r = K / B): max((B c^-1)^1/2, 1).
    - grouped W_q (broadcast, fan-in n, G members of head_dim fixed): the stacked (G head_dim x n) matrix's crossed
      fans give its init min(G^1/2 n^-1, n^-1/2), its trained output 1 on an O(1) input: forward over n terms, gain
      1 - sigma = max(G^-1/2 n, n^1/2) (n along width alone); the input gradient sums G x head_dim terms, aligned over
      the members (`ALIGNED_MEMBERS`), of a trained O(1) gradient: gain -sigma - 0 + 0 = max(G^1/2, G n^-1/2) (G along
      groups alone); the weight gradient sums the B positions (uses fixed): B^1/2. The batched W_block's input
      gradient sums its fixed fan-out only: K = gain = 1.
    - routed experts (top-1 of n, `Graph.route`): a member's output gradient is nonzero at its selected positions
      only. expert_up's input gradient sums n x ff terms of which ff = n are nonzero: K = n; the backward rule's
      aligned sum over the active member, (k + N) / 2 + ... = n over the RMS over all members, is n - n/2 over the
      nonzero terms' RMS (N / k)^1/2 larger: n^1/2 (one member's fan-out). The gate's input gradient: one nonzero
      score, K = gain = 1. A member's weight gradient: the B / n positions selecting it, at least one: max((B
      n^-1)^1/2, 1). All rest on the route's balance, every-step selection and spread weights (`BALANCED_EXPOSURE`,
      `ROUTED_SELECTION`, `SPREAD_ROUTING`).
    """
    half = Fraction(1, 2)
    n, b, groups, c = Mono.of(width=1), Mono.of(batch=1), Mono.of(groups=1), Mono.of(compression=1)
    seq = Mono.of(seq=1)
    trained = TRAINED_GAIN_READING
    routed = (BALANCED_EXPOSURE, ROUTED_SELECTION, SPREAD_ROUTING)

    def sums(setup, name, graph=None):
        graph, d = graph if graph is not None else _setup(setup)[:2]
        op = graph.tensors[name].producer
        return {s.what: (s.length, s.gain, s.assumes) for s in of(op).accumulations(op, d)}

    def derived(graph):
        return graph, derive(graph)

    assert sums("lookup", "embed") == {"row gradient": (b, b * half, (FIXED_ID_LAW,))}
    assert sums("lookup", "pos_embed") == {"row gradient": (b, b * half, ())}
    per_sequence = derived(_per_sequence_lookups())
    assert sums(None, "embed", per_sequence) == {"row gradient": (b + seq, (b + seq) * half, (FIXED_ID_LAW,))}
    assert sums(None, "pos_embed", per_sequence) == {"row gradient": (b, b * half, ())}
    growing_vocab = derived(lookup_mlp())
    assert sums(None, "embed", growing_vocab)["row gradient"] == (mono_max([b - n, ONE]), mono_max([(b - n) * half, ONE]),
                                                                  (UNIFORM_GROWTH,))
    # its piecewise length has no single swamping power (`_gain_fraction`): stated, not an abort of the lint
    (row,) = (e for e in accumulation_errors(growing_vocab[1], BF16, "nearest") if e.op == "embed")
    assert row.rho is None and row.why == "a piecewise length max(1, B n^-1): no single power of K0"
    routed_graph = derived(topk_moe(True))
    assert sums(None, "expert_up", routed_graph)["input gradient"] == (n, n * half, (trained, ALIGNED_MEMBERS) + routed)
    assert sums(None, "gate", routed_graph)["input gradient"] == (Mono(), Mono(), (trained,) + routed)
    assert sums(None, "expert_up", routed_graph)["weight gradient"] == (mono_max([b - n, ONE]),
                                                                       mono_max([(b - n) * half, ONE]), routed)
    assert sums("reductions", "pooled") == {"reduction": (seq, seq * half, (INDEPENDENT_POSITIONS,))}
    assert sums("reductions", "mean") == {"reduction": (n, n, (ALIGNED_CHANGES, trained))}
    assert sums("pooled", "pooled") == {"denominator": (c, c, ()), "pooled values": (c, c, (SPREAD_POOLING, trained)),
                                        "denominator gradient": (c, c, (trained,)),
                                        "weight gradient": (mono_max([b - c, ONE]), mono_max([(b - c) * half, ONE]),
                                                            ())}
    assert sums("grouped", "W_q") == {"forward": (n, mono_max((n - groups * half, n * half)), (trained,)),
                                      "input gradient": (groups, mono_max((groups * half, groups - n * half)),
                                                         (trained, ALIGNED_MEMBERS)),
                                      "weight gradient": (b, b * half, ())}
    assert sums("grouped", "W_block")["input gradient"] == (Mono(), Mono(), (trained,))


def test_undeclared_sums_raise():
    """A frontier primitive (sinkhorn)."""
    with pytest.raises(UndeclaredSums, match="sinkhorn: accumulation of .* is not declared"):
        accumulation_errors(derive(multi_stream()), BF16, "nearest")


# labels at the band's edge, gated in `test_band_edge_offset` only: `tests/known_misses.py`
def test_records_exponents_assumptions_and_crossings():
    _, d, *_ = _setup("block")
    base = {("ln", "mean square"): 32, ("W_o", "forward"): 32, ("W_o", "weight gradient"): 512}
    nearest = {(e.op, e.sum.what): e for e in accumulation_errors(d, BF16, "nearest", base)}
    stochastic = {(e.op, e.sum.what): e for e in accumulation_errors(d, BF16, "stochastic", base)}
    square, forward = nearest[("ln", "mean square")], nearest[("W_o", "forward")]
    width = Mono.of(width=1)
    assert (square.error.exponent, square.worst.exponent, square.swamping.exponent) == (width / 2, width, width)
    assert forward.swamping.exponent == width / 2
    assert {s.name for s in square.stated} == {"bounded partial sums", "mean-independent rounding",
                                               "swamping read at RMS values"}
    assert {s.name for s in stochastic[("ln", "mean square")].stated} == {"bounded partial sums"}
    assert stochastic[("ln", "mean square")].swamping is None
    assert stochastic[("ln", "mean square")].worst.base == 2 * square.worst.base == 2 * 2 ** -8 * 32
    # bf16 u = 2^-8, K = 32 r at width ratio r: the aligned mean square stagnates at u K = 1 (r = 8), the independent
    # forward sum at u sqrt(K) = 1 (r = 2048); the forward error u sqrt(K) reaches 0.1 at r = (0.1 / u)^2 / 32
    assert square.swamping.crossing(1.0, "width", 1.0) == pytest.approx(8.0)
    assert forward.swamping.crossing(1.0, "width", 1.0) == pytest.approx(2048.0)
    assert forward.error.crossing(0.1, "width", 1.0) == pytest.approx((0.1 / 2 ** -8) ** 2 / 32)
    # the weight gradient sums over batch x positions: its gain B^(1/2) seq^(1/2) is a power of K, so the swamping
    # value at the base is u K0^(1/2)
    gradient = nearest[("W_o", "weight gradient")]
    assert gradient.sum.length == Mono.of(batch=1, seq=1)
    assert gradient.swamping.base == pytest.approx(2 ** -8 * 512 ** 0.5) and gradient.why is None
    assert nearest[("W_o", "input gradient")].error.base is None           # no base length: nothing evaluated
    assert nearest[("W_o", "input gradient")].error.crossing(0.1, "width", 1.0) is None


def test_unevaluated_swamping_says_why():
    _, d, *_ = _setup("block")
    fixed = {e.sum.what: e for e in accumulation_errors(d, BF16, "nearest", {("unembed", "input gradient"): 64})
             if e.op == "unembed"}["input gradient"]
    assert fixed.swamping.base is None and "fixed-size" in fixed.why


def test_swamping_reading_fails_for_terms_below_their_rms():
    """`SWAMPING_AT_RMS_VALUES` reads every term at its RMS. The engine's bf16 mean square of 32 r terms first lets a
    typical term be absorbed at r = 8 (K = 256); at K = 64 (r = 2) it reads none absorbed, yet one term of 2^10
    before 63 ones loses every one (bf16's spacing at 1024 is 8). Equal terms, where the reading holds, all move."""
    _, d, *_ = _setup("block")
    square = {(e.op, e.sum.what): e
              for e in accumulation_errors(d, BF16, "nearest", {("ln", "mean square"): 32})}[("ln", "mean square")]
    assert SWAMPING_AT_RMS_VALUES in square.stated
    assert square.swamping.crossing(1.0, "width", 1.0) == pytest.approx(8.0)
    skewed = torch.tensor([[2.0 ** 10] + [1.0] * 63], dtype=torch.float64)
    assert recursive_sum(skewed, torch.bfloat16).item() == 2.0 ** 10
    assert recursive_sum(torch.ones(1, 64, dtype=torch.float64), torch.bfloat16).item() == 64


def test_cancellation_beyond_independent_is_rejected(monkeypatch):
    width = Mono.of(width=1)
    graph, d, *_ = _setup("block")
    op = graph.tensors["ln"].producer
    monkeypatch.setattr(type(of(op)), "accumulations",
                        lambda self, op, d: (Accumulation("mean square", width, width / 4, forward=True),))
    with pytest.raises(ValueError, match="outside"):
        accumulation_errors(d, BF16, "nearest")
