"""Accumulation precision (`precision.accumulation`, `Primitive.accumulations`): every declared sum is executed through
the shipped op, its terms summed with every partial sum rounded to fp16 / bf16 (`experiments/precision_emulation.py`).

Slopes are log-log over 5 sizes (a factor 16) of an rms over 512 rows, one per independent seed set (`SET_RUNS`
independently initialised models each, `SETS` sets), read through `tests/slope_null.py`: the exponent is the declared
one, the competing reading is rejected at its power, and where the finite sizes sit off the exponent by more than the
spread the offset is recorded (`OFFSETS`). An error slope is compared with the standard rounding-error model's on the
same terms (`standard_model`), whose slope carries the declared exponent. Bounds are checked as upper bounds. The
null: fp32 accumulation of the same terms stays under 1% of the fp16 error, so the reference sum and the emulation are
not what is measured.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.precision_emulation import recursive_sum, relative_rms_error
from experiments.reporting import slope
from tensor_engine import ADAM, Graph, Mono, Precision, derive, derive_for, lint, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, NORMALIZED_STREAM_TRANSPORT, ROUTED_SELECTION,
                                       SWAMPING_AT_RMS_VALUES, TRAINED_GAIN_READING, UNIFORM_IDS, Assumptions,
                                       Coherence)
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import (lookup_mlp, multi_stream, prenorm_attention_block, prenorm_mlp_stack,
                                            topk_moe)
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.rules import sum_gains
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Accumulation, Primitive, Sums, UndeclaredSums, derived_factor
from tensor_engine.primitives.delta_rule import UNCORRELATED_SCORES, conformance_graph as delta_rule_graph
from tensor_engine.primitives.depth_read import attnres_graph, source_keys
from tensor_engine.primitives.feature_reduce import ALIGNED_CHANGES
from tensor_engine.assumptions import ALIGNED_MEMBERS
from tensor_engine.primitives.hyper_residual import FIXED_MIXING, conformance_graph as hyper_graph
from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
from tensor_engine.primitives.pool import SPREAD_POOLING
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.primitives.residual import UNCORRELATED_WRITES, _normalized as residual_normalized
from tensor_engine.primitives.score_bias import conformance_graph as score_bias_graph
from tensor_engine.primitives.route import BALANCED_EXPOSURE, SPREAD_ROUTING, UNCORRELATED_MEMBERS, moe_block
from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE, conformance_graph as shortconv_graph
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_ops import NORMALIZED_EPS
from tests import bands
from tests.cached import cache, copied
from tests.known_misses import listed
from tests.slope_null import FINDING, SETS, Mean, expected_miss, misses

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention

ROWS = 512
SET_RUNS = 2        # independently initialised models in one seed set
SR_DRAWS = 3
TORCH_ADAM_BETAS, TORCH_ADAM_EPS = (0.9, 0.999), 1e-8      # torch.optim.Adam's defaults, the measured runs'
BASE = {"vocab": 64, "d_model": 32, "heads": 1, "head_dim": 32}     # head_dim >= 8: K >= 8 in every case
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
WIDTHS = (0.25, 0.5, 1, 2, 4)
SEQS = (16, 32, 64, 128, 256)
BATCHES = (4, 8, 16, 32, 64)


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


@cache
def _setup_rules(name):
    return parameterize(derive_for(_setup(name)[0], ADAM), ADAM)


def model_at(width: float, seed: int = 0, setup: str = "block", depth: float = 1.0, axes=None) -> GraphModel:
    """``axes``: the other axes' ratios (groups, compression, granularity)."""
    graph, d, base, base_depth = _setup(setup)
    torch.manual_seed(seed)
    ratios = {"width": width, "seq": 1.0, "depth": depth, "groups": 1.0, "compression": 1.0, "granularity": 1.0,
              **(axes or {})}
    return GraphModel(graph, d, _setup_rules(setup), Shape(base, ratios, base_depth)).double()


def run(width: float, seq: int, batch: int, seed: int, setup: str, depth: float, axes, reads: tuple[str, ...]):
    """The model's recorded tensors at init, float64: each tensor at its first layer, and every layer's under
    ``"@layers"``. The backward is pruned to the gradients ``reads`` names (those tensors' at every layer and their
    ops' parameters', each complete; other tensors' gradients are unspecified); none: no autograd graph. A setup without a dense
    input reads tokens, each id equally often (`UNIFORM_IDS`, its count exact); else every dense input is drawn (``"x"``
    the main one)."""
    model = model_at(width, seed, setup, depth, axes)
    graph, base = model.graph, model.shape.base
    inputs = {t.name: torch.randn(batch, seq, model.shape.size(graph, t.dims[0].name), dtype=torch.float64)
              for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"}
    tokens = None if inputs else (torch.randperm(batch * seq) % base["vocab"]).reshape(batch, seq)
    x = inputs["x"] if inputs else tokens
    with torch.set_grad_enabled(bool(reads)):
        losses, recorded = model(tokens, record=True, retain_grad=bool(reads), inputs=inputs)
    if reads:
        read = [t for name in reads for t in _with_parameters(model, name, recorded[name])]
        loss = sum((y * torch.randn_like(y)).sum() for y in losses)
        loss.backward(retain_graph=True, inputs=read)    # the graph kept for contributions
    return model, {"x": x, "@layers": recorded, **{name: values[0] for name, values in recorded.items()}}


def _with_parameters(model, name, layers):
    """``name``'s recorded tensors and its op's stored parameter at each of their layers."""
    op = model.graph.tensors[name].producer
    return layers + ([model.params[model._key(op, layer)] for layer in range(len(layers))] if op.param else [])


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


CASES = {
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
    ("attend", "value gradient"): ("block", "attn", "seq", _value_gradient, ("attn", "W_v")),
    ("attend", "probability gradient"): ("block", "attn", "width", _probability_gradient, ("attn", "probs")),
    ("softmax", "weighted gradient"): ("block", "probs", "seq", _weighted_gradient, ("probs", "scores")),
    ("contract", "query gradient"): ("block", "scores", "seq", _query_gradient, ("scores", "W_q")),
    ("contract", "key gradient"): ("block", "scores", "seq", _key_gradient, ("scores", "W_k")),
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
    ("pool", "weighted gradient"): ("pooled", "pooled", "compression", _pool_weighted_gradient, ("pooled", "W_z")),
    ("pool", "weight gradient"): ("pooled", "pooled", "compression", _pool_bias_gradient, ("pooled",)),
    ("grouped", "forward"): ("grouped", "W_q", "width", _grouped_forward, ()),
    ("grouped", "input gradient"): ("grouped", "W_q", "groups", _grouped_input_gradient, ("W_q", "W_in")),
    ("grouped", "weight gradient"): ("grouped", "W_q", "batch", _parameter_gradient(
        "W_q", lambda rec, w: rec["W_q"].grad[..., None] * rec["W_in"][..., None, None, :]), ("W_q",)),
    ("mix", "forward"): ("mixed", "mix", "width", _mix_forward, ()),
    ("sink_softmax", "denominator"): ("sink", "probs", "seq", _sink_denominator, ()),
    ("sink_softmax", "weighted gradient"): ("sink", "probs", "seq", _sink_weighted_gradient, ("probs", "scores")),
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
BOUND_ONLY = {("attend", "value gradient"), ("contract", "key gradient"), ("depth_read", "mixture")}
# Declared gains that are trained readings (`TRAINED_GAIN_READING`), which init cannot show. Measured after training:
# the linear forward's (`test_trained_readout_forward_gain`) and the residual depth's
# (`test_trained_depth_gain_is_an_upper_bound`); the others are unvalidated.
TRAINED_GAINS = {("contract", "contraction"), ("contract", "query gradient"), ("contract", "key gradient"),
                 ("attend", "values"), ("attend", "value gradient"), ("attend", "probability gradient"),
                 ("softmax", "weighted gradient"), ("norm", "radial gradient"), ("norm", "mean gradient"),
                 ("residual", "depth"), ("residual", "depth gradient"), ("expand", "copies gradient"),
                 ("feature_reduce", "reduction"), ("pool", "pooled values"), ("pool", "weighted gradient"),
                 ("grouped", "forward"), ("grouped", "input gradient"),
                 ("mix", "forward"), ("sink_softmax", "weighted gradient"), ("depth_read", "mixture")}
# Trained readings whose terms are independent at init: measured there at K / 2, which the reading must not undercut
INIT_INDEPENDENT = {("feature_reduce", "reduction"), ("pool", "pooled values"), ("pool", "weighted gradient"),
                    ("grouped", "forward"), ("grouped", "input gradient")}
RATIOS = (1, 2, 4, 8, 16)
# (width, seq, batch, depth, other axes' ratios); compression: blocks of 8 to 128 of 128 positions
SIZES = {"width": [(w, 8, 64, 1.0, {}) for w in WIDTHS], "seq": [(1.0, t, 64, 1.0, {}) for t in SEQS],
         "batch": [(1.0, 16, b, 1.0, {}) for b in BATCHES], "depth": [(1.0, 8, 16, r, {}) for r in RATIOS],
         "groups": [(1.0, 8, 64, 1.0, {"groups": g}) for g in WIDTHS],
         "compression": [(1.0, 128, 16, 1.0, {"compression": c}) for c in RATIOS],
         "granularity": [(1.0, 8, 16, 1.0, {"granularity": r}) for r in RATIOS]}


def declared(setup: str, name: str, what: str) -> Accumulation:
    graph, d, *_ = _setup(setup)
    op = graph.tensors[name].producer
    return next(s for s in of(op).accumulations(op, d) if s.what == what)


def readings(length, axis: str) -> list[float]:
    """The exponents along ``axis`` of a sum of ``length`` terms read aligned and independent (`rules.sum_gains`)."""
    return [max(float(term.get(axis)) for term in sum_gains(length, how)) for how in Coherence]


# label -> the offset of a slope off its exponent beyond the seed-set band, measured on held-out seed sets SETS ..
# 2 SETS - 1 (`_gated(case, SETS)`): `tests/known_misses.py`
OFFSETS = listed("precision offsets")


def assert_slope(sizes, curves, expected: float, competing=(), label=None) -> Mean:
    """The log-log slope of each seed set's curve over ``sizes`` rejects each ``competing`` exponent with power and is
    ``expected`` in its band, or, for a ``label`` in `OFFSETS`, at its recorded offset (`slope_null.misses`)."""
    mean = Mean.of([slope(sizes, curve) for curve in curves])
    for other in competing:
        if other != expected:
            assert mean.rejects(other, at=expected), (label, mean, expected, other)
    assert not misses({label: mean}, {label: expected}, recorded(label)), (label, mean)
    return mean


def recorded(label) -> dict:
    """``label``'s recorded offset (`OFFSETS`), if any."""
    return {label: OFFSETS[label]} if label in OFFSETS else {}


def test_every_primitive_states_its_sums():
    """Every primitive states its sums: the ones not declared yet (a str: it raises), ``Sums.NONE`` (the base rule
    returns none), or ``Sums.DECLARED`` (its own `sum_rule`, with numerical conformance cases or hand-derived
    declarations, `HAND`). Every sum the setups' graphs declare is one of those."""
    undeclared = {kind for kind, p in PRIMITIVES.items() if isinstance(p.sums, str)}
    sum_free = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.NONE}
    declaring = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.DECLARED}
    assert undeclared | sum_free | declaring == set(PRIMITIVES)
    for kind in undeclared:
        with pytest.raises(UndeclaredSums, match="not declared"):
            PRIMITIVES[kind].accumulations(None, None)
    assert all(PRIMITIVES[kind].accumulations(None, None) == () for kind in sum_free)
    assert all(type(PRIMITIVES[kind]).sum_rule is not Primitive.sum_rule for kind in declaring)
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
    from tensor_engine.primitives.delta_rule import _contraction_certificate, _erasure_contracts
    slots = op.attrs["slots"]
    certified = ("decay" in slots and _contraction_certificate(op.inputs[slots.index("decay")]) is not None
                 and (not op.attrs["erase"] or _erasure_contracts(op)))
    return op.attrs["memory" if certified else "span"]


# the forward sums whose rules read an effective horizon below the structural count declared: (kind, sum) -> whether
# the op reads one, the horizon its accumulation reads (None: at most the declared) and the count declared
HORIZONS = {("residual", "depth"): (residual_normalized, None, lambda op: op.attrs["depth"]),
            ("delta_rule", "memory"): (lambda op: True, lambda op: op.attrs["memory"], _scan_declared)}


def test_every_forward_accumulation_is_a_declared_forward_sum():
    """A forward sum's term count has one source, `Primitive.forward_sums`, which `feature_softmax.joint_growth` reads.
    In the setups' and hand cases' graphs (every declaring kind, `test_every_primitive_states_its_sums`) a declaring
    op's forward accumulations are its declared forward sums, names unrepeated, each of exactly the declared length but
    where its rule reads an effective horizon (`HORIZONS`: a normalised stream's memory, a scan's; the declaration is
    then the structural count, a scan's span unless its transition is certified). The
    stream start and the stream map execute no sum but declare their blocks' writes; Sinkhorn, its precision sums
    undeclared, declares its normalisations; undeclared sums raise."""
    declaring = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.DECLARED}
    overriding = {kind for kind, p in PRIMITIVES.items() if type(p).forward_sums is not Primitive.forward_sums}
    assert declaring <= overriding and overriding - declaring == {"stream", "stream_map", "sinkhorn"}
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
                assert forward == [] and set(names) <= {"depth"}, (op.output.name, names)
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
HAND = {
    "mix": ("mix", mixed, "mix", "training", [
        ("forward", W, W, (ORTHOGONAL_TERMS,) + TR), ("weights gradient", ONE, ONE, TR),
        ("values gradient", ONE, ONE, TR)]),
    "route": ("route", moe_block, "routed", "training", [
        ("forward", G, G, (UNCORRELATED_MEMBERS,) + TR), ("normaliser", G, G, (SPREAD_ROUTING,)),
        ("score gradient", W, W, TR), ("normaliser gradient", G, G, TR)]),
    "route-init": ("route", lambda: moe_block().along({"granularity": Fraction(1)}, axis="granularity"), "routed",
                   "init", [("forward", G, G, (UNCORRELATED_MEMBERS,) + TR), ("normaliser", G, G, (SPREAD_ROUTING,)),
                            ("score gradient", ONE, ONE, STRUCTURAL), ("normaliser gradient", G, G / 2, STRUCTURAL)]),
    "feature_softmax": ("feature_softmax", lambda: moe_block("softmax"), "scores", "training", [
        ("denominator", N, N, STRUCTURAL), ("weighted gradient", N, N, TR)]),
    "feature_softmax-init": ("feature_softmax", lambda: moe_block("softmax"), "scores", "init", [
        ("denominator", N, N, STRUCTURAL), ("weighted gradient", N, N / 2, STRUCTURAL)]),
    "score_bias": ("score_bias", score_bias_graph, "biased", "training", [("weight gradient", B, B / 2, STRUCTURAL)]),
    "sink_softmax": ("sink_softmax", sink_attention, "probs", "training", [
        ("denominator", T, T, STRUCTURAL), ("weighted gradient", T, T, TR),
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
        ("weighted gradient", L, L, TR), ("key radial gradient", W, W, TR),
        ("query gradient", L, L, TR), ("weight gradient", B, B / 2, STRUCTURAL)]),
    "depth_read-init": ("depth_read", attnres_graph, "read_attn0", "init", [
        ("key mean square", W, W, STRUCTURAL), ("logits", W, W, TR), ("denominator", L, L, STRUCTURAL),
        ("mixture", L, ONE, TR), ("mixing-weight gradient", W, W / 2, STRUCTURAL),
        ("weighted gradient", L, L / 2, STRUCTURAL), ("key radial gradient", W, W / 2, STRUCTURAL),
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
      and a fixed count of pairs, independent: B^(1/2), as `Bias.sum_rule`.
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


def _rms_vjp(g, h):
    """The backward of h / sqrt(mean(h^2) + eps) over the last dim."""
    ms = h.pow(2).mean(-1, keepdim=True) + NORMALIZED_EPS
    return (g - h * (g * h).mean(-1, keepdim=True) / ms) / ms.sqrt()


@copied
def _derived_stream(alpha):
    graph = normalised(alpha)
    return graph, derive(graph)


def _stream_recursions(alpha, ratio, seed, dtype=None):
    """The normalised stream's recursions over its blocks, from the recorded writes b_l: forward x_(l+1) = N(x_l +
    c (b_l - x_l)) and backward g_l = (1 - c) N_l^T g_(l+1) + beta_l (beta_l: the branch path's part of x_l's
    gradient), each accumulator (not the stored stream) rounded to ``dtype`` (None: exact). Returns (forward,
    backward, shipped forward, shipped backward, c, the stream over a write)."""
    graph, d = _derived_stream(alpha)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"in": 16, "d_model": 32, "d_ff": 32, "out": 8}, {"width": 1.0, "depth": ratio},
                             {"stream": 4})).double()
    x0 = torch.randn(16, 8, 16, dtype=torch.float64)
    (logits,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x0})
    (logits * torch.randn_like(logits)).sum().backward()
    _, _, step, factor = weight(model, "res")
    c = (factor * step).detach()
    streams = [recorded["stream"][0]] + recorded["res"]
    writes, grads = recorded["branch_norm"], [x.grad for x in streams]
    scale = grads[-1].pow(2).mean().sqrt()
    hs = [x + c * (b - x) for x, b in zip(streams, writes)]
    betas = [(gx - (1 - c) * _rms_vjp(gy, h)) / scale for gx, gy, h in zip(grads, grads[1:], hs)]

    def rnd(v):
        return v if dtype is None else v.to(dtype).double()
    x = streams[0]
    for b in writes:
        h = rnd(x + c * (b - x))
        x = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + NORMALIZED_EPS)
    g = grads[-1] / scale
    for h, beta in zip(hs[::-1], betas[::-1]):
        g = rnd((1 - c) * _rms_vjp(g, h) + beta)
    ratio = (streams[-1].pow(2).mean() / (c * (writes[-1] - streams[-2])).pow(2).mean()).sqrt()
    return x.detach(), g.detach(), streams[-1].detach(), grads[0] / scale, c, float(ratio.detach())


def _stream_sums(alpha):
    """The normalised stream's declared depth and depth-gradient sums (same length L and gain 1/c)."""
    graph = normalised(None if alpha == 1 else alpha)
    op = graph.tensors["res"].producer
    depth, gradient = (s for s in of(op).accumulations(op, derive(graph)) if s.what in ("depth", "depth gradient"))
    assert depth.length == gradient.length == L and depth.gain == gradient.gain == Mono.of(depth=alpha)
    return depth


def _stream_sweep(alpha, k: int):
    """Seed set ``k`` of the normalised stream's depth sums executed with each accumulator rounded to fp16 (the
    recursion, from the shipped model's recorded writes), depths 4 to 64 blocks: ({forward, backward: relative error},
    stream over a write) per depth. float64 reproduces the shipped stream and gradient, and each error is within u
    M^(1/2) (M = min(L, 1/c^2))."""
    u = float(FP16.unit_roundoff)
    errors, gains = {"forward": [], "backward": []}, []
    for ratio in RATIOS:
        forward, backward, ratios = [], [], []
        for seed in range(SET_RUNS * k, SET_RUNS * (k + 1)):
            exact_x, exact_g, shipped_x, shipped_g, c, gain = _stream_recursions(alpha, ratio, seed)
            assert torch.allclose(exact_x, shipped_x, rtol=1e-9, atol=1e-12)
            assert torch.allclose(exact_g, shipped_g, rtol=1e-9, atol=1e-12)
            x, g, *_ = _stream_recursions(alpha, ratio, seed, torch.float16)
            forward.append(float((x - exact_x).pow(2).mean() / exact_x.pow(2).mean()))
            backward.append(float((g - exact_g).pow(2).mean() / exact_g.pow(2).mean()))
            ratios.append(gain)
        memory = min(4 * ratio, float(c.mean()) ** -2)
        for key, sample in (("forward", forward), ("backward", backward)):
            error = (sum(sample) / SET_RUNS) ** 0.5
            assert error <= u * memory ** 0.5
            errors[key].append(error)
        gains.append(sum(ratios) / SET_RUNS)
    return errors, gains


@pytest.mark.parametrize("alpha", [Fraction(1), Fraction(1, 2)], ids=["alpha 1", "alpha 1/2"])
def test_normalised_stream_depth_sums_reproduce_the_shipped_stream(alpha):
    """One seed set (`_stream_sweep`): the emulated sums are the shipped ones and their errors within the bound."""
    _stream_sums(alpha)
    _stream_sweep(alpha, 0)


@pytest.mark.slow
@pytest.mark.parametrize("alpha", [Fraction(1), Fraction(1, 2)], ids=["alpha 1", "alpha 1/2"])
def test_normalised_stream_depth_sums(alpha):
    """Over SETS seed sets (`_stream_sweep`): the relative error grows like u M^(1/2) (M = L), rejecting L, at its
    recorded offset (`OFFSETS`), and the stream over a write like the declared gain 1/c (L, L^(1/2))."""
    depth = _stream_sums(alpha)
    sweeps = [_stream_sweep(alpha, k) for k in range(SETS)]
    length = float(depth.length.get("depth"))
    for key in ("forward", "backward"):
        assert_slope(RATIOS, [errors[key] for errors, _ in sweeps], length / 2, [length], ("stream", alpha, key))
    assert_slope(RATIOS, [gains for _, gains in sweeps], float(depth.gain.get("depth")),
                 readings(depth.length, "depth"), ("stream", alpha, "gain"))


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
    vocab terms (`UNIFORM_IDS`), independent in training over batch x P_eff = B (P_eff = 1): K and B are incomparable
    (copies raise K, vocab lowers it), so the independent count is min(K, B) ray by ray, and the gain
    max(K - min(K, B) / 2, K / 2) = max(K / 2, K - B / 2) = max(B^1/2 copies^1/2 vocab^-1/2, B^1/2 copies vocab^-1), a
    trained reading. At init every term is independent: K / 2."""
    g = Graph(uses=Mono.of(copies=1))
    x = g.linear(g.input("tokens", g.dim("vocab", vocab=1)), g.dim("d", width=1), "embed")
    g.loss(g.linear(x, g.dim("out"), "W_out"))
    op, half = g.tensors["embed"].producer, Fraction(1, 2)
    count = Mono.of(batch=1, copies=1, vocab=-1)
    trained = Mono.of(batch=half, copies=half, vocab=-half).max(Mono.of(batch=half, copies=1, vocab=-1))
    (row,) = of(op).accumulations(op, derive(g))
    assert (row.length, row.gain, row.assumes) == (count, trained, (TRAINED_GAIN_READING, UNIFORM_IDS))
    (row,) = of(op).accumulations(op, derive_for(g, ADAM, Assumptions(gradient_scale="init")))
    assert (row.length, row.gain, row.assumes) == (count, count * half, (UNIFORM_IDS,))


def test_declared_lengths_and_gains():
    """Hand derivations (n: width, B: batch, G: groups, c: compression; gains at the training gradient scale):

    - lookup, id t's row: the output gradients at the positions holding t. A token id holds 1 / vocab of the B x uses
      positions (`UNIFORM_IDS`): K = B (uses, vocab fixed), B seq (uses seq), B / n (vocab n); terms independent
      over batch x P_eff >= K: gain K / 2. A position index: once per sequence, K = B whatever seq, independent
      examples: B^1/2, nothing stated.
    - position_reduce over the seq positions of a graph input (no change): K = seq, independent at init
      (`INDEPENDENT_POSITIONS`): seq^1/2.
    - feature_reduce, the mean over n of h = W_in x: h is Theta(1) with a Theta(1) aligned change, so mean = n^-1 (h
      summed with gain n/2 at init, n for the change): trained 1, factor n^-1, gain 1 - (-n) - 0 = n, a trained reading.
    - pool over c slots: the normaliser's positive terms add aligned, c; the values (Theta(1)) times weights c^-1 give
      an output whose change w dv adds aligned (c^-1 c = 1): gain 1 - (-c) - 0 = c, read with `SPREAD_POOLING`; the
      weighted gradient at the training scale: aligned, c. The positional bias's slot j sums the logits' gradients
      at its slot of the B x T / r blocks (uses fixed): K = B c^-1, independent blocks (P_eff = positions / r = K / B):
      (B c^-1)^1/2.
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
      score, K = gain = 1. A member's weight gradient: the B / n positions selecting it, (B n^-1)^1/2. All rest on the
      route's balance, every-step selection and spread weights (`BALANCED_EXPOSURE`, `ROUTED_SELECTION`,
      `SPREAD_ROUTING`).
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

    assert sums("lookup", "embed") == {"row gradient": (b, b * half, (UNIFORM_IDS,))}
    assert sums("lookup", "pos_embed") == {"row gradient": (b, b * half, ())}
    per_sequence = derived(_per_sequence_lookups())
    assert sums(None, "embed", per_sequence) == {"row gradient": (b + seq, (b + seq) * half, (UNIFORM_IDS,))}
    assert sums(None, "pos_embed", per_sequence) == {"row gradient": (b, b * half, ())}
    growing_vocab = derived(lookup_mlp())
    assert sums(None, "embed", growing_vocab)["row gradient"][:2] == (b - n, (b - n) * half)
    routed_graph = derived(topk_moe(True))
    assert sums(None, "expert_up", routed_graph)["input gradient"] == (n, n * half, (trained, ALIGNED_MEMBERS) + routed)
    assert sums(None, "gate", routed_graph)["input gradient"] == (Mono(), Mono(), (trained,) + routed)
    assert sums(None, "expert_up", routed_graph)["weight gradient"] == (b - n, (b - n) * half, routed)
    assert sums("reductions", "pooled") == {"reduction": (seq, seq * half, (INDEPENDENT_POSITIONS,))}
    assert sums("reductions", "mean") == {"reduction": (n, n, (ALIGNED_CHANGES, trained))}
    assert sums("pooled", "pooled") == {"denominator": (c, c, ()), "pooled values": (c, c, (SPREAD_POOLING, trained)),
                                        "weighted gradient": (c, c, (trained,)),
                                        "weight gradient": (b - c, (b - c) * half, ())}
    assert sums("grouped", "W_q") == {"forward": (n, mono_max((n - groups * half, n * half)), (trained,)),
                                      "input gradient": (groups, mono_max((groups * half, groups - n * half)),
                                                         (trained, ALIGNED_MEMBERS)),
                                      "weight gradient": (b, b * half, ())}
    assert sums("grouped", "W_block")["input gradient"] == (Mono(), Mono(), (trained,))


def test_undeclared_sums_raise():
    """A frontier primitive (sinkhorn)."""
    with pytest.raises(UndeclaredSums, match="sinkhorn: accumulation of .* is not declared"):
        accumulation_errors(derive(multi_stream()), BF16, "nearest")


SEED_STRIDE = 1000      # seed set k draws its models from seeds k SEED_STRIDE onward: disjoint sets


def _measure(extract, reads, setup, width, seq, batch, depth, axes, first_seed):
    """(K, ``ROWS`` rows of terms) from at least ``SET_RUNS`` independently initialised models seeded from
    ``first_seed`` (the rows of one model share its weights); each run's terms must sum to the shipped value."""
    samples, length, seed = [], None, first_seed
    while seed < first_seed + SET_RUNS or sum(len(s) for s in samples) < ROWS:
        assert seed < first_seed + SEED_STRIDE, "a seed set ran into the next one's seeds"
        length, sample = _sample(extract, reads, setup, width, seq, batch, depth, axes, seed)
        samples.append(sample)
        seed += 1
    return length, torch.cat(samples)[:ROWS]


def _sample(extract, reads, setup, width, seq, batch, depth, axes, seed):
    """One run's (K, rows); its model and records are freed on return."""
    model, rec = run(width, seq, batch, seed, setup, depth, axes, reads)
    terms, computed, shipped = extract(model, rec)
    assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
    return terms.shape[-1], rows(terms, seed)[:ROWS // SET_RUNS]


KEYS = (("fp16", False), ("fp16", True), ("fp32", False))       # (format, stochastic rounding)
MODEL = "model"


def standard_model(terms) -> float:
    """The relative error, up to its constant, of the standard rounding-error model of a recursive sum: each partial
    sum S_i rounded with an independent relative error of size u, so the error's mean square is u^2 sum_i E S_i^2
    (`relative_rms_error`'s rms over rows), from the exact partial sums alone (no format). For exchangeable mean-zero
    terms E S_i^2 grows like i and the error like K^(1/2): the declared K / 2."""
    partial = terms.cumsum(1)
    return float((partial.pow(2).mean(0).sum() / partial[:, -1].pow(2).mean()).sqrt())


@cache
def sweep(case, k: int):
    """Seed set ``k`` of ``case`` (`CASES`) over its axis' sizes: (K, the sum's gain, {`KEYS`: relative error, MODEL:
    `standard_model`}) per size. Each run's terms sum to the shipped value (`_sample`), each error is within u sqrt(K),
    and the fp32 null (the reference sum and the emulation) stays under 1% of the fp16 error."""
    setup, _, axis, extract, reads = CASES[case]
    lengths, gains, errors = [], [], {key: [] for key in (*KEYS, MODEL)}
    for width, seq, batch, depth, axes in SIZES[axis]:
        n, sample = _measure(extract, reads, setup, width, seq, batch, depth, axes, SEED_STRIDE * k)
        lengths.append(n)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        errors[MODEL].append(standard_model(sample))
        for fmt, stochastic in KEYS:
            dtype = {"fp16": torch.float16, "fp32": torch.float32}[fmt]
            # stochastic rounding: rms over SR_DRAWS independent roundings of the same terms (its own sampling noise)
            error = (sum(relative_rms_error(sample, dtype, stochastic, seed) ** 2
                         for seed in range(SR_DRAWS if stochastic else 1)) / (SR_DRAWS if stochastic else 1)) ** 0.5
            assert error <= float({"fp16": FP16, "fp32": FP32}[fmt].unit_roundoff) * n ** 0.5
            errors[(fmt, stochastic)].append(error)
    assert max(errors[("fp32", False)]) < 1e-2 * min(errors[("fp16", False)])
    return lengths, gains, errors




def _ratios(case) -> list:
    axis = CASES[case][2]
    return [{**dict(zip(("width", "seq", "batch", "depth"), size[:4])), **size[4]}[axis] for size in SIZES[axis]]


def _declared(case) -> Accumulation:
    setup, name, *_ = CASES[case]
    return declared(setup, name, case[1])


@pytest.mark.parametrize("case", sorted(CASES, key=str), ids=lambda c: "-".join(map(str, c)))
def test_conformance_terms(case):
    """One seed set (`sweep`): the terms are the shipped sum's, every error within u sqrt(K), the fp32 null under 1%,
    and the measured K at each size the declared length's."""
    lengths, _, _ = sweep(case, 0)
    s, axis = _declared(case), CASES[case][2]
    ratios, others = _ratios(case), dict.fromkeys(s.length.axes, 1.0)
    assert [n / lengths[0] for n in lengths] == pytest.approx([s.length.value({**others, axis: r / ratios[0]})
                                                               for r in ratios])


@cache
def _gated(case, first=0) -> dict:
    """{label: (Mean over SETS seed sets from ``first`` of `sweep`, exponent, competing exponents)} of ``case``'s gated
    slopes: each format's and rounding's error slope minus the standard rounding-error model's on the same terms
    (paired per seed set: 0, the format leaves the slope alone; the worst case K competes on the error slope itself),
    the model's slope (the declared length's K / 2), and the gain (the declared one, and the init reading K / 2 where
    the declared gain is trained and its terms independent at init, `INIT_INDEPENDENT`)."""
    s, axis = _declared(case), CASES[case][2]
    ratios = _ratios(case)
    sweeps = [sweep(case, k) for k in range(first, first + SETS)]
    length = float(s.length.get(axis))
    key, out = case[:2], {}
    if key not in BOUND_ONLY:
        model = [slope(ratios, errors[MODEL]) for _, _, errors in sweeps]
        for fmt, stochastic in KEYS:
            measured = [slope(ratios, errors[fmt, stochastic]) for _, _, errors in sweeps]
            if length:
                assert Mean.of(measured).rejects(length, at=length / 2), (case, fmt, Mean.of(measured))
            out[case, fmt, "stochastic" if stochastic else "nearest"] = (Mean.of(np.subtract(measured, model)), 0.0, ())
        out[case, MODEL] = (Mean.of(model), length / 2, ())
    gains = Mean.of([slope(ratios, gains) for _, gains, _ in sweeps])
    if key not in TRAINED_GAINS:
        out[case, "gain"] = (gains, float(s.gain.get(axis)), readings(s.length, axis))
    if key in INIT_INDEPENDENT:
        assert float(s.gain.get(axis)) >= length / 2
        out[case, "init gain"] = (gains, length / 2, (length,))
    return out


def _rejects(label, mean, expected, competing):
    for other in competing:
        if other != expected:
            assert mean.rejects(other, at=expected), (label, mean, expected, other)


def _offset(label, mean, expected) -> list[str]:
    return misses({label: mean}, {label: expected}, recorded(label))


# labels at the band's edge, gated in `test_band_edge_offset` only: `tests/known_misses.py`
BAND_EDGE = listed("precision band edge")


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(CASES, key=str), ids=lambda c: "-".join(map(str, c)))
def test_conformance(case):
    """Over SETS seed sets every gated slope of ``case`` (`_gated`) rejects its competing exponents with power and is
    its exponent in its band, or at its recorded offset (`OFFSETS`); a `BAND_EDGE` label's offset is gated apart."""
    for label, (mean, expected, competing) in _gated(case).items():
        _rejects(label, mean, expected, competing)
        if label not in BAND_EDGE:
            assert not _offset(label, mean, expected), (label, mean)


@pytest.mark.slow
@pytest.mark.parametrize("label", sorted(BAND_EDGE, key=str), ids=str)
def test_band_edge_offset(label):
    """A `BAND_EDGE` label: a strict expected miss of its gate (`expected_miss`)."""
    mean, expected, _ = _gated(label[0])[label]
    expected_miss(_offset(label, mean, expected), f"offset at the band's edge ({FINDING})")


@pytest.mark.slow
def test_trained_readout_forward_gain():
    """The readout's forward gain is a trained reading (fan-in: its grown part, aligned with the inputs it was trained
    on, dominates its entries); measured after Adam steps on a fixed batch, against the init reading fan-in / 2: each
    reading's slope over independent seed sets is its own exponent and rejects the other with power."""
    forward = declared("block", "unembed", "forward")
    declared_gain, init = float(forward.gain.get("width")), float(forward.length.get("width")) / 2
    widths = (0.5, 1, 2, 4)

    def sweep(seed):
        gains = {0: [], 50: []}
        for steps in gains:
            for width in widths:
                model = model_at(width, seed)
                x = torch.randn(16, 8, round(BASE["d_model"] * width), dtype=torch.float64)
                target = torch.randn(16, 8, BASE["vocab"], dtype=torch.float64)
                optimizer = torch.optim.Adam(param_groups(model, 1e-2, TORCH_ADAM_EPS,
                                                          base_betas=TORCH_ADAM_BETAS, stock=True))
                for _ in range(steps):
                    optimizer.zero_grad()
                    (logits,), _ = model(None, inputs={"x": x})
                    ((logits - target) ** 2).mean().backward()
                    optimizer.step()
                with torch.no_grad():
                    _, rec = model(None, record=True, inputs={"x": x})
                    _, _, w, _ = weight(model, "unembed")
                    terms = rows(rec["ln_f"][0][..., None, :] * w)
                gains[steps].append(float(terms.sum(1).pow(2).mean().sqrt() / terms.pow(2).mean().sqrt()))
        return gains

    sweeps = [sweep(seed) for seed in range(SETS)]
    assert_slope(widths, [gains[0] for gains in sweeps], init, [declared_gain])
    assert_slope(widths, [gains[50] for gains in sweeps], declared_gain, [init])


@pytest.mark.slow
def test_trained_depth_gain_is_an_upper_bound():
    """The residual's depth gain L is a trained reading (`TRAINED_GAIN_READING`): own changes add coherently over the
    blocks. Measured on the branch writes at init (L / 2) and after 30 Adam steps on a fixed batch, over independent
    seed sets, the slope moves off L / 2 (the difference of the two means is beyond its band) but stays below L (the
    trained mean's band is below it): the reading is an upper bound, not attained at this horizon, so `breaks` is early
    here."""
    graph, *_ = _setup("stack")
    assert TRAINED_GAIN_READING in declared("stack", "res", "depth").assumes
    stated = declared("stack", "res", "depth")
    declared_gain, init = float(stated.gain.get("depth")), float(stated.length.get("depth")) / 2
    blocks = (4, 8, 16)

    def sweep(seed):
        gains = {0: [], 30: []}
        for steps in gains:
            for count in blocks:
                model = model_at(1.0, seed, "stack", count / 4)
                torch.manual_seed(100 + seed)
                x = torch.randn(16, 8, 16, dtype=torch.float64)
                target = torch.randn(16, 8, 8, dtype=torch.float64)
                optimizer = torch.optim.Adam(param_groups(model, 1e-2, TORCH_ADAM_EPS,
                                                          base_betas=TORCH_ADAM_BETAS, stock=True))
                for _ in range(steps):
                    optimizer.zero_grad()
                    (y,), _ = model(None, inputs={"x": x})
                    ((y - target) ** 2).mean().backward()
                    optimizer.step()
                with torch.no_grad():
                    _, rec = model(None, record=True, inputs={"x": x})
                    f = model.factor(graph.tensors["res"].producer)
                    writes = torch.stack([f * b for b in rec["W_b"]], -1).reshape(-1, count)
                gains[steps].append(float(writes.sum(1).pow(2).mean().sqrt() / writes.pow(2).mean().sqrt()))
        return gains

    sweeps = [sweep(seed) for seed in range(SETS)]
    at_init = assert_slope(blocks, [gains[0] for gains in sweeps], init)
    trained = Mean.of([slope(blocks, gains[30]) for gains in sweeps])
    assert (trained - at_init).value > (trained - at_init).band, (trained, at_init)
    assert trained.value + trained.band < declared_gain, (trained, declared_gain)


def _fp16_exponents():
    """(error, worst) exponents along the sum's length of fp16 accumulation, as the engine derives them for each
    rounding."""
    _, d, *_ = _setup("block")
    out = {}
    for rounding in ("nearest", "stochastic"):
        entry = next(e for e in accumulation_errors(d, FP16, rounding, {("ln", "mean square"): 32})
                     if (e.op, e.sum.what) == ("ln", "mean square"))
        out[rounding] = float(entry.error.exponent.get("width")), float(entry.worst.exponent.get("width"))
    return out


@pytest.mark.parametrize("stochastic", [False, True])
def test_adversarial_same_sign_terms(stochastic):
    """Repeated positive terms (Higham-Mary's constant vectors): round to nearest attains the derived worst exponent K,
    stochastic rounding keeps the derived error exponent K/2; both stay under the worst-case bound u_r K (u_r = 2u for
    stochastic rounding), and each slope over independent seed sets rejects the other with power."""
    lengths = [32, 64, 128, 256, 512]
    error_e, worst_e = _fp16_exponents()["stochastic" if stochastic else "nearest"]
    exponent, other = (error_e, worst_e) if stochastic else (worst_e, error_e)
    curves = []
    for first in range(SETS):
        errors = []
        for k in lengths:
            gen = torch.Generator().manual_seed(1000 * first + k)
            terms = (0.5 + 0.5 * torch.rand(ROWS, 1, dtype=torch.float64, generator=gen)).expand(ROWS, k)
            exact = terms.sum(1)
            error = (recursive_sum(terms, torch.float16, stochastic) - exact).abs().mean() / exact.pow(2).mean().sqrt()
            assert float(error) <= (2 if stochastic else 1) * float(FP16.unit_roundoff) * k
            errors.append(float(error))
        curves.append(errors)
    assert_slope(lengths, curves, exponent, [other])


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


def test_stagnation_where_predicted():
    """Round to nearest leaves the sqrt(K) law at the predicted swamping size for an aligned sum (positive squares) and
    not for an independent one (random signs) of the same length; stochastic rounding does not stagnate."""
    generator = torch.Generator().manual_seed(0)
    before, after = 32, 1024                       # 1/8 and 4x the aligned sum's crossing u K = 1 in bf16 (K = 256)
    ratio = {}
    for k in (before, after):
        normal = torch.randn(ROWS, k, dtype=torch.float64, generator=generator)
        for label, terms in (("aligned", normal ** 2), ("independent", normal)):
            ratio[(label, k)] = (relative_rms_error(terms, torch.bfloat16, False)
                                 / relative_rms_error(terms, torch.bfloat16, True))
    assert ratio[("aligned", before)] < 2 and ratio[("independent", before)] < 2
    assert ratio[("aligned", after)] > 5
    assert ratio[("independent", after)] < 2


def test_nearest_departs_early_for_terms_near_zero():
    """Squares of Gaussians (a norm's statistic) put mass near zero: round to nearest absorbs the small ones well before
    a typical term reaches u |sum| (`swamping` < 1), so its error outgrows the derived error exponent K/2 from u |sum| /
    rms(term) ~ 0.07 in fp16, while still under the rms bound; stochastic rounding keeps it. Over independent seed sets,
    round to nearest's slope is above that exponent's band, with power against the worst exponent K (its own exponent
    is not derived: the engine's swamping size is an upper bound on where the model holds, not where it starts to
    fail)."""
    lengths = [128, 256, 512, 1024]
    errors = {False: [], True: []}
    for first in range(SETS):
        for stochastic in errors:
            errors[stochastic].append([])
        for k in lengths:
            generator = torch.Generator().manual_seed(1000 * first + k)
            terms = torch.randn(ROWS, k, dtype=torch.float64, generator=generator) ** 2
            for stochastic in errors:
                errors[stochastic][-1].append(relative_rms_error(terms, torch.float16, stochastic))
            assert errors[False][-1][-1] <= float(FP16.unit_roundoff) * k ** 0.5
    error_e, worst_e = _fp16_exponents()["nearest"]
    nearest = Mean.of([slope(lengths, curve) for curve in errors[False]])
    assert nearest.value > error_e and nearest.rejects(error_e, at=worst_e), (nearest, error_e, worst_e)
    assert_slope(lengths, errors[True], error_e, [worst_e], ("squares", "stochastic"))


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


@pytest.mark.parametrize("k", [2048])
def test_nearest_error_within_the_rms_bound(k):
    """Round to nearest's fp16 error of ``k`` Gaussian squares within u sqrt(k); a listed K (`tests/known_misses.py`)
    is a strict expected miss (`expected_miss`)."""
    terms = torch.randn(ROWS, k, dtype=torch.float64, generator=torch.Generator().manual_seed(k)) ** 2
    error, bound = relative_rms_error(terms, torch.float16, False), float(FP16.unit_roundoff) * k ** 0.5
    missed = [f"{error:.3g} > u sqrt(K) = {bound:.3g}"] if error > bound else []
    if k in listed("precision nearest squares rms bound"):
        expected_miss(missed, f"K = {k}")
    assert not missed


def test_cancellation_beyond_independent_is_rejected(monkeypatch):
    width = Mono.of(width=1)
    graph, d, *_ = _setup("block")
    op = graph.tensors["ln"].producer
    monkeypatch.setattr(type(of(op)), "accumulations",
                        lambda self, op, d: (Accumulation("mean square", width, width / 4, forward=True),))
    with pytest.raises(ValueError, match="outside"):
        accumulation_errors(d, BF16, "nearest")
