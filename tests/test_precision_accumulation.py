"""Accumulation precision (`precision.accumulation`, `Primitive.accumulations`): every declared sum is executed through
the shipped op, its terms summed with every partial sum rounded to fp16 / bf16 (`experiments/precision_emulation.py`).

Tolerances: a log-log slope over 5 sizes (a factor 16) of an rms over 512 rows has standard deviation ~0.02 (three seeds
of `experiments/precision_accumulation.py`), so slopes are checked to 0.08 (4 sigma). Bounds are checked as upper bounds
(the rms constants measured are 0.3-0.5 of them). The null: fp32 accumulation of the same terms stays under 1% of the
fp16 error, so the reference sum and the emulation are not what is measured.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from experiments.precision_emulation import recursive_sum, relative_rms_error
from experiments.reporting import slope
from tensor_engine import ADAM, Graph, Mono, derive, parameterize
from tensor_engine.assumptions import TRAINED_GAIN_READING, UNIFORM_IDS
from tensor_engine.model_zoo.models import lookup_mlp, multi_stream
from tensor_engine.primitives.route import support_stated
from tests.test_routing import _router_rule_graph
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.base import Accumulation, Primitive, Sums, UndeclaredSums
from tensor_engine.primitives.feature_reduce import INDEPENDENT_COORDINATES
from tensor_engine.primitives.grouped import ALIGNED_MEMBERS
from tensor_engine.primitives.pool import SPREAD_POOLING
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.torch_model import GraphModel, Shape, param_groups

SLOPE_TOL = 0.08
ROWS = 512
RUNS = 4
SR_DRAWS = 3
BASE = {"vocab": 64, "d_model": 32, "heads": 1, "head_dim": 32}     # head_dim >= 8: K >= 8 in every case
# d_model 8 .. 128: the aligned sums (a norm's squares) stay at u |sum| / |term| <= 0.04 in fp16, inside round to
# nearest's model; `test_nearest_departs_early_for_terms_near_zero` shows it failing beyond
WIDTHS = (0.25, 0.5, 1, 2, 4)
SEQS = (16, 32, 64, 128, 256)
BATCHES = (4, 8, 16, 32, 64)


def block() -> Graph:
    """A pre-norm attention block on a dense input; weight gradients sum over batch x positions (uses = P_eff = seq)."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding="dense")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    o = g.gain(g.bias(g.linear(o, d, "W_o"), "b_o"), "gate", (d,))
    h = g.lerp(h, g.add(h, o, "res"), "mix", "mix_w", (d,))
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer"), vocab, "unembed"))
    return g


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
                 "copied")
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
                    g.dim("out"), "W_mean"))
    return g


def pooled() -> Graph:
    """A softmax pooling with a positional bias over blocks growing along compression, of values (a map of a hidden
    layer) and logits read from an input of their own (logits and values of one input are correlated per channel)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    logits = g.linear(g.input("x_z", g.dim("in_z"), encoding="dense"), d, "W_z")
    pool = g.pool(g.linear(h, d, "W_v"), logits, g.dim("block", compression=1), "pooled")
    g.loss(g.linear(pool, g.dim("out"), "W_out"))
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


GRAPH = block()
D = derive(GRAPH)
SETUPS = {"block": (GRAPH, D, BASE, {}), "stack": (stack(), None, {"in": 16, "d_model": 32, "out": 8}, {"stream": 4}),
          "copies": (copies(), None, {"in": 16, "d": 16, "copies": 32, "out": 8}, {}),
          "lookup": (lookup(), None, {"vocab": 4, "ctx": 256, "d": 128, "out": 64}, {}),
          "reductions": (reductions(), None, {"in": 16, "width": 32, "one": 1, "out": 8}, {}),
          "pooled": (pooled(), None, {"in": 16, "in_z": 16, "d": 16, "block": 8, "out": 8}, {}),
          "grouped": (grouped(), None, {"in": 16, "d_model": 32, "heads": 4, "head_dim": 8, "merged": 32, "out": 8},
                      {})}
SETUPS = {key: (g, d if d is not None else derive(g), base, depth) for key, (g, d, base, depth) in SETUPS.items()}


def model_at(width: float, seed: int = 0, setup: str = "block", depth: float = 1.0, axes=None) -> GraphModel:
    """``axes``: the other axes' ratios (groups, compression)."""
    graph, d, base, base_depth = SETUPS[setup]
    torch.manual_seed(seed)
    ratios = {"width": width, "seq": 1.0, "depth": depth, "groups": 1.0, "compression": 1.0, **(axes or {})}
    return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, ratios, base_depth)).double()


def run(width: float, seq: int, batch: int, seed: int = 0, setup: str = "block", depth: float = 1.0, axes=None):
    """The model's recorded tensors (with gradients) at init, float64: each tensor at its first layer, and every
    layer's under ``"@layers"``. A setup without a dense input reads tokens, each id equally often (`UNIFORM_IDS`, its
    count exact); else every dense input is drawn (``"x"`` the main one)."""
    model = model_at(width, seed, setup, depth, axes)
    graph, _, base, _ = SETUPS[setup]
    inputs = {t.name: torch.randn(batch, seq, model.shape.size(graph, t.dims[0].name), dtype=torch.float64)
              for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"}
    tokens = None if inputs else (torch.randperm(batch * seq) % base["vocab"]).reshape(batch, seq)
    x = inputs["x"] if inputs else tokens
    losses, recorded = model(tokens, record=True, retain_grad=True, inputs=inputs)
    sum((y * torch.randn_like(y)).sum() for y in losses).backward(retain_graph=True)    # kept for contributions
    return model, {"x": x, "@layers": recorded, **{name: values[0] for name, values in recorded.items()}}


def weight(model, name):
    op = model.graph.tensors[name].producer
    stored = model.params[model._key(op, 0)]
    return op, stored, stored * model.use_multiplier(op), model.factor(op) if op.has_factor else 1.0


def rows(terms, seed: int = 1):
    """terms flattened to (rows, K) and subsampled to ``ROWS`` rows."""
    flat = terms.detach().reshape(-1, terms.shape[-1])
    return flat[torch.randperm(flat.shape[0], generator=torch.Generator().manual_seed(seed))[:ROWS]]


# (kind, what) -> (op name, axis, terms(model, rec) -> (terms (..., K), computed from the terms, as shipped))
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
    f = model.factor(GRAPH.tensors["scores"].producer)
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


CASES = {
    ("linear", "forward"): ("block", "W_o", "width", _forward),
    ("linear", "input gradient"): ("block", "W_o", "width", _input_gradient),
    ("linear", "weight gradient"): ("block", "W_o", "batch", _parameter_gradient(
        "W_o", lambda rec, w: rec["W_o"].grad[..., :, None] * rec["merge"][..., None, :])),
    ("bias", "weight gradient"): ("block", "b_o", "batch", _parameter_gradient("b_o", lambda rec, w: rec["b_o"].grad)),
    ("gain", "weight gradient"): ("block", "gate", "batch", _parameter_gradient(
        "gate", lambda rec, w: rec["gate"].grad * rec["b_o"])),
    ("lerp", "weight gradient"): ("block", "mix", "batch", _parameter_gradient(
        "mix", lambda rec, w: rec["mix"].grad * (rec["res"] - rec["x"]))),
    ("norm", "weight gradient"): ("block", "ln", "batch", _parameter_gradient(
        "ln", lambda rec, w: rec["ln"].grad * rec["ln"] / w)),
    ("norm", "mean square"): ("block", "ln", "width", _mean_square("ln")),
    ("norm", "mean"): ("block", "ln_f", "width", _mean),
    ("contract", "contraction"): ("block", "scores", "width", _contraction),
    ("softmax", "denominator"): ("block", "probs", "seq", _denominator),
    ("attend", "values"): ("block", "attn", "seq", _values),
    ("attend", "value gradient"): ("block", "attn", "seq", _value_gradient),
    ("attend", "probability gradient"): ("block", "attn", "width", _probability_gradient),
    ("softmax", "weighted gradient"): ("block", "probs", "seq", _weighted_gradient),
    ("contract", "query gradient"): ("block", "scores", "seq", _query_gradient),
    ("contract", "key gradient"): ("block", "scores", "seq", _key_gradient),
    ("norm", "radial gradient"): ("stack", "ln", "width", _radial_gradient("ln")),
    ("norm", "mean gradient"): ("block", "ln_f", "width", _mean_gradient),
    ("residual", "depth gradient"): ("stack", "res", "depth", _depth_gradient),
    ("residual", "depth"): ("stack", "res", "depth", _depth),
    ("expand", "copies gradient"): ("copies", "copied", "width", _copies_gradient),
    ("linear", "row gradient"): ("lookup", "embed", "batch", _row_gradient),
    ("position_reduce", "reduction"): ("reductions", "pooled", "seq", _position_reduction),
    ("feature_reduce", "reduction"): ("reductions", "mean", "width", _feature_reduction),
    ("pool", "denominator"): ("pooled", "pooled", "compression", _pool_denominator),
    ("pool", "pooled values"): ("pooled", "pooled", "compression", _pooled_values),
    ("pool", "weighted gradient"): ("pooled", "pooled", "compression", _pool_weighted_gradient),
    ("pool", "weight gradient"): ("pooled", "pooled", "compression", _pool_bias_gradient),
    ("grouped", "forward"): ("grouped", "W_q", "width", _grouped_forward),
    ("grouped", "input gradient"): ("grouped", "W_q", "groups", _grouped_input_gradient),
    ("grouped", "weight gradient"): ("grouped", "W_q", "batch", _parameter_gradient(
        "W_q", lambda rec, w: rec["W_q"].grad[..., None] * rec["W_in"][..., None, None, :])),
}
# Sums whose growth is checked only against the bound: a causal key's gradients weight its queries by ~1/query, so
# their late terms are tiny next to the partial sum and the slope is noisy (synthetic g_q / q terms in fp16, K = 16 to
# 4096, 512 rows: per-octave slopes 0.37-0.70, round to nearest and stochastic).
BOUND_ONLY = {("attend", "value gradient"), ("contract", "key gradient")}
# Declared gains that are trained readings (`TRAINED_GAIN_READING`), which init cannot show. Measured after training:
# the linear forward's (`test_trained_readout_forward_gain`) and the residual depth's
# (`test_trained_depth_gain_is_an_upper_bound`); the others are unvalidated.
TRAINED_GAINS = {("contract", "contraction"), ("contract", "query gradient"), ("contract", "key gradient"),
                 ("attend", "values"), ("attend", "value gradient"), ("attend", "probability gradient"),
                 ("softmax", "weighted gradient"), ("norm", "radial gradient"), ("norm", "mean gradient"),
                 ("residual", "depth"), ("residual", "depth gradient"), ("expand", "copies gradient"),
                 ("feature_reduce", "reduction"), ("pool", "pooled values"), ("pool", "weighted gradient"),
                 ("grouped", "forward"), ("grouped", "input gradient")}
# Trained readings whose terms are independent at init: measured there at K / 2, which the reading must not undercut
INIT_INDEPENDENT = {("feature_reduce", "reduction"), ("pool", "pooled values"), ("pool", "weighted gradient"),
                    ("grouped", "forward"), ("grouped", "input gradient")}
# (width, seq, batch, depth, other axes' ratios); compression: blocks of 8 to 128 of 128 positions
SIZES = {"width": [(w, 8, 64, 1.0, {}) for w in WIDTHS], "seq": [(1.0, t, 64, 1.0, {}) for t in SEQS],
         "batch": [(1.0, 16, b, 1.0, {}) for b in BATCHES], "depth": [(1.0, 8, 16, r, {}) for r in (1, 2, 4, 8, 16)],
         "groups": [(1.0, 8, 64, 1.0, {"groups": g}) for g in WIDTHS],
         "compression": [(1.0, 128, 16, 1.0, {"compression": c}) for c in (1, 2, 4, 8, 16)]}


def declared(setup: str, name: str, what: str) -> Accumulation:
    graph, d, *_ = SETUPS[setup]
    op = graph.tensors[name].producer
    return next(s for s in of(op).accumulations(op, d) if s.what == what)


def test_every_primitive_states_its_sums():
    """Every primitive states its sums: the ones not declared yet (a str: it raises), ``Sums.NONE`` (the base rule
    returns none), or ``Sums.DECLARED`` (its own `sum_rule`, with conformance cases)."""
    undeclared = {kind for kind, p in PRIMITIVES.items() if isinstance(p.sums, str)}
    sum_free = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.NONE}
    declaring = {kind for kind, p in PRIMITIVES.items() if p.sums is Sums.DECLARED}
    assert undeclared | sum_free | declaring == set(PRIMITIVES)
    for kind in undeclared:
        with pytest.raises(UndeclaredSums, match="not declared"):
            PRIMITIVES[kind].accumulations(None, None)
    assert all(PRIMITIVES[kind].accumulations(None, None) == () for kind in sum_free)
    assert all(type(PRIMITIVES[kind]).sum_rule is not Primitive.sum_rule for kind in declaring)
    assert declaring == {kind for kind, _ in CASES}
    for case in TRAINED_GAINS:                       # an unmeasurable gain is one the rule states as a trained reading
        setup, name, *_ = CASES[case]
        assert TRAINED_GAIN_READING in declared(setup, name, case[1]).assumes, case
    assert {(op.kind, s.what) for graph, d, *_ in SETUPS.values() for op in graph.ops
            for s in of(op).accumulations(op, d)} == set(CASES)
    assert {"hyper_residual", "mix", "sink_softmax"} <= undeclared
    assert {"spatial_pool", "unfold"} <= sum_free         # a fixed window, no scaling axis
    with pytest.raises(TypeError, match="states no `Sums`"):       # an engine bug, not undeclared sums
        Primitive().accumulations(None, None)

    class Declaring(Primitive):
        sums = Sums.DECLARED
    with pytest.raises(TypeError, match="no sum rule"):
        Declaring().accumulations(None, None)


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
                   axes={"width": (32, 64), "seq": (8, 16)})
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


def _per_sequence_lookups():
    """Token and position tables at uses = P_eff = seq."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1), uses=Mono.of(seq=1))
    d = g.dim("d", width=1)
    x = g.add(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"),
              g.linear(g.input("positions", g.dim("ctx", seq=1), encoding="position_index"), d, "pos_embed"), "x")
    g.loss(g.linear(x, g.dim("out"), "W_out"))
    return g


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
    - grouped W_q (broadcast, fan-in n, G members of head_dim fixed): forward n (aligned as a linear's); the input
      gradient sums G x head_dim terms, aligned over the members (`ALIGNED_MEMBERS`): G; the weight gradient sums the B
      positions (uses fixed): B^1/2. The batched W_block's input gradient sums its fixed fan-out only: K = gain = 1.
    - routed experts (top-1 of n, `Graph.route`): a member's output gradient is nonzero at its selected positions
      only. expert_up's input gradient sums n x ff terms of which ff = n are nonzero: K = n; the backward rule's
      aligned sum over the active member, (k + N) / 2 + ... = n over the RMS over all members, is n - n/2 over the
      nonzero terms' RMS (N / k)^1/2 larger: n^1/2 (one member's fan-out). The gate's input gradient: one nonzero
      score, K = gain = 1. A member's weight gradient: the B / n positions selecting it, (B n^-1)^1/2. All rest on the
      route's balance (`support_stated`).
    """
    half = Fraction(1, 2)
    n, b, groups, c = Mono.of(width=1), Mono.of(batch=1), Mono.of(groups=1), Mono.of(compression=1)
    seq = Mono.of(seq=1)
    trained = TRAINED_GAIN_READING
    routed = support_stated(_router_rule_graph(True).tensors["gate"].producer)
    assert len(routed) == 2

    def sums(setup, name, graph=None):
        graph, d = graph if graph is not None else SETUPS[setup][:2]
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
    routed_graph = derived(_router_rule_graph(True))
    assert sums(None, "expert_up", routed_graph)["input gradient"] == (n, n * half, (trained, ALIGNED_MEMBERS) + routed)
    assert sums(None, "gate", routed_graph)["input gradient"] == (Mono(), Mono(), (trained,) + routed)
    assert sums(None, "expert_up", routed_graph)["weight gradient"] == (b - n, (b - n) * half, routed)
    assert sums("reductions", "pooled") == {"reduction": (seq, seq * half, (INDEPENDENT_POSITIONS,))}
    assert sums("reductions", "mean") == {"reduction": (n, n, (INDEPENDENT_COORDINATES, trained))}
    assert sums("pooled", "pooled") == {"denominator": (c, c, ()), "pooled values": (c, c, (SPREAD_POOLING, trained)),
                                        "weighted gradient": (c, c, (trained,)),
                                        "weight gradient": (b - c, (b - c) * half, ())}
    assert sums("grouped", "W_q") == {"forward": (n, n, (trained,)),
                                      "input gradient": (groups, groups, (trained, ALIGNED_MEMBERS)),
                                      "weight gradient": (b, b * half, ())}
    assert sums("grouped", "W_block")["input gradient"] == (Mono(), Mono(), (trained,))


def test_undeclared_sums_raise():
    """Frontier primitives (mix, sinkhorn)."""
    with pytest.raises(UndeclaredSums, match="(mix|sinkhorn): accumulation of .* is not declared"):
        accumulation_errors(derive(multi_stream()), BF16, "nearest")


def _measure(extract, setup, width, seq, batch, depth, axes):
    """(K, ``ROWS`` rows of terms) from at least ``RUNS`` independently initialised models (the rows of one model share
    its weights); each run's terms must sum to the shipped value."""
    samples, length, seed = [], None, 0
    while seed < RUNS or sum(len(s) for s in samples) < ROWS:
        model, rec = run(width, seq, batch, seed, setup, depth, axes)
        terms, computed, shipped = extract(model, rec)
        assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
        length = terms.shape[-1]
        samples.append(rows(terms, seed)[:ROWS // RUNS])
        seed += 1
    return length, torch.cat(samples)[:ROWS]


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}")
def test_conformance(case):
    _conform(case, *CASES[case])


@pytest.mark.parametrize("axis", ["batch", "seq"])
def test_position_row_conformance(axis):
    """A position table's row sums the batch's gradients at its position: K = B, not growing with seq."""
    _conform(("linear", "row gradient"), "lookup", "pos_embed", axis, _position_row_gradient)


def _conform(case, setup, name, axis, extract):
    s = declared(setup, name, case[1])
    keys = (("fp16", False), ("fp16", True), ("fp32", False))
    lengths, gains, errors = [], [], {key: [] for key in keys}
    for width, seq, batch, depth, axes in SIZES[axis]:
        k, sample = _measure(extract, setup, width, seq, batch, depth, axes)
        lengths.append(k)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        for fmt, stochastic in keys:
            dtype = {"fp16": torch.float16, "fp32": torch.float32}[fmt]
            # stochastic rounding: rms over SR_DRAWS independent roundings of the same terms (its own sampling noise)
            error = (sum(relative_rms_error(sample, dtype, stochastic, seed) ** 2
                         for seed in range(SR_DRAWS if stochastic else 1)) / (SR_DRAWS if stochastic else 1)) ** 0.5
            assert error <= float({"fp16": FP16, "fp32": FP32}[fmt].unit_roundoff) * k ** 0.5
            errors[(fmt, stochastic)].append(error)
    ratios = [{**dict(zip(("width", "seq", "batch", "depth"), size[:4])), **size[4]}[axis] for size in SIZES[axis]]
    others = dict.fromkeys(s.length.axes, 1.0)
    assert [n / lengths[0] for n in lengths] == pytest.approx([s.length.value({**others, axis: r / ratios[0]})
                                                               for r in ratios])
    if case not in BOUND_ONLY:
        for key in keys[:2]:
            assert slope(ratios, errors[key]) == pytest.approx(float(s.length.get(axis)) / 2, abs=SLOPE_TOL), key
    assert max(errors[("fp32", False)]) < 1e-2 * min(errors[("fp16", False)])
    if case not in TRAINED_GAINS:
        assert slope(ratios, gains) == pytest.approx(float(s.gain.get(axis)), abs=SLOPE_TOL)
    if case in INIT_INDEPENDENT:
        init = float(s.length.get(axis)) / 2
        assert slope(ratios, gains) == pytest.approx(init, abs=SLOPE_TOL) and float(s.gain.get(axis)) >= init


def test_trained_readout_forward_gain():
    """The readout's forward gain is a trained reading (fan-in: its grown part, aligned with the inputs it was trained
    on, dominates its entries); measured after Adam steps on a fixed batch, against the init reading fan-in / 2.
    Tolerance: at this lr and step count three seeds gave slopes 0.94-0.98 (0.94-1.16 at 30 steps; 0.77-0.87 at lr
    3e-2, where the grown part no longer acts like one aligned update), so SLOPE_TOL is twice the seed spread here."""
    declared_gain = float(declared("block", "unembed", "forward").gain.get("width"))
    widths, gains = (0.5, 1, 2, 4), {}
    for steps in (0, 50):
        gains[steps] = []
        for width in widths:
            model = model_at(width)
            x = torch.randn(16, 8, round(BASE["d_model"] * width), dtype=torch.float64)
            target = torch.randn(16, 8, BASE["vocab"], dtype=torch.float64)
            optimizer = torch.optim.Adam(param_groups(model, 1e-2))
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
    assert slope(widths, gains[0]) == pytest.approx(0.5, abs=SLOPE_TOL)
    assert slope(widths, gains[50]) == pytest.approx(declared_gain, abs=SLOPE_TOL)


def test_trained_depth_gain_is_an_upper_bound():
    """The residual's depth gain L is a trained reading (`TRAINED_GAIN_READING`): own changes add coherently over the
    blocks. Measured on the branch writes at init (L / 2) and after 30 Adam steps on a fixed batch, the slope moves off
    L / 2 but stays well below L (0.62 after 30 steps, 0.62-0.68 after 100 at lr 1e-2 / 3e-2, L = 4 to 16): the
    reading is an upper bound, not attained at this horizon, so `breaks` is early here."""
    graph, d, *_ = SETUPS["stack"]
    assert TRAINED_GAIN_READING in declared("stack", "res", "depth").assumes
    declared_gain = float(declared("stack", "res", "depth").gain.get("depth"))
    blocks, gains = (4, 8, 16), {}
    for steps in (0, 30):
        gains[steps] = []
        for count in blocks:
            model = model_at(1.0, 0, "stack", count / 4)
            torch.manual_seed(100)
            x = torch.randn(16, 8, 16, dtype=torch.float64)
            target = torch.randn(16, 8, 8, dtype=torch.float64)
            optimizer = torch.optim.Adam(param_groups(model, 1e-2))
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
    assert slope(blocks, gains[0]) == pytest.approx(0.5, abs=SLOPE_TOL)
    assert slope(blocks, gains[0]) < slope(blocks, gains[30]) < declared_gain


@pytest.mark.parametrize("stochastic, exponent", [(False, 1), (True, Fraction(1, 2))])
def test_adversarial_same_sign_terms(stochastic, exponent):
    """Repeated positive terms (Higham-Mary's constant vectors): round to nearest attains the worst exponent K,
    stochastic rounding keeps K/2; both stay under the worst-case bound u_r K (u_r = 2u for stochastic rounding)."""
    lengths, errors = [32, 64, 128, 256, 512], []
    for k in lengths:
        terms = (0.5 + 0.5 * torch.rand(ROWS, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(k)))
        terms = terms.expand(ROWS, k)
        exact = terms.sum(1)
        error = (recursive_sum(terms, torch.float16, stochastic) - exact).abs().mean() / exact.pow(2).mean().sqrt()
        assert float(error) <= (2 if stochastic else 1) * float(FP16.unit_roundoff) * k
        errors.append(float(error))
    assert slope(lengths, errors) == pytest.approx(float(exponent), abs=SLOPE_TOL)


def test_records_exponents_assumptions_and_crossings():
    base = {("ln", "mean square"): 32, ("W_o", "forward"): 32, ("W_o", "weight gradient"): 512}
    nearest = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "nearest", base)}
    stochastic = {(e.op, e.sum.what): e for e in accumulation_errors(D, BF16, "stochastic", base)}
    square, forward = nearest[("ln", "mean square")], nearest[("W_o", "forward")]
    width = Mono.of(width=1)
    assert (square.error.exponent, square.worst.exponent, square.swamping.exponent) == (width / 2, width, width)
    assert forward.swamping.exponent == width / 2
    assert {s.name for s in square.stated} == {"bounded partial sums", "mean-independent rounding"}
    assert {s.name for s in stochastic[("ln", "mean square")].stated} == {"bounded partial sums"}
    assert stochastic[("ln", "mean square")].swamping is None
    assert stochastic[("ln", "mean square")].worst.base == 2 * square.worst.base == 2 * 2 ** -8 * 32
    # bf16 u = 2^-8, K = 32 r at width ratio r: the aligned mean square stagnates at u K = 1 (r = 8), the independent
    # forward sum at u sqrt(K) = 1 (r = 2048); the forward error bound u sqrt(K) reaches 0.1 first, at
    # r = (0.1 / u)^2 / 32
    assert square.breaks(1.0, "width", 1.0) == pytest.approx(8.0)
    assert forward.swamping.crossing(1.0, "width", 1.0) == pytest.approx(2048.0)
    assert forward.breaks(0.1, "width", 1.0) == pytest.approx((0.1 / 2 ** -8) ** 2 / 32)
    # the weight gradient sums over batch x positions: its gain B^(1/2) seq^(1/2) is a power of K, so the swamping
    # value at the base is u K0^(1/2)
    gradient = nearest[("W_o", "weight gradient")]
    assert gradient.sum.length == Mono.of(batch=1, seq=1)
    assert gradient.swamping.base == pytest.approx(2 ** -8 * 512 ** 0.5) and gradient.why is None
    assert nearest[("W_o", "input gradient")].error.base is None           # no base length: nothing evaluated
    assert nearest[("W_o", "input gradient")].breaks(0.1, "width", 1.0) is None


def test_unevaluated_swamping_says_why():
    fixed = {e.sum.what: e for e in accumulation_errors(D, BF16, "nearest", {("unembed", "input gradient"): 64})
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
    a typical term reaches u |sum| (`swamping` < 1), so its error outgrows sqrt(K) from u |sum| / rms(term) ~ 0.07 in
    fp16, while still under the rms bound; stochastic rounding keeps sqrt(K). The engine's swamping size is an upper
    bound on where the model holds, not where it starts to fail."""
    lengths = [128, 256, 512, 1024]
    errors = {False: [], True: []}
    for k in lengths:
        terms = torch.randn(ROWS, k, dtype=torch.float64, generator=torch.Generator().manual_seed(k)) ** 2
        for stochastic in errors:
            errors[stochastic].append(relative_rms_error(terms, torch.float16, stochastic))
        assert errors[False][-1] <= float(FP16.unit_roundoff) * k ** 0.5
    assert slope(lengths, errors[False]) > 0.5 + 2 * SLOPE_TOL
    assert slope(lengths, errors[True]) == pytest.approx(0.5, abs=SLOPE_TOL)


def test_cancellation_beyond_independent_is_rejected(monkeypatch):
    width = Mono.of(width=1)
    op = GRAPH.tensors["ln"].producer
    monkeypatch.setattr(type(of(op)), "accumulations",
                        lambda self, op, d: (Accumulation("mean square", width, width / 4),))
    with pytest.raises(ValueError, match="outside"):
        accumulation_errors(D, BF16, "nearest")
