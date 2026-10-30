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
from tensor_engine import ADAM, Graph, Mono, Precision, derive, derive_for, lint, parameterize
from tensor_engine.assumptions import TRAINED_GAIN_READING, Assumptions
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.primitives.delta_rule import conformance_graph as delta_rule_graph
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.hyper_residual import conformance_graph as hyper_graph
from tensor_engine.primitives.route import moe_block
from tensor_engine.primitives.shortconv import conformance_graph as shortconv_graph
from tensor_engine.primitives.base import Accumulation, Primitive, Sums, UndeclaredSums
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


GRAPH = block()
D = derive(GRAPH)
SETUPS = {"block": (GRAPH, D, BASE, {}, "d_model"), "stack": (stack(), None, {"in": 16, "d_model": 32, "out": 8},
                                                              {"stream": 4}, "in"),
          "copies": (copies(), None, {"in": 16, "d": 16, "copies": 32, "out": 8}, {}, "in")}
SETUPS = {key: (g, d if d is not None else derive(g), base, depth, input_dim)
          for key, (g, d, base, depth, input_dim) in SETUPS.items()}


def model_at(width: float, seed: int = 0, setup: str = "block", depth: float = 1.0) -> GraphModel:
    graph, d, base, base_depth, _ = SETUPS[setup]
    torch.manual_seed(seed)
    shape = Shape(base, {"width": width, "seq": 1.0, "depth": depth}, base_depth)
    return GraphModel(graph, d, parameterize(d, ADAM), shape).double()


def run(width: float, seq: int, batch: int, seed: int = 0, setup: str = "block", depth: float = 1.0):
    """The model's recorded tensors (with gradients) at init, float64: each tensor at its first layer, and every
    layer's under ``"@layers"``."""
    model = model_at(width, seed, setup, depth)
    graph, _, base, _, input_dim = SETUPS[setup]
    x = torch.randn(batch, seq, model.shape.size(graph, input_dim), dtype=torch.float64)
    (logits,), recorded = model(None, record=True, retain_grad=True, inputs={"x": x})
    (logits * torch.randn_like(logits)).sum().backward(retain_graph=True)    # kept for input-gradient contributions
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
                 ("residual", "depth"), ("residual", "depth gradient"), ("expand", "copies gradient")}
SIZES = {"width": [(w, 8, 64, 1.0) for w in WIDTHS], "seq": [(1.0, t, 64, 1.0) for t in SEQS],
         "batch": [(1.0, 16, b, 1.0) for b in BATCHES], "depth": [(1.0, 8, 16, r) for r in (1, 2, 4, 8, 16)]}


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
    assert declaring == {kind for kind, _ in CASES} | {kind for kind, *_ in HAND.values()}
    for case in TRAINED_GAINS:                       # an unmeasurable gain is one the rule states as a trained reading
        setup, name, *_ = CASES[case]
        assert TRAINED_GAIN_READING in declared(setup, name, case[1]).assumes, case
    assert {(op.kind, s.what) for graph, d, *_ in SETUPS.values() for op in graph.ops
            for s in of(op).accumulations(op, d)} == set(CASES)
    assert {"grouped", "position_reduce", "sinkhorn"} <= undeclared
    assert "cancel beyond independent terms" in PRIMITIVES["sinkhorn"].sums     # its backward's, see the class
    assert PRIMITIVES["depth_push"].sums is Sums.NONE                           # a concatenation
    with pytest.raises(TypeError, match="states no `Sums`"):       # an engine bug, not undeclared sums
        Primitive().accumulations(None, None)

    class Declaring(Primitive):
        sums = Sums.DECLARED
    with pytest.raises(TypeError, match="no sum rule"):
        Declaring().accumulations(None, None)


W, L, G, B, T, ONE = (Mono.of(width=1), Mono.of(depth=1), Mono.of(granularity=1), Mono.of(batch=1), Mono.of(seq=1),
                      Mono())


def _mixed_targets() -> Graph:
    """sigmoid weights (n x k targets) and values (n x m) from separate linear maps of one input, mixed over n."""
    g = Graph()
    x = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "ln", gain=False)
    n, k, m = g.dim("n", width=1), g.dim("k"), g.dim("m")
    w = g.act(g.linear(x, (n, k), "W_w"), "sigmoid", name="weights")
    g.loss(g.linear(g.mix(w, g.linear(x, (n, m), "W_v"), n, "mix"), g.dim("out"), "W_out"))
    return g


def _sink_attention() -> Graph:
    """Causal attention over growing positions whose softmax has a learned sink per head."""
    g = Graph(seq=T, positions=T, uses=T)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    q, k, v = (g.linear(h, (heads, hd), name) for name in ("W_q", "W_k", "W_v"))
    probs = g.sink_softmax(g.contract(q, k, over=hd, name="scores", scale=ONE), "probs", sink="sink", mask="causal")
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("out"), "W_out"))
    return g


def _normalised(alpha: Fraction | None = None) -> Graph:
    """The normalised-stream MLP stack; ``alpha``: a residual multiplier L^-alpha imposed (default derived)."""
    return prenorm_mlp_stack(None if alpha is None else Mono.of(depth=-alpha), stream="normalized")


# case -> (kind, graph, op, gradient scale, [(what, K, gain, trained reading)]), hand-derived in
# `test_declared_sums_by_hand`. W: width, L: depth (blocks, stack sources), G: granularity (k), B: batch, T: seq.
TRAINED, AT_INIT = True, False
HAND = {
    "mix": ("mix", _mixed_targets, "mix", "training", [
        ("forward", W, W, TRAINED), ("weights gradient", ONE, ONE, TRAINED), ("values gradient", ONE, ONE, TRAINED)]),
    "route": ("route", moe_block, "routed", "training", [
        ("forward", G, G, TRAINED), ("normaliser", G, G, AT_INIT), ("score gradient", W, W, TRAINED),
        ("normaliser gradient", G, G, TRAINED)]),
    "route-init": ("route", moe_block, "routed", "init", [
        ("forward", G, G, TRAINED), ("normaliser", G, G, AT_INIT), ("score gradient", W, W / 2, AT_INIT),
        ("normaliser gradient", G, G / 2, AT_INIT)]),
    "sink_softmax": ("sink_softmax", _sink_attention, "probs", "training", [
        ("denominator", T, T, AT_INIT), ("weighted gradient", T, T, TRAINED),
        ("weight gradient", B + T, (B + T) / 2, AT_INIT)]),
    "shortconv": ("shortconv", shortconv_graph, "conv", "training", [
        ("window", ONE, ONE, AT_INIT), ("window gradient", ONE, ONE, TRAINED), ("weight gradient", B, B / 2, AT_INIT)]),
    "delta_rule": ("delta_rule", delta_rule_graph, "o", "training", [
        ("memory", ONE, ONE, AT_INIT), ("read", W, W, TRAINED), ("erasure", W, W, AT_INIT),
        ("state gradient", ONE, ONE, TRAINED), ("value-channel gradient", W, W, TRAINED),
        ("key-channel gradient", W, W, TRAINED)]),
    "delta_rule-init": ("delta_rule", delta_rule_graph, "o", "init", [
        ("memory", ONE, ONE, AT_INIT), ("read", W, W, TRAINED), ("erasure", W, W, AT_INIT),
        ("state gradient", ONE, ONE, AT_INIT), ("value-channel gradient", W, W / 2, AT_INIT),
        ("key-channel gradient", W, W / 2, AT_INIT)]),
    "hyper_residual": ("hyper_residual", hyper_graph, "res", "training", [
        ("streams", ONE, ONE, AT_INIT), ("depth", L, L, TRAINED), ("depth gradient", L, L, TRAINED),
        ("stream gradient", ONE, ONE, TRAINED), ("mixing gradient", W, W, TRAINED), ("write gradient", W, W, TRAINED),
        ("branch gradient", ONE, ONE, TRAINED)]),
    "depth_read": ("depth_read", attnres_graph, "read_attn0", "training", [
        ("key mean square", W, W, AT_INIT), ("logits", W, W, TRAINED), ("denominator", L, L, AT_INIT),
        ("mixture", L, L, TRAINED), ("mixing-weight gradient", W, W, TRAINED), ("weighted gradient", L, L, TRAINED),
        ("key radial gradient", W, W, TRAINED), ("weight gradient", B + L, B / 2 + L, TRAINED)]),
    "depth_read-init": ("depth_read", attnres_graph, "read_attn0", "init", [
        ("key mean square", W, W, AT_INIT), ("logits", W, W, TRAINED), ("denominator", L, L, AT_INIT),
        ("mixture", L, L, TRAINED), ("mixing-weight gradient", W, W / 2, AT_INIT),
        ("weighted gradient", L, L / 2, AT_INIT), ("key radial gradient", W, W / 2, AT_INIT),
        ("weight gradient", B + L, (B + L) / 2, AT_INIT)]),
    "normalised residual": ("residual", _normalised, "res", "training", [
        ("depth", L, L, AT_INIT), ("mean square", W, W, AT_INIT), ("depth gradient", L, L, AT_INIT),
        ("radial gradient", W, W, TRAINED), ("weight gradient", B, B / 2, AT_INIT)]),
    "normalised residual, alpha 1/2": ("residual", lambda: _normalised(Fraction(1, 2)), "res", "training", [
        ("depth", L / 2, L / 2, AT_INIT), ("mean square", W, W, AT_INIT), ("depth gradient", L / 2, L / 2, AT_INIT),
        ("radial gradient", W, W, TRAINED), ("weight gradient", B, B / 2, AT_INIT)]),
}


@pytest.mark.parametrize("case", sorted(HAND))
def test_declared_sums_by_hand(case):
    """Each declared sum's K and gain, derived by hand (exponents; `rules.sum_gains`: K / 2 independent, K aligned):

    * mix: sum_i w_i x_i over n (grows): w = sigmoid(W_w x) and v = W_v x are odd under different random maps
      (orthogonal terms at init, K / 2), but the output changes in training, read aligned (K, trained); the weights'
      gradient sums g x over the values' rest m (fixed), the values' gradient sum_k w_ik g_k over the k targets (fixed).
    * route: k = G selected members, uncorrelated at init (K / 2), the change aligned (K, trained); the normaliser
      S = sum of k positive scores = k s (claims.ROUTE_NORMALIZER: K, at init too); backward a score's <g, v_e> over the
      d_model value coordinates and sum_j s_j dw_j over the k members: K in training, K / 2 at init.
    * sink_softmax: the denominator, positive exponentials over T causal keys (K); sum_k p_k g_k over them (K in
      training); the sink's gradient over its B T uses, every position independent (P_eff = T): (B T)^(1/2).
    * shortconv: 4 fixed taps, so the window and its transpose are fixed sums (K = gain = 1); the taps' gradient over
      the batch (the graph has no positions), independent: B^(1/2).
    * delta_rule: memory fixed (the bounded decay); q . S over dk (W): q, k normalised maps of different random
      matrices (CLT at init), the read's change aligned (K, trained); the erasure k . S, k with itself (coherent, K);
      backward over the fixed memory, over dv (q's S do, k's G v, beta's, the per-channel decay's) and over dk (v's
      G^T k, beta's, the erasure's k^T G): K in training, K / 2 at init.
    * hyper_residual: n fixed streams (the mixing, M g, sum_k c_k g_k: K = 1); over the L blocks the branch's own change
      is coherent (K, its init and own parts of one scale, asserted); backward one branch gradient per block (K in
      training); the mixing's and the write's g x over the d features (K in training).
    * depth_read (zero, trainable query; n = L stack sources): the keys' mean square over d (squares, K); the logits
      over d, the grown query read aligned (trained); the softmax denominator over the L sources (positive, K); the
      mixture of L uncorrelated sources (K / 2 at init) whose change is aligned (K, trained); backward g . v_s over d,
      sum_s alpha_s dalpha_s over L, the keys' radial projection over d (K in training, K / 2 at init); the query's
      gradient over B uses x L sources: all independent at init ((B L)^(1/2)), aligned within a use in training
      (B^(1/2) L).
    * normalised residual: c = factor x step = L^-1 (derived, alpha = 1) or L^(-1/2) (imposed), memory M = 1/c blocks;
      each write c (b - x) adds to a stream M times its size, its -c x part coherent (K = gain = M, not a training
      reading), the carried gradient alike; the renormalisation's squares over d (K), its radial gradient (K in training); the
      step's gradient over the batch, independent (B^(1/2))."""
    kind, graph, name, scale, expected = HAND[case]
    g = graph()
    d = derive(g) if scale == "training" else derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    op = g.tensors[name].producer
    assert op.kind == kind
    if kind == "hyper_residual":
        assert d.forward[op.inputs[3].name] == d.own[op.inputs[3].name]
    got = [(s.what, s.length, s.gain, TRAINED_GAIN_READING in s.assumes) for s in of(op).accumulations(op, d)]
    assert got == expected


def test_fixed_length_sums_give_no_finding():
    """A sum over a fixed number of terms (streams, taps) has no growing K: lint reports no accumulation for it, and
    round to nearest's swamping says why it has no base value."""
    found = lint(hyper_graph(), ADAM, precision=Precision(BF16, BF16, BF16))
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


def _lookup():
    g = Graph()
    g.loss(g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed"))
    return g


def _grouped():
    g = Graph()
    g.loss(g.grouped(g.input("x", g.dim("in", width=1)), g.dim("members"), g.dim("out"), "W"))
    return g


@pytest.mark.parametrize("graph", [_lookup, _grouped], ids=["lookup", "grouped"])
def test_undeclared_sums_raise(graph):
    with pytest.raises(UndeclaredSums, match="not declared"):
        accumulation_errors(derive(graph()), BF16, "nearest")


def _measure(extract, setup, width, seq, batch, depth):
    """(K, ``ROWS`` rows of terms) from at least ``RUNS`` independently initialised models (the rows of one model share
    its weights); each run's terms must sum to the shipped value."""
    samples, length, seed = [], None, 0
    while seed < RUNS or sum(len(s) for s in samples) < ROWS:
        model, rec = run(width, seq, batch, seed, setup, depth)
        terms, computed, shipped = extract(model, rec)
        assert torch.allclose(computed, shipped, rtol=1e-9, atol=1e-12)    # the terms are the shipped op's sum
        length = terms.shape[-1]
        samples.append(rows(terms, seed)[:ROWS // RUNS])
        seed += 1
    return length, torch.cat(samples)[:ROWS]


@pytest.mark.parametrize("case", sorted(CASES), ids=lambda c: f"{c[0]}-{c[1]}")
def test_conformance(case):
    setup, name, axis, extract = CASES[case]
    s = declared(setup, name, case[1])
    keys = (("fp16", False), ("fp16", True), ("fp32", False))
    lengths, gains, errors = [], [], {key: [] for key in keys}
    for width, seq, batch, depth in SIZES[axis]:
        k, sample = _measure(extract, setup, width, seq, batch, depth)
        lengths.append(k)
        gains.append(float(sample.sum(1).pow(2).mean().sqrt() / sample.pow(2).mean().sqrt()))
        for fmt, stochastic in keys:
            dtype = {"fp16": torch.float16, "fp32": torch.float32}[fmt]
            # stochastic rounding: rms over SR_DRAWS independent roundings of the same terms (its own sampling noise)
            error = (sum(relative_rms_error(sample, dtype, stochastic, seed) ** 2
                         for seed in range(SR_DRAWS if stochastic else 1)) / (SR_DRAWS if stochastic else 1)) ** 0.5
            assert error <= float({"fp16": FP16, "fp32": FP32}[fmt].unit_roundoff) * k ** 0.5
            errors[(fmt, stochastic)].append(error)
    ratios = [size[{"width": 0, "seq": 1, "batch": 2, "depth": 3}[axis]] for size in SIZES[axis]]
    others = dict.fromkeys(s.length.axes, 1.0)
    assert [n / lengths[0] for n in lengths] == pytest.approx([s.length.value({**others, axis: r / ratios[0]})
                                                               for r in ratios])
    if case not in BOUND_ONLY:
        for key in keys[:2]:
            assert slope(ratios, errors[key]) == pytest.approx(float(s.length.get(axis)) / 2, abs=SLOPE_TOL), key
    assert max(errors[("fp32", False)]) < 1e-2 * min(errors[("fp16", False)])
    if case not in TRAINED_GAINS:
        assert slope(ratios, gains) == pytest.approx(float(s.gain.get(axis)), abs=SLOPE_TOL)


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
