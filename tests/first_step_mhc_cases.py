"""mHC first-step predictions and float64 execution checks at hashed seeds."""
import dataclasses
import math

import numpy as np

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, measurable, parameterize, provenance
from tensor_engine import latent as latent_module
from tensor_engine.along import Along
from tensor_engine.contract import update_contract
from tensor_engine.exponents import ONE
from tensor_engine.latent import PREDICTED_ZERO, Latent, conditional, valued
from tensor_engine.model_zoo.models import multi_stream, parallel_block
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.param_geometry import param_geometry
from tensor_engine.parameterization import Rule, Status
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives import mix as mix_module
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.step_constants import Stat, StepContext, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import Context
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.known_misses import listed
from tests.step_constants_cases import hashed_seeds

BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64, "half": 16, "joined": 64}
BATCH, SEQ, SEEDS, SEED_BLOCK = 2, 4, 48, 5
# Model error plus two measured standard errors. SGD's energy gain has twice the sign gain's relative error.
BUDGET = {"adam": 0.15, "sgd": 0.25, "muon": 0.15}
OPTIMIZERS = {"adam": ADAM, "sgd": SGD, "muon": MUON}
ZERO = 1e-9


def _copies(g, width=1):
    vocab, d, n = g.dim("vocab"), g.dim("d", width=width), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    return vocab, d, n, x


def _bias_before_norm():
    """A read of copies, then a bias of nonzero init, then a norm: the read's gradient is not orthogonal to it."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.act(g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre"), "sigmoid", name="A")
    read = g.bias(g.mix(gate, x, n, "read"), "rb", zero_init=False)
    g.loss(g.linear(g.norm(read, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _heads_from_fixed_kv(heads_grow):
    """Key-value heads (a fixed axis) repeated onto the query heads, an activation, an output map: grouped-query
    attention's value path. Fixed-size key-value heads copied onto growing query heads are per-use factors."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads = g.dim("heads", width=1) if heads_grow else g.dim("heads")
    kv, head_dim = g.dim("kv"), g.dim("hd") if heads_grow else g.dim("hd", width=1)
    v = g.expand(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), (kv, head_dim), "W_v"), (heads, head_dim),
                 "v_rep", new=())
    o = g.linear(g.act(v, "tanh", name="a"), d, "W_o")
    g.loss(g.linear(g.norm(o, "lnf", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _offset_act():
    """A shifted pre-activation: an activation's input with a derived nonzero mean."""
    g = Graph()
    i, h, o = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    z = g.offset(g.linear(g.input("x", i, encoding="dense"), h, "W1"), "sh", value=1.0)
    g.loss(g.linear(g.act(z, "tanh", name="a"), o, "W2"), CROSS_ENTROPY)
    return g


def _shifted_read(shift, values="sigmoid"):
    """Copies of an activation (a derived nonzero mean) read by a gate, shifted, then normalised: the read is one
    summand of the shifted tensor, whose cosine with it carries the means' cross term."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    v = g.expand(g.act(g.linear(g.input("tokens", vocab), d, "embed"), values, name="v"), (n, d), "copies", new=(0,))
    gate = g.act(g.bias(g.linear(g.norm(v, "vh", gain=False), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.offset(g.mix(gate, v, n, "read"), "shift", value=shift), "ln", gain=False), vocab,
                    "head"), CROSS_ENTROPY)
    return g


def _written(whole, gate_fn="sigmoid", streams="n", through=None, random_bias=False, between=None, sharp=None,
             gain=None):
    """Gates times a branch, written into the streams and normalised over the streams and features (``whole``) or per
    stream: the write gates' gradient is orthogonal to the gates (whole) or zero (per stream); the normalisation's
    statistic varies per use with the gates. ``through(g, write, embedding)``: an op between the write and the norm;
    ``sharp``: a fixed factor on the gates' pre-activation. ``gain``: a learned scalar's base init before the bias."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim(streams)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    if gate_fn is None:
        gate = g.offset(g.linear(e, (n,), "W_post"), "shift", value=0.5)
    else:
        z = g.linear(e, (n,), "W_post")
        if gain is not None:
            g.init_laws["alpha"] = "const"
            z = g.gain(z, "alpha", dims=())
            g.init_constants["alpha"] = gain
            z.producer.attrs["parameter_shape"] = (1,)
        z = g.bias(z, "S_post", zero_init=not random_bias)
        if sharp is not None:
            z = g.scale(z, ONE, name="sharp", base_factor=sharp)
        gate = g.act(z, gate_fn, name="C")
    if between is not None:
        gate = between(g, gate)
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)),
                  "write")
    if through is not None:
        write = through(g, write, e)
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims if whole else (d,)), vocab, "head"), CROSS_ENTROPY)
    return g


def _gated_residual(kind="rms", sharp=1.0, loud=1.0):
    """The embedding plus a per-token scalar gate (sigmoid of a linear of the embedding, its pre-activation times
    ``sharp``) times a branch (times ``loud``), then a gained final norm and a head: the norm's statistic varies per
    token with the gate."""
    g = Graph()
    vocab, d, one = g.dim("vocab"), g.dim("d", width=1), g.dim("one")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    z = g.scale(g.bias(g.linear(e, (one,), "W_gate"), "b_gate"), ONE, name="sharp", base_factor=sharp)
    branch = g.scale(g.linear(e, d, "W_b"), ONE, name="loud", base_factor=loud)
    write = g.mul(g.expand(g.act(z, "sigmoid", name="s"), (one, d), "sx", new=(1,)),
                  g.expand(branch, (one, d), "bx", new=(0,)), "write")
    res = g.add(g.expand(e, (one, d), "ex", new=(0,)), write, "res")
    g.loss(g.linear(g.norm(res, "ln_f", over=(d,), kind=kind), vocab, "head"), CROSS_ENTROPY)
    return g


THROUGH = {
    "relu": lambda g, w, e: g.act(w, "relu", name="post"),
    "dropout": lambda g, w, e: g.dropout(w, 0.1, "drop"),
    "concat": lambda g, w, e: g.concat([w, w], (w.dims[0], g.dim("joined", width=1)), "cat"),
    "add": lambda g, w, e: g.add(g.linear(g.input("ids", g.dims["vocab"]), w.dims, "E_s"), w, "sum"),
    "offset": lambda g, w, e: g.offset(w, "shift", value=1.0),
    **{f"offset_{c}": lambda g, w, e, c=c: g.offset(w, "shift", value=c) for c in (0.05, 0.3)},
}


def _read_through(fn):
    """Copies of tanh values read by a gate, an activation, a normalisation: a positively homogeneous one keeps the
    read's orthogonality to it (the read gate's gradient is zero), another does not derive it."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    v = g.expand(g.act(g.linear(g.input("tokens", vocab), d, "embed"), "tanh", name="v"), (n, d), "copies", new=(0,))
    gate = g.act(g.bias(g.linear(g.norm(v, "vh", gain=False), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.act(g.mix(gate, v, n, "read"), fn, name="post"), "ln", gain=False), vocab, "head"),
           CROSS_ENTROPY)
    return g


def _nested_sum(shift):
    """A read of sigmoid copies plus two sigmoid tensors (one shifted by ``shift``), summed in two adds, normalised:
    the second split of a share whose first split had a cross term of means."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    v = g.expand(g.act(e, "sigmoid", name="v"), (n, d), "copies", new=(0,))
    gate = g.act(g.bias(g.linear(g.norm(v, "vh", gain=False), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    first = g.act(g.linear(e, d, "W_s1"), "sigmoid", name="s1")
    if shift:
        first = g.offset(first, "shift", value=shift)
    second = g.act(g.linear(e, d, "W_s2"), "sigmoid", name="s2")
    total = g.add(g.add(g.mix(gate, v, n, "read"), first, "a1"), second, "a2")
    g.loss(g.linear(g.norm(total, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _summed_sigmoids(shift, *, fresh=False):
    """A sigmoid and two maps of a shared embedding, with or without private linear directions."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.act(g.linear(e, d, "W_a"), "sigmoid", name="s_a")
    first, second = (g.linear(e, d, f"W_{k}") for k in ("s1", "s2"))
    if not fresh:
        first, second = (g.act(t, "sigmoid", name=f"s_{k}") for k, t in (("s1", first), ("s2", second)))
    if shift:
        first = g.offset(first, "shift", value=shift)
    g.loss(g.linear(g.norm(g.add(g.add(a, first, "a1"), second, "a2"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _zero_mean_read(gate_fn=None):
    """Copies read by zero-mean gates (a linear of their norm, bare or through tanh), normalised: the read's per-use
    mean square is S^2 |v|^2 with S the gates' sum, one square whose law reaches 0."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    gate = g.linear(g.norm(x, "xh", gain=False), (n,), "W_pre")
    if gate_fn is not None:
        gate = g.act(gate, gate_fn, name="A")
    g.loss(g.linear(g.norm(g.mix(gate, x, n, "read"), "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _mixed_biased_written(**sinkhorn):
    """A biased Sinkhorn mix and a fresh gated write, normalised together."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    d_ff = g.dim("d_ff", width=1)
    xh = g.norm(x, "xh", gain=False)
    logits = g.bias(g.linear(xh, (n, n), "W_res"), "S_res")
    weights = g.sinkhorn(logits, n, n, "B", **sinkhorn)
    mixed = g.bias(g.mix(weights, x, n, "mixed"), "yb", zero_init=False)
    gate = g.act(g.bias(g.linear(xh, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    read = g.norm(g.mix(g.act(g.linear(xh, (n,), "W_pre"), "sigmoid", name="A"), x, n, "rd"), "l0")
    branch = g.linear(g.act(g.linear(read, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(branch, (n, d), "bx", new=(0,)), "write")
    g.loss(g.linear(g.norm(g.add(mixed, write, "X1"), "ny", gain=False, over=(n, d)), vocab, "head"), CROSS_ENTROPY)
    return g


def _gated_experts():
    """Sigmoid gates weighing independent experts (a linear onto (n, d)), normalised: values independent along the
    summed axis, read by the mix's own rule (not `mixed_stream`)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    gates = g.act(g.bias(g.linear(e, (n,), "W_r"), "S_r"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(gates, g.linear(e, (n, d), "W_e"), n, "mixed"), "ln", gain=False), vocab, "head"),
           CROSS_ENTROPY)
    return g


def _mixed_copies(sinkhorn=True):
    """Copies mixed by a Sinkhorn (or a sigmoid) of their norm, read out over the streams and features (no normalisation
    of the mix): the logits' cotangent is constant along the sources, which the Sinkhorn annihilates."""
    g = Graph()
    vocab, d, n, x = _copies(g)
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    mixing = g.sinkhorn(logits, n, n, "B") if sinkhorn else g.act(logits, "sigmoid", name="B")
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), vocab, "head"), CROSS_ENTROPY)
    return g


def _norm_stack():
    """embed -> norm -> MLP -> norm -> head, no streams: the plain stack whose final norm's gain reads its statistic at
    the mean (`NORM_STATISTIC_AT_MEAN`)."""
    g = Graph()
    vocab, d, f = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln_in")
    h = g.linear(g.act(g.linear(h, f, "W_up"), "gelu", name="up"), d, "W_down")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def _gated_mix(reshaped=False, normalised=False):
    """Mix copies with Sinkhorn weights and gate by a second embedding before the readout."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    tokens = g.input("tokens", vocab)
    gate = g.expand(g.linear(tokens, d, "E_gate"), (n, d), "gate_copies", new=(0,))
    if reshaped:
        gate = g.reshape(gate, (n, d), "gate")
    x = g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,))
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    y = g.mul(g.mix(g.sinkhorn(logits, n, n, "B", eps=0.0), x, n, "mixed"), gate, "gated")
    if normalised:
        y = g.norm(y, "ln", gain=False, over=y.dims)
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


def _written_shared(shift):
    """Sharpened sigmoid gates and a branch reading norm(embedding + shift): every use's gate input shares the direction
    of the constant shift, so the gates' pre-activations share one weight-draw component across uses."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.norm(g.offset(g.linear(g.input("tokens", vocab), d, "embed"), "shift", value=shift), "en", gain=False)
    z = g.scale(g.bias(g.linear(e, (n,), "W_post"), "S_post"), ONE, name="sharp", base_factor=4.0)
    write = g.mul(g.expand(g.act(z, "sigmoid", name="C"), (n, d), "Cx", new=(1,)),
                  g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)), "write")
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims), vocab, "head"), CROSS_ENTROPY)
    return g


def _two_sources(shared):
    """A gate sigmoid(sigmoid(z_a) sigmoid(z_c)) of two sources, one reading the embedding, the other the shifted
    embedding's norm (``shared``: a component every use shares) or the embedding too, weighing a write."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    other = g.norm(g.offset(e, "shift", value=3.0), "en", gain=False) if shared else e
    a = g.act(g.linear(other, (n,), "W_a"), "sigmoid", name="A")
    c = g.act(g.linear(e, (n,), "W_c"), "sigmoid", name="B")
    gate = g.act(g.mul(a, c, "ab"), "sigmoid", name="C")
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)),
                  "write")
    g.loss(g.linear(g.norm(write, "ny", gain=False, over=write.dims), vocab, "head"), CROSS_ENTROPY)
    return g


def _written_read(copy=0.0, *, eps=1e-12):
    """Streams written as sigmoid gates times one branch, X_j = C_j b (``copy``: plus that multiple of a copy of the
    embedding), read by sigmoid gates of their norm and normalised: without the copy the read is a positive scalar
    times b, which the norm cancels at eps=0, so every gate's gain is exactly 0 there."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    C = g.act(g.bias(g.linear(e, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    X = g.mul(g.expand(C, (n, d), "Cx", new=(1,)), g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)), "write")
    if copy:
        X = g.add(X, g.scale(g.expand(e, (n, d), "copies", new=(0,)), ONE, name="small", base_factor=copy), "X")
    A = g.act(g.bias(g.linear(g.norm(X, "xh", gain=False, eps=eps), (n,), "W_pre"), "S_pre"), "sigmoid", name="A")
    g.loss(g.linear(g.norm(g.mix(A, X, n, "read"), "ln", gain=False, eps=eps), vocab, "head"), CROSS_ENTROPY)
    return g


def _scaled_copies(eps=0.0):
    """Copies mixed by a one-iteration Sinkhorn of their norm (eps 1e-2): rows not summing to 1 make X_j = r_j x,
    collapsed by sigmoid gates of their norm and normalised at eps=0, so W_res / S_res have exactly no gain."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,))
    logits = g.bias(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), "S_res")
    X = g.mix(g.sinkhorn(logits, n, n, "B", iters=1, eps=1e-2), x, n, "mixed")
    pre = g.act(g.bias(g.linear(g.norm(X, "xf", gain=False, eps=eps), (n,), "W_head_pre"), "S_head_pre"), "sigmoid",
                name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f", eps=eps), vocab, "head"), CROSS_ENTROPY)
    return g


def _capped():
    """A gated write normalised, then a scale of the logits after the head (a fixed-size output downstream of the
    gated statistic, not a source of its latent)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    e = g.linear(g.input("tokens", vocab), d, "embed")
    gate = g.act(g.bias(g.linear(e, (n,), "W_post"), "S_post"), "sigmoid", name="C")
    write = g.mul(g.expand(gate, (n, d), "Cx", new=(1,)), g.expand(g.linear(e, d, "W_b"), (n, d), "bx", new=(0,)),
                  "write")
    logits = g.linear(g.norm(write, "ny", gain=False, over=write.dims), vocab, "head")
    g.loss(g.scale(logits, ONE, name="cap", base_factor=2.0), CROSS_ENTROPY)
    return g


GQA_BASE = {"vocab": 32, "d": 32, "heads": 4, "kv": 2, "hd": 8}
CASES = {
    "multi_stream": (lambda: multi_stream(blocks=2), BASE, {}),
    "multi_stream_single_block": (lambda: multi_stream(blocks=1), BASE, {}),
    "multi_stream_1": (lambda: multi_stream(blocks=2, streams=1), {**BASE, "n": 1}, {}),
    "hyper_1": (lambda: conformance_graph(streams=1), {**BASE, "n": 1}, {"stream": 2}),
    "gated_mix": (_gated_mix, BASE, {}),
    "gated_residual": (_gated_residual, {**BASE, "one": 1}, {}),
    "gated_residual_loud": (lambda: _gated_residual(sharp=4.0, loud=4.0), {**BASE, "one": 1}, {}),
    "gated_residual_loud_layer": (lambda: _gated_residual("layer", 4.0, 4.0), {**BASE, "one": 1}, {}),
    "gated_mix_reshaped": (lambda: _gated_mix(reshaped=True), BASE, {}),
    "gated_mix_normalised": (lambda: _gated_mix(normalised=True), BASE, {}),
    "mixed_copies": (_mixed_copies, BASE, {}),
    "hyper": (conformance_graph, BASE, {"stream": 2}),
    "hyper_single_block": (conformance_graph, BASE, {"stream": 1}),
    "bias_before_norm": (lambda: _bias_before_norm(), BASE, {}),
    "gqa_growing": (lambda: _heads_from_fixed_kv(True), {**GQA_BASE, "kv": 1}, {}),
    "gqa_fixed": (lambda: _heads_from_fixed_kv(False), GQA_BASE, {}),
    "offset_act": (_offset_act, {"in": 16, "hidden": 32, "out": 8}, {}),
    "shifted_read": (lambda: _shifted_read(0.5), BASE, {}),
    "shifted_read_negative": (lambda: _shifted_read(-0.5), BASE, {}),
    "shifted_read_tanh": (lambda: _shifted_read(0.5, "tanh"), BASE, {}),
    "written_whole": (lambda: _written(True), BASE, {}),
    "written_per_stream": (lambda: _written(False), BASE, {}),
    "written_tanh": (lambda: _written(True, "tanh"), BASE, {}),
    "written_tanh_two": (lambda: _written(True, "tanh", "two"), {**BASE, "two": 2}, {}),
    **{f"written_tanh_{op}": (lambda op=op: _written(True, "tanh", through=THROUGH[op]), BASE, {}) for op in THROUGH},
    "written_sharp": (lambda: _written(True, sharp=4.0), BASE, {}),
    "written_two": (lambda: _written(True, streams="two"), {**BASE, "two": 2}, {}),
    "written_relu": (lambda: _written(True, "relu"), BASE, {}),
    "written_relu_scaled": (lambda: _written(True, "relu", between=lambda g, x: g.scale(x, name="s")), BASE, {}),
    "written_shifted_gaussian": (lambda: _written(True, None), BASE, {}),
    "written_gained": (lambda: _written(True, gain=0.25), BASE, {}),
    "written_random_bias": (lambda: _written(True, random_bias=True), BASE, {}),
    "written_tanh_biased": (lambda: _written(True, "tanh", random_bias=True), BASE, {}),
    "relu_read": (lambda: _read_through("relu"), BASE, {}),
    "lin_read": (lambda: _zero_mean_read(), BASE, {}),
    "tanh_read": (lambda: _zero_mean_read("tanh"), BASE, {}),
    "gelu_read": (lambda: _read_through("gelu"), BASE, {}),
    "nested_sum": (lambda: _nested_sum(0.0), BASE, {}),
    "nested_sum_negative": (lambda: _nested_sum(-1.0), BASE, {}),
    "mixed_biased_written": (_mixed_biased_written, BASE, {}),
    "gated_experts": (_gated_experts, BASE, {}),
    "summed_sigmoids": (lambda: _summed_sigmoids(0.0), BASE, {}),
    "summed_sigmoids_shifted": (lambda: _summed_sigmoids(-1.0), BASE, {}),
    "summed_fresh": (lambda: _summed_sigmoids(0.0, fresh=True), BASE, {}),
    "multi_stream_3": (lambda: multi_stream(blocks=3), BASE, {}),
    "multi_stream_vocab2": (lambda: multi_stream(blocks=2), {**BASE, "vocab": 2}, {}),
    "mixed_biased_written_vocab2": (_mixed_biased_written, {**BASE, "vocab": 2}, {}),
    "written_shared": (lambda: _written_shared(3.0), {**BASE, "n": 16}, {}),
    "norm_stack": (_norm_stack, BASE, {}),
    "norm_stack_vocab4": (_norm_stack, {**BASE, "vocab": 4}, {}),
    "two_sources_shared": (lambda: _two_sources(True), BASE, {}),
    "two_sources": (lambda: _two_sources(False), BASE, {}),
    "capped": (_capped, BASE, {}),
    "written_read": (lambda: _written_read(eps=0.0), BASE, {}),
    "written_read_copy": (lambda: _written_read(1.0), BASE, {}),
    "near_copies_0.1": (lambda: _written_read(0.1), BASE, {}),
    "near_copies_0.01": (lambda: _written_read(0.01), BASE, {}),
    "scaled_copies": (_scaled_copies, BASE, {}),
    "written_read_eps": (_written_read, BASE, {}),
    "scaled_copies_eps": (lambda: _scaled_copies(1e-12), BASE, {}),
    "parallel_block": (parallel_block, {"vocab": 64, "d_model": 32, "d_ff": 64, "heads": 4, "kv_heads": 1,
                                        "head_dim": 8}, {}),
}


def _case_derivation(case, optimizer):
    build, _, _ = CASES[case]
    graph = build()
    return graph, derive_for(graph, optimizer, init_independent_of=("depth",))


def _model(case, optimizer):
    graph, derivation = _case_derivation(case, optimizer)
    _, base, depth = CASES[case]
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": 1}), depth))


def _predict(case, name, batch=BATCH, seq=SEQ):
    optimizer = OPTIMIZERS[name]
    return step_constants(_model(case, optimizer), optimizer, batch=batch, seq_len=seq, betas=DEFAULT_BETAS)


def _measured(case, name, batch=BATCH, seq=SEQ, seeds=SEEDS):
    optimizer = OPTIMIZERS[name]
    graph, derivation = _case_derivation(case, optimizer)
    _, base, depth = CASES[case]
    runs = [measure_first_step(graph, optimizer, base, {"width": 1}, batch=batch, seq=seq, seed=seed,
                               derivation=derivation, base_depth=depth).gain
            for seed in hashed_seeds(seeds, SEED_BLOCK)]
    return {key: np.array([run[key] for run in runs]) for key in runs[0]}


def _misses(case, name, predicted, params=None, batch=BATCH, seq=SEQ, seeds=SEEDS, *, measured=None,
            cancellations=()):
    """The parameters (of ``params``, default all) whose predicted gain falls outside the budget of the measured one
    (plus two standard errors and the latent quadrature's interval half-width, `ParamStep.quadrature_error`), structural
    zeros (``cancellations``) bounded apart, a prediction below `PREDICTED_ZERO` passing only with a
    measurement below `ZERO` or within budget; a refused use misses: (key, predicted or its refusal, measured mean, its
    standard error)."""
    if measured is None:
        measured = _measured(case, name, batch, seq, seeds)
    if params is not None:
        assert set(params) <= {key[0] for key in measured}
    total = sum(gains.mean() for gains in measured.values())
    resolution = PREDICTED_ZERO * total
    misses = []
    for key, gains in measured.items():
        if params is not None and key[0] not in params:
            continue
        mean, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
        step = predicted.params.get(key)
        if step is None and key not in predicted.zero:
            misses.append((key, predicted.refused.get(key, "neither derived nor refused"), mean, se))
            continue
        pred = 0.0 if step is None else step.gain
        if pred == 0.0 or key in cancellations:
            if abs(pred) > resolution or abs(mean) > ZERO * total:
                misses.append((key, pred, mean, se))
        elif abs(pred) <= resolution and abs(mean) <= ZERO * total:
            continue
        elif not mean or abs(pred / mean - 1.0) > BUDGET[name] + (2.0 * se + quadrature(step) * abs(pred)) / mean:
            misses.append((key, pred, mean, se))
    return misses


def quadrature(step) -> float:
    """A latent-read gain's relative interval half-width (0: read without the latent)."""
    return step.quadrature_error or 0.0


LISTED = listed("first-step misses")    # (case, optimizer, batch, seq, seeds, parameter) -> its pinned ratio
PIN = 1e-3      # the pins' recorded precision: the hashed seeds make a measurement move only with the code


def _assert_listed_misses(case, name, predicted, batch=BATCH, seq=SEQ, seeds=SEEDS):
    """Every parameter compared: the parameters missing their budget are exactly the listed ones, both ways, each at
    its pinned predicted / measured ratio."""
    found = _misses(case, name, predicted, None, batch, seq, seeds)
    misses = {key[0]: pred / mean for key, pred, mean, _ in found}
    assert len(misses) == len(found), ("a parameter misses at several layers: pin them apart", found)
    pinned = {key[-1]: ratio for key, ratio in LISTED.items() if key[:-1] == (case, name, batch, seq, seeds)}
    assert misses.keys() <= pinned.keys(), ("unlisted", misses)
    assert pinned.keys() <= misses.keys(), ("closed: remove it from tests/known_misses.py", pinned.keys() - misses)
    moved = {p: misses[p] for p, ratio in pinned.items() if abs(misses[p] - ratio) > PIN}
    assert not moved, ("moved off its pin", moved, pinned)


LOST_DIRECTIONS = r"lost directions.*are not derived"


def _drop_mix_moments(monkeypatch, field, where):
    mixed_stream = mix_module.mixed_stream

    def drop_moments(sc, op, *args):
        out, backward = mixed_stream(sc, op, *args)

        def back(g):
            if where(op) and (field != "lost" or g.lost is not None and not g.lost.empty):
                g = dataclasses.replace(g, **{field: None})
            return backward(g)
        return out, back

    monkeypatch.setattr(mix_module, "mixed_stream", drop_moments)


def _fixed_model(graph, sizes, optimizer, **kwargs):
    """Unit rules for ``optimizer``'s contract."""
    geometry = param_geometry(graph)
    rules = {name: Rule(name, "", ONE, ONE, ONE, ONE, role=None, stock=None, status=Status.STEPPED,
                        contract=update_contract(optimizer, p, geometry[name]))
             for name, p in graph.params.items()}
    return GraphModel(graph, None, rules, Shape(sizes, _ratios_of({"width": 1}), {}), **kwargs)


def _local(sizes, init=1.0, multiplier=1.0, *, graph=None):
    size = sizes.__getitem__
    return StepContext(Context(size, size, lambda op: 1.0, lambda op: init, lambda op: multiplier,
                               lambda op: 1, {}), 1, 1, frozenset(),
                       facts=None if graph is None else measurable.analyse(graph),
                       provenance=None if graph is None else provenance.init_provenance(graph))


def _back(tensor, inputs, incoming, sc):
    op = tensor.producer
    return PRIMITIVES[op.kind].first_step(op, inputs, None, sc).backward(incoming)


def _latent_rule(tensor, arrays, sc):
    op = tensor.producer
    normal = Stat(1.0, along=Along(0.0))
    xs = [valued(np.asarray(a, dtype=float), normal, sc, t.dims) for a, t in zip(arrays, op.inputs)]
    return Latent({}, 0, {}, np.empty(0), np.empty(0)).executed(op, xs, 1.0, sc)[0]


def _drawn(rho, groups, size=1, seed=0):
    """Draws of one source of ``size`` entries sharing ``rho`` across uses, in groups of `latent.GROUP` per-use draws
    sharing a common draw (Gaussian, as `latent._drawn`'s): their `latent.conditional` weights and source normals."""
    rng = np.random.default_rng(seed)
    shared = {0: rho}
    latents = [Latent({0: 0}, size, {}, rng.standard_normal(size), c, shared=shared)
               for c in rng.standard_normal((groups, size)) for _ in range(latent_module.GROUP)]
    normals = np.array([math.sqrt(rho) * d.common + math.sqrt(1.0 - rho) * d.normals for d in latents])
    return conditional(latents), normals


def _own(groups):
    """The weights reading each group's own draws alone."""
    return np.kron(np.eye(groups), np.full((1, latent_module.GROUP), 1 / latent_module.GROUP))
